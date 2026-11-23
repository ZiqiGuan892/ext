#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: subprocess_worker_persistent.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-25
创建时间: 21:26:28
描述: 
    持久化子进程 worker 脚本（v3.23 性能优化）
    
    与 subprocess_worker.py 的区别：
    - subprocess_worker.py: 一次性处理，处理完就退出
    - subprocess_worker_persistent.py: 长期运行，循环处理多个任务
    
    关键特性：
    1. 循环从 stdin 读取任务（JSON 格式，每行一个）
    2. 第一次调用时初始化处理器（缓存）
    3. 后续任务复用处理器（模型只加载一次）
    4. 收到 SHUTDOWN 命令时优雅退出
    
    性能提升：
    - 旧版：每个任务启动新进程，模型重复加载
    - 新版：进程持久化，模型只加载一次
    - 提升：10-100 倍（取决于模型加载时间）

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import sys
import os
import json
import traceback
import importlib
from pathlib import Path
from typing import Any, Dict, Optional

# v3.25: Worker ID 日志前缀（全局变量，在 main() 中初始化）
_log_prefix = ""

# 全局缓存处理器（在第一次任务时初始化）
_cached_processor: Optional[Any] = None
_cached_processor_config: Optional[Dict[str, Any]] = None


def _parse_dtype(dtype_str: str) -> type:
    """
    解析dtype字符串为实际类型

    参数:
        dtype_str: 类型字符串（如 "builtins.str" 或 "str"）

    返回:
        类型对象
    """
    # 内置类型映射
    builtin_types = {
        "str": str,
        "int": int,
        "float": float,
        "bytes": bytes,
        "bool": bool,
        "builtins.str": str,
        "builtins.int": int,
        "builtins.float": float,
        "builtins.bytes": bytes,
        "builtins.bool": bool,
    }

    if dtype_str in builtin_types:
        return builtin_types[dtype_str]

    # 其他类型：尝试动态导入
    if "." in dtype_str:
        module_path, class_name = dtype_str.rsplit(".", 1)
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
    else:
        # 尝试builtins
        return getattr(__builtins__, dtype_str)


def load_processor_class(module_path: str, class_name: str) -> type:
    """
    动态加载处理器类

    参数:
        module_path: 模块路径（如 "my_module.processors"）
        class_name: 类名（如 "UppercaseProcessor"）

    返回:
        处理器类
    """
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def initialize_processor(task_data: Dict[str, Any]) -> Any:
    """
    初始化处理器（仅第一次调用）

    参数:
        task_data: 任务数据字典

    返回:
        处理器实例
    """
    global _cached_processor, _cached_processor_config

    # 添加额外的sys.path (如果有)
    extra_paths = task_data.get("extra_sys_paths", [])
    for path in extra_paths:
        if path not in sys.path:
            sys.path.insert(0, path)

    # 1. 加载处理器类
    processor_cls = load_processor_class(
        task_data["processor_module"],
        task_data["processor_class"]
    )

    # 2. 反序列化 Pydantic BaseModel（如果有）
    from pydantic import BaseModel

    def deserialize_value(value):
        """反序列化值，支持 Pydantic BaseModel"""
        if isinstance(value, dict) and "__pydantic__" in value:
            # 动态导入类型
            module_name, class_name = value["__dtype__"].rsplit(".", 1)
            module = importlib.import_module(module_name)
            dtype = getattr(module, class_name)

            # 使用 Pydantic 官方 API 恢复
            return dtype.model_validate(value["__pydantic__"])
        return value

    # 反序列化 args 和 kwargs
    deserialized_args = [deserialize_value(
        arg) for arg in task_data["processor_init_args"]]
    deserialized_kwargs = {k: deserialize_value(
        v) for k, v in task_data["processor_init_kwargs"].items()}

    # [GPU 分配修复] 根据 CUDA_VISIBLE_DEVICES 自动设置 device
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    if cuda_visible:
        target_device = 'cuda'

        # 遍历所有 kwargs，查找并修改 Pydantic config 对象的 device 字段
        for key, value in deserialized_kwargs.items():
            if isinstance(value, BaseModel) and hasattr(value, 'device'):
                deserialized_kwargs[key] = value.model_copy(
                    update={'device': target_device})

    # 3. 创建处理器实例（模型加载发生在这里）
    # [Bug Fix v3.27] 临时重定向 stdout，防止第三方库（如 funasr）打印版本信息干扰 JSON 通信
    print(
        f"{_log_prefix}[PERSISTENT] Initializing processor {task_data['processor_class']}...", file=sys.stderr)

    import io
    original_stdout = sys.stdout
    sys.stdout = io.StringIO()  # 临时重定向 stdout 到内存

    try:
        processor = processor_cls(*deserialized_args, **deserialized_kwargs)
    finally:
        # 恢复 stdout（无论是否成功）
        captured_output = sys.stdout.getvalue()
        sys.stdout = original_stdout

        # 如果有捕获的输出，输出到 stderr（方便调试）
        if captured_output.strip():
            print(
                f"{_log_prefix}[PERSISTENT] Captured stdout during init: {captured_output.strip()}", file=sys.stderr)

    print(
        f"{_log_prefix}[PERSISTENT] Processor initialized successfully", file=sys.stderr)

    # 缓存处理器和配置
    _cached_processor = processor
    _cached_processor_config = {
        "module": task_data["processor_module"],
        "class": task_data["processor_class"],
        "args": task_data["processor_init_args"],
        "kwargs": task_data["processor_init_kwargs"],
    }

    return processor


def execute_task(task_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    执行单个任务（复用缓存的处理器）

    参数:
        task_data: 任务数据字典

    返回:
        结果字典
    """
    global _cached_processor

    try:
        # 获取或初始化处理器
        if _cached_processor is None:
            processor = initialize_processor(task_data)
        else:
            processor = _cached_processor
            print(
                f"{_log_prefix}[PERSISTENT] Reusing cached processor", file=sys.stderr)

        # 获取 path_modes
        input_path_modes = task_data.get("input_path_modes", [])
        output_path_modes = task_data.get("output_path_modes", [])

        # 4. 准备输入数据（根据 path_modes）
        from modelbest_audio_dataset.core.production.blueprint_driven_production.storage.serializer import load_data

        input_data = []
        for i, (file_path, dtype_str) in enumerate(zip(task_data["input_files"], task_data["input_dtypes"])):
            # 检查是否为 path 模式
            is_path_mode = i < len(
                input_path_modes) and input_path_modes[i] == "input"

            if is_path_mode:
                # Path 模式：直接传递路径（零拷贝）
                input_data.append(Path(file_path))
            else:
                # 正常模式：加载数据
                dtype = _parse_dtype(dtype_str)
                data = load_data(Path(file_path), dtype)
                input_data.append(data)

        # 5. 准备输出路径（对于 path 模式的输出）
        output_paths = []
        for i, file_path in enumerate(task_data["output_files"]):
            # 确保输出目录存在
            path_obj = Path(file_path)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            output_paths.append(path_obj)

            # 检查是否为 path 模式
            is_path_mode = i < len(
                output_path_modes) and output_path_modes[i] == "output"

            if is_path_mode:
                # Path 模式：将路径添加到输入参数中
                input_data.append(path_obj)

        # 6. 执行处理器
        result = processor(*input_data)

        # 7. 保存输出数据（仅对非 path 模式的输出）
        from modelbest_audio_dataset.core.production.blueprint_driven_production.storage.serializer import save_data

        if result is not None:
            if len(task_data["output_files"]) == 1:
                # 单输出
                results = [result]
            else:
                # 多输出（tuple）
                results = list(result)
        else:
            # Path 模式下处理器返回 None
            results = []

        for i, (file_path, dtype_str) in enumerate(zip(task_data["output_files"], task_data["output_dtypes"])):
            # 检查是否为 path 模式
            is_path_mode = i < len(
                output_path_modes) and output_path_modes[i] == "output"

            if is_path_mode:
                # Path 模式：处理器已直接写入文件，不需要保存
                continue
            else:
                # 正常模式：保存数据
                dtype = _parse_dtype(dtype_str)
                save_data(output_paths[i], results[i], dtype)

        return {
            "status": "success",
            "file_id": task_data["file_id"]
        }

    except Exception as e:
        return {
            "status": "failed",
            "file_id": task_data["file_id"],
            "error": str(e),
            "traceback": traceback.format_exc()
        }


def main() -> None:
    """
    主函数：持久化运行，循环处理任务

    通信协议：
    - 输入：每行一个 JSON 对象
    - 输出：每行一个 JSON 结果
    - 特殊命令：{"command": "SHUTDOWN"} 用于优雅退出
    """
    # v3.25: 读取 worker_id（用于日志显示）
    global _log_prefix
    worker_id = os.environ.get('WORKER_ID', '?')
    gpu_id = os.environ.get('GPU_ID', None)

    # v3.29: 同时显示 worker_id 和 gpu_id
    if gpu_id is not None:
        _log_prefix = f"[Worker-{worker_id}(GPU-{gpu_id})]"
    else:
        _log_prefix = f"[Worker-{worker_id}]"
    log_prefix = _log_prefix

    # [DEBUG] 打印环境信息
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'NOT_SET')
    print(
        f"{log_prefix}[PERSISTENT] Started persistent worker", file=sys.stderr)
    print(
        f"{log_prefix}[PERSISTENT] CUDA_VISIBLE_DEVICES={cuda_visible}", file=sys.stderr)
    print(f"{log_prefix}[PERSISTENT] PID={os.getpid()}", file=sys.stderr)
    sys.stderr.flush()

    task_count = 0

    try:
        # 循环处理任务
        while True:
            # 从 stdin 读取一行 JSON
            line = sys.stdin.readline()

            # 如果 EOF，退出
            if not line:
                print(
                    f"{log_prefix}[PERSISTENT] EOF received, shutting down gracefully", file=sys.stderr)
                break

            line = line.strip()
            if not line:
                continue

            try:
                task_data = json.loads(line)
            except json.JSONDecodeError as e:
                error_result = {
                    "status": "failed",
                    "error": f"Invalid JSON: {e}",
                    "traceback": traceback.format_exc()
                }
                print(json.dumps(error_result))
                sys.stdout.flush()
                continue

            # 检查是否是 SHUTDOWN 命令
            if task_data.get("command") == "SHUTDOWN":
                print(
                    f"{log_prefix}[PERSISTENT] SHUTDOWN command received, processed {task_count} tasks", file=sys.stderr)
                break

            # 执行任务
            task_count += 1
            print(
                f"{log_prefix}[PERSISTENT] Processing task #{task_count}: file_id={task_data.get('file_id', 'unknown')}", file=sys.stderr)
            sys.stderr.flush()

            result = execute_task(task_data)

            # 输出结果（一行 JSON）
            print(json.dumps(result))
            sys.stdout.flush()

            print(
                f"{log_prefix}[PERSISTENT] Task #{task_count} completed: {result['status']}", file=sys.stderr)
            sys.stderr.flush()

    except KeyboardInterrupt:
        print(
            f"{log_prefix}[PERSISTENT] KeyboardInterrupt, processed {task_count} tasks", file=sys.stderr)
    except Exception as e:
        print(f"{log_prefix}[PERSISTENT] Fatal error: {e}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        sys.exit(1)

    print(
        f"{log_prefix}[PERSISTENT] Worker exiting normally after {task_count} tasks", file=sys.stderr)
    sys.exit(0)


if __name__ == "__main__":
    main()
