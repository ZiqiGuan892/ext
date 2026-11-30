#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: subprocess_worker.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-14
创建时间: 03:30:00
描述: 子进程worker脚本，用于在指定的Python环境中执行处理器

这个脚本作为独立的子进程运行，通过JSON格式与父进程通信：
- 从stdin读取任务数据（JSON格式）
- 执行处理器
- 将结果写入stdout（JSON格式）

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import sys
import os
import json
import traceback
import importlib
from pathlib import Path
from typing import Any, Dict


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


def execute_task(task_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    执行单个任务

    参数:
        task_data: 任务数据字典，包含：
            - processor_module: 处理器模块路径
            - processor_class: 处理器类名
            - processor_init_args: 初始化位置参数
            - processor_init_kwargs: 初始化关键字参数
            - input_files: 输入文件路径列表
            - input_dtypes: 输入数据类型列表
            - output_files: 输出文件路径列表
            - output_dtypes: 输出数据类型列表
            - file_id: 文件ID
            - extra_sys_paths: (可选) 额外的sys.path路径列表
            - input_path_modes: (可选) 输入 Path 模式列表
            - output_path_modes: (可选) 输出 Path 模式列表

    返回:
        结果字典
    """
    try:
        # 添加额外的sys.path (如果有)
        extra_paths = task_data.get("extra_sys_paths", [])
        for path in extra_paths:
            if path not in sys.path:
                sys.path.insert(0, path)

        # 获取 path_modes
        input_path_modes = task_data.get("input_path_modes", [])
        output_path_modes = task_data.get("output_path_modes", [])

        # 1. 加载处理器类
        processor_cls = load_processor_class(
            task_data["processor_module"],
            task_data["processor_class"]
        )

        # 2. 反序列化 Pydantic BaseModel（如果有）
        import importlib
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
            # 子进程中 CUDA_VISIBLE_DEVICES 已经过滤，只能看到分配给它的 GPU
            # 因此使用 'cuda' 即可（等价于 'cuda:0'，但指向实际分配的物理 GPU）
            target_device = 'cuda'

            # 遍历所有 kwargs，查找并修改 Pydantic config 对象的 device 字段
            for key, value in deserialized_kwargs.items():
                if isinstance(value, BaseModel) and hasattr(value, 'device'):
                    # 使用 Pydantic 的 model_copy 方法修改字段
                    deserialized_kwargs[key] = value.model_copy(
                        update={'device': target_device})

        # 3. 创建处理器实例
        processor = processor_cls(
            *deserialized_args,
            **deserialized_kwargs
        )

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
    """主函数：从stdin读取任务，执行，结果写入stdout"""
    try:
        # [DEBUG] 打印 CUDA 环境变量
        import os
        cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'NOT_SET')
        print(
            f"[DEBUG subprocess_worker] CUDA_VISIBLE_DEVICES={cuda_visible}", file=sys.stderr)

        # 从stdin读取JSON任务数据
        task_data = json.load(sys.stdin)

        # 执行任务
        result = execute_task(task_data)

        # 将结果写入stdout
        json.dump(result, sys.stdout)
        sys.stdout.flush()

        # 根据结果返回退出码
        sys.exit(0 if result["status"] == "success" else 1)

    except Exception as e:
        # 发生严重错误
        error_result = {
            "status": "failed",
            "error": str(e),
            "traceback": traceback.format_exc()
        }
        json.dump(error_result, sys.stdout)
        sys.stdout.flush()
        sys.exit(1)


if __name__ == "__main__":
    main()
