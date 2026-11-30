#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: processor_runner.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-14
创建时间: 02:58:55
描述: 单个处理器的运行器，负责执行单个ProcessorNode

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from modelbest_audio_dataset.utils.parallel_processor import ParallelProcessor
from modelbest_audio_dataset.core.production.blueprint_driven_production.storage.serializer import (
    save_data,
    load_data
)
from modelbest_audio_dataset.core.production.blueprint_driven_production.storage.file_manager import FilePathManager
from typing import TYPE_CHECKING, Set, Dict, Any, List, cast, Optional
from pathlib import Path
import traceback
import subprocess
import json
import sys
import os
import multiprocessing
import threading
import atexit

from tqdm import tqdm

# v3.55: 在模块导入时捕获原始环境变量
# 确保子进程使用用户启动时设置的环境（PYTHONPATH、CUDA_VISIBLE_DEVICES 等）
# 而非主进程运行过程中可能修改过的环境
_ORIGINAL_ENV = os.environ.copy()


if TYPE_CHECKING:
    from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.nodes import ProcessorNode


# ============================================================================
# ParallelExecutor 辅助类（v3.25 spawn 模式兼容）
# ============================================================================

class _ProcessorInitializer:
    """
    可序列化的 Processor 初始化器（用于 spawn 模式）

    v3.25: Spawn 模式需要 pickle 所有传递给子进程的对象，
           因此不能使用局部函数（闭包），需要定义为模块级类
    """

    def __init__(
        self,
        processor_class: Any,
        processor_init_args: List[Any],
        processor_init_kwargs: Dict[str, Any],
        file_manager: FilePathManager,
    ):
        self.processor_class = processor_class
        self.processor_init_args = processor_init_args
        self.processor_init_kwargs = processor_init_kwargs
        self.file_manager = file_manager

    def __call__(self) -> Dict[str, Any]:
        # 自动注入 device 到 Config（使用模块级函数）
        kwargs = _auto_inject_device_to_config(self.processor_init_kwargs)
        processor = self.processor_class(*self.processor_init_args, **kwargs)
        return {"processor": processor, "file_manager": self.file_manager}


class _ProcessorTaskExecutor:
    """
    可序列化的 Processor 任务执行器（用于 spawn 模式）

    v3.25: Spawn 模式需要 pickle 所有传递给子进程的对象，
           因此不能使用局部函数（闭包），需要定义为模块级类
    """

    def __init__(
        self,
        input_data_nodes: List[Any],
        output_data_nodes: List[Any],
        dataset_name: str,
        processor_node: Any,
    ):
        self.input_data_nodes = input_data_nodes
        self.output_data_nodes = output_data_nodes
        self.dataset_name = dataset_name
        self.processor_node = processor_node

    def __call__(self, file_id: str, resources: Dict[str, Any]) -> Dict[str, Any]:
        processor = resources["processor"]
        file_manager = resources["file_manager"]

        try:
            # 获取 path_modes（支持 Path 模式）
            proc_call = self.processor_node.processor_call
            input_path_modes = proc_call.input_path_modes or []
            output_path_modes = proc_call.output_path_modes or []

            # 准备输入数据（根据 path_modes）
            input_data = []
            for i, data_node in enumerate(self.input_data_nodes):
                feature = data_node.feature_ref
                feature_name = feature.variable_name or feature.display_name
                suffix = feature.suffix or "bin"
                tag = feature.tag

                file_path = file_manager.get_feature_path(
                    self.dataset_name, feature_name, file_id, tag, suffix
                )

                # 检查是否为 path 模式
                is_path_mode = i < len(
                    input_path_modes) and input_path_modes[i] == "input"

                if is_path_mode:
                    # Path 模式：直接传递路径（零拷贝）
                    input_data.append(file_path)
                else:
                    # 正常模式：加载数据
                    dtype = feature.dtype
                    data = load_data(file_path, dtype)
                    input_data.append(data)

            # 准备输出路径（对于 path 模式的输出）
            for i, data_node in enumerate(self.output_data_nodes):
                feature = data_node.feature_ref
                feature_name = feature.variable_name or feature.display_name
                suffix = feature.suffix or "bin"
                tag = feature.tag

                # 确保输出目录存在
                file_manager.ensure_feature_dir(
                    self.dataset_name, feature_name)

                output_path = file_manager.get_feature_path(
                    self.dataset_name, feature_name, file_id, tag, suffix
                )

                # 检查是否为 path 模式
                is_path_mode = i < len(
                    output_path_modes) and output_path_modes[i] == "output"

                if is_path_mode:
                    # Path 模式：将路径添加到输入参数中
                    input_data.append(output_path)

            # 执行处理器
            if len(input_data) == 1:
                result = processor(input_data[0])
            else:
                result = processor(*input_data)

            # 保存输出数据（仅对非 path 模式的输出）
            if result is not None:
                if not isinstance(result, tuple):
                    result = (result,)
            else:
                # Path 模式下处理器返回 None
                result = ()

            for i, (data_node, output_val) in enumerate(zip(self.output_data_nodes, result)):
                # 检查是否为 path 模式
                is_path_mode = i < len(
                    output_path_modes) and output_path_modes[i] == "output"

                if is_path_mode:
                    # Path 模式：处理器已直接写入文件，不需要保存
                    continue

                feature = data_node.feature_ref
                feature_name = feature.variable_name or feature.display_name
                suffix = feature.suffix or "bin"
                tag = feature.tag

                output_path = file_manager.get_feature_path(
                    self.dataset_name, feature_name, file_id, tag, suffix
                )

                # 保存数据
                dtype = feature.dtype
                save_data(output_path, output_val, dtype)

            return {"status": "success", "file_id": file_id}

        except Exception as e:
            return {
                "status": "failed",
                "file_id": file_id,
                "error": str(e)
            }


# ============================================================================
# 全局缓存：持久化 subprocess（v3.23 性能优化）
# ============================================================================

# 缓存持久化的 subprocess 进程
# key: worker_pid (int), value: subprocess.Popen 对象
_persistent_subprocess_cache: Dict[int, subprocess.Popen] = {}
_subprocess_cache_lock = threading.Lock()

# v3.29: Worker ID 分配（用于日志显示）
# 使用 multiprocessing.Value 创建跨进程共享的计数器
_shared_worker_id_counter: Optional[Any] = None
_shared_worker_id_lock: Optional[Any] = None
_worker_pid_to_id: Dict[int, int] = {}


def _get_shared_counter():
    """获取或创建共享的 worker_id 计数器"""
    global _shared_worker_id_counter, _shared_worker_id_lock
    if _shared_worker_id_counter is None:
        # 使用 multiprocessing.Value 和 Lock，可以跨进程共享
        _shared_worker_id_counter = multiprocessing.Value('i', 0)
        _shared_worker_id_lock = multiprocessing.Lock()
    return _shared_worker_id_counter, _shared_worker_id_lock


def _forward_subprocess_stderr(proc: subprocess.Popen) -> None:
    """
    转发子进程的 stderr 到主进程的 stderr（后台线程）

    v3.25: 用于显示子进程的 [Worker-N][PERSISTENT] 日志
    """
    try:
        for line in iter(proc.stderr.readline, ''):  # type: ignore
            if not line:
                break
            sys.stderr.write(line)
            sys.stderr.flush()
    except Exception:
        # 子进程可能已退出，忽略错误
        pass


def _cleanup_persistent_subprocesses():
    """
    优雅关闭所有持久化 subprocess

    在程序退出时自动调用（通过 atexit 注册）
    """
    with _subprocess_cache_lock:
        if not _persistent_subprocess_cache:
            return

        print(
            f"\n[CLEANUP] Shutting down {len(_persistent_subprocess_cache)} persistent subprocesses...")
        for key, proc in list(_persistent_subprocess_cache.items()):
            try:
                # 发送 SHUTDOWN 命令
                if proc.poll() is None:  # 进程仍在运行
                    proc.stdin.write(b'{"command": "SHUTDOWN"}\n')
                    proc.stdin.flush()

                    # 等待进程退出（最多 5 秒）
                    proc.wait(timeout=5)
                    print(f"  ✓ Subprocess (key={key}) shut down gracefully")
            except subprocess.TimeoutExpired:
                print(f"  ⚠ Subprocess (key={key}) timeout, terminating...")
                proc.terminate()
                proc.wait(timeout=1)
            except Exception as e:
                print(f"  ✗ Error shutting down subprocess (key={key}): {e}")

        _persistent_subprocess_cache.clear()
        print("[CLEANUP] All subprocesses shut down")


# 注册退出时清理
atexit.register(_cleanup_persistent_subprocesses)


# ============================================================================
# 辅助函数
# ============================================================================


def _auto_inject_device_to_config(kwargs: Dict) -> Dict:
    """
    自动注入 device 到 Pydantic Config（模块级函数，可被 pickle）

    v3.25: Spawn 模式需要 pickle 所有对象，因此将实例方法提取为模块级函数

    规则：
    1. 检测环境变量 CUDA_VISIBLE_DEVICES
    2. 如果存在且非空 → device='cuda'
    3. 否则 → device='cpu'
    4. 强制覆盖 Config.device（因为默认值可能不准确）

    参数:
        kwargs: processor_init_kwargs

    返回:
        修改后的 kwargs
    """
    kwargs = kwargs.copy()

    # 检测当前进程的设备环境
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if cuda_visible and cuda_visible != '':
        target_device = 'cuda'
    else:
        target_device = 'cpu'

    # 自动修改所有 Pydantic Config 的 device 字段
    from pydantic import BaseModel
    for key, value in kwargs.items():
        if isinstance(value, BaseModel) and hasattr(value, 'device'):
            # 强制覆盖（因为默认值可能不准确）
            kwargs[key] = value.model_copy(update={'device': target_device})

    return kwargs


def _get_available_gpu_count() -> int:
    """
    获取可用的 GPU 数量

    返回:
        可用 GPU 数量（通过 CUDA_VISIBLE_DEVICES 过滤后）

    注意:
        - 优先使用 torch.cuda.device_count()（如果 torch 可用）
        - 如果 torch 不可用，返回 0（假设无 GPU）
        - 自动尊重 CUDA_VISIBLE_DEVICES 环境变量
    """
    try:
        import torch
        return torch.cuda.device_count()
    except ImportError:
        # torch 不可用，假设无 GPU
        return 0
    except Exception:
        # 其他错误，假设无 GPU
        return 0


def _calculate_default_gpu_workers(gpu_per_worker: float) -> int:
    """
    根据 gpu_per_worker 和可用 GPU 数量计算默认的 gpu_workers

    参数:
        gpu_per_worker: 每个 worker 占用的 GPU 数量（如 0.5 表示 2 个 worker 共享 1 个 GPU）

    返回:
        推荐的 gpu_workers 数量

    计算逻辑:
        - 基础公式: available_gpus / gpu_per_worker
        - 上限: available_gpus * 2（避免过度并发）
        - 下限: 1（至少 1 个 worker）

    示例:
        - 1 个 GPU, gpu_per_worker=0.5 → 2 workers
        - 4 个 GPU, gpu_per_worker=0.5 → 8 workers
        - 0 个 GPU, gpu_per_worker=0.5 → 1 worker（降级到 CPU）
    """
    available_gpus = _get_available_gpu_count()

    if available_gpus == 0:
        # 无 GPU 可用，降级到 1 个 worker
        return 1

    # 计算基础 worker 数量
    base_workers = available_gpus / gpu_per_worker

    # 应用上限（避免过度并发）
    max_workers = available_gpus * 2

    # 取最小值，并确保至少 1 个 worker
    return max(1, int(min(base_workers, max_workers)))


# ============================================================================
# 子进程执行辅助函数
# ============================================================================

def _save_error_log(
    processor_node: Any,
    file_manager: FilePathManager,
    dataset_name: str,
    file_id: str,
    error_msg: str
) -> None:
    """
    保存错误日志到所有输出特征的日志文件

    参数:
        processor_node: 处理器节点
        file_manager: 文件管理器
        dataset_name: 数据集名称
        file_id: 文件ID
        error_msg: 错误信息
    """
    for data_node in processor_node.output_data_nodes:
        feature = data_node.feature_ref
        feature_name = feature.variable_name or feature.display_name
        suffix = feature.suffix or "bin"
        tag = feature.tag

        try:
            log_path = file_manager.get_error_log_path(
                dataset_name, feature_name, file_id, tag, suffix
            )
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, 'w', encoding='utf-8') as f:
                f.write(error_msg)
        except Exception as log_error:
            # 日志写入失败不应该影响主流程，只打印警告
            print(f"警告: 无法写入错误日志 {log_path}: {log_error}")


def _execute_subprocess_with_args(args):
    """
    全局辅助函数：解包参数并调用 _execute_in_subprocess
    用于 multiprocessing.Pool.map（需要可 pickle 的函数）

    参数:
        args: 包含所有参数的字典或元组
    """
    if isinstance(args, dict):
        return _execute_in_subprocess(**args)
    else:
        # 元组：(file_id, gpu_id, fixed_args_dict)
        file_id, gpu_id, fixed_args = args
        return _execute_in_subprocess(
            file_id=file_id,
            gpu_id=gpu_id,
            **fixed_args
        )


def _execute_in_subprocess(
    python_executable: str,
    file_id: str,
    processor_node: Any,
    file_manager: FilePathManager,
    dataset_name: str,
    max_retries: int,
    gpu_id: int | None = None
) -> Dict[str, Any]:
    """
    在子进程中执行处理器（使用指定的Python环境）

    参数:
        python_executable: Python可执行文件路径
        file_id: 文件ID
        processor_node: 处理器节点
        file_manager: 文件管理器
        dataset_name: 数据集名称
        max_retries: 最大重试次数
        gpu_id: 指定的 GPU ID（可选，用于多 GPU 分配）

    返回:
        结果字典
    """
    # 准备输入文件路径
    input_files = []
    input_dtypes = []
    for data_node in processor_node.input_data_nodes:
        feature = data_node.feature_ref
        feature_name = feature.variable_name or feature.display_name
        suffix = feature.suffix or "bin"
        tag = feature.tag

        file_path = file_manager.get_feature_path(
            dataset_name, feature_name, file_id, tag, suffix
        )
        input_files.append(str(file_path))
        # 将dtype转换为字符串表示
        dtype_str = f"{feature.dtype.__module__}.{feature.dtype.__name__}" if hasattr(
            feature.dtype, '__module__') else feature.dtype.__name__
        input_dtypes.append(dtype_str)

    # 准备输出文件路径
    output_files = []
    output_dtypes = []
    for data_node in processor_node.output_data_nodes:
        feature = data_node.feature_ref
        feature_name = feature.variable_name or feature.display_name
        suffix = feature.suffix or "bin"
        tag = feature.tag

        file_path = file_manager.get_feature_path(
            dataset_name, feature_name, file_id, tag, suffix
        )
        output_files.append(str(file_path))
        dtype_str = f"{feature.dtype.__module__}.{feature.dtype.__name__}" if hasattr(
            feature.dtype, '__module__') else feature.dtype.__name__
        output_dtypes.append(dtype_str)

    # 准备任务数据
    # 处理 init_args 和 init_kwargs，支持 Pydantic BaseModel 序列化
    from pydantic import BaseModel

    def serialize_value(value):
        """序列化值，支持 Pydantic BaseModel"""
        if isinstance(value, BaseModel):
            return {
                "__pydantic__": value.model_dump(mode='python'),
                "__dtype__": f"{value.__class__.__module__}.{value.__class__.__name__}"
            }
        return value

    serialized_args = [serialize_value(
        arg) for arg in processor_node.processor_call.processor_init_args]
    serialized_kwargs = {k: serialize_value(
        v) for k, v in processor_node.processor_call.processor_init_kwargs.items()}

    task_data = {
        "processor_module": processor_node.processor_call.processor_class.__module__,
        "processor_class": processor_node.processor_call.processor_class.__name__,
        "processor_init_args": serialized_args,
        "processor_init_kwargs": serialized_kwargs,
        "input_files": input_files,
        "input_dtypes": input_dtypes,
        "output_files": output_files,
        "output_dtypes": output_dtypes,
        "file_id": file_id,
        # v3.55: 不传递 extra_sys_paths，子进程通过 PYTHONPATH 环境变量找到项目
        # 这样子进程的 sys.path 完全由其 Python 解释器决定，不会被父进程污染
        "extra_sys_paths": [],
        # Path 模式信息
        "input_path_modes": processor_node.processor_call.input_path_modes or [],
        "output_path_modes": processor_node.processor_call.output_path_modes or [],
    }

    # v3.23: 使用持久化 subprocess，避免重复启动和模型加载
    # 获取 worker 脚本路径（持久化版本）
    worker_script = Path(__file__).parent / "subprocess_worker_persistent.py"

    # v3.55: 使用原始环境变量（用户启动时设置的），而非当前 os.environ
    # 这样用户设置的 PYTHONPATH、CUDA_VISIBLE_DEVICES 等都会透传给子进程
    env = _ORIGINAL_ENV.copy()

    # 处理 PYTHONPATH：resolve 相对路径（如 PYTHONPATH=.）
    if 'PYTHONPATH' in env:
        paths = env['PYTHONPATH'].split(os.pathsep)
        resolved = [str(Path(p).resolve()) for p in paths if p]
        env['PYTHONPATH'] = os.pathsep.join(resolved)
    else:
        # 未设置 PYTHONPATH，使用当前工作目录（假设用户在项目根目录运行）
        env['PYTHONPATH'] = str(Path.cwd())

    # v3.23: 缓存 key 只使用 worker_pid，不包含 gpu_id
    # 原因：旧版代码为每个任务分配不同的 gpu_id（循环分配），导致缓存失效
    # 新版：每个 Pool worker 固定使用第一次分配的 GPU
    worker_pid = os.getpid()
    cache_key = worker_pid  # 只使用 worker_pid

    # v3.29: 为每个 Pool worker 分配唯一的 worker_id（使用共享计数器）
    # 同时保留 gpu_id 信息，日志中同时显示 worker_id 和 gpu_id
    global _worker_pid_to_id

    if worker_pid not in _worker_pid_to_id:
        # 首次调用：从共享计数器获取唯一 ID
        counter, lock = _get_shared_counter()
        with lock:
            worker_id = counter.value
            counter.value += 1
            _worker_pid_to_id[worker_pid] = worker_id
    else:
        # 后续调用：复用已分配的 ID
        worker_id = _worker_pid_to_id[worker_pid]

    # v3.29: 将 worker_id 和 gpu_id 都设置到环境变量（传递给子进程）
    env['WORKER_ID'] = str(worker_id)
    if gpu_id is not None:
        env['GPU_ID'] = str(gpu_id)  # 新增：传递 GPU ID

    # 获取或创建持久化 subprocess
    with _subprocess_cache_lock:
        if cache_key not in _persistent_subprocess_cache:
            # 首次调用：启动持久化 subprocess
            # 使用首次分配的 gpu_id 设置 CUDA_VISIBLE_DEVICES
            if gpu_id is not None:
                env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

            try:
                # v3.29: 日志中同时显示 worker_id 和 gpu_id
                if gpu_id is not None:
                    log_msg = f"[PERSISTENT] Pool worker {worker_pid} (Worker-{worker_id}): Starting persistent subprocess (GPU-{gpu_id})"
                else:
                    log_msg = f"[PERSISTENT] Pool worker {worker_pid} (Worker-{worker_id}): Starting persistent subprocess (CPU mode)"
                print(log_msg, file=sys.stderr)

                proc = subprocess.Popen(
                    [python_executable, str(worker_script)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                    bufsize=1  # 行缓冲
                )
                _persistent_subprocess_cache[cache_key] = proc
                print(
                    f"[PERSISTENT] Subprocess started: PID={proc.pid}, will reuse for all tasks from this worker", file=sys.stderr)

                # v3.25: 启动线程转发 stderr（显示 [Worker-N][PERSISTENT] 日志）
                stderr_thread = threading.Thread(
                    target=_forward_subprocess_stderr,
                    args=(proc,),
                    daemon=True
                )
                stderr_thread.start()
            except Exception as e:
                error_msg = f"无法启动持久化 subprocess: {e}\n{traceback.format_exc()}"
                _save_error_log(processor_node, file_manager,
                                dataset_name, file_id, error_msg)
                return {"file_id": file_id, "status": "failed", "error": str(e)}
        else:
            # 复用缓存的 subprocess
            # 注意：忽略当前任务的 gpu_id，使用首次启动时的 GPU
            pass

        proc = _persistent_subprocess_cache[cache_key]

    # 通过 stdin/stdout 与持久化 subprocess 通信
    last_error = None
    for attempt in range(max_retries):
        try:
            # 检查 subprocess 是否存活
            if proc.poll() is not None:
                # subprocess 已退出，尝试重启
                with _subprocess_cache_lock:
                    if cache_key in _persistent_subprocess_cache:
                        del _persistent_subprocess_cache[cache_key]

                # 重启 subprocess
                try:
                    proc = subprocess.Popen(
                        [python_executable, str(worker_script)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        env=env,
                        bufsize=1
                    )
                    with _subprocess_cache_lock:
                        _persistent_subprocess_cache[cache_key] = proc

                    # v3.25: 启动线程转发 stderr（显示 [Worker-N][PERSISTENT] 日志）
                    stderr_thread = threading.Thread(
                        target=_forward_subprocess_stderr,
                        args=(proc,),
                        daemon=True
                    )
                    stderr_thread.start()
                except Exception as e:
                    error_msg = f"无法重启 subprocess: {e}"
                    _save_error_log(processor_node, file_manager,
                                    dataset_name, file_id, error_msg)
                    return {"file_id": file_id, "status": "failed", "error": str(e)}

            # 发送任务（一行 JSON）
            task_json = json.dumps(task_data) + "\n"
            if proc.stdin:
                proc.stdin.write(task_json)
                proc.stdin.flush()
            else:
                raise RuntimeError("Subprocess stdin is None")

            # 读取结果（一行 JSON）
            if proc.stdout:
                result_line = proc.stdout.readline()
            else:
                raise RuntimeError("Subprocess stdout is None")

            if not result_line:
                # 读取失败，subprocess 可能崩溃
                last_error = "Subprocess crashed (no output)"
                if attempt < max_retries - 1:
                    # 清除缓存，下次重试时会重启
                    with _subprocess_cache_lock:
                        if cache_key in _persistent_subprocess_cache:
                            del _persistent_subprocess_cache[cache_key]
                    continue
                else:
                    error_msg = f"Subprocess 崩溃 (重试{max_retries}次后)"
                    _save_error_log(processor_node, file_manager,
                                    dataset_name, file_id, error_msg)
                    return {"file_id": file_id, "status": "failed", "error": last_error}

            # 解析结果
            try:
                response = json.loads(result_line.strip())
                if response["status"] == "success":
                    return {"file_id": file_id, "status": "success"}
                else:
                    # 失败但有结果
                    last_error = response.get("error", "Unknown error")
                    if attempt < max_retries - 1:
                        continue
                    else:
                        # 保存错误日志
                        error_msg = f"处理失败 (重试{max_retries}次后):\n{last_error}\n{response.get('traceback', '')}"
                        _save_error_log(processor_node, file_manager,
                                        dataset_name, file_id, error_msg)
                        return {"file_id": file_id, "status": "failed", "error": last_error}
            except json.JSONDecodeError as e:
                # JSON 解析失败
                last_error = f"Invalid JSON from subprocess: {e}"
                if attempt < max_retries - 1:
                    continue
                else:
                    error_msg = f"子进程返回无效 JSON (重试{max_retries}次后):\n{result_line[:500]}"
                    _save_error_log(processor_node, file_manager,
                                    dataset_name, file_id, error_msg)
                    return {"file_id": file_id, "status": "failed", "error": last_error}

        except Exception as e:
            last_error = str(e)
            if attempt < max_retries - 1:
                continue
            else:
                # 保存错误日志
                error_msg = f"通信失败 (重试{max_retries}次后):\n{traceback.format_exc()}"
                _save_error_log(processor_node, file_manager,
                                dataset_name, file_id, error_msg)
                return {"file_id": file_id, "status": "failed", "error": last_error}

    # 如果max_retries <= 0或者循环异常结束
    return {"file_id": file_id, "status": "failed", "error": last_error or "No retries attempted"}


# ============================================================================
# 模块级函数：用于 ParallelProcessor（必须在模块级以支持pickle）
# ============================================================================

def _blueprint_worker_init(
    worker_id: int,
    device: str,
    processor_node: Any,
    file_manager: Any,
    dataset_name: str,
    max_retries: int,
    **kwargs: Any
) -> Dict[str, Any]:
    """
    初始化worker进程

    参数:
        worker_id: worker ID
        device: 设备（cpu或cuda:0等）
        processor_node: 处理器节点（通过kwargs传入）
        file_manager: 文件管理器（通过kwargs传入）
        dataset_name: 数据集名称（通过kwargs传入）
        max_retries: 最大重试次数（通过kwargs传入）

    返回:
        worker资源字典
    """
    # 创建processor实例
    proc_instance = processor_node.create_processor_instance()

    # 返回所有需要的资源
    return {
        "processor": proc_instance,
        "processor_node": processor_node,
        "file_manager": file_manager,
        "dataset_name": dataset_name,
        "max_retries": max_retries,
        "device": device,
        "worker_id": worker_id,  # v3.25: 添加 worker_id
    }


def _blueprint_worker_process(
    task: Dict[str, Any],
    worker_resources: Dict[str, Any]
) -> Dict[str, Any]:
    """
    处理单个file_id

    参数:
        task: 任务字典 {"file_id": "001"}
        worker_resources: worker资源（从init函数返回）

    返回:
        处理结果字典
    """
    file_id = task["file_id"]

    # 从resources中获取所有需要的对象
    processor = worker_resources["processor"]
    processor_node = worker_resources["processor_node"]
    file_manager = worker_resources["file_manager"]
    dataset_name = worker_resources["dataset_name"]
    max_retries = worker_resources["max_retries"]

    # 获取 path_modes
    proc_call = processor_node.processor_call
    input_path_modes = proc_call.input_path_modes or []
    output_path_modes = proc_call.output_path_modes or []

    # 尝试处理，支持重试
    last_error: str | None = None
    for attempt in range(max_retries):
        try:
            # 1. 准备输入数据（根据 path_modes）
            input_data = []
            for i, data_node in enumerate(processor_node.input_data_nodes):
                feature = data_node.feature_ref
                feature_name = feature.variable_name or feature.display_name
                suffix = feature.suffix or "bin"
                tag = feature.tag

                file_path = file_manager.get_feature_path(
                    dataset_name, feature_name, file_id, tag, suffix
                )

                # 检查是否为 path 模式
                is_path_mode = i < len(
                    input_path_modes) and input_path_modes[i] == "input"

                if is_path_mode:
                    # Path 模式：直接传递路径（零拷贝）
                    input_data.append(file_path)
                else:
                    # 正常模式：加载数据
                    data = load_data(file_path, feature.dtype)
                    input_data.append(data)

            # 2. 准备输出路径（对于 path 模式的输出）
            output_paths = []
            for i, data_node in enumerate(processor_node.output_data_nodes):
                feature = data_node.feature_ref
                feature_name = feature.variable_name or feature.display_name
                suffix = feature.suffix or "bin"
                tag = feature.tag

                # 确保输出目录存在
                file_manager.ensure_feature_dir(dataset_name, feature_name)

                output_path = file_manager.get_feature_path(
                    dataset_name, feature_name, file_id, tag, suffix
                )
                output_paths.append(output_path)

                # 检查是否为 path 模式
                is_path_mode = i < len(
                    output_path_modes) and output_path_modes[i] == "output"

                if is_path_mode:
                    # Path 模式：将路径添加到输入参数中
                    input_data.append(output_path)

            # 3. 执行处理器
            result = processor(*input_data)

            # 4. 保存输出数据（仅对非 path 模式的输出）
            if result is not None:
                if len(processor_node.output_data_nodes) == 1:
                    # 单输出
                    results = [result]
                else:
                    # 多输出（tuple）
                    results = list(result)
            else:
                # Path 模式下处理器返回 None
                results = []

            for i, data_node in enumerate(processor_node.output_data_nodes):
                # 检查是否为 path 模式
                is_path_mode = i < len(
                    output_path_modes) and output_path_modes[i] == "output"

                if is_path_mode:
                    # Path 模式：处理器已直接写入文件，不需要保存
                    continue
                else:
                    # 正常模式：保存数据
                    feature = data_node.feature_ref
                    save_data(output_paths[i], results[i], feature.dtype)

            return {"file_id": file_id, "status": "success"}

        except Exception as e:
            last_error = str(e)
            if attempt < max_retries - 1:
                # 还有重试机会，继续
                continue
            else:
                # 最后一次尝试也失败了，记录错误日志
                error_msg = f"处理失败 (重试{max_retries}次后):\n{traceback.format_exc()}"
                _save_error_log(processor_node, file_manager,
                                dataset_name, file_id, error_msg)
                return {"file_id": file_id, "status": "failed", "error": last_error}

    # 如果max_retries <= 0或者循环异常结束
    return {"file_id": file_id, "status": "failed", "error": last_error or "No retries attempted"}


class ProcessorRunner:
    """
    单个处理器的运行器

    负责：
    - 计算待处理的file_id
    - 并行执行处理
    - 错误处理和重试
    - 保存结果和错误日志
    """

    def __init__(
        self,
        processor_node: 'ProcessorNode',
        dataset_name: str,
        file_manager: FilePathManager,
        max_retries: int = 3
    ):
        """
        初始化处理器运行器

        参数:
            processor_node: 处理器节点
            dataset_name: 数据集名称
            file_manager: 文件路径管理器
            max_retries: 最大重试次数
        """
        self.processor_node = processor_node
        self.dataset_name = dataset_name
        self.file_manager = file_manager
        self.max_retries = max_retries

    def compute_pending_file_ids(self) -> Set[str]:
        """
        计算待处理的file_id集合

        返回:
            待处理的file_id集合
        """
        # 1. 获取所有输入features的file_ids，取交集
        input_file_ids: Set[str] | None = None

        for data_node in self.processor_node.input_data_nodes:
            feature = data_node.feature_ref
            feature_name = feature.variable_name or feature.display_name
            suffix = feature.suffix or "bin"
            tag = feature.tag

            file_ids = self.file_manager.scan_file_ids(
                self.dataset_name,
                feature_name,
                tag=tag,
                suffix=suffix
            )

            if input_file_ids is None:
                input_file_ids = file_ids
            else:
                input_file_ids &= file_ids

        if input_file_ids is None or len(input_file_ids) == 0:
            return set()

        # 2. 获取所有输出features的file_ids，取交集（已完成的）
        completed_file_ids: Set[str] | None = None

        for data_node in self.processor_node.output_data_nodes:
            feature = data_node.feature_ref
            feature_name = feature.variable_name or feature.display_name
            suffix = feature.suffix or "bin"
            tag = feature.tag

            file_ids = self.file_manager.scan_file_ids(
                self.dataset_name,
                feature_name,
                tag=tag,
                suffix=suffix
            )

            if completed_file_ids is None:
                completed_file_ids = file_ids
            else:
                completed_file_ids &= file_ids

        if completed_file_ids is None:
            completed_file_ids = set()

        # 3. 待处理 = 输入 - 已完成
        pending = input_file_ids - completed_file_ids

        return pending

    def _auto_inject_device(self, kwargs: Dict) -> Dict:
        """
        自动注入 device 到 Pydantic Config（向后兼容方法）

        v3.25: 实际调用模块级函数，保持向后兼容

        参数:
            kwargs: processor_init_kwargs

        返回:
            修改后的 kwargs
        """
        return _auto_inject_device_to_config(kwargs)

    def _run_with_parallel_executor(
        self,
        pending_file_ids: Set[str],
        cpu_workers: int | None,
        gpu_workers: int | None
    ) -> Dict[str, Any]:
        """
        使用 ParallelExecutor 执行（同环境并行）

        参数:
            pending_file_ids: 待处理的文件ID集合
            cpu_workers: CPU worker 数量
            gpu_workers: GPU worker 数量

        返回:
            执行统计信息
        """
        from .parallel_executor import ParallelExecutor, WorkerConfig

        # 判断任务类型
        gpu_per_worker = self.processor_node.processor_call.gpu_per_worker
        is_gpu_task = gpu_per_worker is not None and gpu_per_worker > 0

        # 提前获取 processor 信息（避免闭包中的 linter 错误）
        processor_call = self.processor_node.processor_call
        processor_class = processor_call.processor_class
        processor_init_args = list(processor_call.processor_init_args or [])
        processor_init_kwargs = dict(
            processor_call.processor_init_kwargs or {})
        file_manager = self.file_manager

        # v3.25: 使用可序列化的类（spawn 模式兼容）
        init_fn = _ProcessorInitializer(
            processor_class=processor_class,
            processor_init_args=processor_init_args,
            processor_init_kwargs=processor_init_kwargs,
            file_manager=file_manager,
        )

        process_fn = _ProcessorTaskExecutor(
            input_data_nodes=self.processor_node.input_data_nodes,
            output_data_nodes=self.processor_node.output_data_nodes,
            dataset_name=self.dataset_name,
            processor_node=self.processor_node,
        )

        # 配置 WorkerConfig
        config = WorkerConfig(
            cpu_workers=cpu_workers if not is_gpu_task else None,
            gpu_workers=gpu_workers if is_gpu_task else None,
            gpu_per_worker=gpu_per_worker if is_gpu_task else None
        )

        # 创建执行器
        executor = ParallelExecutor(
            worker_init_fn=init_fn,
            worker_process_fn=process_fn,
            config=config
        )

        # 执行任务
        tasks = sorted(pending_file_ids)
        results = executor.run(tasks)

        # 统计结果并保存错误日志
        success_count = 0
        failed_count = 0

        for result in results:
            if isinstance(result, dict):
                if result.get("status") == "success":
                    success_count += 1
                else:
                    failed_count += 1
                    # 保存错误日志
                    file_id = result.get("file_id", "unknown")
                    error_msg = result.get("error", "Unknown error")

                    # 打印错误信息（前3个）
                    if failed_count <= 3:
                        print(f"  ❌ [{file_id}] 失败: {error_msg}")

                    # 保存错误日志到所有输出特征
                    _save_error_log(
                        self.processor_node,
                        self.file_manager,
                        self.dataset_name,
                        file_id,
                        error_msg
                    )
            else:
                failed_count += 1

        print(f"  完成: {success_count}/{len(results)}, 失败: {failed_count}")

        if failed_count > 3:
            print(f"  ⚠️  还有 {failed_count - 3} 个失败样本（已保存错误日志）")

        return {
            "total": len(results),
            "success": success_count,
            "failed": failed_count
        }

    def run(
        self,
        cpu_workers: int | None = None,
        gpu_workers: int | None = None
    ) -> Dict[str, Any]:
        """
        运行处理器，处理所有待处理的file_id

        参数:
            cpu_workers: CPU 任务的并行进程数（默认 1）
            gpu_workers: GPU 任务的并行进程数（默认根据 gpu_per_worker 和可用 GPU 数量自动计算）

        返回:
            运行统计信息

        判断逻辑:
            - 如果 gpu_per_worker > 0，视为 GPU 任务，使用 gpu_workers
            - 否则视为 CPU 任务，使用 cpu_workers
        """
        # 计算待处理的file_id
        pending_file_ids = self.compute_pending_file_ids()

        if len(pending_file_ids) == 0:
            print(f"  所有数据已处理完成，跳过")
            return {"total": 0, "success": 0, "failed": 0}

        print(f"  待处理样本数: {len(pending_file_ids)}")

        # 判断任务类型（GPU/CPU）
        gpu_per_worker = self.processor_node.processor_call.gpu_per_worker
        is_gpu_task = gpu_per_worker is not None and gpu_per_worker > 0

        if is_gpu_task:
            print(f"  GPU 任务（gpu_per_worker: {gpu_per_worker}）")
        else:
            print(f"  CPU 任务")

        # 检查是否需要使用子进程（指定了python_executable_path）
        python_executable = self.processor_node.processor_call.python_executable_path

        if python_executable is None:
            # 模式 1: 同环境并行 - 使用 ParallelExecutor
            print(f"  使用 ParallelExecutor（同环境并行）")
            return self._run_with_parallel_executor(pending_file_ids, cpu_workers, gpu_workers)

        # 模式 2: 环境隔离 - 使用 subprocess
        if python_executable:
            # 使用子进程方式执行（单独的Python环境）
            print(f"  使用子进程执行（Python: {python_executable}）")

            # 准备任务列表
            file_id_list = sorted(pending_file_ids)

            # 确定并行度和 GPU 分配
            if is_gpu_task:
                # GPU 任务：并行执行，分配 GPU
                assert gpu_per_worker is not None and gpu_per_worker > 0

                if gpu_workers is not None:
                    num_parallel = gpu_workers
                    print(f"  使用指定的 {num_parallel} 个并行子进程")
                else:
                    num_parallel = _calculate_default_gpu_workers(
                        gpu_per_worker)
                    available_gpus = _get_available_gpu_count()
                    print(
                        f"  可用 GPU: {available_gpus}，自动分配 {num_parallel} 个并行子进程")

                # 获取可用的 GPU ID 列表
                import os
                cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', None)
                if cuda_visible:
                    gpu_ids = [int(x.strip()) for x in cuda_visible.split(',')]
                else:
                    gpu_ids = list(range(_get_available_gpu_count()))

                # 打印 GPU 分配信息（与 ParallelProcessor 一致）
                if len(gpu_ids) > 1 or num_parallel > 1:
                    workers_per_gpu = num_parallel // len(gpu_ids)
                    print("  子进程 GPU 分配：")
                    worker_idx = 0
                    for gpu_id in gpu_ids:
                        gpu_workers_list = []
                        for _ in range(workers_per_gpu):
                            if worker_idx < num_parallel:
                                gpu_workers_list.append(f"Worker-{worker_idx}")
                                worker_idx += 1
                        if gpu_workers_list:
                            print(
                                f"    cuda:{gpu_id} → {', '.join(gpu_workers_list)}")
                    # 剩余的 workers
                    if worker_idx < num_parallel:
                        remaining = [
                            f"Worker-{i}" for i in range(worker_idx, num_parallel)]
                        print(
                            f"    cuda:{gpu_ids[0]} → {', '.join(remaining)} (补充)")

                # 准备固定参数（可 pickle）
                fixed_args = {
                    'python_executable': python_executable,
                    'processor_node': self.processor_node,
                    'file_manager': self.file_manager,
                    'dataset_name': self.dataset_name,
                    'max_retries': self.max_retries,
                }

                # v3.29: 在创建 Pool 之前初始化共享计数器（确保在 fork 之前创建）
                _get_shared_counter()

                # 为每个任务分配 GPU ID（循环分配）
                tasks_with_gpu = []
                for idx, file_id in enumerate(file_id_list):
                    gpu_id = gpu_ids[idx % len(gpu_ids)]
                    tasks_with_gpu.append((file_id, gpu_id, fixed_args))

                # 使用 multiprocessing.Pool 并行执行
                with multiprocessing.Pool(processes=num_parallel) as pool:
                    results = list(tqdm(
                        pool.imap(_execute_subprocess_with_args,
                                  tasks_with_gpu),
                        total=len(tasks_with_gpu),
                        desc="  处理进度"
                    ))
            else:
                # CPU 任务：并行执行，不分配 GPU
                if cpu_workers is not None:
                    num_parallel = cpu_workers
                    print(f"  使用指定的 {num_parallel} 个并行子进程")
                else:
                    num_parallel = 1
                    print(f"  使用默认的 {num_parallel} 个并行子进程")

                # 打印并行信息（多个 worker 时）
                if num_parallel > 1:
                    print(f"  子进程并行：{num_parallel} 个 CPU workers")

                # 准备固定参数（可 pickle）
                fixed_args = {
                    'python_executable': python_executable,
                    'processor_node': self.processor_node,
                    'file_manager': self.file_manager,
                    'dataset_name': self.dataset_name,
                    'max_retries': self.max_retries,
                }

                # v3.29: 在创建 Pool 之前初始化共享计数器（确保在 fork 之前创建）
                _get_shared_counter()

                # 准备任务列表（file_id, gpu_id=None, fixed_args）
                tasks_cpu = [(file_id, None, fixed_args)
                             for file_id in file_id_list]

                # 使用 multiprocessing.Pool 并行执行
                with multiprocessing.Pool(processes=num_parallel) as pool:
                    results = list(tqdm(
                        pool.imap(_execute_subprocess_with_args, tasks_cpu),
                        total=len(tasks_cpu),
                        desc="  处理进度"
                    ))
        else:
            # 使用ParallelProcessor并行处理（同一Python环境）
            # 准备任务列表
            tasks = [{"file_id": file_id}
                     for file_id in sorted(pending_file_ids)]

            # 确定worker数量（根据任务类型）
            if is_gpu_task:
                # GPU 任务（is_gpu_task=True 保证 gpu_per_worker 不为 None）
                assert gpu_per_worker is not None and gpu_per_worker > 0

                if gpu_workers is not None:
                    actual_num_workers = gpu_workers
                    print(f"  使用指定的 {actual_num_workers} 个 GPU workers")
                else:
                    # 自动计算默认值
                    actual_num_workers = _calculate_default_gpu_workers(
                        gpu_per_worker)
                    available_gpus = _get_available_gpu_count()
                    print(
                        f"  可用 GPU: {available_gpus}，自动分配 {actual_num_workers} 个 workers")
            else:
                # CPU 任务
                if cpu_workers is not None:
                    actual_num_workers = cpu_workers
                    print(f"  使用指定的 {actual_num_workers} 个 CPU workers")
                else:
                    actual_num_workers = 1  # 默认 1 个 worker
                    print(f"  使用默认的 {actual_num_workers} 个 worker")

            # 准备worker初始化参数（通过kwargs传递所有需要的对象）
            worker_init_kwargs = {
                "processor_node": self.processor_node,
                "file_manager": self.file_manager,
                "dataset_name": self.dataset_name,
                "max_retries": self.max_retries,
            }

            # 使用ParallelProcessor并行处理
            parallel_processor = ParallelProcessor(
                worker_init_fn=_blueprint_worker_init,
                worker_process_fn=_blueprint_worker_process,
                num_workers_per_gpu=actual_num_workers,
                worker_init_kwargs=worker_init_kwargs,
                force_cpu=(not is_gpu_task)  # CPU 任务强制使用 CPU，避免误检测 GPU
            )

            results = parallel_processor.run(tasks)

        # 统计结果
        success_count = sum(1 for r in results if isinstance(
            r, dict) and r.get("status") == "success")
        failed_count = len(results) - success_count

        print(
            f"  完成: {success_count}/{len(results)}, 失败: {failed_count}")

        return {
            "total": len(results),
            "success": success_count,
            "failed": failed_count
        }
