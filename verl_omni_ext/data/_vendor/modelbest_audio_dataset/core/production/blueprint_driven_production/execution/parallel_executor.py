#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: parallel_executor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-24
描述: 
    新一代并行任务执行器，实现设备管理透明化
    
    核心特性：
    1. worker_init_fn 不再接收 device 参数
    2. 通过环境变量 CUDA_VISIBLE_DEVICES 透明传递设备信息
    3. 统一的 CPU/GPU worker 配置
    4. 通用、独立、可复用
    
    设计原则：
    - 关注点分离：设备管理完全由 Framework 负责，Processor 不关心
    - 透明性：用户编写 Processor 时无需考虑设备，Framework 自动注入
    - 一致性：所有 Processor 的设备管理由 Framework 统一处理

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

import os
import platform
import multiprocessing
import multiprocessing.queues
import queue
from typing import Callable, List, Any, Dict, Optional
from dataclasses import dataclass
from tqdm import tqdm
from collections import defaultdict


# v3.25: Worker stderr wrapper（模块级，可被 pickle）
class _WorkerStderrWrapper:
    """
    Worker stderr 包装器，自动为所有输出添加 [Worker-N] 前缀

    v3.25: 定义为模块级类，确保 spawn 模式下可以被 pickle
    """

    def __init__(self, worker_id: int, original_stream):
        self.worker_id = worker_id
        self.original_stream = original_stream
        self.prefix = f"[Worker-{worker_id}]"

    def write(self, text):
        if text and text != '\n':
            # 为每一行添加前缀
            lines = text.splitlines(keepends=True)
            for line in lines:
                if line.strip():  # 跳过空行
                    self.original_stream.write(f"{self.prefix}{line}")
                else:
                    self.original_stream.write(line)
        else:
            self.original_stream.write(text)

    def flush(self):
        self.original_stream.flush()

    def __getattr__(self, name):
        return getattr(self.original_stream, name)


@dataclass
class WorkerConfig:
    """
    Worker 配置

    Attributes:
        cpu_workers: CPU 任务的并行进程数（默认 None）
        gpu_workers: GPU 任务的并行进程数（默认 None）
        gpu_per_worker: 每个 worker 占用的 GPU 资源（0-1之间，仅用于默认值计算）

    使用规则：
        1. 显式 CPU 模式：cpu_workers > 0, gpu_workers=None
        2. 显式 GPU 模式：gpu_workers > 0
        3. 自动模式（两者都是 None）：检测 GPU 并自动配置
    """
    cpu_workers: int | None = None
    gpu_workers: int | None = None
    gpu_per_worker: float | None = None


class ParallelExecutor:
    """
    新一代并行任务执行器

    核心改进：
    1. worker_init_fn 不再接收 device 参数（与 utils/parallel_processor.py 不同）
    2. 设备通过环境变量透明传递
    3. 支持 CPU/GPU 混合任务

    示例用法：
        # 定义初始化和处理函数（不需要 device 参数）
        def init_fn(model_path: str) -> Dict[str, Any]:
            # 模型自动使用环境变量指定的设备
            model = load_model(model_path)
            return {"model": model}

        def process_fn(task: Any, resources: Dict[str, Any]) -> Any:
            return resources["model"](task)

        # 创建执行器
        executor = ParallelExecutor(
            worker_init_fn=init_fn,
            worker_process_fn=process_fn,
            worker_init_kwargs={"model_path": "/path/to/model"},
            config=WorkerConfig(gpu_workers=16, gpu_per_worker=0.5)
        )

        # 执行任务
        results = executor.run(tasks)
    """

    def __init__(
        self,
        worker_init_fn: Callable[..., Dict[str, Any]],
        worker_process_fn: Callable[[Any, Dict[str, Any]], Any],
        worker_init_kwargs: Optional[Dict[str, Any]] = None,
        config: Optional[WorkerConfig] = None,
    ):
        """
        初始化并行执行器

        参数:
            worker_init_fn: 工作进程初始化函数
                签名: (**kwargs) -> Dict[str, Any]
                返回: 进程资源字典
                注意: 不再接收 device 参数！设备通过环境变量自动设置

            worker_process_fn: 任务处理函数
                签名: (task, resources) -> result

            worker_init_kwargs: 传递给 worker_init_fn 的参数

            config: Worker 配置
                - cpu_workers: CPU 任务的并行数（默认 1）
                - gpu_workers: GPU 任务的并行数（默认根据 GPU 数量计算）
                - gpu_per_worker: 每个 worker 占用的 GPU 份额（用于计算默认值）
        """
        self.worker_init_fn = worker_init_fn
        self.worker_process_fn = worker_process_fn
        self.worker_init_kwargs = worker_init_kwargs or {}
        self.config = config or WorkerConfig()

        # 决定执行模式和 worker 数量
        self._determine_execution_mode()

    def _determine_execution_mode(self):
        """决定执行模式（CPU/GPU）和 worker 数量"""
        gpu_ids = self._get_available_gpus()

        if self.config.cpu_workers is not None and self.config.cpu_workers > 0:
            # 显式 CPU 模式
            self.mode = 'cpu'
            self.num_workers = self.config.cpu_workers
            self.device_map = [{'type': 'cpu', 'worker_id': i}
                               for i in range(self.num_workers)]

        elif self.config.gpu_workers is not None and self.config.gpu_workers > 0:
            # 显式 GPU 模式
            if not gpu_ids:
                raise RuntimeError("指定了 gpu_workers 但未检测到可用 GPU")
            self.mode = 'gpu'
            self.num_workers = self.config.gpu_workers
            self.device_map = self._create_gpu_device_map(
                gpu_ids, self.num_workers)

        elif self.config.gpu_per_worker is not None:
            # 自动 GPU 模式（根据 gpu_per_worker 计算）
            if not gpu_ids:
                raise RuntimeError("指定了 gpu_per_worker 但未检测到可用 GPU")
            self.mode = 'gpu'
            self.num_workers = self._calculate_gpu_workers(
                len(gpu_ids), self.config.gpu_per_worker
            )
            self.device_map = self._create_gpu_device_map(
                gpu_ids, self.num_workers)

        else:
            # 默认：如果有 GPU 则使用，否则 CPU
            if gpu_ids:
                self.mode = 'gpu'
                self.num_workers = len(gpu_ids) * 2  # 默认每 GPU 2 workers
                self.device_map = self._create_gpu_device_map(
                    gpu_ids, self.num_workers)
            else:
                self.mode = 'cpu'
                self.num_workers = 1
                self.device_map = [{'type': 'cpu', 'worker_id': 0}]

        # 打印配置信息
        print(f"执行模式: {self.mode.upper()}")
        print(f"Workers: {self.num_workers}")
        if self.mode == 'gpu':
            self._print_device_allocation()

    def _get_available_gpus(self) -> List[int]:
        """获取可用的 GPU 列表"""
        cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if cuda_visible:
            try:
                return [int(x.strip()) for x in cuda_visible.split(',') if x.strip()]
            except ValueError:
                return []

        try:
            import torch
            if torch.cuda.is_available():
                return list(range(torch.cuda.device_count()))
        except ImportError:
            pass

        return []

    def _calculate_gpu_workers(self, num_gpus: int, gpu_per_worker: float) -> int:
        """计算 GPU workers 数量"""
        if gpu_per_worker <= 0:
            raise ValueError(f"gpu_per_worker 必须 > 0，当前值: {gpu_per_worker}")
        return int(num_gpus / gpu_per_worker)

    def _create_gpu_device_map(self, gpu_ids: List[int], num_workers: int) -> List[Dict]:
        """创建 GPU 设备映射（循环分配）"""
        device_map = []
        for i in range(num_workers):
            gpu_id = gpu_ids[i % len(gpu_ids)]
            device_map.append({
                'type': 'gpu',
                'gpu_id': gpu_id,
                'worker_id': i
            })
        return device_map

    def _print_device_allocation(self):
        """打印设备分配信息"""
        gpu_workers = defaultdict(list)
        for device_info in self.device_map:
            if device_info['type'] == 'gpu':
                gpu_id = device_info['gpu_id']
                worker_id = device_info['worker_id']
                gpu_workers[gpu_id].append(worker_id)

        if len(gpu_workers) > 1 or max(len(v) for v in gpu_workers.values()) > 1:
            print("  设备分配:")
            for gpu_id in sorted(gpu_workers.keys()):
                workers = gpu_workers[gpu_id]
                worker_list = ", ".join([f"Worker-{w}" for w in workers])
                print(f"    cuda:{gpu_id} → {worker_list}")

    def run(self, tasks: List[Any]) -> List[Any]:
        """
        执行任务列表

        参数:
            tasks: 任务列表

        返回:
            结果列表
        """
        if not tasks:
            return []

        # v3.30: 根据任务类型自动选择 multiprocessing context
        # - GPU 任务：spawn（CUDA 要求）
        # - CPU 任务：fork（Linux/macOS，快速启动）或 spawn（Windows）
        has_gpu_workers = any(d['type'] == 'gpu' for d in self.device_map)
        
        if has_gpu_workers:
            # GPU 任务必须使用 spawn（所有平台）
            ctx = multiprocessing.get_context('spawn')
        else:
            # CPU 任务：根据平台选择
            if platform.system() == 'Windows':
                # Windows 不支持 fork
                ctx = multiprocessing.get_context('spawn')
            else:
                # Linux/macOS 使用 fork（快速启动）
                ctx = multiprocessing.get_context('fork')

        # 使用 context 创建 Manager 和队列
        manager = ctx.Manager()
        task_queue = manager.Queue()
        result_queue = manager.Queue()
        stop_event = manager.Event()

        # 填充任务
        for task in tasks:
            task_queue.put(task)

        # 启动 workers（使用 context 的 Process）
        processes = []
        for device_info in self.device_map:
            p = ctx.Process(
                target=_worker_main,
                args=(
                    device_info,
                    self.worker_init_fn,
                    self.worker_process_fn,
                    self.worker_init_kwargs,
                    task_queue,
                    result_queue,
                    stop_event,
                )
            )
            processes.append(p)
            p.start()

        # 添加哨兵值
        for _ in range(self.num_workers):
            task_queue.put(None)

        # 收集结果
        results = []
        fatal_error_occurred = False

        with tqdm(total=len(tasks), desc="  处理任务") as pbar:
            for _ in range(len(tasks)):
                try:
                    result = result_queue.get(timeout=3600)  # 1小时超时

                    # 检查致命错误
                    if isinstance(result, dict) and result.get('fatal_error'):
                        print(f"\n致命错误: {result.get('error')}")
                        fatal_error_occurred = True
                        stop_event.set()
                        break

                    results.append(result)
                    pbar.update(1)
                except Exception as e:
                    print(f"\n收集结果时出错: {e}")
                    stop_event.set()
                    break

        # 等待所有进程结束
        for p in processes:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join()

        if fatal_error_occurred:
            raise RuntimeError("Worker 初始化失败，中止执行")

        return results


def _worker_main(
    device_info: Dict,
    worker_init_fn: Callable,
    worker_process_fn: Callable,
    worker_init_kwargs: Dict,
    task_queue: Any,  # multiprocessing.Queue
    result_queue: Any,  # multiprocessing.Queue
    stop_event: Any,  # multiprocessing.Event
):
    """
    Worker 主函数（在独立进程中运行）

    关键：在调用 worker_init_fn 之前设置环境变量

    参数:
        device_info: 设备信息字典
            - type: 'cpu' 或 'gpu'
            - gpu_id: GPU ID（仅 GPU 模式）
            - worker_id: Worker ID
        worker_init_fn: 用户初始化函数
        worker_process_fn: 用户处理函数
        worker_init_kwargs: 初始化参数
        task_queue: 任务队列
        result_queue: 结果队列
        stop_event: 停止事件
    """
    # 1. 设置环境变量（必须在任何模型导入之前）
    if device_info['type'] == 'gpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(device_info['gpu_id'])
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''  # 禁用 GPU

    # v3.25: 设置 WORKER_ID 环境变量（用于日志显示）
    worker_id = device_info['worker_id']
    os.environ['WORKER_ID'] = str(worker_id)

    # v3.25: 修改 stderr，让所有输出自动添加 [Worker-N] 前缀
    import sys
    original_stderr = sys.stderr
    sys.stderr = _WorkerStderrWrapper(worker_id, original_stderr)

    # 2. 初始化 worker 资源（用户代码不需要知道 device）
    try:
        worker_resources = worker_init_fn(**worker_init_kwargs)
    except (ImportError, ModuleNotFoundError) as e:
        # 环境配置问题（致命错误）
        result_queue.put({
            "fatal_error": True,
            "error_type": "ImportError",
            "error": f"Worker {device_info.get('worker_id', 'unknown')} 环境配置错误: {e}",
        })
        return
    except Exception as e:
        # 其他初始化错误
        result_queue.put({
            "fatal_error": True,
            "error": f"Worker {device_info.get('worker_id', 'unknown')} 初始化失败: {e}"
        })
        return

    # 3. 处理任务
    while not stop_event.is_set():
        try:
            task = task_queue.get(timeout=1)
            if task is None:  # 哨兵值
                break

            try:
                result = worker_process_fn(task, worker_resources)
                result_queue.put(result)
            except Exception as e:
                # 单个任务失败，记录错误但继续处理
                result_queue.put({
                    "error": str(e),
                    "task": str(task)[:100]  # 截断任务描述
                })
        except (KeyboardInterrupt, SystemExit):
            break
        except Exception as e:
            # 队列超时或为空，继续等待
            if "Empty" in str(type(e).__name__):
                continue
            # 其他异常，记录并继续
            result_queue.put({
                "error": f"Worker 处理任务时出错: {e}",
                "task": "unknown"
            })
