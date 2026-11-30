#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: parallel_processor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-24
描述: 通用的、可复用的并行处理框架 ParallelProcessor，支持 CPU/GPU 多进程并行任务执行。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

"""
此模块提供了一个通用的、可复用的并行处理框架 `ParallelProcessor`。

该框架设计用于在多个 CPU 或 GPU 设备上并行执行任意的任务。其核心思想是将任务的定义与并行调度的逻辑解耦。
使用者只需提供一个任务执行函数和一个任务初始化函数，框架便会自动处理进程创建、设备分配、任务分发和进度跟踪。

主要特性:
- 自动检测并分配可用的 CUDA 设备（可通过 CUDA_VISIBLE_DEVICES 控制）。
- 支持为每个设备启动多个工作进程 (worker)。
- 通过 `multiprocessing` 实现真正的并行计算，绕开 GIL。
- 使用进程安全的队列进行任务分发。
- 提供清晰的进度条展示任务完成情况和 Worker 分配信息。
- 优雅地处理进程的启动与关闭。
- 支持 `force_cpu` 模式，强制使用 CPU 并避免 GPU 检测（防止误导性日志）。

使用示例:
    
    # 1. 定义任务执行函数和初始化函数
    def my_worker_init_fn(worker_id, device):
        # 初始化一些每个进程只需要一次的资源，例如模型加载
        # model = load_model(device)
        return {"model": "some_model_instance"}

    def my_worker_process_fn(task, worker_resources):
        # 执行具体任务
        # model = worker_resources["model"]
        # result = model.process(task["input_data"])
        # return f"Task {task['id']} processed with result {result}"
        return f"Processed task {task['id']}"

    # 2. 准备任务列表
    tasks = [{"id": i, "input_data": f"data_{i}"} for i in range(100)]

    # 3. 启动并行处理器（GPU 模式）
    processor = ParallelProcessor(
        worker_init_fn=my_worker_init_fn,
        worker_process_fn=my_worker_process_fn,
        num_workers_per_gpu=2
    )
    results = processor.run(tasks)
    
    # 4. 启动并行处理器（强制 CPU 模式）
    processor_cpu = ParallelProcessor(
        worker_init_fn=my_worker_init_fn,
        worker_process_fn=my_worker_process_fn,
        num_workers_per_gpu=4,
        force_cpu=True  # 强制使用 CPU，避免 GPU 检测
    )
    results = processor_cpu.run(tasks)
    
    # 5. 查看结果
    for r in results:
        print(r)

版本历史:
- v1.0 (2025-10-24): 初始版本，支持 CPU/GPU 并行处理
- v1.1 (2025-10-24): 添加 force_cpu 参数，支持强制 CPU 模式
- v1.2 (2025-10-24): 添加 Worker 分配信息显示（多设备或多 worker 时）
"""

import os
import multiprocessing
import time
from tqdm import tqdm
from typing import Callable, List, Dict, Any, Optional


def _worker_main(
    worker_id: int,
    device: str,
    worker_init_fn: Callable,
    worker_process_fn: Callable,
    task_queue: multiprocessing.Queue,
    result_queue: multiprocessing.Queue,
    stop_event: multiprocessing.Event,
    worker_init_kwargs: Dict,
):
    """
    独立工作进程的主循环函数。

    该函数在一个独立的进程中运行，负责初始化、接收任务、处理任务和返回结果。

    Args:
        worker_id (int): 工作进程的唯一标识符。
        device (str): 分配给此进程的计算设备 (例如, 'cuda:0' 或 'cpu')。
        worker_init_fn (Callable): 用于初始化工作资源的函数。
        worker_process_fn (Callable): 用于处理单个任务的函数。
        task_queue (multiprocessing.Queue): 用于接收任务的队列。
        result_queue (multiprocessing.Queue): 用于发送处理结果的队列。
        stop_event (multiprocessing.Event): 用于通知进程停止的事件。
        worker_init_kwargs (Dict): 传递给 `worker_init_fn` 的额外关键字参数。
    """
    try:
        worker_resources = worker_init_fn(
            worker_id, device, **worker_init_kwargs)
    except (ImportError, ModuleNotFoundError) as e:
        # 环境配置问题（致命错误）：立即中断所有处理
        result_queue.put({
            "fatal_error": True,
            "error_type": "ImportError",
            "message": f"Worker {worker_id} on device {device} 环境配置错误: {e}",
            "details": str(e)
        })
        stop_event.set()  # 通知所有进程停止
        return
    except Exception as e:
        # 其他初始化错误：跳过该 worker，但不中断整体处理
        result_queue.put({
            "fatal_error": False,
            "error": f"Worker {worker_id} on device {device} failed to initialize: {e}",
            "details": str(e)
        })
        return

    while not stop_event.is_set():
        try:
            # 非阻塞地获取任务，超时1秒
            task = task_queue.get(timeout=1)
            if task is None:  # 收到哨兵信号，终止进程
                break
            try:
                result = worker_process_fn(task, worker_resources)
                result_queue.put(result)
            except Exception as e:
                # 处理任务时发生异常，记录错误
                error_info = {
                    "error": f"Worker {worker_id} failed on task {task}", "details": str(e)}
                result_queue.put(error_info)
        except multiprocessing.queues.Empty:
            # 队列为空时，继续检查 stop_event
            continue
        except (KeyboardInterrupt, SystemExit):
            break


class ParallelProcessor:
    """
    一个通用的多进程并行任务处理器。
    """

    def __init__(
        self,
        worker_init_fn: Callable,
        worker_process_fn: Callable,
        num_workers_per_gpu: int = 1,
        worker_init_kwargs: Optional[Dict] = None,
        force_cpu: bool = False,
    ):
        """
        初始化并行处理器。

        Args:
            worker_init_fn (Callable):
                工作进程初始化函数。它接收 `worker_id` 和 `device` 两个参数，
                以及 `worker_init_kwargs` 中的所有键值对作为关键字参数。
                例如: `def init(worker_id, device, model_path): return {"model": load_model(device, model_path)}`

            worker_process_fn (Callable):
                任务处理函数。它接收 `task` 和 `worker_resources` (来自 `worker_init_fn` 的返回值)
                两个参数，并返回处理结果。
                例如: `def process(task, resources): return resources["model"](task["input"])`

            num_workers_per_gpu (int):
                希望在每个可用的 GPU 上启动多少个工作进程。
                如果未检测到 GPU 或 force_cpu=True，则会在 CPU 上启动 `num_workers_per_gpu` 个进程。

            worker_init_kwargs (Optional[Dict]):
                一个字典，包含需要传递给 `worker_init_fn` 的额外关键字参数。

            force_cpu (bool):
                强制使用 CPU 模式，不检测 GPU。默认 False。
                设置为 True 时，即使有 GPU 可用，也只会使用 CPU 设备。
        """
        self.worker_init_fn = worker_init_fn
        self.worker_process_fn = worker_process_fn
        self.num_workers_per_gpu = num_workers_per_gpu
        self.worker_init_kwargs = worker_init_kwargs if worker_init_kwargs is not None else {}
        self.force_cpu = force_cpu
        self._devices = self._get_available_devices()
        self.total_workers = len(self._devices) * self.num_workers_per_gpu

        print(f"检测到可用设备: {self._devices}")
        print(
            f"将在每个设备上启动 {self.num_workers_per_gpu} 个工作进程，总计 {self.total_workers} 个进程。")

    def _get_available_devices(self) -> List[str]:
        """
        检测 `CUDA_VISIBLE_DEVICES` 环境变量并返回可用的设备列表。

        如果 force_cpu=True，直接返回 ["cpu"]，不检测 GPU。
        """
        if self.force_cpu:
            return ["cpu"]

        visible_devices_str = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible_devices_str:
            try:
                # 验证是否为有效的数字列表
                device_indices = [int(x)
                                  for x in visible_devices_str.split(',')]
                # 检查 torch 是否能看到这些卡
                import torch
                if torch.cuda.is_available():
                    # 返回映射后的 cuda:0, cuda:1, ...
                    return [f"cuda:{i}" for i in range(len(device_indices))]
            except (ValueError, ImportError):
                print(
                    f"警告: 'CUDA_VISIBLE_DEVICES' ({visible_devices_str}) 格式无效或无法导入torch，将回退到CPU。")
                return ["cpu"]
        else:
            # 如果没有设置环境变量，尝试用 torch 检测
            try:
                import torch
                if torch.cuda.is_available():
                    return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
            except ImportError:
                pass

        # 如果以上都不行，默认使用 CPU
        print("未检测到 CUDA 或 'CUDA_VISIBLE_DEVICES' 未设置。将使用 CPU。")
        return ["cpu"]

    def run(self, tasks: List[Any]) -> List[Any]:
        """
        启动并行处理流程。

        Args:
            tasks (List[Any]): 需要处理的任务列表。

        Returns:
            List[Any]: 所有任务的处理结果列表。
        """
        if not tasks:
            return []

        # 使用 spawn 或 forkserver 启动方法，以获得更好的跨平台兼容性和CUDA安全性
        # ctx = multiprocessing.get_context("spawn")

        task_queue = multiprocessing.Manager().Queue()
        result_queue = multiprocessing.Manager().Queue()
        stop_event = multiprocessing.Manager().Event()

        for task in tasks:
            task_queue.put(task)

        processes = []
        worker_id_counter = 0
        worker_device_map = {}  # 收集 worker → device 映射

        for device in self._devices:
            for _ in range(self.num_workers_per_gpu):
                p = multiprocessing.Process(
                    target=_worker_main,
                    args=(
                        worker_id_counter,
                        device,
                        self.worker_init_fn,
                        self.worker_process_fn,
                        task_queue,
                        result_queue,
                        stop_event,
                        self.worker_init_kwargs,
                    ),
                )
                processes.append(p)
                worker_device_map[worker_id_counter] = device
                worker_id_counter += 1

        # 打印 worker 分配信息（仅当有多个设备或多个 worker 时）
        if len(self._devices) > 1 or self.num_workers_per_gpu > 1:
            print("  Worker 分配：")
            # 按设备分组显示
            device_workers = {}
            for worker_id, device in worker_device_map.items():
                if device not in device_workers:
                    device_workers[device] = []
                device_workers[device].append(worker_id)

            for device, workers in device_workers.items():
                worker_list = ", ".join([f"Worker-{w}" for w in workers])
                print(f"    {device} → {worker_list}")

        # 为每个 worker 添加一个 None 哨兵值，确保它们最终都能退出
        for _ in range(self.total_workers):
            task_queue.put(None)

        for p in processes:
            p.start()

        results = []
        fatal_error_occurred = False

        with tqdm(total=len(tasks), desc="处理任务") as pbar:
            for _ in range(len(tasks)):
                try:
                    result = result_queue.get(timeout=3600)  # 设置一个较长的超时以防万一

                    # 检测致命错误（ImportError/ModuleNotFoundError）
                    if isinstance(result, dict) and result.get("fatal_error"):
                        print(f"\n❌ 致命错误: {result.get('message')}")
                        print(f"   错误类型: {result.get('error_type')}")
                        print(f"   详情: {result.get('details')}")
                        print("\n💡 请检查 Python 环境配置，确保所有依赖包已正确安装。")
                        fatal_error_occurred = True
                        stop_event.set()  # 通知所有进程停止
                        break  # 立即中断处理循环

                    # 普通错误：打印但继续处理
                    if isinstance(result, dict) and "error" in result:
                        print(
                            f"处理过程中发生错误: {result['error']}\n详情: {result.get('details')}")

                    results.append(result)
                except multiprocessing.queues.Empty:
                    print("长时间未收到结果，可能存在死锁或任务耗时过长。")
                    break
                finally:
                    pbar.update(1)

        # 清理所有进程
        stop_event.set()

        for p in processes:
            p.join(timeout=5 if fatal_error_occurred else 10)
            if p.is_alive():
                if fatal_error_occurred:
                    p.terminate()  # 致命错误时直接终止
                else:
                    print(f"警告: 工作进程 {p.pid} 未能正常退出，将强制终止。")
                    p.terminate()

        # 如果发生致命错误，抛出异常中断执行
        if fatal_error_occurred:
            raise RuntimeError(
                "处理器初始化失败: 环境配置错误（ImportError/ModuleNotFoundError）。"
                "请检查 Python 环境并确保所有依赖包已正确安装。"
            )

        return results
