#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: stats.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-07-26
最后修改日期: 2024-07-29
描述: 
提供一个中心化的、线程安全的统计管理器，用于在数据处理流程中收集和报告指标。
支持单机（多线程/多进程）和分布式（torchrun）环境。
"""
from __future__ import annotations
import multiprocessing
import random
import threading
import time
import abc
from collections import defaultdict
from typing import Any, Dict, List, Optional, Union, cast, DefaultDict
from multiprocessing.synchronize import Lock as MpLock

try:
    import torch
    import torch.distributed as dist
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    # 创建一个虚拟的 dist 模块，以便在未安装 torch 时代码也能正常工作

    class FakeDist:
        def is_available(self) -> bool:
            return False

        def is_initialized(self) -> bool:
            return False
    dist = FakeDist()  # type: ignore


# 为类型注解定义一个联合类型，使其可以同时接受线程锁和进程锁
LockType = Union[threading.Lock, MpLock]


class StatsManager:
    """
    一个单例的、线程/进程安全的统计管理器，支持分布式环境。

    功能:
    - 提供全局唯一的实例来收集统计数据。
    - 自动检测并适应单机（多线程/多进程）和分布式（torchrun）环境。
    - 使用 `increment()` 方法以安全的方式递增计数器。
    - 在分布式环境中，提供 `gather_and_aggregate()` 方法来同步所有节点的统计数据。
    - 使用 `print_report()` 轻松打印格式化的报告。
    - 使用 `reset()` 清空统计，为下一轮做准备。

    使用示例 (分布式 torchrun):
    ```python
    # 在使用 torchrun 启动的脚本中
    # dist.init_process_group(backend='nccl')

    # 1. 在代码各处直接增加计数
    STATS_MANAGER.increment("docs.processed", 10)

    # 2. 在需要同步时 (例如 epoch 结束时)，调用聚合
    #    此方法无返回值，它会用聚合结果覆盖内部状态
    STATS_MANAGER.gather_and_aggregate()

    # 3. 仅在 rank 0 打印聚合报告
    if STATS_MANAGER.rank == 0:
        STATS_MANAGER.print_report()

    # 4. 重置所有计数器，开始下一轮
    STATS_MANAGER.reset()
    ```
    """
    _instance: Optional['StatsManager'] = None
    _singleton_lock = threading.Lock()

    # 用于多进程支持的类级别属性
    _mp_manager = None
    _shared_stats: Optional[Dict[str, int]] = None
    _shared_lock: Optional[LockType] = None
    _multiprocessing_enabled = False
    _initialized = False

    def __new__(cls, *args, **kwargs) -> 'StatsManager':
        if not cls._instance:
            with cls._singleton_lock:
                if not cls._instance:
                    cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def enable_multiprocessing(cls) -> None:
        """
        启用多进程支持。

        此方法必须在主进程中、在任何子进程被创建之前调用。
        它会设置一个共享的字典和锁，供所有进程使用。
        """
        if cls._multiprocessing_enabled:
            return
        cls._mp_manager = multiprocessing.Manager()
        # 使用 cast 告知类型检查器 manager.dict() 的类型，以解决兼容性问题
        cls._shared_stats = cast(Dict[str, int], cls._mp_manager.dict())
        cls._shared_lock = cls._mp_manager.Lock()
        cls._multiprocessing_enabled = True

    def __init__(self) -> None:
        if StatsManager._initialized:
            return

        with self._singleton_lock:
            if StatsManager._initialized:
                return

            self.stats: Union[Dict[str, int], DefaultDict[str, int]]
            self._lock: LockType

            # 分布式环境检测
            self.is_dist = TORCH_AVAILABLE and dist.is_available() and dist.is_initialized()
            self.rank = dist.get_rank() if self.is_dist else -1
            self.world_size = dist.get_world_size() if self.is_dist else 1
            self._is_aggregated = False  # 状态标记：当前统计是否是聚合后的结果

            if self.is_dist:
                # 分布式模式：每个 rank 一个独立的、线程安全的本地统计
                self.stats = defaultdict(int)
                self._lock = threading.Lock()
            elif StatsManager._multiprocessing_enabled:
                # 多进程模式：使用共享内存
                assert StatsManager._shared_stats is not None, \
                    "多进程模式下 _shared_stats 未初始化，请先在主进程中调用 StatsManager.enable_multiprocessing()"
                assert StatsManager._shared_lock is not None, \
                    "多进程模式下 _shared_lock 未初始化，请先在主进程中调用 StatsManager.enable_multiprocessing()"
                self.stats = StatsManager._shared_stats
                self._lock = StatsManager._shared_lock
            else:
                # 单进程/多线程模式：使用本地状态
                self.stats = defaultdict(int)
                self._lock = threading.Lock()

            self._reporter_thread: Optional[threading.Thread] = None
            self._stop_event = threading.Event()

            StatsManager._initialized = True

    def increment(self, key: str, value: int = 1) -> None:
        """
        以线程或进程安全的方式为一个键增加计数值。

        Args:
            key (str): 统计项的键。
            value (int): 要增加的值，默认为1。
        """
        with self._lock:
            # 任何 increment 操作都意味着数据不再是聚合状态
            self._is_aggregated = False
            # 在多进程或分布式模式下，stats可能是共享字典，不支持defaultdict
            # 因此需要显式检查键是否存在。
            if key not in self.stats:
                self.stats[key] = 0
            self.stats[key] += value

    def get_stats(self) -> Dict[str, Any]:
        """获取当前所有统计数据的快照。"""
        with self._lock:
            # 返回副本以避免外部修改
            return dict(self.stats.items())

    def reset(self) -> None:
        """
        重置所有统计计数器。
        在分布式环境中，此操作是本地的，应在所有进程上调用以保持状态一致。
        """
        with self._lock:
            self.stats.clear()
            self._is_aggregated = False

    def gather_and_aggregate(self) -> None:
        """
        在所有分布式 ranks 之间收集并聚合统计数据，然后用聚合结果覆盖本地统计。

        此方法应在所有 ranks 上同时调用。它会执行一个 all-gather 操作来同步数据。
        操作完成后，每个 rank 上的统计都将是全局聚合后的结果。

        在非分布式环境下，此方法不执行任何操作。
        """
        if not self.is_dist or self.world_size == 1:
            return

        # 1. 在锁保护下，获取本地统计数据的快照
        with self._lock:
            local_stats = dict(self.stats.items())

        # 2. 准备一个列表，用于从所有 ranks 收集数据
        gathered_stats_list: List[Optional[Dict[str, int]]] = [
            None] * self.world_size
        dist.all_gather_object(gathered_stats_list, local_stats)

        # 3. 在每个 rank 上独立地聚合结果
        aggregated_stats: DefaultDict[str, int] = defaultdict(int)
        for stats_dict in gathered_stats_list:
            if stats_dict:
                for key, value in stats_dict.items():
                    aggregated_stats[key] += value

        # 4. 用聚合后的数据覆盖本地统计
        with self._lock:
            self.stats.clear()
            self.stats.update(aggregated_stats)
            self._is_aggregated = True

    def _format_report(self, stats: Dict[str, int], title: str) -> str:
        """将统计字典格式化为适合打印的字符串。"""
        report_lines = [f"\n--- {title} ---"]
        if not stats:
            report_lines.append("No stats to report.")
        else:
            for key, value in sorted(stats.items()):
                report_lines.append(f"{key}: {value}")
        report_lines.append(f"--- End of {title} ---\n")
        return "\n".join(report_lines)

    def print_report(self, title: Optional[str] = None) -> None:
        """
        打印当前统计数据的格式化报告。

        方法会自动根据当前环境（是否分布式、数据是否已聚合）生成合适的标题。

        Args:
            title (Optional[str]): 如果提供，则覆盖自动生成的标题。
        """
        stats_snapshot = self.get_stats()

        if title is None:
            if self.is_dist:
                if self._is_aggregated:
                    # 在分布式环境中，通常只有 rank 0 需要打印聚合报告
                    title = "Aggregated Stats"
                else:
                    title = f"[Rank {self.rank}] Local Stats"
            else:
                title = "Stats Report"

        report_str = self._format_report(stats_snapshot, title)
        print(report_str)

    def _report_loop(self, interval_seconds: int) -> None:
        """报告循环，由后台线程执行。"""
        while not self._stop_event.wait(interval_seconds):
            # 定时报告打印的是本地统计数据
            self.print_report()

    def start_reporting(self, interval_seconds: int = 60) -> None:
        """
        启动后台线程，异步打印统计报告。

        在分布式环境中，此报告只显示 **当前 rank 的本地** 统计数据，主要用于调试。
        若要查看聚合后的全局统计，请手动调用 `gather_and_aggregate()` 后再调用 `print_report()`。

        Args:
            interval_seconds (int): 报告的时间间隔（秒）。
        """
        if self._reporter_thread is None or not self._reporter_thread.is_alive():
            self._stop_event.clear()
            self._reporter_thread = threading.Thread(
                target=self._report_loop,
                args=(interval_seconds,),
                daemon=True  # 设置为守护线程，主程序退出时它也会退出
            )
            self._reporter_thread.start()
            report_msg = f"[StatsManager] Reporter started. Reporting every {interval_seconds} seconds."
            if self.is_dist:
                report_msg = f"[StatsManager on Rank {self.rank}] Local reporter started."
            print(report_msg)

    def stop_reporting(self) -> None:
        """停止后台的报告线程。"""
        if self._reporter_thread and self._reporter_thread.is_alive():
            self._stop_event.set()
            # 等待线程结束
            self._reporter_thread.join(timeout=2)
            self._reporter_thread = None
            report_msg = "[StatsManager] Reporter stopped."
            if self.is_dist:
                report_msg = f"[StatsManager on Rank {self.rank}] Local reporter stopped."
            print(report_msg)


# 在脚本的模块级别重置初始化状态，这对于测试或多次运行很重要
STATS_MANAGER_LOCK = threading.Lock()


def _reset_global_singleton():
    """内部函数，用于测试时重置单例状态。"""
    with STATS_MANAGER_LOCK:
        StatsManager._instance = None
        StatsManager._initialized = False
        StatsManager._multiprocessing_enabled = False
        StatsManager._mp_manager = None
        StatsManager._shared_stats = None
        StatsManager._shared_lock = None
        # 重新创建全局实例
        globals()['STATS_MANAGER'] = StatsManager()


_reset_global_singleton()

# 提供一个全局单例，方便在项目各处直接导入和使用。
# STATS_MANAGER = StatsManager() # 这行已被移到 _reset_global_singleton 中


class BaseMonitor(abc.ABC):
    """
    监控钩子的抽象基类。

    开发者可以继承此类并实现其方法，以定义在数据处理过程中的特定行为。
    这些钩子可以被传递给数据处理组件（如`MBDataloaderSegment`），用于执行自定义的统计或日志记录。
    """

    @abc.abstractmethod
    def on_start_processing(self, context: Optional[Dict[str, Any]] = None):
        """在开始处理一个数据单元时调用。"""
        pass

    @abc.abstractmethod
    def on_finish_processing(self, yielded_units_count: int, context: Optional[Dict[str, Any]] = None):
        """在一个数据单元处理完成（无论是否成功）后调用。"""
        pass

    @abc.abstractmethod
    def on_error(self, exception: Exception, context: Optional[Dict[str, Any]] = None):
        """在处理数据单元过程中发生异常时调用。"""
        pass


class DefaultStatsMonitor(BaseMonitor):
    """
    一个默认的监控实现，它使用全局的 `STATS_MANAGER` 来记录标准统计信息。

    统计项:
    - `docs.processed.started`: 已开始处理的样本总数。
    - `docs.processed.finished`: 已完成处理的样本总数。
    - `docs.processed.errors`: 处理失败的样本总数。
    - `docs.yielded_zero_units`: 未能产出任何训练单元的样本数。
    - `units.yielded.total`: 产出的训练单元总数。
    - `errors.<ExceptionType>`: 按异常类型分类的错误计数。
    """

    def on_start_processing(self, context: Optional[Dict[str, Any]] = None) -> None:
        STATS_MANAGER.increment("docs.processed.started")

    def on_finish_processing(self, yielded_units_count: int, context: Optional[Dict[str, Any]] = None) -> None:
        STATS_MANAGER.increment("docs.processed.finished")
        if yielded_units_count == 0:
            STATS_MANAGER.increment("docs.yielded_zero_units")
        STATS_MANAGER.increment("units.yielded.total", yielded_units_count)

    def on_error(self, exception: Exception, context: Optional[Dict[str, Any]] = None):
        STATS_MANAGER.increment("docs.processed.errors")
        error_type = type(exception).__name__
        STATS_MANAGER.increment(f"errors.{error_type}")


def example_usage_on_main():
    """
    示例用法：主进程
    """
    print("--- Running Main Example ---")
    _reset_global_singleton()  # 重置以确保示例独立

    STATS_MANAGER.start_reporting(interval_seconds=1)
    time.sleep(2)
    STATS_MANAGER.increment("feature1")
    time.sleep(2)
    STATS_MANAGER.increment("feature2")
    time.sleep(2)
    STATS_MANAGER.increment("feature2")
    time.sleep(2)
    STATS_MANAGER.increment("feature1", 10)
    time.sleep(2)
    STATS_MANAGER.stop_reporting()
    STATS_MANAGER.print_report("Final Main Stats")


def example_usage_multi_thread():
    """
    示例用法：多线程
    """
    print("\n--- Running Multi-Thread Example ---")
    _reset_global_singleton()  # 重置以确保示例独立

    def worker():
        STATS_MANAGER.increment("feature1")
        time.sleep(random.uniform(0.1, 0.3))
        STATS_MANAGER.increment("feature2")
        time.sleep(random.uniform(0.1, 0.3))
        STATS_MANAGER.increment("feature1")
        time.sleep(random.uniform(0.1, 0.3))
        STATS_MANAGER.increment("feature2")
        time.sleep(random.uniform(0.1, 0.3))

    STATS_MANAGER.start_reporting(interval_seconds=1)
    threads = []
    for i in range(10):
        thread = threading.Thread(target=worker)
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    STATS_MANAGER.stop_reporting()
    STATS_MANAGER.print_report("Final Multi-Thread Stats")


def example_usage_multi_process():
    """
    示例用法: 多进程
    """
    print("\n--- Running Multi-Process Example ---")
    _reset_global_singleton()  # 重置以确保示例独立

    # 1. 在主进程中，启动任何子进程之前，启用多进程支持。
    # 注意：这需要特殊的重置逻辑，因为它影响类级别的属性
    with STATS_MANAGER_LOCK:
        StatsManager.enable_multiprocessing()
        # 必须在这里重新获取实例以连接到 Manager
        global STATS_MANAGER
        STATS_MANAGER = StatsManager()

    # 2. 定义将在独立进程中运行的工作函数。
    def worker():
        # 在工作进程中，只需像平常一样获取 StatsManager 的实例。
        # 它将自动连接到共享的状态。
        STATS_MANAGER.increment("feature1")
        time.sleep(random.uniform(0.1, 0.3))
        STATS_MANAGER.increment("feature2")
        time.sleep(random.uniform(0.1, 0.3))
        STATS_MANAGER.increment("feature1")
        time.sleep(random.uniform(0.1, 0.3))
        STATS_MANAGER.increment("feature2")

    # 3. 在主进程中，启动报告。
    STATS_MANAGER.start_reporting(interval_seconds=1)

    # 4. 创建并启动进程。
    processes = []
    for i in range(10):
        # 注意：不再需要将任何共享对象传递给子进程。
        process = multiprocessing.Process(target=worker)
        process.start()
        processes.append(process)

    # 5. 等待所有进程完成。
    for process in processes:
        process.join()

    # 6. 停止报告并打印最终统计数据。
    STATS_MANAGER.stop_reporting()
    STATS_MANAGER.print_report("Final Multi-Process Stats")


def example_usage_torchrun():
    """
    示例用法: 分布式 (使用 torchrun 启动)

    如何运行:
    1. 单机双进程:
       torchrun --nproc_per_node=2 modelbest_audio_dataset/core/stats.py torch
    2. 如果只想看单进程效果 (world_size=1):
       python modelbest_audio_dataset/core/stats.py torch
    """
    print("\n--- Running Distributed (torchrun) Example ---")
    _reset_global_singleton()  # 重置以确保示例独立

    if not (TORCH_AVAILABLE and dist.is_available()):
        print("torch or torch.distributed is not available. Skipping torchrun example.")
        return

    import os
    if not dist.is_initialized():
        if 'WORLD_SIZE' in os.environ:
            dist.init_process_group(backend='gloo')
        else:
            os.environ['MASTER_ADDR'] = 'localhost'
            os.environ['MASTER_PORT'] = '29501'
            dist.init_process_group(backend='gloo', rank=0, world_size=1)

    print(
        f"[Rank {STATS_MANAGER.rank}/{STATS_MANAGER.world_size}] Worker started.")

    # 1. 各个 rank 独立地增加自己的本地统计
    STATS_MANAGER.increment("worker.started")
    STATS_MANAGER.increment(f"worker.rank_{STATS_MANAGER.rank}.started")
    time.sleep(random.uniform(0.2, 0.5))
    STATS_MANAGER.increment("docs.processed", 10)
    time.sleep(random.uniform(0.2, 0.5))

    # 2. 打印本地统计信息 (可选)
    STATS_MANAGER.print_report()

    # 3. 在所有进程中调用聚合方法 (这是一个同步点)
    print(f"[Rank {STATS_MANAGER.rank}] Reaching aggregation barrier...")
    STATS_MANAGER.gather_and_aggregate()
    print(f"[Rank {STATS_MANAGER.rank}] Aggregation finished.")

    # 4. 仅在 rank 0 上打印最终的聚合报告
    if STATS_MANAGER.rank == 0:
        STATS_MANAGER.print_report()

    # 5. 聚合后再次增加计数，状态变为非聚合
    STATS_MANAGER.increment("events.after_aggregation", 5)

    # 6. 再次打印本地报告，会看到标题变回 Local
    STATS_MANAGER.print_report()

    # 7. 再次聚合
    STATS_MANAGER.gather_and_aggregate()

    # 8. Rank 0 打印最终的报告
    if STATS_MANAGER.rank == 0:
        STATS_MANAGER.print_report(
            title="Final Report After Second Aggregation")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'torch':
        example_usage_torchrun()
    else:
        # 注意：由于 multiprocessing 的工作方式，它必须是第一个运行的示例
        # 才能正确地 fork 进程。
        example_usage_multi_process()
        example_usage_on_main()
        example_usage_multi_thread()
