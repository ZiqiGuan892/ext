#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ordered_task_scheduler.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-08
描述: 有序任务调度器 - 支持并行处理、顺序输出、内存可控

================================================================================
设计背景
================================================================================

问题场景：
  - 有 N 个 sstable 文件，每个文件有 M_i 行
  - 需要对每一行进行 CPU 密集型处理（如 AI 推理）
  - 输出必须保持原始顺序（文件顺序 + 行顺序）
  - 单个文件的所有行处理完才能一次性保存（MbTableBuilder 的约束）
  - 内存有限，不能 OOM

核心挑战：
  1. 并行处理会导致完成顺序不确定
  2. 必须等文件所有行凑齐才能写入，这会占用内存
  3. 如果处理太快、写入太慢，内存会爆
  4. 如果限制内存但处理乱序过大，可能死锁

================================================================================
解决方案：分桶收集 + 背压控制 + 死锁检测
================================================================================

核心机制：
  1. Input Queue：按 (file_i, row_j) 顺序发放任务，保证任务大致有序
  2. Output Scheduler：
     - 分桶收集：按 file_idx 分桶，每个桶收集该文件的所有行
     - 桶满触发：某个桶收齐所有行后，触发异步写入
     - 背压控制：限制总 item 数，满了就阻塞生产者
     - 死锁检测：如果满了但没有桶能写，说明死锁，抛出异常

安全条件（保证不死锁）：
  max_items >= max(row_count) + buffer_margin
  
  原因：只要能装下一个最大的文件，且任务大致有序，
       第一个文件总能凑齐并 flush，释放空间给后面的文件。

================================================================================
架构图
================================================================================

┌─────────────────────────────────────────────────────────────────────────────┐
│  TaskDistributor (任务分发器)                                                │
│    按 (file_0, row_0) → (file_0, row_1) → ... → (file_1, row_0) 顺序分发    │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ get_task()
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Processors (K 个并行处理器)                                                 │
│    P0, P1, P2, ... Pk  (可能乱序完成)                                       │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ submit(result)
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  OutputScheduler (输出调度器)                                                │
│                                                                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                         │
│  │ Bucket[0]   │  │ Bucket[1]   │  │ Bucket[2]   │  ...                    │
│  │ file_0 的   │  │ file_1 的   │  │ file_2 的   │                         │
│  │ 部分结果    │  │ 部分结果    │  │ 空          │                         │
│  └──────┬──────┘  └─────────────┘  └─────────────┘                         │
│         │ 收齐了！                                                          │
│         ▼                                                                   │
│  ┌──────────────────────────────────────────┐                              │
│  │ Writer Pool (N 个异步写入器)              │                              │
│  │   排序 → 写入 MbTableBuilder → flush     │                              │
│  │   完成后释放内存，通知等待的生产者         │                              │
│  └──────────────────────────────────────────┘                              │
│                                                                             │
│  背压控制：item_count >= max_items 时，submit() 阻塞                        │
│  死锁检测：满了 + 没有活跃 writer + 没有可写的桶 = DeadlockError           │
└─────────────────────────────────────────────────────────────────────────────┘

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import threading
import time
import sys
from typing import TypeVar, Generic, Optional, Dict, List, Tuple, Callable, Any
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, Future
from queue import Queue, Empty, Full
import ray
from ray import logger

T = TypeVar('T')  # 输入数据类型
R = TypeVar('R')  # 输出结果类型


# ============================================================================
# 数据结构定义
# ============================================================================

@dataclass
class TaskId:
    """任务标识：(file_index, row_index)

    唯一标识一个原子任务。用于追踪任务在系统中的流转。
    """
    file_idx: int  # 文件索引（0-based）
    row_idx: int   # 行索引（0-based）

    def __hash__(self) -> int:
        return hash((self.file_idx, self.row_idx))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TaskId):
            return False
        return self.file_idx == other.file_idx and self.row_idx == other.row_idx

    def __repr__(self) -> str:
        return f"TaskId(file={self.file_idx}, row={self.row_idx})"


@dataclass
class TaskInput(Generic[T]):
    """任务输入：包含任务 ID 和待处理数据"""
    task_id: TaskId
    data: T


@dataclass
class TaskResult(Generic[R]):
    """任务结果：包含任务 ID 和处理结果"""
    task_id: TaskId
    result: R

    @property
    def file_idx(self) -> int:
        return self.task_id.file_idx

    @property
    def row_idx(self) -> int:
        return self.task_id.row_idx


@dataclass
class FileSpec:
    """文件规格：描述一个待处理的文件

    Attributes:
        file_idx: 文件索引，用于排序和分桶
        file_name: 文件名，用于日志和写入
        row_count: 该文件的总行数，用于判断桶是否收齐
    """
    file_idx: int
    file_name: str
    row_count: int


@dataclass
class SchedulerConfig:
    """调度器配置

    Attributes:
        max_items: 最大缓存 item 数。None 表示自动计算。
                   自动计算公式: max_row_count * n_writers + min_buffer_margin
        n_writers: 并发 writer 数。控制同时写入的文件数。
        n_processors: 并发 processor 数。控制并行处理的任务数。
        memory_limit_ratio: 内存使用上限比例（预留，暂未实现动态调整）
        deadlock_check_interval: 监控线程打印状态的间隔（秒）
        min_buffer_margin: 最小缓冲余量。防止极端乱序导致死锁。
                           建议值：10000（如果还死锁，说明某个任务处理时间
                           超过平均值的 10000 倍，此时应检查任务本身）
    """
    max_items: Optional[int] = None
    n_writers: int = 2
    n_processors: int = 4
    memory_limit_ratio: float = 0.8
    deadlock_check_interval: float = 5.0
    min_buffer_margin: int = 10000


# ============================================================================
# 异常定义
# ============================================================================

class DeadlockError(Exception):
    """死锁异常

    当检测到以下条件同时满足时抛出：
    1. item_count >= max_items（缓冲区满）
    2. active_writers == 0（没有正在写入的任务）
    3. 没有任何一个桶是完整的（没有可以触发写入的桶）

    这意味着生产者无法继续放入结果，而又没有办法释放空间。

    解决方案：增大 max_items 参数。
    """
    pass


# ============================================================================
# FileBucket：单个文件的结果桶
# ============================================================================

class FileBucket(Generic[R]):
    """单个文件的结果桶

    职责：
    1. 收集该文件所有行的处理结果（可能乱序到达）
    2. 判断是否已收齐所有行
    3. 提供按行顺序排列的结果

    线程安全：add() 和 get_sorted_results() 使用锁保护

    生命周期：
    1. 创建：当该文件的第一个结果到达时创建
    2. 收集：不断 add() 结果
    3. 完成：is_complete() 返回 True
    4. 读取：get_sorted_results() 获取有序结果
    5. 销毁：从 OutputScheduler 中删除，触发 GC
    """

    def __init__(self, file_spec: FileSpec):
        self.file_spec = file_spec
        self.results: Dict[int, R] = {}  # row_idx -> result
        self.expected_count = file_spec.row_count
        self._lock = threading.Lock()

    @property
    def file_idx(self) -> int:
        return self.file_spec.file_idx

    @property
    def file_name(self) -> str:
        return self.file_spec.file_name

    def add(self, row_idx: int, result: R) -> None:
        """添加一行结果

        Args:
            row_idx: 行索引
            result: 处理结果

        Raises:
            ValueError: 如果该行已存在（重复提交）
        """
        with self._lock:
            if row_idx in self.results:
                raise ValueError(
                    f"[FileBucket] Duplicate row_idx {row_idx} for file {self.file_idx}. "
                    f"This indicates a bug in the scheduler."
                )
            self.results[row_idx] = result

    def is_complete(self) -> bool:
        """是否已收齐所有行"""
        return len(self.results) == self.expected_count

    def get_sorted_results(self) -> List[R]:
        """获取按行顺序排序的结果

        Returns:
            按 row_idx 升序排列的结果列表

        Note:
            调用前应确保 is_complete() == True，否则会抛出 KeyError
        """
        with self._lock:
            return [self.results[i] for i in range(self.expected_count)]

    def current_count(self) -> int:
        """当前已收集的行数"""
        return len(self.results)

    def clear(self) -> None:
        """清空结果，释放内存"""
        with self._lock:
            self.results.clear()


# ============================================================================
# OutputScheduler：输出调度器
# ============================================================================

class OutputScheduler(Generic[R]):
    """输出调度器：分桶收集 + 背压控制 + 异步写入 + 死锁检测

    核心职责：
    1. 分桶管理：按 file_idx 分桶收集结果
    2. 背压控制：item 计数 + max_item 限制，满了就阻塞
    3. 触发写入：桶满时启动异步 writer
    4. 死锁检测：满 + 无 writer + 无完整桶 = 死锁

    线程安全：
    - buckets: 使用 _buckets_lock 保护
    - item_count: 使用 _item_count_lock + Condition 保护
    - active_writers: 使用 _active_writers_lock 保护

    背压机制：
    当 item_count >= max_items 时，submit() 会阻塞，等待 writer 完成释放空间。
    这实现了从消费者（writer）到生产者（processor）的背压传导。

    死锁检测：
    在阻塞等待期间，会检查是否满足死锁条件。如果满足，抛出 DeadlockError。
    """

    def __init__(
        self,
        file_specs: List[FileSpec],
        writer_func: Callable[[FileSpec, List[R]], None],
        config: SchedulerConfig
    ):
        """初始化输出调度器

        Args:
            file_specs: 所有文件的规格列表
            writer_func: 写入函数，签名为 (file_spec, sorted_results) -> None
            config: 调度器配置
        """
        self.file_specs = {spec.file_idx: spec for spec in file_specs}
        self.writer_func = writer_func
        self.config = config

        # ---------- 计算 max_items ----------
        max_row_count = max(spec.row_count for spec in file_specs)
        if config.max_items is None:
            # 自动计算：最大文件行数 * writer 数 + 余量
            # 这保证了即使有 n_writers 个文件同时在收集，也不会超限
            self.max_items = max_row_count * config.n_writers + config.min_buffer_margin
            logger.info(
                f"[OutputScheduler] Auto-calculated max_items={self.max_items} "
                f"(max_row_count={max_row_count} * n_writers={config.n_writers} "
                f"+ margin={config.min_buffer_margin})"
            )
        else:
            self.max_items = config.max_items

        # ---------- 检查 max_items 是否足够 ----------
        # 必须能装下一个最大的文件 + 余量，否则可能死锁
        min_required = max_row_count + config.min_buffer_margin
        if self.max_items < min_required:
            raise ValueError(
                f"[OutputScheduler] max_items ({self.max_items}) < min_required ({min_required}). "
                f"max_row_count={max_row_count}, min_buffer_margin={config.min_buffer_margin}. "
                f"请增大 max_items 参数或增加内存。"
            )

        # ---------- 桶管理 ----------
        self.buckets: Dict[int, FileBucket[R]] = {}
        self._buckets_lock = threading.Lock()

        # ---------- 计数与流控 ----------
        self._item_count = 0  # 当前缓冲区中的 item 总数
        self._item_count_lock = threading.Lock()
        self._not_full = threading.Condition(self._item_count_lock)  # 用于阻塞/唤醒

        # ---------- Writer 线程池 ----------
        self._writer_pool = ThreadPoolExecutor(max_workers=config.n_writers)
        self._active_writers = 0  # 当前活跃的 writer 数
        self._active_writers_lock = threading.Lock()
        self._pending_writes: List[Future] = []

        # ---------- 状态标志 ----------
        self._shutdown = False
        self._dynamic_max_items = self.max_items  # 预留：动态调整（暂未实现）

        # ---------- 统计 ----------
        self._files_written = 0
        self._total_items_processed = 0
        self._start_time = time.time()

        logger.info(
            f"[OutputScheduler] Initialized: max_items={self.max_items}, "
            f"n_writers={config.n_writers}, n_files={len(file_specs)}, "
            f"max_row_count={max_row_count}"
        )

    def submit(
        self,
        task_result: TaskResult[R],
        block: bool = True,
        timeout: Optional[float] = None
    ) -> None:
        """提交一个任务结果

        流程：
        1. 如果缓冲区满，阻塞等待空间释放（背压）
        2. 将结果放入对应的桶
        3. 增加 item 计数
        4. 如果桶收齐了，触发异步写入

        Args:
            task_result: 任务结果
            block: 如果缓冲区满，是否阻塞等待
            timeout: 阻塞超时时间（秒），None 表示无限等待

        Raises:
            Full: 如果非阻塞且缓冲区满
            DeadlockError: 如果检测到死锁
            RuntimeError: 如果调度器正在关闭
        """
        file_idx = task_result.file_idx
        row_idx = task_result.row_idx
        result = task_result.result

        # ===== Step 1: 等待有空间（背压控制）=====
        with self._not_full:
            wait_logged = False
            while self._item_count >= self._dynamic_max_items:
                # 检查关闭标志
                if self._shutdown:
                    raise RuntimeError(
                        "[OutputScheduler] Scheduler is shutting down")

                # 检查死锁
                if self._check_deadlock():
                    raise DeadlockError(
                        f"[OutputScheduler] Deadlock detected! "
                        f"item_count={self._item_count}, max_items={self._dynamic_max_items}, "
                        f"active_writers={self._active_writers}. "
                        f"请增大 max_items 参数。"
                    )

                # 非阻塞模式直接抛出
                if not block:
                    raise Full("[OutputScheduler] Buffer is full")

                # 打印等待日志（只打印一次）
                if not wait_logged:
                    logger.warning(
                        f"[OutputScheduler] Buffer full, waiting... "
                        f"item_count={self._item_count}, max_items={self._dynamic_max_items}"
                    )
                    wait_logged = True

                # 等待空间释放（带超时，定期检查死锁）
                if not self._not_full.wait(timeout=timeout or 1.0):
                    if timeout is not None:
                        raise Full(
                            "[OutputScheduler] Timeout waiting for buffer space")

        # ===== Step 2: 放入对应的桶 =====
        with self._buckets_lock:
            if file_idx not in self.buckets:
                # 第一次收到该文件的结果，创建桶
                self.buckets[file_idx] = FileBucket(self.file_specs[file_idx])
                logger.debug(
                    f"[OutputScheduler] Created bucket for file {file_idx} "
                    f"({self.file_specs[file_idx].file_name})"
                )
            bucket = self.buckets[file_idx]

        bucket.add(row_idx, result)

        # ===== Step 3: 增加计数 =====
        with self._item_count_lock:
            self._item_count += 1
            self._total_items_processed += 1

        # ===== Step 4: 检查桶是否满了，触发写入 =====
        if bucket.is_complete():
            logger.info(
                f"[OutputScheduler] Bucket complete: file {file_idx} "
                f"({bucket.file_name}), {bucket.expected_count} rows"
            )
            self._trigger_write(file_idx)

    def _check_deadlock(self) -> bool:
        """检测死锁条件

        死锁条件：
        1. 缓冲区满（已在调用处检查）
        2. 没有活跃的 writer（不会有空间释放）
        3. 没有完整的桶（不会触发新的 writer）

        Returns:
            True 如果检测到死锁
        """
        # 检查是否有活跃的 writer
        with self._active_writers_lock:
            if self._active_writers > 0:
                return False  # 有 writer 在工作，会释放空间

        # 检查是否有完整的桶
        with self._buckets_lock:
            for bucket in self.buckets.values():
                if bucket.is_complete():
                    return False  # 有可写的桶，会触发 writer

        # 满了 + 没有 writer + 没有可写的桶 = 死锁
        logger.error(
            f"[OutputScheduler] Deadlock condition detected! "
            f"item_count={self._item_count}, active_writers=0, no complete buckets"
        )
        return True

    def _trigger_write(self, file_idx: int) -> None:
        """触发异步写入

        流程：
        1. 从桶管理中移除该桶（防止重复触发）
        2. 获取排序后的结果
        3. 增加 active_writer 计数
        4. 提交异步写入任务
        """
        # ===== 从桶管理中移除 =====
        with self._buckets_lock:
            if file_idx not in self.buckets:
                return
            bucket = self.buckets[file_idx]
            if not bucket.is_complete():
                return
            del self.buckets[file_idx]

        # ===== 准备写入数据 =====
        sorted_results = bucket.get_sorted_results()
        file_spec = bucket.file_spec
        item_count = bucket.expected_count

        # ===== 增加 active writer 计数 =====
        with self._active_writers_lock:
            self._active_writers += 1
            logger.debug(
                f"[OutputScheduler] Starting writer for file {file_idx}, "
                f"active_writers={self._active_writers}"
            )

        # ===== 提交异步写入任务 =====
        future = self._writer_pool.submit(
            self._write_and_release, file_spec, sorted_results, item_count
        )
        self._pending_writes.append(future)

    def _write_and_release(
        self,
        file_spec: FileSpec,
        results: List[R],
        item_count: int
    ) -> None:
        """执行写入并释放资源（在 writer 线程中执行）

        流程：
        1. 调用用户提供的 writer_func 执行写入
        2. 更新统计计数
        3. 减少 active_writer 计数
        4. 减少 item_count 并通知等待的生产者
        """
        write_start = time.time()
        try:
            # ===== 执行写入 =====
            self.writer_func(file_spec, results)
            write_duration = time.time() - write_start
            self._files_written += 1

            logger.info(
                f"[OutputScheduler] Written file {file_spec.file_name} "
                f"({item_count} rows) in {write_duration:.2f}s, "
                f"total_written={self._files_written}"
            )
        except Exception as e:
            logger.error(
                f"[OutputScheduler] Failed to write file {file_spec.file_name}: {e}"
            )
            raise
        finally:
            # ===== 释放资源 =====
            with self._active_writers_lock:
                self._active_writers -= 1
                logger.debug(
                    f"[OutputScheduler] Writer finished for file {file_spec.file_idx}, "
                    f"active_writers={self._active_writers}"
                )

            # ===== 减少计数并通知等待者 =====
            with self._not_full:
                self._item_count -= item_count
                self._not_full.notify_all()  # 唤醒所有等待的生产者
                logger.debug(
                    f"[OutputScheduler] Released {item_count} items, "
                    f"current_count={self._item_count}"
                )

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息

        Returns:
            包含以下字段的字典：
            - current_items: 当前缓冲区中的 item 数
            - max_items: 最大允许的 item 数
            - active_writers: 当前活跃的 writer 数
            - pending_buckets: 正在收集中的桶数
            - bucket_sizes: 各桶当前的大小 {file_idx: count}
            - files_written: 已写入的文件数
            - total_items_processed: 总共处理的 item 数
            - elapsed_time: 运行时间（秒）
        """
        with self._item_count_lock:
            current_count = self._item_count
        with self._active_writers_lock:
            active_writers = self._active_writers
        with self._buckets_lock:
            pending_buckets = len(self.buckets)
            bucket_sizes = {
                idx: b.current_count() for idx, b in self.buckets.items()
            }

        return {
            "current_items": current_count,
            "max_items": self._dynamic_max_items,
            "active_writers": active_writers,
            "pending_buckets": pending_buckets,
            "bucket_sizes": bucket_sizes,
            "files_written": self._files_written,
            "total_items_processed": self._total_items_processed,
            "elapsed_time": time.time() - self._start_time,
        }

    def wait_completion(self, timeout: Optional[float] = None) -> bool:
        """等待所有写入完成

        Args:
            timeout: 超时时间（秒），None 表示无限等待

        Returns:
            True 如果全部完成，False 如果超时
        """
        logger.info("[OutputScheduler] Waiting for all writes to complete...")
        start_time = time.time()

        for future in self._pending_writes:
            remaining = None
            if timeout is not None:
                elapsed = time.time() - start_time
                remaining = max(0, timeout - elapsed)
                if remaining <= 0:
                    logger.warning(
                        "[OutputScheduler] Timeout waiting for writes")
                    return False
            try:
                future.result(timeout=remaining)
            except Exception as e:
                logger.error(f"[OutputScheduler] Writer task failed: {e}")
                raise

        logger.info(
            f"[OutputScheduler] All writes completed. "
            f"files_written={self._files_written}, "
            f"total_items={self._total_items_processed}, "
            f"elapsed={time.time() - self._start_time:.2f}s"
        )
        return True

    def shutdown(self) -> None:
        """关闭调度器"""
        logger.info("[OutputScheduler] Shutting down...")
        self._shutdown = True
        self._writer_pool.shutdown(wait=True)
        logger.info("[OutputScheduler] Shutdown complete")


# ============================================================================
# TaskDistributor：任务分发器
# ============================================================================

class TaskDistributor(Generic[T]):
    """任务分发器：按 (file_idx, row_idx) 顺序发放任务

    职责：
    1. 按文件顺序、行顺序生成任务
    2. 通过队列将任务分发给多个处理器
    3. 在任务全部发放后发送结束信号

    实现：
    - 后台线程负责生产任务（调用 data_reader）
    - 主线程通过 get_task() 获取任务
    - 使用有界队列实现背压（防止读取太快占用内存）

    结束信号：
    - 当所有任务发放完毕，向队列放入 None
    - get_task() 返回 None 表示结束
    """

    def __init__(
        self,
        file_specs: List[FileSpec],
        data_reader: Callable[[FileSpec, int], T],
        queue_size: int = 100
    ):
        """初始化任务分发器

        Args:
            file_specs: 所有文件的规格列表
            data_reader: 数据读取函数，签名为 (file_spec, row_idx) -> data
            queue_size: 任务队列大小，用于控制预读取的任务数
        """
        # 按 file_idx 排序，确保顺序
        self.file_specs = sorted(file_specs, key=lambda x: x.file_idx)
        self.data_reader = data_reader
        self._queue: Queue[Optional[TaskInput[T]]] = Queue(maxsize=queue_size)
        self._shutdown = False
        self._producer_thread: Optional[threading.Thread] = None
        self._total_tasks = sum(spec.row_count for spec in file_specs)
        self._tasks_distributed = 0
        self._start_time: Optional[float] = None

    def start(self) -> None:
        """启动后台生产者线程"""
        self._start_time = time.time()
        self._producer_thread = threading.Thread(
            target=self._produce, daemon=True, name="TaskDistributor-Producer"
        )
        self._producer_thread.start()
        logger.info(
            f"[TaskDistributor] Started. total_tasks={self._total_tasks}, "
            f"n_files={len(self.file_specs)}"
        )

    def _produce(self) -> None:
        """生产任务（在后台线程中执行）"""
        try:
            for file_spec in self.file_specs:
                logger.debug(
                    f"[TaskDistributor] Starting file {file_spec.file_idx} "
                    f"({file_spec.file_name}), {file_spec.row_count} rows"
                )
                for row_idx in range(file_spec.row_count):
                    if self._shutdown:
                        logger.info(
                            "[TaskDistributor] Shutdown requested, stopping")
                        return

                    # 读取数据
                    task_id = TaskId(file_spec.file_idx, row_idx)
                    data = self.data_reader(file_spec, row_idx)
                    task_input = TaskInput(task_id=task_id, data=data)

                    # 放入队列（可能阻塞）
                    self._queue.put(task_input)
                    self._tasks_distributed += 1

                    # 定期打印进度
                    if self._tasks_distributed % 1000 == 0:
                        logger.debug(
                            f"[TaskDistributor] Distributed {self._tasks_distributed}/{self._total_tasks}"
                        )
        except Exception as e:
            logger.error(f"[TaskDistributor] Error in producer: {e}")
            raise
        finally:
            # 发送结束信号
            self._queue.put(None)
            logger.info(
                f"[TaskDistributor] Finished distributing all {self._tasks_distributed} tasks"
            )

    def get_task(self, timeout: Optional[float] = None) -> Optional[TaskInput[T]]:
        """获取下一个任务

        Args:
            timeout: 超时时间（秒）

        Returns:
            TaskInput 或 None（如果已结束）
        """
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    def get_progress(self) -> Tuple[int, int]:
        """获取进度

        Returns:
            (已分发数, 总数)
        """
        return self._tasks_distributed, self._total_tasks

    def shutdown(self) -> None:
        """关闭分发器"""
        logger.info("[TaskDistributor] Shutting down...")
        self._shutdown = True
        if self._producer_thread:
            self._producer_thread.join(timeout=5)


# ============================================================================
# OrderedTaskScheduler：主调度器（本地多线程版）
# ============================================================================

class OrderedTaskScheduler(Generic[T, R]):
    """有序任务调度器：整合 TaskDistributor 和 OutputScheduler

    这是一个完整的调度器，提供简单的 API：
    1. 定义 file_specs（文件列表）
    2. 定义 data_reader（如何读取一行）
    3. 定义 processor（如何处理一行）
    4. 定义 writer（如何写入一个文件）
    5. 调用 run() 执行

    使用示例:
        >>> def read_row(file_spec, row_idx):
        ...     return partition.read_row(file_spec.file_name, row_idx)
        >>> 
        >>> def process(data):
        ...     return model.inference(data)
        >>> 
        >>> def write_file(file_spec, results):
        ...     builder = MbTableBuilder(file_spec.file_name)
        ...     for r in results:
        ...         builder.write(r.serialize())
        ...     builder.flush()
        >>> 
        >>> scheduler = OrderedTaskScheduler(
        ...     file_specs=file_specs,
        ...     data_reader=read_row,
        ...     processor=process,
        ...     writer=write_file,
        ...     config=SchedulerConfig(n_processors=8, n_writers=2)
        ... )
        >>> scheduler.run()
    """

    def __init__(
        self,
        file_specs: List[FileSpec],
        data_reader: Callable[[FileSpec, int], T],
        processor: Callable[[T], R],
        writer: Callable[[FileSpec, List[R]], None],
        config: Optional[SchedulerConfig] = None
    ):
        """初始化调度器

        Args:
            file_specs: 所有文件的规格列表
            data_reader: 数据读取函数
            processor: 数据处理函数
            writer: 文件写入函数
            config: 调度器配置
        """
        self.file_specs = file_specs
        self.data_reader = data_reader
        self.processor = processor
        self.writer = writer
        self.config = config or SchedulerConfig()

        # 初始化组件
        self.distributor = TaskDistributor(
            file_specs=file_specs,
            data_reader=data_reader,
            queue_size=self.config.n_processors * 2  # 预取 2 倍的任务
        )

        self.output_scheduler = OutputScheduler(
            file_specs=file_specs,
            writer_func=writer,
            config=self.config
        )

        # 处理器线程池
        self._processor_pool = ThreadPoolExecutor(
            max_workers=self.config.n_processors,
            thread_name_prefix="Processor"
        )
        self._processor_futures: List[Future] = []

        # 监控
        self._monitor_thread: Optional[threading.Thread] = None
        self._shutdown = False
        self._start_time: Optional[float] = None

    def run(self) -> None:
        """运行调度器，阻塞直到完成"""
        self._start_time = time.time()
        total_rows = sum(f.row_count for f in self.file_specs)

        logger.info(
            f"[OrderedTaskScheduler] Starting: "
            f"n_files={len(self.file_specs)}, total_rows={total_rows}, "
            f"n_processors={self.config.n_processors}, n_writers={self.config.n_writers}"
        )

        # ===== 启动分发器 =====
        self.distributor.start()

        # ===== 启动监控线程 =====
        self._monitor_thread = threading.Thread(
            target=self._monitor, daemon=True, name="Monitor"
        )
        self._monitor_thread.start()

        # ===== 启动处理器 =====
        for i in range(self.config.n_processors):
            future = self._processor_pool.submit(self._processor_loop, i)
            self._processor_futures.append(future)

        # ===== 等待所有处理器完成 =====
        for i, future in enumerate(self._processor_futures):
            try:
                future.result()
            except Exception as e:
                logger.error(
                    f"[OrderedTaskScheduler] Processor {i} failed: {e}")
                raise

        # ===== 等待所有写入完成 =====
        self.output_scheduler.wait_completion()

        # ===== 关闭 =====
        self._shutdown = True
        self.distributor.shutdown()
        self.output_scheduler.shutdown()
        self._processor_pool.shutdown()

        elapsed = time.time() - self._start_time
        throughput = total_rows / elapsed if elapsed > 0 else 0
        logger.info(
            f"[OrderedTaskScheduler] Completed: "
            f"elapsed={elapsed:.2f}s, throughput={throughput:.1f} rows/s"
        )

    def _processor_loop(self, processor_id: int) -> None:
        """处理器主循环（在 processor 线程中执行）"""
        processed_count = 0
        logger.debug(f"[Processor-{processor_id}] Started")

        while True:
            # ===== 获取任务 =====
            task_input = self.distributor.get_task(timeout=1.0)

            if task_input is None:
                # 结束信号
                logger.debug(
                    f"[Processor-{processor_id}] Finished, processed {processed_count} tasks"
                )
                return

            # ===== 处理 =====
            try:
                result = self.processor(task_input.data)
                task_result = TaskResult(
                    task_id=task_input.task_id, result=result)

                # 提交结果
                self.output_scheduler.submit(task_result)
                processed_count += 1

            except Exception as e:
                logger.error(
                    f"[Processor-{processor_id}] Failed on task {task_input.task_id}: {e}"
                )
                raise

    def _monitor(self) -> None:
        """监控线程：定期打印状态"""
        while not self._shutdown:
            time.sleep(self.config.deadlock_check_interval)

            if self._shutdown:
                break

            # 获取状态
            dist_progress = self.distributor.get_progress()
            output_stats = self.output_scheduler.get_stats()
            elapsed = time.time() - (self._start_time or time.time())

            # 计算速度
            items_per_sec = output_stats['total_items_processed'] / \
                elapsed if elapsed > 0 else 0

            logger.info(
                f"[Monitor] Progress: "
                f"distributed={dist_progress[0]}/{dist_progress[1]}, "
                f"buffered={output_stats['current_items']}/{output_stats['max_items']}, "
                f"pending_buckets={output_stats['pending_buckets']}, "
                f"active_writers={output_stats['active_writers']}, "
                f"files_written={output_stats['files_written']}, "
                f"speed={items_per_sec:.1f} items/s"
            )


# ============================================================================
# RayOrderedTaskScheduler：Ray 分布式版
# ============================================================================

@ray.remote
class RayProcessorActor:
    """Ray Processor Actor（暂未使用，预留）"""

    def __init__(self, processor_func: Callable[[Any], Any]):
        self.processor_func = processor_func

    def process(self, task_input: TaskInput) -> TaskResult:
        result = self.processor_func(task_input.data)
        return TaskResult(task_id=task_input.task_id, result=result)


class RayOrderedTaskScheduler(Generic[T, R]):
    """基于 Ray 的有序任务调度器

    使用 Ray 进行分布式并行处理。

    与 OrderedTaskScheduler 的区别：
    - 使用 ray.remote 进行分布式处理
    - 任务调度使用 ray.wait 而非线程池
    - 可以利用多机资源

    限制：
    - data_reader 和 processor 必须是可序列化的
    - OutputScheduler 仍在主进程中，写入是本地的
    """

    def __init__(
        self,
        file_specs: List[FileSpec],
        data_reader: Callable[[FileSpec, int], T],
        processor: Callable[[T], R],
        writer: Callable[[FileSpec, List[R]], None],
        config: Optional[SchedulerConfig] = None
    ):
        self.file_specs = file_specs
        self.data_reader = data_reader
        self.processor = processor
        self.writer = writer
        self.config = config or SchedulerConfig()

        # 输出调度器（本地）
        self.output_scheduler = OutputScheduler(
            file_specs=file_specs,
            writer_func=writer,
            config=self.config
        )

    def run(self) -> None:
        """运行调度器"""
        total_rows = sum(f.row_count for f in self.file_specs)
        start_time = time.time()

        logger.info(
            f"[RayOrderedTaskScheduler] Starting: "
            f"n_files={len(self.file_specs)}, total_rows={total_rows}"
        )

        # ===== 生成所有任务 =====
        all_tasks: List[TaskInput[T]] = []
        for file_spec in sorted(self.file_specs, key=lambda x: x.file_idx):
            for row_idx in range(file_spec.row_count):
                task_id = TaskId(file_spec.file_idx, row_idx)
                data = self.data_reader(file_spec, row_idx)
                all_tasks.append(TaskInput(task_id=task_id, data=data))

        logger.info(
            f"[RayOrderedTaskScheduler] Generated {len(all_tasks)} tasks")

        # ===== 提交 Ray 任务 =====
        pending_refs: Dict[ray.ObjectRef, TaskId] = {}
        task_idx = 0
        max_pending = self.config.n_processors * 2
        completed = 0

        while task_idx < len(all_tasks) or pending_refs:
            # 填充 pending 队列
            while task_idx < len(all_tasks) and len(pending_refs) < max_pending:
                task = all_tasks[task_idx]
                ref = self._process_remote.remote(self.processor, task)
                pending_refs[ref] = task.task_id
                task_idx += 1

            # 等待至少一个完成
            if pending_refs:
                done_refs, _ = ray.wait(
                    list(pending_refs.keys()), num_returns=1)

                for ref in done_refs:
                    task_result = ray.get(ref)
                    del pending_refs[ref]

                    # 提交到输出调度器
                    self.output_scheduler.submit(task_result)
                    completed += 1

                    # 定期打印进度
                    if completed % 100 == 0:
                        logger.debug(
                            f"[RayOrderedTaskScheduler] Completed {completed}/{len(all_tasks)}"
                        )

        # ===== 等待所有写入完成 =====
        self.output_scheduler.wait_completion()
        self.output_scheduler.shutdown()

        elapsed = time.time() - start_time
        throughput = total_rows / elapsed if elapsed > 0 else 0
        logger.info(
            f"[RayOrderedTaskScheduler] Completed: "
            f"elapsed={elapsed:.2f}s, throughput={throughput:.1f} rows/s"
        )

    @staticmethod
    @ray.remote
    def _process_remote(
        processor: Callable[[T], R],
        task_input: TaskInput[T]
    ) -> TaskResult[R]:
        """远程处理任务"""
        result = processor(task_input.data)
        return TaskResult(task_id=task_input.task_id, result=result)


# ============================================================================
# 测试代码
# ============================================================================

def _test_basic() -> None:
    """基础功能测试"""
    import random

    print("\n" + "=" * 60)
    print("Running basic test...")
    print("=" * 60)

    # 模拟数据
    files = [
        FileSpec(file_idx=0, file_name="file_0.sst", row_count=100),
        FileSpec(file_idx=1, file_name="file_1.sst", row_count=50),
        FileSpec(file_idx=2, file_name="file_2.sst", row_count=80),
    ]

    data_store: Dict[Tuple[int, int], str] = {}
    for f in files:
        for r in range(f.row_count):
            data_store[(f.file_idx, r)] = f"data_{f.file_idx}_{r}"

    written_files: Dict[str, List[str]] = {}
    write_lock = threading.Lock()

    def read_row(file_spec: FileSpec, row_idx: int) -> str:
        return data_store[(file_spec.file_idx, row_idx)]

    def process(data: str) -> str:
        # 模拟处理，随机延迟
        time.sleep(random.uniform(0.001, 0.01))
        return f"processed_{data}"

    def write_file(file_spec: FileSpec, results: List[str]) -> None:
        with write_lock:
            written_files[file_spec.file_name] = results

    # 运行调度器
    config = SchedulerConfig(n_processors=4, n_writers=2)
    scheduler = OrderedTaskScheduler(
        file_specs=files,
        data_reader=read_row,
        processor=process,
        writer=write_file,
        config=config
    )
    scheduler.run()

    # 验证结果
    assert len(
        written_files) == 3, f"Expected 3 files, got {len(written_files)}"
    for f in files:
        assert f.file_name in written_files, f"Missing file {f.file_name}"
        results = written_files[f.file_name]
        assert len(results) == f.row_count, \
            f"Expected {f.row_count} rows, got {len(results)}"
        for r in range(f.row_count):
            expected = f"processed_data_{f.file_idx}_{r}"
            assert results[r] == expected, \
                f"Mismatch at {f.file_name}[{r}]: {results[r]} != {expected}"

    print("✅ Basic test passed!")


def _test_ray_version() -> None:
    """Ray 版本测试"""
    import random
    ray.init(ignore_reinit_error=True)

    print("\n" + "=" * 60)
    print("Running Ray version test...")
    print("=" * 60)

    files = [
        FileSpec(file_idx=0, file_name="ray_file_0.sst", row_count=50),
        FileSpec(file_idx=1, file_name="ray_file_1.sst", row_count=30),
    ]

    data_store: Dict[Tuple[int, int], str] = {}
    for f in files:
        for r in range(f.row_count):
            data_store[(f.file_idx, r)] = f"data_{f.file_idx}_{r}"

    written_files: Dict[str, List[str]] = {}
    write_lock = threading.Lock()

    def read_row(file_spec: FileSpec, row_idx: int) -> str:
        return data_store[(file_spec.file_idx, row_idx)]

    def process(data: str) -> str:
        time.sleep(random.uniform(0.001, 0.01))
        return f"processed_{data}"

    def write_file(file_spec: FileSpec, results: List[str]) -> None:
        with write_lock:
            written_files[file_spec.file_name] = results

    config = SchedulerConfig(n_processors=4, n_writers=2)
    scheduler = RayOrderedTaskScheduler(
        file_specs=files,
        data_reader=read_row,
        processor=process,
        writer=write_file,
        config=config
    )
    scheduler.run()

    # 验证
    assert len(
        written_files) == 2, f"Expected 2 files, got {len(written_files)}"
    for f in files:
        assert f.file_name in written_files, f"Missing file {f.file_name}"
        results = written_files[f.file_name]
        assert len(results) == f.row_count, \
            f"Expected {f.row_count} rows, got {len(results)}"

    print("✅ Ray version test passed!")


if __name__ == "__main__":
    _test_basic()
    _test_ray_version()
    print("\n🎉 All tests passed!")
