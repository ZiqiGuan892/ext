#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ordered_tag_queue.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-08
描述: 有序标签队列 - 支持乱序生产、按 tag + idx 顺序消费

设计目标：
  - 多个生产者可以并行 put(tag, idx, item)，顺序任意
  - 消费者调用 get_next(tag) 时，按 idx 顺序返回
  - 支持多个 tag 并发处理

使用场景：
  - 行级并行处理 sstable，保证输出顺序
  - 多 worker 并行处理，单 writer 顺序写入

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import asyncio
import time
from typing import TypeVar, Generic, Optional, Dict, Tuple, Any
from dataclasses import dataclass

import ray
from ray import logger

T = TypeVar('T')


class Empty(Exception):
    """队列为空异常"""
    pass


class TagNotRegistered(Exception):
    """Tag 未注册异常"""
    pass


class TagAlreadyDone(Exception):
    """Tag 已完成异常"""
    pass


@dataclass
class TagProgress:
    """Tag 进度信息"""
    consumed: int       # 已消费数量
    buffered: int       # 缓冲区中数量
    total: int          # 总数量
    
    @property
    def remaining(self) -> int:
        return self.total - self.consumed
    
    @property
    def is_done(self) -> bool:
        return self.consumed >= self.total


class _OrderedTagQueueActor:
    """有序标签队列的 Actor 实现
    
    内部数据结构：
      slots: Dict[tag, Dict[idx, item]]  - 存储槽位
      next_idx: Dict[tag, int]           - 下一个待消费的 idx
      total_count: Dict[tag, int]        - 每个 tag 的总数
    """
    
    def __init__(self):
        self.slots: Dict[str, Dict[int, Any]] = {}
        self.next_idx: Dict[str, int] = {}
        self.total_count: Dict[str, int] = {}
        self._lock = asyncio.Lock()
        self._conditions: Dict[str, asyncio.Condition] = {}
    
    def _get_condition(self, tag: str) -> asyncio.Condition:
        """获取或创建 tag 对应的 condition"""
        if tag not in self._conditions:
            self._conditions[tag] = asyncio.Condition(self._lock)
        return self._conditions[tag]
    
    async def register(self, tag: str, total_count: int) -> None:
        """注册一个 tag，声明该 tag 下的总条目数"""
        async with self._lock:
            if tag in self.slots:
                raise ValueError(f"Tag '{tag}' already registered")
            self.slots[tag] = {}
            self.next_idx[tag] = 0
            self.total_count[tag] = total_count
            self._conditions[tag] = asyncio.Condition(self._lock)
            logger.info(f"OrderedTagQueue: registered tag='{tag}', total={total_count}")
    
    async def put(self, tag: str, idx: int, item: Any) -> None:
        """放入指定位置"""
        async with self._lock:
            if tag not in self.slots:
                raise TagNotRegistered(f"Tag '{tag}' not registered")
            if idx < 0 or idx >= self.total_count[tag]:
                raise ValueError(f"idx {idx} out of range [0, {self.total_count[tag]})")
            
            self.slots[tag][idx] = item
            
            # 通知等待的消费者
            condition = self._conditions[tag]
            condition.notify_all()
    
    def put_nowait(self, tag: str, idx: int, item: Any) -> None:
        """非阻塞放入（用于 remote 调用）"""
        if tag not in self.slots:
            raise TagNotRegistered(f"Tag '{tag}' not registered")
        if idx < 0 or idx >= self.total_count[tag]:
            raise ValueError(f"idx {idx} out of range [0, {self.total_count[tag]})")
        
        self.slots[tag][idx] = item
    
    async def get(self, tag: str, timeout: Optional[float] = None) -> Any:
        """阻塞获取下一个（按顺序）"""
        if tag not in self.slots:
            raise TagNotRegistered(f"Tag '{tag}' not registered")
        
        condition = self._get_condition(tag)
        
        async with condition:
            # 等待下一个 idx 可用
            while True:
                next_idx = self.next_idx[tag]
                
                # 检查是否已完成
                if next_idx >= self.total_count[tag]:
                    raise TagAlreadyDone(f"Tag '{tag}' already done")
                
                # 检查是否有数据
                if next_idx in self.slots[tag]:
                    item = self.slots[tag].pop(next_idx)
                    self.next_idx[tag] += 1
                    return item
                
                # 等待通知
                try:
                    await asyncio.wait_for(condition.wait(), timeout)
                except asyncio.TimeoutError:
                    raise Empty(f"Timeout waiting for idx {next_idx} of tag '{tag}'")
    
    def try_get_next(self, tag: str) -> Tuple[bool, int, Optional[Any]]:
        """尝试获取下一个，非阻塞
        
        Returns:
            (success, next_idx, item)
            - success=True: 成功获取，item 为数据
            - success=False, next_idx < total: 数据未到，需要等待
            - success=False, next_idx >= total: 已全部消费完
        """
        if tag not in self.slots:
            raise TagNotRegistered(f"Tag '{tag}' not registered")
        
        next_idx = self.next_idx[tag]
        
        # 已完成
        if next_idx >= self.total_count[tag]:
            return False, next_idx, None
        
        # 尝试获取
        if next_idx in self.slots[tag]:
            item = self.slots[tag].pop(next_idx)
            self.next_idx[tag] += 1
            return True, next_idx, item
        
        return False, next_idx, None
    
    def get_progress(self, tag: str) -> TagProgress:
        """获取 tag 的进度"""
        if tag not in self.slots:
            raise TagNotRegistered(f"Tag '{tag}' not registered")
        
        return TagProgress(
            consumed=self.next_idx[tag],
            buffered=len(self.slots[tag]),
            total=self.total_count[tag]
        )
    
    def is_done(self, tag: str) -> bool:
        """检查 tag 是否已全部消费"""
        if tag not in self.slots:
            return True
        return self.next_idx[tag] >= self.total_count[tag]
    
    async def unregister(self, tag: str) -> None:
        """清理 tag（释放内存）"""
        async with self._lock:
            self.slots.pop(tag, None)
            self.next_idx.pop(tag, None)
            self.total_count.pop(tag, None)
            self._conditions.pop(tag, None)
            logger.info(f"OrderedTagQueue: unregistered tag='{tag}'")
    
    def get_all_tags(self) -> list:
        """获取所有已注册的 tags"""
        return list(self.slots.keys())


class OrderedTagQueue(Generic[T]):
    """有序标签队列 - 支持乱序生产、按 tag + idx 顺序消费
    
    类似 ray.util.queue.Queue，但支持：
      - 多个 tag（如多个 sstable）
      - 按 idx 顺序消费（乱序生产，顺序消费）
    
    使用示例:
        >>> queue = OrderedTagQueue[OutputWithLog]()
        >>> queue.register("sstable_0", total_count=1000)
        >>> 
        >>> # 生产者（可并行，顺序任意）
        >>> queue.put("sstable_0", idx=42, item=output_42)
        >>> queue.put("sstable_0", idx=0, item=output_0)
        >>> queue.put("sstable_0", idx=1, item=output_1)
        >>> 
        >>> # 消费者（按顺序获取）
        >>> item_0 = queue.get_next("sstable_0")  # 返回 output_0
        >>> item_1 = queue.get_next("sstable_0")  # 返回 output_1
        >>> # ...直到 idx=41 都到了，才返回 output_42
    
    Args:
        actor_options: 传递给底层 Actor 的选项（如 num_cpus）
    """
    
    def __init__(self, actor_options: Optional[Dict] = None):
        actor_options = actor_options or {}
        self.actor = (
            ray.remote(_OrderedTagQueueActor)
            .options(**actor_options)
            .remote()
        )
    
    def register(self, tag: str, total_count: int) -> None:
        """注册一个 tag，声明该 tag 下的总条目数
        
        Args:
            tag: 标签名（如 sstable 名）
            total_count: 该 tag 下的总条目数
        
        Raises:
            ValueError: 如果 tag 已注册
        """
        ray.get(self.actor.register.remote(tag, total_count))
    
    def put(self, tag: str, idx: int, item: T) -> None:
        """放入指定位置（异步，不等待）
        
        Args:
            tag: 标签名
            idx: 位置索引（0-based）
            item: 数据
        
        Note:
            此方法是异步的，不等待 Actor 确认。
            如需确认，使用 put_blocking()。
        """
        self.actor.put_nowait.remote(tag, idx, item)
    
    def put_blocking(self, tag: str, idx: int, item: T) -> None:
        """放入指定位置（同步，等待确认）"""
        ray.get(self.actor.put.remote(tag, idx, item))
    
    def get_next(
        self, 
        tag: str, 
        poll_interval: float = 0.01,
        log_interval: float = 10.0,
        timeout: Optional[float] = None
    ) -> Optional[T]:
        """顺序获取下一个，阻塞直到可用或全部完成
        
        Args:
            tag: 标签名
            poll_interval: 轮询间隔（秒）
            log_interval: 日志间隔（秒）
            timeout: 超时时间（秒），None 表示无限等待
        
        Returns:
            下一个数据，如果已全部消费则返回 None
        
        Raises:
            Empty: 如果超时
            TagNotRegistered: 如果 tag 未注册
        """
        start_time = time.time()
        last_log_time = start_time
        
        while True:
            success, next_idx, item = ray.get(
                self.actor.try_get_next.remote(tag)
            )
            
            if success:
                return item
            
            # 检查是否已完成
            if ray.get(self.actor.is_done.remote(tag)):
                return None
            
            # 检查超时
            elapsed = time.time() - start_time
            if timeout is not None and elapsed > timeout:
                raise Empty(f"Timeout waiting for idx {next_idx} of tag '{tag}'")
            
            # 定期打印进度
            now = time.time()
            if now - last_log_time > log_interval:
                progress = self.get_progress(tag)
                logger.info(
                    f"OrderedTagQueue: tag='{tag}', waiting for idx={next_idx}, "
                    f"consumed={progress.consumed}, buffered={progress.buffered}, "
                    f"total={progress.total}"
                )
                last_log_time = now
            
            time.sleep(poll_interval)
    
    def get_next_nowait(self, tag: str) -> Tuple[bool, Optional[T]]:
        """非阻塞获取下一个
        
        Returns:
            (success, item)
            - success=True: 成功获取
            - success=False, item=None: 数据未到或已完成
        """
        success, _, item = ray.get(self.actor.try_get_next.remote(tag))
        return success, item
    
    def get_progress(self, tag: str) -> TagProgress:
        """获取 tag 的进度信息"""
        return ray.get(self.actor.get_progress.remote(tag))
    
    def is_done(self, tag: str) -> bool:
        """检查 tag 是否已全部消费"""
        return ray.get(self.actor.is_done.remote(tag))
    
    def unregister(self, tag: str) -> None:
        """清理 tag（释放内存）
        
        建议在 tag 处理完成后调用，释放内存。
        """
        ray.get(self.actor.unregister.remote(tag))
    
    def shutdown(self, force: bool = False, grace_period_s: int = 5) -> None:
        """终止底层 Actor
        
        Args:
            force: 是否强制终止
            grace_period_s: 优雅终止等待时间
        """
        if self.actor:
            if force:
                ray.kill(self.actor, no_restart=True)
            else:
                done_ref = self.actor.__ray_terminate__.remote()
                done, not_done = ray.wait([done_ref], timeout=grace_period_s)
                if not_done:
                    ray.kill(self.actor, no_restart=True)
        self.actor = None


# ============ 测试代码 ============

def _test_basic():
    """基础功能测试"""
    import ray
    ray.init(ignore_reinit_error=True)
    
    queue: OrderedTagQueue[str] = OrderedTagQueue()
    
    # 注册 tag
    queue.register("test", total_count=5)
    
    # 乱序放入
    queue.put("test", idx=2, item="item_2")
    queue.put("test", idx=0, item="item_0")
    queue.put("test", idx=4, item="item_4")
    queue.put("test", idx=1, item="item_1")
    queue.put("test", idx=3, item="item_3")
    
    # 等待一下让 put 完成
    time.sleep(0.1)
    
    # 顺序获取
    results = []
    for i in range(5):
        item = queue.get_next("test", poll_interval=0.001)
        results.append(item)
        print(f"Got: {item}")
    
    # 验证顺序
    expected = ["item_0", "item_1", "item_2", "item_3", "item_4"]
    assert results == expected, f"Expected {expected}, got {results}"
    
    # 验证完成
    assert queue.is_done("test")
    assert queue.get_next("test") is None
    
    # 清理
    queue.unregister("test")
    queue.shutdown()
    
    print("✅ Basic test passed!")


def _test_concurrent_producers():
    """并发生产者测试"""
    import ray
    ray.init(ignore_reinit_error=True)
    
    queue: OrderedTagQueue[int] = OrderedTagQueue()
    n_items = 100
    
    queue.register("concurrent", total_count=n_items)
    
    # 并发生产者
    @ray.remote
    def producer(queue_actor, tag: str, idx: int):
        # 直接调用 actor 的 put_nowait
        ray.get(queue_actor.put.remote(tag, idx, idx * 10))
        return idx
    
    # 启动所有生产者（乱序）
    import random
    indices = list(range(n_items))
    random.shuffle(indices)
    
    refs = [producer.remote(queue.actor, "concurrent", idx) for idx in indices]
    ray.get(refs)  # 等待所有生产者完成
    
    # 消费者验证顺序
    for expected_idx in range(n_items):
        item = queue.get_next("concurrent", poll_interval=0.001)
        expected_value = expected_idx * 10
        assert item == expected_value, f"Expected {expected_value}, got {item}"
    
    assert queue.is_done("concurrent")
    queue.shutdown()
    
    print("✅ Concurrent producers test passed!")


def _test_multiple_tags():
    """多 tag 测试"""
    import ray
    ray.init(ignore_reinit_error=True)
    
    queue: OrderedTagQueue[str] = OrderedTagQueue()
    
    # 注册多个 tag
    queue.register("tag_a", total_count=3)
    queue.register("tag_b", total_count=2)
    
    # 交叉放入
    queue.put("tag_b", idx=1, item="b_1")
    queue.put("tag_a", idx=0, item="a_0")
    queue.put("tag_a", idx=2, item="a_2")
    queue.put("tag_b", idx=0, item="b_0")
    queue.put("tag_a", idx=1, item="a_1")
    
    time.sleep(0.1)
    
    # 分别消费
    results_a = [queue.get_next("tag_a", poll_interval=0.001) for _ in range(3)]
    results_b = [queue.get_next("tag_b", poll_interval=0.001) for _ in range(2)]
    
    assert results_a == ["a_0", "a_1", "a_2"]
    assert results_b == ["b_0", "b_1"]
    
    queue.shutdown()
    
    print("✅ Multiple tags test passed!")


if __name__ == "__main__":
    _test_basic()
    _test_concurrent_producers()
    _test_multiple_tags()
    print("\n🎉 All tests passed!")


