#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多池子聚合迭代器

从多个池子（List）中按策略取数据，实现均衡迭代。
完全独立于业务逻辑，是一个通用的聚合迭代组件。

核心功能：
- 接收多个池子（List[T]）
- 按策略从池子中取数据（随机 / 按比例均匀）
- 返回带索引的元素（pool_index, item_index, data）

使用场景：
- 多说话人数据均衡迭代
- 多数据源混合采样
- 任何需要从多个列表均衡取数据的场景

Copyright (c) 2025
"""
from __future__ import annotations

import random
from enum import Enum
from typing import Generic, Iterator, List, Optional, TypeVar

from pydantic import BaseModel, Field

T = TypeVar('T')


class PoolSelectionStrategy(str, Enum):
    """池子选择策略"""
    RANDOM = "random"              # 完全随机选择池子
    PROPORTIONAL = "proportional"  # 按比例均匀选择（最均衡）


class PooledItem(BaseModel, Generic[T]):
    """带索引的池子元素
    
    包装从池子中取出的元素，携带三层索引信息便于追溯。
    
    Attributes:
        global_index: 全局迭代计数（第几个被迭代出的，0-based）
        pool_index: 池子索引（第几个池子，0-based）
        item_index: 元素在该池子中的原始索引（0-based）
        data: 实际数据
    """
    global_index: int = Field(..., description="全局迭代计数（第几个被迭代出的，0-based）")
    pool_index: int = Field(..., description="池子索引（第几个池子，0-based）")
    item_index: int = Field(..., description="元素在池子中的原始索引（0-based）")
    data: T = Field(..., description="实际数据")
    
    class Config:
        arbitrary_types_allowed = True


class MultiListPoolIterator(Generic[T]):
    """多池子聚合迭代器
    
    从多个池子中按策略取数据，实现均衡迭代。
    完全独立于业务逻辑。
    
    两种策略：
    - RANDOM: 每次随机选择一个非空池子
    - PROPORTIONAL: 按比例均匀选择，使各池子的消耗速度与其大小成正比
    
    Example:
        pools = [list(range(20)), list(range(100, 110))]
        
        # 按比例均匀模式（推荐）
        for item in MultiListPoolIterator(pools, strategy="proportional"):
            print(f"池子{item.pool_index}[{item.item_index}]: {item.data}")
    
    Attributes:
        strategy: 池子选择策略
        total_items: 所有池子的元素总数
        num_pools: 池子数量
    """
    
    def __init__(
        self,
        pools: List[List[T]],
        strategy: PoolSelectionStrategy = PoolSelectionStrategy.PROPORTIONAL,
        shuffle_within_pool: bool = True,
        seed: Optional[int] = None,
    ):
        """初始化多池子迭代器
        
        Args:
            pools: 多个池子，每个池子是一个 list。空池子会被自动过滤。
            strategy: 池子选择策略，默认 PROPORTIONAL（按比例均匀）
            shuffle_within_pool: 是否在每个池子内部打乱顺序，默认 True
            seed: 随机种子，用于可复现性。None 表示不固定种子。
        """
        self._rng = random.Random(seed)
        self.strategy = strategy
        
        # 过滤空池子，记录原始索引映射
        self._pools: List[List[tuple[int, T]]] = []  # [(original_index, data), ...]
        self._pool_index_mapping: List[int] = []  # 新索引 -> 原始池子索引
        
        for orig_idx, pool in enumerate(pools):
            if pool:
                # 保存 (原始索引, 数据) 的元组
                indexed_pool = [(i, item) for i, item in enumerate(pool)]
                if shuffle_within_pool:
                    self._rng.shuffle(indexed_pool)
                self._pools.append(indexed_pool)
                self._pool_index_mapping.append(orig_idx)
        
        # 记录原始大小（用于按比例计算）
        self._original_sizes: List[int] = [len(p) for p in self._pools]
        self._total_original = sum(self._original_sizes)
        
        # 按比例策略的状态
        self._pool_counts: List[int] = [0] * len(self._pools)
        self._total_count: int = 0
    
    @property
    def total_items(self) -> int:
        """所有池子的元素总数（原始）"""
        return self._total_original
    
    @property
    def num_pools(self) -> int:
        """非空池子数量"""
        return len(self._pools)
    
    @property
    def remaining_items(self) -> int:
        """剩余未迭代的元素数量"""
        return sum(len(p) for p in self._pools)
    
    def _get_non_empty_pool_indices(self) -> List[int]:
        """获取所有非空池子的索引"""
        return [i for i, p in enumerate(self._pools) if p]
    
    def _select_pool_random(self) -> Optional[int]:
        """随机选择一个非空池子"""
        non_empty = self._get_non_empty_pool_indices()
        if not non_empty:
            return None
        return self._rng.choice(non_empty)
    
    def _select_pool_proportional(self) -> Optional[int]:
        """按比例均匀选择池子
        
        原理：选择当前"欠债"最多的池子
        欠债 = 期望取数 - 实际取数
        """
        non_empty = self._get_non_empty_pool_indices()
        if not non_empty:
            return None
        
        if self._total_count == 0:
            return max(non_empty, key=lambda i: self._original_sizes[i])
        
        def compute_debt(pool_idx: int) -> float:
            ratio = self._original_sizes[pool_idx] / self._total_original
            expected = ratio * self._total_count
            actual = self._pool_counts[pool_idx]
            return expected - actual
        
        return max(non_empty, key=compute_debt)
    
    def _select_pool(self) -> Optional[int]:
        """根据策略选择池子"""
        if self.strategy == PoolSelectionStrategy.RANDOM:
            return self._select_pool_random()
        else:
            return self._select_pool_proportional()
    
    def __iter__(self) -> Iterator[PooledItem[T]]:
        return self
    
    def __next__(self) -> PooledItem[T]:
        """获取下一个元素（带索引）
        
        Returns:
            PooledItem[T]: 包含 global_index, pool_index, item_index, data
            
        Raises:
            StopIteration: 所有池子都已空
        """
        pool_idx = self._select_pool()
        if pool_idx is None:
            raise StopIteration
        
        # 从选中的池子取出 (原始索引, 数据)
        item_index, data = self._pools[pool_idx].pop(0)
        
        # 记录当前全局索引（在更新计数之前）
        global_index = self._total_count
        
        # 更新计数
        self._pool_counts[pool_idx] += 1
        self._total_count += 1
        
        # 映射回原始池子索引
        original_pool_index = self._pool_index_mapping[pool_idx]
        
        return PooledItem(
            global_index=global_index,
            pool_index=original_pool_index,
            item_index=item_index,
            data=data,
        )
    
    def __len__(self) -> int:
        """返回剩余元素数量"""
        return self.remaining_items
    
    def get_pool_stats(self) -> List[dict]:
        """获取各池子的统计信息"""
        stats = []
        for i in range(len(self._pools)):
            original = self._original_sizes[i]
            consumed = self._pool_counts[i]
            remaining = len(self._pools[i])
            stats.append({
                "pool_index": self._pool_index_mapping[i],
                "original_size": original,
                "remaining": remaining,
                "consumed": consumed,
                "consumption_ratio": consumed / original if original > 0 else 0.0,
            })
        return stats


# =============================================================================
# Demo: 直观展示两种策略的效果
# =============================================================================

def _demo_visualize_sequence(sequence: List[str], title: str) -> None:
    """可视化产出序列"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"产出序列（共 {len(sequence)} 个）:")
    
    # 每行显示 20 个
    for i in range(0, len(sequence), 20):
        chunk = sequence[i:i+20]
        print(f"  {''.join(chunk)}")
    
    # 统计连续相同的最大长度
    max_consecutive = 1
    current = 1
    for i in range(1, len(sequence)):
        if sequence[i] == sequence[i-1]:
            current += 1
            max_consecutive = max(max_consecutive, current)
        else:
            current = 1
    print(f"\n最大连续相同: {max_consecutive}")


def demo_random_vs_proportional():
    """Demo: 对比随机策略和按比例均匀策略"""
    print("\n" + "="*60)
    print("  MultiListPoolIterator Demo")
    print("  对比两种策略：RANDOM vs PROPORTIONAL")
    print("="*60)
    
    # 场景：3 个池子，比例 6:3:1
    pool_A = ["A"] * 6
    pool_B = ["B"] * 3
    pool_C = ["C"] * 1
    pools = [pool_A, pool_B, pool_C]
    
    print(f"\n输入池子:")
    print(f"  池子 0 (A): {len(pool_A)} 个")
    print(f"  池子 1 (B): {len(pool_B)} 个")
    print(f"  池子 2 (C): {len(pool_C)} 个")
    print(f"  比例: 6:3:1")
    
    # 策略 1: RANDOM
    iter_random = MultiListPoolIterator(
        pools=[p.copy() for p in pools],
        strategy=PoolSelectionStrategy.RANDOM,
        shuffle_within_pool=False,
        seed=42,
    )
    seq_random = [item.data for item in iter_random]
    _demo_visualize_sequence(seq_random, "策略: RANDOM（随机）")
    print("特点: 完全随机，可能出现连续多个相同池子")
    
    # 策略 2: PROPORTIONAL
    iter_prop = MultiListPoolIterator(
        pools=[p.copy() for p in pools],
        strategy=PoolSelectionStrategy.PROPORTIONAL,
        shuffle_within_pool=False,
        seed=42,
    )
    seq_prop = [item.data for item in iter_prop]
    _demo_visualize_sequence(seq_prop, "策略: PROPORTIONAL（按比例均匀）")
    print("特点: 按比例交错，A:B:C ≈ 6:3:1，均匀分布")


def demo_pooled_item_with_index():
    """Demo: 展示返回值带三层索引信息"""
    print("\n" + "="*60)
    print("  PooledItem 三层索引 Demo")
    print("="*60)
    
    pools = [
        ["apple", "banana"],
        ["cat", "dog", "elephant"],
    ]
    
    print(f"\n输入池子:")
    print(f"  池子 0: {pools[0]}")
    print(f"  池子 1: {pools[1]}")
    
    print(f"\n迭代输出（三层索引）:")
    print(f"  global_index | pool_index | item_index | data")
    print(f"  {'-'*50}")
    iter_obj = MultiListPoolIterator(
        pools=pools,
        strategy=PoolSelectionStrategy.PROPORTIONAL,
        shuffle_within_pool=False,
    )
    
    for item in iter_obj:
        print(f"  {item.global_index:12} | {item.pool_index:10} | {item.item_index:10} | '{item.data}'")


def demo_speaker_balance():
    """Demo: 模拟说话人均衡场景"""
    print("\n" + "="*60)
    print("  说话人均衡场景 Demo")
    print("="*60)
    
    # 模拟：speaker_1 有 20 个样本，speaker_2 有 10 个样本
    speaker_1_samples = [f"spk1_{i}" for i in range(20)]
    speaker_2_samples = [f"spk2_{i}" for i in range(10)]
    
    print(f"\n输入:")
    print(f"  Speaker 1: {len(speaker_1_samples)} 个样本")
    print(f"  Speaker 2: {len(speaker_2_samples)} 个样本")
    
    iter_obj = MultiListPoolIterator(
        pools=[speaker_1_samples, speaker_2_samples],
        strategy=PoolSelectionStrategy.PROPORTIONAL,
        shuffle_within_pool=True,
        seed=42,
    )
    
    print(f"\n前 15 个产出（展示交错效果）:")
    for item in iter_obj:
        if item.global_index >= 15:
            break
        speaker = "Speaker1" if item.pool_index == 0 else "Speaker2"
        print(f"  [global={item.global_index:2d}] {speaker}[{item.item_index}]: {item.data}")
    
    print(f"\n效果: Speaker1 和 Speaker2 以 2:1 的比例交错产出")


if __name__ == "__main__":
    demo_random_vs_proportional()
    demo_pooled_item_with_index()
    demo_speaker_balance()

