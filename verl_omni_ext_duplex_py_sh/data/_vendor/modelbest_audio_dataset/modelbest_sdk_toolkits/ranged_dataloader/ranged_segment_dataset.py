#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ranged_segment_dataset.py
描述: 替换 SDK SegmentDataset，修复无产出 doc 的 checkpoint 标记问题

## 问题背景

SDK 的 SegmentDataset 在 __iter__ 中遍历 prefetch_chunk_dataset 产出的 doc，
然后对每个 doc 调用 segment() 并 yield 产出的数据。问题在于：

    for detailed_doc in self.prefetch_chunk_dataset:
        for data in self.segment(detailed_doc):
            if data is not None:
                yield data  # ← 只有 yield 的 doc 才会被下游 update

当 segment 不 yield 任何东西时（例如：数据不满足条件、处理失败），
这个 doc 的 position 信息丢失，不会被标记为 used。

## 问题后果

- Resume 训练时，这些 doc 被认为"没读过"，会被重复读取
- 如果一个数据集大部分 doc 都不产出，会导致无限循环读取
- Checkpoint 的 used 信息不准确，无法正确恢复训练进度

## 解决方案

创建 RangedSegmentDataset 替换 SDK SegmentDataset：
1. 跟踪每个 doc 是否有产出（yielded 标志）
2. 无产出时直接调用 prefetch_chunk_dataset.update() 标记已处理
3. 反序列化失败的 doc 也会被标记

## 验证结果（2025-12-31）

真实数据测试：
    [SEGMENT] sample_idx=50432 | yield=0 ⚠️ SKIPPED  → 被标记 ✅
    [SEGMENT] sample_idx=50433 | yield=0 ⚠️ SKIPPED  → 被标记 ✅  
    [SEGMENT] sample_idx=50434 | yield=2             → 由下游标记

单元测试：tests/modelbest_audio_dataset/modelbest_sdk_toolkits/ranged_dataloader/test_empty_segment_update.py

Copyright (c) 2025
"""
from __future__ import annotations

import torch
from typing import Optional, Dict, List, TYPE_CHECKING
from modelbest_sdk.dataset.segment.segment_factory import SegmentFactory, NO_SEGMENT
from modelbest_sdk.dataset.thrift_wrapper.base_doc import DetailedDoc
from modelbest_sdk.dataset.thrift_wrapper.dataset_checkpoint import LastSample, Chunk

if TYPE_CHECKING:
    from .ranged_modelbest_dataloader import RangedModelbestDataloader
    from .ranged_prefetch_chunk_dataset import RangedPrefetchChunkDataset, RangedDatasetCheckpoint


class RangedSegmentDataset(torch.utils.data.IterableDataset):
    """
    替换 SDK SegmentDataset，支持无产出 doc 的 update。
    
    与 SDK SegmentDataset 的区别：
    1. 显式接收 dataloader 参数
    2. 当 segment 无产出时，自动调用 dataloader.update() 标记 doc 已处理
    3. 反序列化失败的 doc 也会被标记
    
    使用方式：
        与 SDK SegmentDataset 完全兼容，只需在创建时传入 dataloader 参数
    """
    
    def __init__(
        self, 
        prefetch_chunk_dataset: "RangedPrefetchChunkDataset", 
        segment_type=NO_SEGMENT, 
        max_len: int = 1024,
        dataloader: Optional["RangedModelbestDataloader"] = None,
        **kwargs
    ):
        """
        Args:
            prefetch_chunk_dataset: 预取数据集
            segment_type: 分段类型
            max_len: 最大长度
            dataloader: dataloader 引用，用于无产出时调用 update
            **kwargs: 透传给 segment
        """
        self.name = prefetch_chunk_dataset.dataset_info.name
        self.prefetch_chunk_dataset = prefetch_chunk_dataset
        self.dataloader = dataloader
        
        self.segment = SegmentFactory.create_segment(
            segment_type, max_len, drop_last=False,
            dataloader=dataloader,  # 透传给 segment（如 MBDataloaderSegment）
            **kwargs
        )
        self.load_last_sample: Optional[LastSample] = None
        self.last_sample: Optional[LastSample] = None

    def __iter__(self):
        for detailed_doc in self.prefetch_chunk_dataset:
            detailed_doc: DetailedDoc
            
            if not detailed_doc.deserialize():
                # 反序列化失败也要标记为已处理
                self._update_position_if_needed(detailed_doc)
                continue
            
            detailed_doc.tag_or_default([self.name])
            
            # 处理 last_sample（用于精确恢复）
            if (self.load_last_sample is not None 
                and detailed_doc.position.chunk == self.load_last_sample.chunk 
                and detailed_doc.position.index == self.load_last_sample.index):
                _, detailed_doc = detailed_doc.split(self.load_last_sample.offset)
                self.load_last_sample = None
            
            # 遍历 segment 产出
            yielded = False
            for data in self.segment(detailed_doc):
                if data is not None:
                    yielded = True
                    # 标记 chunk 有产出（用于检测空 chunk）
                    self.prefetch_chunk_dataset.mark_yield(detailed_doc.position.chunk)
                    yield data
            
            # 🔑 segment 无产出时，直接 update 标记已处理
            if not yielded:
                self._update_position_if_needed(detailed_doc)
    
    def _update_position_if_needed(self, doc: DetailedDoc) -> None:
        """标记 doc 已处理（直接调用 prefetch_chunk_dataset.update）"""
        # 直接调用 prefetch_chunk_dataset.update()，不需要通过 dataloader
        # 因为 doc.dataset_idx 在这个阶段还没有被设置（是在 RangedWeightedDataset 中设置的）
        self.prefetch_chunk_dataset.update({doc.position.chunk: [doc.position.index]})
    
    def checkpoint(self) -> "RangedDatasetCheckpoint":
        ckpt = self.prefetch_chunk_dataset.checkpoint()
        ckpt.last_sample = self.last_sample
        return ckpt
    
    def empty_checkpoint(self) -> "RangedDatasetCheckpoint":
        return self.prefetch_chunk_dataset.empty_checkpoint()
    
    def load_checkpoint(self, checkpoint: "RangedDatasetCheckpoint") -> None:
        self.prefetch_chunk_dataset.load_checkpoint(checkpoint)
        self.load_last_sample = checkpoint.last_sample
        self.last_sample = self.load_last_sample
            
    def update(self, consumed_sample_indexes: Dict[Chunk, List[int]], last_sample: Optional[LastSample] = None) -> None:
        self.prefetch_chunk_dataset.update(consumed_sample_indexes)
        self.last_sample = last_sample
    
    def __len__(self) -> int:
        return len(self.prefetch_chunk_dataset)
    
    @property
    def path(self) -> str:
        return self.prefetch_chunk_dataset.path

