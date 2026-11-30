#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: __init__.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-04
创建时间: 12:00:00
描述: Audio Turn-based Dataset

特点：
- 单列自包含（无跨列依赖）
- Metadata 驱动（快速检索）
- 轮次结构（user 和 assistant 交替）

用法：
    from modelbest_audio_dataset.single_column_datasets.audio_turn_based import (
        AudioTurnBasedGroup,
        AudioTurnBasedIterator,
    )
    
    iterator = AudioTurnBasedIterator.from_datasets(
        group_name=AudioTurnBasedGroup.group_name(),
        dataset_names=["BH-HT-202508", "BH-HT-202506"],
    )

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from .shared import (
    AudioTurnBasedGroup,
    AudioTurnBasedColumn,
    AudioTurnBasedColumnData,
    AudioTurnBasedTrainUnit,
    AudioTurnBasedIterator,
    AudioTurnBasedToMMConvIterator,
    AudioTurnBasedToMMConvConfig,
)

__all__ = [
    "AudioTurnBasedGroup",
    "AudioTurnBasedColumn",
    "AudioTurnBasedColumnData",
    "AudioTurnBasedTrainUnit",
    "AudioTurnBasedIterator",
    "AudioTurnBasedToMMConvIterator",
    "AudioTurnBasedToMMConvConfig",
]

