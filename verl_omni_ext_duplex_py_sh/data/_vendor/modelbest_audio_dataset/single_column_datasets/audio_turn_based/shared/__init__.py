#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: __init__.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-04
创建时间: 12:00:00
描述: Shared 包导出

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from .group import AudioTurnBasedGroup
from .column import AudioTurnBasedColumn, AudioTurnBasedColumnData
from .train_unit import AudioTurnBasedTrainUnit
from .iterator import (
    AudioTurnBasedIterator,
    AudioTurnBasedToMMConvIterator,
    AudioTurnBasedToMMConvConfig,
)
from .omni_iterator import (
    OmniTurnBasedToMMConvIterator,
    OmniTurnBasedToMMConvConfig,
    DATASET_TO_VIDEO_FOLDER,
    get_video_path,
)
from .system_prompt_strategy import (
    AudioTurnBasedSystemPrompts,
    AudioTurnBasedSystemPromptStrategy,
    AudioTurnBasedSystemPromptStrategyRegistry,
)
from .lufs_normalizer import (
    normalize_lufs_bytes,
    normalize_train_unit_lufs,
    measure_lufs,  # v1.6.0 新增
)

__all__ = [
    "AudioTurnBasedGroup",
    "AudioTurnBasedColumn",
    "AudioTurnBasedColumnData",
    "AudioTurnBasedTrainUnit",
    "AudioTurnBasedIterator",
    "AudioTurnBasedToMMConvIterator",
    "AudioTurnBasedToMMConvConfig",
    # Omni Iterator（带视频支持）
    "OmniTurnBasedToMMConvIterator",
    "OmniTurnBasedToMMConvConfig",
    "DATASET_TO_VIDEO_FOLDER",
    "get_video_path",
    # System Prompt 策略
    "AudioTurnBasedSystemPrompts",
    "AudioTurnBasedSystemPromptStrategy",
    "AudioTurnBasedSystemPromptStrategyRegistry",
    # LUFS 归一化
    "normalize_lufs_bytes",
    "normalize_train_unit_lufs",
    "measure_lufs",  # v1.6.0 新增
]
