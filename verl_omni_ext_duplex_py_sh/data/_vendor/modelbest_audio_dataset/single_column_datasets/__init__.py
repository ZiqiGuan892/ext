#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single Column Datasets

特点：
- 单列自包含（无跨列依赖）
- 简洁的架构（无需动态列）
- 直接从静态列迭代出训练单元

架构对比：
- datasets/: 列式存储，多列对齐，复杂依赖
- single_column_datasets/: 自包含存储，单列完整，简洁架构

包含的数据集：
- archived_omni_duplex: 全双工对话数据集（已弃用，使用 TurnBasedAudioChatData）
- audio_duplex: 全双工对话数据集（新版，使用 UnifiedAudioChatDuplexTrainUnit）
- audio_turn_based: 轮次结构对话数据集（使用 UnifiedAudioChatTurnBasedTrainUnit）
- audio_turn_based_sft: 音频对话 SFT 数据集（存储 StandardData，运行时应用模板）
- audio_turn_based_augmented: 音频对话增强数据集（直接存储 StandardChat）
"""
from __future__ import annotations

from .audio_duplex import AudioDuplexGroup
from .audio_turn_based import AudioTurnBasedGroup
from .audio_turn_based_sft import AudioTurnBasedSFTGroup
from .audio_turn_based_augmented import AudioTurnBasedAugmentedGroup
from .cached_mmconv import CachedMMConvGroup
from .cached_turn_aware_duplex import CachedTurnAwareDuplexGroup

__all__ = [
    "AudioDuplexGroup",
    "AudioTurnBasedGroup",
    "AudioTurnBasedSFTGroup",
    "AudioTurnBasedAugmentedGroup",
]
