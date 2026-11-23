#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: train_unit.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-04
创建时间: 12:00:00
描述: Audio Turn-based 训练单元

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from pydantic import Field
from modelbest_audio_dataset.core.shared import BaseTrainUnit
from modelbest_audio_dataset.unified_data.audio.train_unit import (
    UnifiedAudioChatTurnBasedTrainUnit,
)


class AudioTurnBasedTrainUnit(BaseTrainUnit):
    """
    Audio Turn-based 训练单元（迭代器输出）

    包装 UnifiedAudioChatTurnBasedTrainUnit。

    数据结构：
    - unit_idx: 训练单元索引（继承自 BaseTrainUnit）
    - train_unit_data: 完整的训练数据（UnifiedAudioChatTurnBasedTrainUnit）
      - 包含 sample_uid, system_prompt, ref_audio_bytes, messages 等所有数据

    用途：
    - 迭代器输出的训练单元
    - 所有实际数据都在 train_unit_data 中，避免冗余
    """

    train_unit_data: UnifiedAudioChatTurnBasedTrainUnit = Field(
        ..., description="统一的 turn-based 对话训练数据"
    )
