#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: group.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-04
创建时间: 12:00:00
描述: Audio Turn-based 数据集组定义

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from modelbest_audio_dataset.core.shared import (
    BaseMBDatasetGroup,
    MBDatasetCenter,
)


class _AudioTurnBasedGroup(BaseMBDatasetGroup):
    """
    Audio Turn-based 数据集组

    定义：
    - 组名：single_column.audio_turn_based
    - 包含的列：audio_turn_based_unified_train_unit（数据列）+ metadata（索引列）

    用途：
    - 管理 audio_turn_based 数据集的全局配置
    - 提供 metadata 更新接口
    """

    @property
    def group_name(self) -> str:
        """返回数据集组名称"""
        return "single_column.audio_turn_based"


# 创建单例并注册
AudioTurnBasedGroup = _AudioTurnBasedGroup()
MBDatasetCenter.register_dataset_group(AudioTurnBasedGroup)
