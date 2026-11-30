#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: sensevoice_adapter.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-28
描述: SenseVoice 算子输出 → CTCTrack 转换

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from decimal import Decimal

from modelbest_audio_dataset.unified_data.audio.tracks.ctc_track import (
    CTCInterval,
    CTCTrack,
    AnnotationStatus,
)
from modelbest_audio_dataset.algorithms.text_align_sense_voice.sample_level_schema import (
    SampleLevelTextAlignContent,
)


def sensevoice_adapter(result: SampleLevelTextAlignContent) -> CTCTrack:
    """将 SenseVoice 算子输出转换为 CTCTrack

    Args:
        result: SenseVoice 的输出结果（SampleLevelTextAlignContent）

    Returns:
        CTCTrack 实例，包含所有 CTC 区间

    Example:
        >>> sensevoice_result = run_sensevoice(audio)
        >>> ctc_track = sensevoice_adapter(sensevoice_result)
        >>> print(ctc_track.text_with_punc)
        "Hello, world."
    """
    # 从 SampleLevelTextAlignContent 获取所有 timestamps
    timestamps = result.get_sample_level_timestamps()
    
    intervals = [
        CTCInterval(
            start=ts.start_time,
            end=ts.end_time,
            text=ts.token,
            punc_prefix="",
            punc_suffix="",
            prob=ts.prob,
            status=AnnotationStatus.success,  # 默认 success
            loss=0.0,  # TokenWithTimeStamp 没有 loss 字段
        )
        for ts in timestamps
    ]
    return CTCTrack(intervals=intervals)

