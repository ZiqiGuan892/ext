#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: vad_track.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-28
描述: VAD 轨道（Voice Activity Detection）

预留接口，暂未实现。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from modelbest_audio_dataset.unified_data.audio.tracks.base import BaseInterval, BaseTrack


class VADInterval(BaseInterval):
    """VAD 时间区间（语音活动检测）
    
    预留接口，暂未实现。
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("VADInterval 暂未实现")


class VADTrack(BaseTrack[VADInterval]):
    """VAD 轨道（语音活动检测）
    
    预留接口，暂未实现。
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("VADTrack 暂未实现")

