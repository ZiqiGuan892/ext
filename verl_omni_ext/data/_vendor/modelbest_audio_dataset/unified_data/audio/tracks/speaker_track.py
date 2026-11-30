#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: speaker_track.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-28
描述: 说话人轨道（Speaker Diarization）

预留接口，暂未实现。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from modelbest_audio_dataset.unified_data.audio.tracks.base import BaseInterval, BaseTrack


class SpeakerInterval(BaseInterval):
    """说话人时间区间（Speaker Diarization）
    
    预留接口，暂未实现。
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("SpeakerInterval 暂未实现")


class SpeakerTrack(BaseTrack[SpeakerInterval]):
    """说话人轨道（Speaker Diarization）
    
    预留接口，暂未实现。
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("SpeakerTrack 暂未实现")

