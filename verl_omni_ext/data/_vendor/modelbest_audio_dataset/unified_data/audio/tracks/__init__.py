#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音频标注轨道数据结构

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from modelbest_audio_dataset.unified_data.audio.tracks.base import (
    BaseInterval,
    BaseTrack,
)
from modelbest_audio_dataset.unified_data.audio.tracks.ctc_track import (
    AnnotationStatus,
    CTCInterval,
    CTCTrack,
)
from modelbest_audio_dataset.unified_data.audio.tracks.vad_track import (
    VADInterval,
    VADTrack,
)
from modelbest_audio_dataset.unified_data.audio.tracks.speaker_track import (
    SpeakerInterval,
    SpeakerTrack,
)
from modelbest_audio_dataset.unified_data.audio.tracks.vad_ctc_track import (
    VADSegmentWithCTC,
    VADCTCTrack,
)

__all__ = [
    "BaseInterval",
    "BaseTrack",
    "AnnotationStatus",
    "CTCInterval",
    "CTCTrack",
    "VADInterval",
    "VADTrack",
    "SpeakerInterval",
    "SpeakerTrack",
    # 三层结构（v0.5.0）
    "VADSegmentWithCTC",
    "VADCTCTrack",
]

