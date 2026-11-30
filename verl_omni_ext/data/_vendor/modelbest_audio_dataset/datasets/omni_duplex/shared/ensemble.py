#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ensemble.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-06-18
创建时间: 12:00:00
描述: 定义 OmniDuplex 数据类型的核心数据结构，包括最终的整合体(Ensemble)和训练单元(TrainUnit)。
这些结构是动态列处理的最终目标，也是迭代器产出的内容。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Optional
from decimal import Decimal

from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

from modelbest_audio_dataset.core.shared import BaseTrainUnit
from modelbest_audio_dataset.datasets.passage_level.shared.dynamic_columns.audio_with_annotations import (
    AudioTrack,
    CTCTrack,
)
from modelbest_audio_dataset.utils.audio import save_bytes_to_mp3
from modelbest_audio_dataset.datasets.omni_duplex.shared.omni_duplex_type import OmniDuplexType
from modelbest_audio_dataset.datasets.omni_duplex.shared.data_quality.bh_quality import BHQuality
from modelbest_audio_dataset.datasets.omni_duplex.shared.get_ref_audio import get_ref_audio, NoRefAudioException


class OmniDuplexAnnotationEnsemble(BaseModel):
    """整合后的全双工单人音频标注数据。

    这个结构体是动态列处理的最终产物，将多个独立的静态列数据融合成一个高层级的、
    面向应用的数据对象。其中的字段是可选的，以适应不同类型的源数据。
    """
    omni_duplex_type: OmniDuplexType = Field(..., description="数据的全双工类型")
    ref_audio: Optional[bytes] = Field(
        default=None, description="参考音频，用于TTS", exclude=True)
    original_uid: Optional[str] = Field(
        default=None, description="源id，用于溯源")
    quanlity: BHQuality = Field(
        default=BHQuality.UNKNOWN, description="质量评级")
    assistant_audio: AudioTrack = Field(..., description="助理的音频轨道，包含原始音频数据和时长")
    user_audio: AudioTrack = Field(..., description="用户的音频轨道，包含原始音频数据和时长")
    user_video_path: Optional[str] = Field(
        default=None, description="用户的视频文件路径")
    video_info_json: Optional[str] = Field(
        default=None, description="视频信息JSON")
    # ASR 结果
    mix_ctc_whisper: CTCTrack = Field(...,
                                      description="Whisper ASR的CTC级别时间戳和标点结果")
    mix_ctc_paraformer: CTCTrack = Field(...,
                                         description="Paraformer ASR的CTC级别时间戳和标点结果")

    @model_validator(mode='after')
    def add_ref_audio_if_needed(self) -> Self:
        """
        如果需要，根据 original_uid 添加 ref_audio
        如果 ref_audio 不存在，则返回的 ensemble 中 ref_audio 为 None
        """
        if self.original_uid:
            try:
                self.ref_audio = get_ref_audio(self.original_uid)
            except NoRefAudioException:
                self.ref_audio = None
        return self

    @model_validator(mode='after')
    def cap_ctc_tracks_at_assistant_duration(self) -> Self:
        """
        修正CTC轨道的时间戳，确保它们不超过助理音频的时长。
        这是因为ASR结果可能存在微小误差，导致最后一个词的时间戳略微超出音频范围。
        """
        if self.assistant_audio.is_empty:
            return self

        assistant_duration = self.assistant_audio.duration
        # 0.5秒的容忍度
        tolerance = Decimal("0.5")

        if self.mix_ctc_whisper and not self.mix_ctc_whisper.is_empty:
            self.mix_ctc_whisper.cap_at_duration(
                assistant_duration, tolerance)
        if self.mix_ctc_paraformer and not self.mix_ctc_paraformer.is_empty:
            self.mix_ctc_paraformer.cap_at_duration(
                assistant_duration, tolerance)
        return self

    @model_validator(mode='after')
    def check_video_path_consistency(self) -> Self:
        """
        校验user_video_path是否与omni_duplex_type一致
        """
        is_video_type = self.omni_duplex_type in [
            OmniDuplexType.VIDEO_AUDIO_CHAT,
            OmniDuplexType.VIDEO_WITH_AUDIO_NARRATION,
            OmniDuplexType.VIDEO_SELF_NARRATION
        ]
        if is_video_type:
            if self.user_video_path is None:
                raise ValueError(
                    f"user_video_path must be provided for video type: {self.omni_duplex_type}")
        else:  # AUDIO_AUDIO_CHAT
            if self.user_video_path is not None:
                raise ValueError(
                    f"user_video_path must be None for audio-only type: {self.omni_duplex_type}")
        return self


class OmniDuplexTrainUnit(BaseTrainUnit):
    """
    全双工（omni_duplex）训练单元。
    直接封装了处理后的 ensemble 数据。
    """
    omni_duplex_type: OmniDuplexType = Field(..., description="该训练单元的全双工类型")
    ensemble: OmniDuplexAnnotationEnsemble = Field(
        ..., description="整合后的全双工单人音频标注数据")

    def save(self, save_dir: str, save_name: str):
        """
        保存 OmniDuplexTrainUnit 到指定目录。
        会根据ensemble中实际存在的字段进行保存。
        """
        save_dir_path = Path(save_dir)

        os.makedirs(save_dir_path, exist_ok=True)
        json_save_path = save_dir_path / f"{save_name}.json"
        with open(json_save_path, "w") as f:
            f.write(self.ensemble.model_dump_json(
                indent=4))

        if self.ensemble.ref_audio:
            ref_audio_save_path = save_dir_path / f"{save_name}.ref.mp3"
            save_bytes_to_mp3(
                self.ensemble.ref_audio, str(ref_audio_save_path))

        if self.ensemble.assistant_audio.audio_bytes:
            assistant_audio_save_path = save_dir_path / \
                f"{save_name}.assistant.mp3"
            save_bytes_to_mp3(
                self.ensemble.assistant_audio.audio_bytes, str(assistant_audio_save_path))

        if self.ensemble.user_audio and self.ensemble.user_audio.audio_bytes:
            user_audio_save_path = save_dir_path / f"{save_name}.user.mp3"
            save_bytes_to_mp3(
                self.ensemble.user_audio.audio_bytes, str(user_audio_save_path))

    def __repr__(self) -> str:
        """
        返回 OmniDuplexTrainUnit 的字符串表示形式。
        """
        return f"OmniDuplexTrainUnit(unit_idx={self.unit_idx}, ensemble={self.ensemble})"
