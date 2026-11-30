#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: omni_duplex_column.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-06-20
描述: 用于处理所有 OmniDuplex 类型的统一动态列。
"""
from __future__ import annotations
from typing import List, Type
from typing_extensions import Self
from decimal import Decimal
import os

from modelbest_audio_dataset.core.shared import (
    BaseDynamicColumn,
    BaseDynamicColumnData,
    BaseStaticColumn,
    ColumnsDictData,
)
from modelbest_audio_dataset.datasets.omni_duplex.omni_duplex_group import OmniDuplexGroup
from modelbest_audio_dataset.datasets.omni_duplex.shared.ensemble import OmniDuplexAnnotationEnsemble
from modelbest_audio_dataset.datasets.passage_level.shared.dynamic_columns.audio_with_annotations import AudioTrack, CTCTrack, AudioInterval
from modelbest_audio_dataset.datasets.passage_level.shared.static_columns import (
    ASRWhisperColumnData,
    ASRParaformerFromVocalAlignASRWhisperColumnData,
    TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData,
)
from modelbest_audio_dataset.datasets.omni_duplex.shared.static_columns import (
    WavBytesRawColumnData,
    ASRWhisperPuncFromAssistantRawColumn,
    AssistantAudioRawColumn,
    UserAudioRawColumn,
    ASRParaformerFromAssistantRawColumn,
    ASRParaformerPuncFromAssistantRawColumn,
    TextAlignSenseVoiceFromAssistantRawColumn,
    CoreInfoColumn,
    CoreInfoColumnData,
)
from modelbest_audio_dataset.datasets.omni_duplex.shared.omni_duplex_type import OmniDuplexStreamRole


# 默认静音阈值（秒）
OMNI_DUPLEX_APPLY_PUNC_BY_SILENCE_GAP: bool = os.environ.get(
    "OMNI_DUPLEX_APPLY_PUNC_BY_SILENCE_GAP", "true") in ["true", "True", "TRUE", "1"]
OMNI_DUPLEX_LIMIT_EACH_INTERVAL_DURATION: Decimal = Decimal(os.environ.get(
    "OMNI_DUPLEX_LIMIT_EACH_INTERVAL_DURATION", "0.05"))
OMNI_DUPLEX_MIN_SILENCE_FOR_COMMA: float = float(os.environ.get(
    "OMNI_DUPLEX_MIN_SILENCE_FOR_COMMA", "0.5"))
OMNI_DUPLEX_MIN_SILENCE_FOR_FULL_STOP: float = float(os.environ.get(
    "OMNI_DUPLEX_MIN_SILENCE_FOR_FULL_STOP", "1.0"))


class OmniDuplexColumnData(BaseDynamicColumnData):
    """
    统一处理所有 OmniDuplex 类型的动态列数据结构。
    """
    core_info: CoreInfoColumnData
    assistant_audio_raw: WavBytesRawColumnData
    user_audio_raw: WavBytesRawColumnData
    asr_whisper_punc_from_assistant_raw: ASRWhisperColumnData
    asr_paraformer_from_assistant_raw: ASRParaformerFromVocalAlignASRWhisperColumnData
    asr_paraformer_punc_from_assistant_raw: ASRParaformerFromVocalAlignASRWhisperColumnData
    text_align_sense_voice_from_assistant_raw: TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData
    ensemble: OmniDuplexAnnotationEnsemble

    @classmethod
    def static_column_types(cls) -> List[Type[BaseStaticColumn]]:
        # 总是尝试获取所有可能的列，后续根据core_info动态处理
        return [
            CoreInfoColumn,
            AssistantAudioRawColumn,
            UserAudioRawColumn,
            ASRWhisperPuncFromAssistantRawColumn,
            ASRParaformerFromAssistantRawColumn,
            ASRParaformerPuncFromAssistantRawColumn,
            TextAlignSenseVoiceFromAssistantRawColumn,
        ]

    @classmethod
    def construct_from_dict_data(cls, dict_data: ColumnsDictData) -> Self:
        core_info = dict_data[CoreInfoColumn]
        assistant_audio_raw = dict_data[AssistantAudioRawColumn]
        user_audio_raw = dict_data[UserAudioRawColumn]
        asr_whisper_punc = dict_data[ASRWhisperPuncFromAssistantRawColumn]
        asr_paraformer_align = dict_data[ASRParaformerFromAssistantRawColumn]
        asr_paraformer_punc = dict_data[ASRParaformerPuncFromAssistantRawColumn]
        text_align = dict_data[TextAlignSenseVoiceFromAssistantRawColumn]

        # 基础音轨
        assistant_audio = assistant_audio_raw.to_audio_track()
        user_audio = user_audio_raw.to_audio_track()

        # ASR/Align 结果
        mix_ctc_whisper = CTCTrack.from_whisper(
            text_align=text_align, punc_asr=asr_whisper_punc)
        mix_ctc_paraformer = CTCTrack.from_paraformer(
            asr_paraformer=asr_paraformer_align,
            asr_paraformer_punc=asr_paraformer_punc,
        )

        # 限制每个 CTCInterval 的时长（就地更新）
        if OMNI_DUPLEX_LIMIT_EACH_INTERVAL_DURATION > 0:
            mix_ctc_whisper.limit_each_interval_duration(
                OMNI_DUPLEX_LIMIT_EACH_INTERVAL_DURATION)
            mix_ctc_paraformer.limit_each_interval_duration(
                OMNI_DUPLEX_LIMIT_EACH_INTERVAL_DURATION)
        else:
            raise ValueError(
                "OMNI_DUPLEX_LIMIT_EACH_INTERVAL_DURATION must be greater than 0")

        # 基于静音为 CTC 补标点（就地更新）
        if OMNI_DUPLEX_APPLY_PUNC_BY_SILENCE_GAP and mix_ctc_whisper and not mix_ctc_whisper.is_empty:
            mix_ctc_whisper.punctuate_by_silence_gap(
                OMNI_DUPLEX_MIN_SILENCE_FOR_COMMA,
                OMNI_DUPLEX_MIN_SILENCE_FOR_FULL_STOP,
            )
        if OMNI_DUPLEX_APPLY_PUNC_BY_SILENCE_GAP and mix_ctc_paraformer and not mix_ctc_paraformer.is_empty:
            mix_ctc_paraformer.punctuate_by_silence_gap(
                OMNI_DUPLEX_MIN_SILENCE_FOR_COMMA,
                OMNI_DUPLEX_MIN_SILENCE_FOR_FULL_STOP,
            )

        # 视频路径（可能为None）
        user_video_path = core_info.stream_paths.get(
            OmniDuplexStreamRole.USER_VIDEO)
        video_info_json = core_info.video_info_json

        ensemble = OmniDuplexAnnotationEnsemble(
            omni_duplex_type=core_info.omni_duplex_type,
            original_uid=core_info.original_uid,
            quanlity=core_info.bh_quanlity,
            assistant_audio=assistant_audio,
            user_audio=user_audio,
            user_video_path=user_video_path,
            video_info_json=video_info_json,
            mix_ctc_whisper=mix_ctc_whisper,
            mix_ctc_paraformer=mix_ctc_paraformer,
        )

        return cls(
            core_info=core_info,
            assistant_audio_raw=assistant_audio_raw,
            user_audio_raw=user_audio_raw,
            asr_whisper_punc_from_assistant_raw=asr_whisper_punc,
            asr_paraformer_from_assistant_raw=asr_paraformer_align,
            asr_paraformer_punc_from_assistant_raw=asr_paraformer_punc,
            text_align_sense_voice_from_assistant_raw=text_align,
            ensemble=ensemble,
        )

    def to_column_dict_data(self) -> ColumnsDictData:
        column_dict_data = ColumnsDictData()
        column_dict_data[CoreInfoColumn] = self.core_info
        column_dict_data[AssistantAudioRawColumn] = self.assistant_audio_raw
        column_dict_data[ASRWhisperPuncFromAssistantRawColumn] = self.asr_whisper_punc_from_assistant_raw
        column_dict_data[ASRParaformerFromAssistantRawColumn] = self.asr_paraformer_from_assistant_raw
        column_dict_data[ASRParaformerPuncFromAssistantRawColumn] = self.asr_paraformer_punc_from_assistant_raw
        column_dict_data[TextAlignSenseVoiceFromAssistantRawColumn] = self.text_align_sense_voice_from_assistant_raw
        column_dict_data[UserAudioRawColumn] = self.user_audio_raw
        return column_dict_data


@OmniDuplexGroup.register_dynamic_column
class OmniDuplexColumn(BaseDynamicColumn[OmniDuplexColumnData]):
    @classmethod
    def data_kclass(cls) -> Type[OmniDuplexColumnData]:
        return OmniDuplexColumnData

    @classmethod
    def column_name(cls) -> str:
        return 'omni_duplex'
