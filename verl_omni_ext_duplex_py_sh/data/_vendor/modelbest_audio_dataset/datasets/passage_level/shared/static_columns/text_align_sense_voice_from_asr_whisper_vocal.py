#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: sense_voice_text_align.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-16
描述: 文本对齐相关的数据模型定义和列定义

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Optional, Literal, Dict, Type
from typing_extensions import Self
from decimal import Decimal
from pydantic import BaseModel, Field


from modelbest_audio_dataset.datasets.passage_level import PassageLevelGroup
from modelbest_audio_dataset.datasets.passage_level.shared.static_columns.asr_whisper import ASRWhisperSentence
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumnData, BaseStaticColumn, FileConfig

from modelbest_audio_dataset.modelbest_sdk_toolkits import Messages, Content, DocType, Audio, Msg, IdxTrace
from modelbest_audio_dataset.modelbest_sdk_toolkits import Metadata as STMetadata
from modelbest_audio_dataset.version import __version__
from modelbest_audio_dataset.core.shared import ValidationData
from modelbest_audio_dataset.algorithms.text_align_sense_voice.sample_level_schema import SampleLevelTextAlignContent
from modelbest_audio_dataset.algorithms.text_align_sense_voice import *


class TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData(BaseStaticColumnData):
    """扩展ASR的输出，将content替换为带对齐信息的版本"""
    version: str
    idx_trace: IdxTrace
    wav_file_path: str
    duration: float | None
    content: Optional[SampleLevelTextAlignContent] = Field(
        None, description="如果成功，为带对齐信息的转录内容")
    status: Literal["success", "runtime_error",
                    "input_error"] = Field(..., description="处理状态")
    message: Optional[str] = Field(None, description="如果失败，保存错误信息")

    @classmethod
    def runtime_error(cls, message: str, idx_trace: IdxTrace, wav_file_path: str, duration: float | None) -> Self:
        return cls(
            version=__version__,
            idx_trace=idx_trace,
            wav_file_path=wav_file_path,
            duration=duration,
            content=None,
            status="runtime_error",
            message=message
        )

    @classmethod
    def input_error(cls, message: str, idx_trace: IdxTrace, wav_file_path: str, duration: float | None) -> Self:
        return cls(
            version=__version__,
            idx_trace=idx_trace,
            wav_file_path=wav_file_path,
            duration=duration,
            content=None,
            status="input_error",
            message=message
        )

    @property
    def validation_data(self) -> ValidationData:
        return ValidationData(
            idx_trace=self.idx_trace,
            wav_file_path=self.wav_file_path,
            status=self.status,
            message=self.message,
            duration=self.duration
        )

    @classmethod
    def from_messages(cls, messages: Messages) -> Self:
        assert messages.messages[0].role == 'whole'
        assert messages.messages[0].content[0].dtype.value == DocType.AUDIO.value
        assert messages.messages[0].content[0].value.wav == b''
        obj = cls.model_validate_json(messages.reserved_column)
        return obj

    def to_messages(self) -> Messages:
        metadata = STMetadata(wav_file_path="")
        content = Content(dtype=DocType.AUDIO, value=Audio(
            wav=b'', text=None, tokens=[]))
        msg = Msg(role='whole', content=[content])
        msg_list = [msg]
        return Messages(msg_list, metadata, reserved_column=self.model_dump_json())


@PassageLevelGroup.register_static_column
class TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumn(BaseStaticColumn[TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData]):
    """文本对齐结果列"""
    _name = "text_align_sense_voice_from_asr_whisper_from_raw_and_vocal"

    @classmethod
    def data_kclass(cls) -> Type[TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData]:
        return TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData

    @classmethod
    def column_name(cls) -> str:
        return cls._name

    def default_save_func(self, file_config: FileConfig, idx_trace: IdxTrace, data: TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData) -> None:
        self._default_save_func_json(file_config, idx_trace, data)
