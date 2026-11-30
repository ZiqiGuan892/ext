#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: asr_stepaudio2.py
作者: AI Assistant
邮箱: ai@modelbest.cn
创建日期: 2025-10-10
描述: StepAudio2 ASR列定义
"""
from __future__ import annotations
from decimal import Decimal
from typing import List, Optional, Literal, Type
from typing_extensions import Self
from pydantic import BaseModel, field_validator, Field

from modelbest_audio_dataset.core.shared import ValidationData
from modelbest_audio_dataset.modelbest_sdk_toolkits import IdxTrace, Messages, Metadata, Content, DocType, Audio, Msg
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn, BaseStaticColumnData, FileConfig
from modelbest_audio_dataset.utils.dup_text import is_string_dirty
from modelbest_audio_dataset.utils.lang import detect_lang, LangType
from modelbest_audio_dataset.version import __version__
from modelbest_audio_dataset.datasets.dialect import DialectGroup
from modelbest_audio_dataset.datasets.passage_level.shared.static_columns.asr_paraformer_from_vocal_align_whisper_from_raw import ASRParaformerSentence


class ASRStepAudio2Sentence(ASRParaformerSentence):
    """StepAudio2 ASR句子，继承自ASRParaformerSentence，增加方言区域和说话人属性"""
    region: Optional[str] = None
    speaker: Optional[int] = None

    def __repr__(self) -> str:
        return f"[{self.start}s -> {self.end}s](loss={self.loss})(transcriber: {self.transcriber})(region: {self.region})(speaker: {self.speaker});{self.text} "


class ASRStepAudio2Content(BaseModel):
    sentences: List[ASRStepAudio2Sentence]
    language: Optional[str] = None
    speech_time: Optional[float] = None
    dialect_region: Optional[str] = None  # 方言区域

    @property
    def num_sentences(self) -> int:
        return len(self.sentences)

    def __repr__(self) -> str:
        return (f"ASRStepAudio2(num_sentences={self.num_sentences}, language={self.language}, speech_time={self.speech_time}, dialect_region={self.dialect_region}, \n{self.sentences}")

    @property
    def is_sample_dirty(self) -> bool:
        return any([sentence.is_dirty(0.2) for sentence in self.sentences])

    @property
    def sentence_dirty_rate(self) -> float:
        return sum([sentence.is_dirty(0.2) for sentence in self.sentences]) / len(self.sentences)


class ASRStepAudio2ColumnData(BaseStaticColumnData):
    """此类型用于读写解析所用，不要轻易修改"""
    version: str = __version__
    data: Optional[ASRStepAudio2Content] = None
    idx_trace: IdxTrace
    wav_file_path: str
    status: Literal["success", "fail", "partial_success"]
    message: Optional[str] = None
    duration: Optional[float] = None
    exception: Optional[str] = None

    @property
    def validation_data(self) -> ValidationData:
        return ValidationData(
            idx_trace=self.idx_trace,
            duration=self.duration,
            wav_file_path=self.wav_file_path,
            status=self.status,
            message=self.message,
        )

    @property
    def sentences(self) -> List[ASRStepAudio2Sentence]:
        if self.data is None:
            return []
        return self.data.sentences

    @property
    def has_sample_level_error(self) -> bool:
        return any(
            [
                self.status == "fail",
                self.status is None,
                self.data is None,
                len(self.data.sentences) == 0 if self.data is not None else False,
                self.duration is None,
                self.idx_trace is None,
            ]
        )

    @property
    def num_sentences(self) -> int:
        return len(self.sentences)

    def to_messages(self) -> Messages:
        """生成Messages对象, 用于生成sstable文件

        Returns:
            Messages: 生成的Messages对象。
        """
        metadata = Metadata(wav_file_path=self.wav_file_path)
        content = Content(dtype=DocType.AUDIO, value=Audio(
            wav=b'', text=None, tokens=[]))
        msg = Msg(role='whole', content=[content])
        msg_list = [msg]
        return Messages(msg_list, metadata, reserved_column=self.model_dump_json())

    @classmethod
    def from_messages(cls, messages: Messages) -> Self:
        """
        从Messages对象生成ASRTranscription对象。
        建议从sstable 读取后使用此方法获得ASRTranscription对象。

        Args:
            messages (Messages): Messages对象。

        Returns:
            ASRTranscription: 生成的ASRTranscription对象。
        """
        assert messages.messages[0].role == 'whole'
        assert messages.messages[0].content[0].dtype.value == DocType.AUDIO.value
        assert messages.messages[0].content[0].value.wav == b''
        obj = cls.model_validate_json(messages.reserved_column)
        assert messages.metadata.wav_file_path == obj.wav_file_path
        return obj


class _BaseASRStepAudio2Column(BaseStaticColumn[ASRStepAudio2ColumnData]):
    @classmethod
    def data_kclass(cls) -> Type[ASRStepAudio2ColumnData]:
        return ASRStepAudio2ColumnData

    def default_save_func(self, file_config: FileConfig, idx_trace: IdxTrace, data: ASRStepAudio2ColumnData) -> None:
        self._default_save_func_json(file_config, idx_trace, data)


@DialectGroup.register_static_column
class ASRStepAudio2FromRawAlignSDDiarizenAlignVADColumn(_BaseASRStepAudio2Column):
    @classmethod
    def column_name(cls) -> str:
        return "asr_stepaudio2_from_raw_align_sd_darizen_align_vad"

