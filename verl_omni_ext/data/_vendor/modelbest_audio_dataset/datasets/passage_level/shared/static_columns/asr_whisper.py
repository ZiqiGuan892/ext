#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: asr.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-13
创建时间: 20:24:48
描述: 

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Optional, Literal, Type
from typing_extensions import Self  # 这里尽量使用python3.10
from pydantic import BaseModel, field_validator

from modelbest_audio_dataset.modelbest_sdk_toolkits import IdxTrace, Messages, Metadata, Content, DocType, Audio, Msg
from modelbest_audio_dataset.core.shared import ValidationData
from modelbest_audio_dataset.datasets.passage_level import PassageLevelGroup
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn, BaseStaticColumnData, FileConfig

from modelbest_audio_dataset.utils.dup_text import is_string_dirty
from modelbest_audio_dataset.utils.lang import detect_lang, LangType


class ASRWhisperSentence(BaseModel):
    start: float
    end: float
    text: str
    loss: float
    no_speech_prob: float
    transcriber: Optional[str] = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    @field_validator('start')
    def round_start(cls, v: float) -> float:
        v = round(v, 7)
        return v

    @field_validator('end')
    def round_end(cls, v: float) -> float:
        v = round(v, 7)
        return v

    @field_validator('no_speech_prob')
    def round_no_speech_prob(cls, v: float) -> float:
        v = round(v, 4)
        return v

    @field_validator('loss')
    def round_loss(cls, v: float) -> float:
        v = round(v, 4)
        return v

    def __str__(self) -> str:
        return repr(self)

    def __repr__(self) -> str:
        return f"[{self.start}s -> {self.end}s](loss={self.loss})(no_speech_prob: {self.no_speech_prob})(transcriber: {self.transcriber});{self.text} "

    @property
    def language(self) -> LangType:
        return detect_lang(self.text)

    def is_dirty(self, dirty_loss_threthold: float) -> bool:
        try:
            text = self.text
            duration = self.end - self.start
            if text is None or not text:
                return True
            if duration < 1:
                return True
            lang = detect_lang(text)
            ratio_text2duration = len(text) / duration
            if lang in [LangType.ZH, LangType.ZH_EN]:
                if ratio_text2duration > 10:
                    return True
                if ratio_text2duration < 1:
                    return True
            elif lang == LangType.EN:
                if ratio_text2duration < 1:
                    return True
                if ratio_text2duration > 20:
                    return True
            elif lang == LangType.OTHER:
                return True
            else:
                raise ValueError(f"Unknown language: {lang}")
            if is_string_dirty(text):
                return True
            return self.loss >= dirty_loss_threthold
        except Exception as e:
            print(f"Error occur when check dirty: {e}")
            return True


class ASRWhisperContent(BaseModel):
    sentences: List[ASRWhisperSentence]
    language: Optional[str] = None
    language_probability: Optional[float] = None
    speech_time: float

    @property
    def language_by_whisper(self) -> LangType:
        """由whisper的语言检测模型给出的整个passage的language，原本可能是多语种，暂只映射为zh en 和 other"""
        if self.language is None:
            return LangType.MISSING
        if self.language == "zh":
            return LangType.ZH
        elif self.language == "en":
            return LangType.EN
        else:
            return LangType.OTHER

    @property
    def language_by_analysis(self) -> LangType:
        """由每个句子转出的文本，经过 detect_lang 的 unicode分析得出，再merge到一起"""
        lang_types = [sentence.language for sentence in self.sentences]
        return LangType.merge_lang_types(lang_types)

    @property
    def num_sentences(self) -> int:
        return len(self.sentences)

    @field_validator('language_probability')
    def round_language_probability(cls, v: float) -> float:
        v = round(v, 4)
        return v

    @field_validator('speech_time')
    def round_speech_time(cls, v: float) -> float:
        v = round(v, 7)
        return v

    def __repr__(self) -> str:
        return (f"ASRWhisper(num_sentences={self.num_sentences}, language={self.language}, language_probability={self.language_probability:.2f}, speech_time={self.speech_time})"
                f"\n{self.sentences}")

    @property
    def is_sample_dirty(self) -> bool:
        return any([sentence.is_dirty(0.2) for sentence in self.sentences])

    @property
    def sentence_dirty_rate(self) -> float:
        return sum([sentence.is_dirty(0.2) for sentence in self.sentences]) / len(self.sentences)


class ASRWhisperColumnData(BaseStaticColumnData):
    """此类型用于读写解析所用，不要轻易修改"""
    version: str
    data: Optional[ASRWhisperContent] = None
    idx: int
    idx_trace: IdxTrace
    wav_file_path: str
    status: Literal["success", "fail"]
    exception: Optional[str] = None
    duration: float

    @property
    def validation_data(self) -> ValidationData:
        return ValidationData(
            idx_trace=self.idx_trace,
            status=self.status,
            wav_file_path=self.wav_file_path,
            duration=self.duration,
            message=self.exception
        )

    @property
    def sentences(self) -> List[ASRWhisperSentence]:
        if self.data is None:
            return []
        return self.data.sentences

    @property
    def language_by_whisper(self) -> LangType:
        if self.data is None:
            return LangType.MISSING
        return self.data.language_by_whisper

    @property
    def has_sample_level_error(self) -> bool:
        return any(
            [
                self.status == "fail",
                self.status is None,
                self.data is None,
                len(self.data.sentences) == 0 if self.data is not None else False,
                self.duration is None,
                self.idx is None,
                self.idx_trace is None,
                self.data.language is None if self.data is not None else False,
                self.data.language_probability is None if self.data is not None else False,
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


class ASRWhisperColumnBase(BaseStaticColumn[ASRWhisperColumnData]):
    @classmethod
    def data_kclass(cls) -> Type[ASRWhisperColumnData]:
        return ASRWhisperColumnData

    @classmethod
    def column_name(cls) -> str:
        raise NotImplementedError("column_name must be implemented")

    def default_save_func(self, file_config: FileConfig, idx_trace: IdxTrace, data: ASRWhisperColumnData) -> None:
        self._default_save_func_json(file_config, idx_trace, data)


@PassageLevelGroup.register_static_column
class ASRWhisperFromRawColumn(ASRWhisperColumnBase):
    @classmethod
    def column_name(cls) -> str:
        return "asr_whisper_from_raw"


@PassageLevelGroup.register_static_column
class ASRWhisperPuncFromRawColumn(ASRWhisperColumnBase):
    @classmethod
    def column_name(cls) -> str:
        return "asr_whisper_punc_from_raw"


def test_data_self_insistancy() -> None:
    """测试数据自一致性"""
    data = ASRWhisperColumnData(
        version="1.0",
        wav_file_path="test.wav",
        data=ASRWhisperContent(
            sentences=[
                ASRWhisperSentence(
                    text="测试文本1",
                    start=0.0,
                    end=1.0,
                    loss=0.1,
                    no_speech_prob=0.1,
                    transcriber="whisper"
                ),
                ASRWhisperSentence(
                    text="测试文本2",
                    start=1.0,
                    end=2.0,
                    loss=0.1,
                    no_speech_prob=0.1,
                    transcriber="whisper"
                )
            ],
            language="zh",
            language_probability=0.99,
            speech_time=2.0
        ),
        status="success",
        duration=2.0,
        idx=0,
        idx_trace=IdxTrace(
            sstable_file_path="test.sstable",
            idx_in_file=0,
            idx_in_folder=0
        )
    )
    messages = data.to_messages()
    data_from_messages = ASRWhisperColumnData.from_messages(messages)
    assert data == data_from_messages
    print("test_data_self_insistancy passed")


if __name__ == '__main__':
    test_data_self_insistancy()
