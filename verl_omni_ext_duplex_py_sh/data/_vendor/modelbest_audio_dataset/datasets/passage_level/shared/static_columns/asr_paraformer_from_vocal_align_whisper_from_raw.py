#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: asr_paraformer.py
作者: liuxin, sunweiyue
邮箱: liuxin@modelbest.cn, sunweiyue@modelbest.cn
创建日期: 2025-03-13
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
from modelbest_audio_dataset.datasets.passage_level import PassageLevelGroup
from modelbest_audio_dataset.algorithms.punc_recover.utils import *


class CTCUnit(BaseModel):
    text: str
    start: Decimal = Field(description="字符开始时间, 单位: 秒")
    end: Decimal = Field(description="字符结束时间, 单位: 秒")


class ASRParaformerSentence(BaseModel):
    start: float
    end: float
    text: str | None
    loss: float = -1
    timestamp: Optional[List[List[int]]] = None  # 【start_ms, end_ms】
    transcriber: str | None = None
    status: Literal["success", "fail"]
    message: Optional[str] = None

    def get_ctc_units(self) -> List[CTCUnit]:
        """获取CTC单元列表, 时间原点为sentence.start
        warining！ 这是基于原始未加标点的paraformer output 的 text，它具有空格作为分词符。
        """
        if self.text is None:
            return []
        if not self.text:
            return []
        if self.timestamp is None:
            return []
        tokens = self.text.strip().split(" ")
        if len(tokens) != len(self.timestamp):
            raise ValueError(
                f"tokens length {len(tokens)} != timestamp length {len(self.timestamp)}, text: {self.text}")

        units = [CTCUnit(text=token, start=Decimal(start_ms) / 1000, end=Decimal(end_ms) / 1000)
                 for token, (start_ms, end_ms) in zip(tokens, self.timestamp)]

        # 进行后处理
        for unit1, unit2 in zip(units[:-1], units[1:]):
            unit1.end = min(unit2.start, unit1.end + 2)  # 通常最多一个字2s
        if units:
            units[-1].end = min(units[-1].end + 2, Decimal(str(self.duration)))

        # 添加start为基准时间
        for unit in units:
            unit.start += Decimal(str(self.start))
            unit.end += Decimal(str(self.start))
        return units

    def build_punctuated_text(
        self,
        comma_gap_seconds: float = 0.3,
        period_gap_seconds: float = 0.8,
    ) -> str:
        """
        基于 CTC 单元生成带标点的文本：
        - 中文字符之间不保留空格
        - 相邻字符间隔 >= comma_gap_seconds 加句号（。），否则加逗号（，）
        - 对英文/数字，尽量保留词内空格（相邻均为 ASCII 字母/数字时在两者之间保留一个空格）

        参数:
            comma_gap_seconds: 加句号与逗号的阈值（秒）。gap >= 阈值 → 句号，否则逗号。

        返回:
            处理后的文本字符串
        """
        units = self.get_ctc_units()
        if not units:
            # 回退：无 CTC 信息时，移除原始中文间空格
            raw = (self.text or "").strip()
            return raw.replace(" ", "")

        def is_ascii_word(token: str) -> bool:
            return token.isascii() and token.replace(" ", "").isalnum()

        parts: List[str] = []
        for idx, unit in enumerate(units):
            token = unit.text.replace(" ", "")

            if idx > 0:
                prev_token = units[idx - 1].text.replace(" ", "")
                if is_ascii_word(prev_token) and is_ascii_word(token):
                    parts.append(" ")

            parts.append(token)

            # 仅基于 start-to-start 的间隔插入标点（最后一个字符后续在末尾兜底句号）
            if idx < len(units) - 1:
                start_gap = float(units[idx + 1].start - unit.start)
                if start_gap >= period_gap_seconds:
                    parts.append("。")
                elif start_gap >= comma_gap_seconds:
                    parts.append("，")

        # 句末兜底句号
        if parts and parts[-1] not in ("。", "！", "？"):
            parts.append("。")

        return "".join(parts)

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

    @field_validator('loss')
    def round_loss(cls, v: float) -> float:
        v = round(v, 4)
        return v

    def __str__(self) -> str:
        return repr(self)

    def __repr__(self) -> str:
        return f"[{self.start}s -> {self.end}s](loss={self.loss})(transcriber: {self.transcriber});{self.text} "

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


class ASRParaformerContent(BaseModel):
    sentences: List[ASRParaformerSentence]

    @property
    def num_sentences(self) -> int:
        return len(self.sentences)

    def __repr__(self) -> str:
        return (f"ASRParaformer(num_sentences={self.num_sentences}, \n{self.sentences}")

    @property
    def is_sample_dirty(self) -> bool:
        return any([sentence.is_dirty(0.2) for sentence in self.sentences])

    @property
    def sentence_dirty_rate(self) -> float:
        return sum([sentence.is_dirty(0.2) for sentence in self.sentences]) / len(self.sentences)

    def get_ctc_units(self) -> List[CTCUnit]:
        """获取CTC单元列表, 时间原点为完整音频的0s"""
        ctc_units = []
        for sentence in self.sentences:
            sentence_ctc_units = sentence.get_ctc_units()
            ctc_units.extend(sentence_ctc_units)
        return ctc_units


class ASRParaformerFromVocalAlignASRWhisperColumnData(BaseStaticColumnData):
    """此类型用于读写解析所用，不要轻易修改"""
    version: str = __version__
    data: Optional[ASRParaformerContent] = None
    idx_trace: IdxTrace
    wav_file_path: str
    status: Literal["success", "fail", "partial_success"]
    message: Optional[str] = None
    duration: Optional[float] = None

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
    def sentences(self) -> List[ASRParaformerSentence]:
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


class _BaseASRParaformerFromVocalAlignASRWhisperFromRawColumn(BaseStaticColumn[ASRParaformerFromVocalAlignASRWhisperColumnData]):
    @classmethod
    def data_kclass(cls) -> Type[ASRParaformerFromVocalAlignASRWhisperColumnData]:
        return ASRParaformerFromVocalAlignASRWhisperColumnData

    def default_save_func(self, file_config: FileConfig, idx_trace: IdxTrace, data: ASRParaformerFromVocalAlignASRWhisperColumnData) -> None:
        self._default_save_func_json(file_config, idx_trace, data)


@PassageLevelGroup.register_static_column
class ASRParaformerFromVocalAlignASRWhisperFromRawColumn(_BaseASRParaformerFromVocalAlignASRWhisperFromRawColumn):
    @classmethod
    def column_name(cls) -> str:
        return "asr_paraformer_from_vocal_align_whisper_from_raw"


@PassageLevelGroup.register_static_column
class ASRParaformerPuncFromVocalAlignASRWhisperFromRawColumn(_BaseASRParaformerFromVocalAlignASRWhisperFromRawColumn):
    @classmethod
    def column_name(cls) -> str:
        return "asr_paraformer_punc_from_vocal_align_whisper_from_raw"


@PassageLevelGroup.register_static_column
class ASRParaformerFromRawAlignASRWhisperFromRawColumn(_BaseASRParaformerFromVocalAlignASRWhisperFromRawColumn):
    @classmethod
    def column_name(cls) -> str:
        return "asr_paraformer_from_raw_align_whisper_from_raw"


@PassageLevelGroup.register_static_column
class ASRParaformerPuncFromRawAlignASRWhisperFromRawColumn(_BaseASRParaformerFromVocalAlignASRWhisperFromRawColumn):
    @classmethod
    def column_name(cls) -> str:
        return "asr_paraformer_punc_from_raw_align_whisper_from_raw"


def test_data_self_insistancy() -> None:
    """测试数据自一致性"""
    data = ASRParaformerFromVocalAlignASRWhisperColumnData(
        version="1.0",
        wav_file_path="test.wav",
        data=ASRParaformerContent(
            sentences=[
                ASRParaformerSentence(
                    text="测试文本1",
                    start=0.0,
                    end=1.0,
                    loss=0.1,
                    status="success",
                    transcriber="Paraformer"
                ),
                ASRParaformerSentence(
                    text="测试文本2",
                    start=1.0,
                    end=2.0,
                    status="success",
                    transcriber="Paraformer"
                )
            ],
        ),
        status="success",
        duration=2.0,
        idx_trace=IdxTrace(
            sstable_file_path="test.sstable",
            idx_in_file=0,
            idx_in_folder=0
        )
    )
    messages = data.to_messages()
    data_from_messages = ASRParaformerFromVocalAlignASRWhisperColumnData.from_messages(
        messages)
    assert data == data_from_messages
    print("test_data_self_insistancy passed")


if __name__ == '__main__':
    test_data_self_insistancy()
