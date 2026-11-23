#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: schema.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-19
描述: ASR相关的数据模型定义

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Optional, Literal
from typing_extensions import Self
from pydantic import BaseModel, field_validator, Field, model_validator
from decimal import Decimal
from modelbest_audio_dataset.utils.dup_text import is_string_dirty


class CoreASRSentence(BaseModel):
    start: Decimal = Field(..., description="句子开始时间(s)")
    end: Decimal = Field(..., description="句子结束时间(s)")
    text: str = Field(..., description="句子文本")
    loss: float = Field(..., description="模型给出的loss")
    no_speech_prob: float = Field(..., description="模型给出的无语音概率")
    transcriber: Optional[str] = Field(None, description="转录器名称，用于标记文本来源")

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

    def __repr__(self) -> str:
        return f"[{self.start}s -> {self.end}s](loss={self.loss}) {self.text}"

    def is_dirty(self, dirty_loss_threthold: float) -> bool:
        try:
            text = self.text
            duration = self.end - self.start
            if len(text) < 1:
                return True
            if duration < 1:
                return True
            ratio_text2duration = len(text) / duration
            if ratio_text2duration > 10:
                return True
            if ratio_text2duration < 1:
                return True
            if is_string_dirty(text):
                return True
            return self.loss >= dirty_loss_threthold
        except Exception as e:
            print(f"Error occur when check dirty: {e}")
            return True


class CoreASRContent(BaseModel):
    sentences: List[CoreASRSentence] = Field(..., description="每个句子，按顺序排列")
    language: Optional[str] = Field(None, description="最大概率的语言")
    language_probability: Optional[float] = Field(
        None, description="如果有语言，该语言的概率")
    speech_time: float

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
        return (f"ASRResult(num_sentences={self.num_sentences}, language={self.language}, language_probability={self.language_probability:.2f}, speech_time={self.speech_time})"
                f"\n{self.sentences}")
