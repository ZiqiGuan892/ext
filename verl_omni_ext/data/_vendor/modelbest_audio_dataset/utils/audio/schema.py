#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: schema.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-08-14
创建时间: 00:00:00
描述: 
    包含与音频相关的核心数据结构和类型定义。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations
from typing import Optional, Dict
from pydantic import BaseModel, Field, ConfigDict
from enum import Enum
import numpy as np
import torch
from pydantic import field_validator


class AudioTensor(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    data: torch.Tensor
    sr: int

    @field_validator('data')
    def check_tensor_shape(cls, v):
        if not isinstance(v, torch.Tensor):
            raise TypeError("Data must be a torch.Tensor.")
        if v.ndim != 2:
            raise ValueError(
                f"Tensor must be 2-dimensional (channels, length), but got {v.ndim} dimensions.")
        if v.shape[0] not in [1, 2]:
            raise ValueError(
                f"Channel count must be 1 or 2, but got {v.shape[0]}.")
        return v

    @property
    def n_channels(self) -> int:
        return self.data.shape[0]

    @property
    def length(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        return self.length / self.sr


class AudioNpArray(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    data: np.ndarray
    sr: int

    @field_validator('data')
    def check_array_shape(cls, v):
        if not isinstance(v, np.ndarray):
            raise TypeError("Data must be a numpy.ndarray.")
        if v.ndim != 2:
            raise ValueError(
                f"Array must be 2-dimensional (channels, length), but got {v.ndim} dimensions.")
        if v.shape[0] not in [1, 2]:
            raise ValueError(
                f"Channel count must be 1 or 2, but got {v.shape[0]}.")
        return v

    @property
    def n_channels(self) -> int:
        return self.data.shape[0]

    @property
    def length(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        return self.length / self.sr


class AudioMetaData(BaseModel):
    """
    结构化的音频元数据。

    设计为可逐步填充（lazily populated）。
    """
    duration: float = Field(..., description="音频时长（秒）")
    sample_rate: Optional[int] = Field(None, description="采样率 (Hz)")
    channels: Optional[int] = Field(None, description="通道数")
    path: Optional[str] = Field(None, description="原始文件路径（如果适用）")


class AudioFormat(str, Enum):
    WAV = "wav"
    MP3 = "mp3"
    FLAC = "flac"
    OGG = "ogg"
    PCM = "pcm"
    AAC = "aac"
    WMA = "wma"
    APE = "ape"
    UNKNOWN = "unknown"


class AudioInfo(BaseModel):
    """一个标准化的音频信息格式，用于对不同函数的返回结果进行统一比较。"""
    model_config = ConfigDict(frozen=True)
    sample_rate: Optional[int] = Field(None, description="采样率 (Hz)")
    channels: Optional[int] = Field(None, description="通道数")
    duration_s: Optional[float] = Field(None, description="音频时长（秒）")
    format: Optional[AudioFormat] = Field(None, description="音频格式")

    def compare(self, other: "AudioInfo") -> Dict[str, str]:
        """比较两个实例，返回不匹配的字段和具体差异。"""
        mismatches = {}
        for field in self.model_fields:
            self_val = getattr(self, field)
            other_val = getattr(other, field)

            # 如果是torchaudio返回的UNKNOWN，也算通过
            if field == "format" and self_val == AudioFormat.UNKNOWN and other_val == AudioFormat.MP3:
                continue

            if self_val is None:
                continue

            # 对时长进行容差比较
            if field == "duration_s" and isinstance(self_val, float) and isinstance(other_val, float):
                # 5% relative tolerance or 0.1s absolute
                if not np.isclose(self_val, other_val, rtol=0.05, atol=0.1):
                    mismatches[field] = f"Got: {self_val}, GT: {other_val}"
            elif isinstance(self_val, float) and isinstance(other_val, float):
                if not np.isclose(self_val, other_val, rtol=1e-2):
                    mismatches[field] = f"Got: {self_val}, GT: {other_val}"
            elif self_val != other_val:
                mismatches[field] = f"Got: {self_val}, GT: {other_val}"
        return mismatches


class MP3FrameCountInfo(BaseModel):
    """
    MP3 帧数统计的“原始元信息”载体，尽量避免冗余存储，让推导量通过属性计算：

    基础概念（快速了解）：
    - 帧（frame）: 编码后的基本单位；每帧代表固定的采样点数（Layer III: MPEG-1 为 1152，MPEG-2/2.5 为 576），
      但每帧的“字节数”会随比特率变化（CBR/VBR）。
    - 标签（ID3v2/ID3v1）: 元数据，不是音频帧，统计时会被排除。
    - gapless（LAME）: enc_delay 与 enc_padding 用于扣除首尾的无效采样，使拼接无缝。

    字段（仅保留“真实原始”信息）：
    - total_frames: 帧数（不含 ID3 标签），可能来自精确遍历或头部 total_frames；
    - sample_rate / channels: 从首个有效帧解析到的参数；
    - exact: 该帧数是否为“绝对精确”（逐帧或头部直读）；否则为估算；
    - encoder_delay / encoder_padding: LAME gapless 信息（采样点）；
    - bitrate_bps: 比特率（如 CBR 的名义比特率；VBR 情况通常为 None）；
    - format: 固定为 AudioFormat.MP3。

    常用推导（通过属性提供，不冗余存储）：
    - samples_per_frame: 由 sample_rate 推断（MPEG-1:1152；MPEG-2/2.5:576）；
    - samples_total: total_frames × samples_per_frame；
    - samples_gapless: 若有 LAME 信息，则为 max(0, samples_total - delay - padding)；
    - nominal_duration_s: samples_total / sample_rate；
    - gapless_duration_s: samples_gapless / sample_rate。
    """
    model_config = ConfigDict(frozen=True)
    total_frames: int = Field(..., description="音频帧数（不含 ID3）")
    sample_rate: Optional[int] = Field(None, description="采样率 (Hz)")
    channels: Optional[int] = Field(None, description="通道数")
    exact: bool = Field(..., description="帧数是否为绝对精确")
    encoder_delay: Optional[int] = Field(
        None, description="LAME 编码延迟（samples）")
    encoder_padding: Optional[int] = Field(
        None, description="LAME 尾部填充（samples）")
    bitrate_bps: Optional[int] = Field(
        None, description="比特率（bps），CBR 可用；VBR 通常为 None")
    format: AudioFormat = Field(AudioFormat.MP3, description="音频格式")

    @property
    def has_gapless(self) -> bool:
        """是否解析到完整的 LAME gapless 信息。"""
        return self.encoder_delay is not None and self.encoder_padding is not None

    @property
    def samples_per_frame(self) -> int:
        """按采样率推断每帧采样数（Layer III 规则）。"""
        if self.sample_rate in (44100, 48000, 32000):  # MPEG-1
            return 1152
        if self.sample_rate in (22050, 24000, 16000, 11025, 12000, 8000):  # MPEG-2/2.5
            return 576
        # 未知采样率时返回 0，以避免误用
        return 0

    @property
    def nominal_samples_per_channel(self) -> int:
        """
        返回每声道的“名义”采样点数（total_frames × samples_per_frame）。
        此值未扣除 encoder delay/padding，通常会比解码器输出的样本数多。
        """
        spf = self.samples_per_frame
        return int(self.total_frames * spf) if spf > 0 else 0

    @property
    def reliable_samples_per_channel(self) -> Optional[int]:
        """
        返回每声道的“可靠”采样点数，优先使用 gapless 修正值。

        该值代表实际可听的样本数，旨在与 pydub/librosa 等库的解码结果对齐。
        如果 LAME gapless 信息不可用，则返回 None，表示无法提供解码器级别的精确值。
        """
        if not self.has_gapless:
            return None
        # for type checker
        assert self.encoder_delay is not None and self.encoder_padding is not None
        # 扣除 delay/padding，并额外减去一个解码器通常会跳过的“首帧”
        val = self.nominal_samples_per_channel - self.encoder_delay - \
            self.encoder_padding - self.samples_per_frame
        return int(val) if val > 0 else 0

    @property
    def nominal_duration_s(self) -> Optional[float]:
        """名义时长（秒）= nominal_samples_per_channel / sample_rate。"""
        if self.sample_rate and self.sample_rate > 0:
            return self.nominal_samples_per_channel / self.sample_rate
        return None

    @property
    def gapless_duration_s(self) -> Optional[float]:
        """可听时长（秒），若存在 gapless 信息则优先使用其结果。"""
        if self.sample_rate and self.sample_rate > 0:
            sg = self.reliable_samples_per_channel
            if sg is not None:
                return sg / self.sample_rate
            return self.nominal_samples_per_channel / self.sample_rate
        return None

    @property
    def num_samples_per_channel(self) -> int:
        """
        对外统一暴露的“每声道样本点数”。

        语义：若存在 gapless 信息，返回 gapless 校正后的样本数；否则回退为名义样本数。
        与 librosa/pydub 的解码行为保持一致（无 gapless 时即等于名义样本数）。
        """
        rs = self.reliable_samples_per_channel
        return rs if rs is not None else self.nominal_samples_per_channel

    @property
    def duration_s(self) -> float:
        """
        对外统一暴露的“时长（秒）”。

        语义：优先基于 gapless 校正后的样本数；若无 gapless，则回退为名义时长。
        """
        sr = self.sample_rate if self.sample_rate is not None else 0
        if sr <= 0:
            raise ValueError("无法确定采样率，无法计算时长")
        return self.num_samples_per_channel / sr
