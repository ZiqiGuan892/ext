#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: pydub_conversions.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-31
描述: 包含所有与 pydub 相关的转换算子。
"""
from __future__ import annotations
import io
from typing import cast

import numpy as np
import torch
from pydub import AudioSegment

from modelbest_audio_dataset.utils.audio.internal.operators.base import (
    ProcessOperator,
    add_impl,
)
from modelbest_audio_dataset.utils.audio.internal.datatypes.carriers import (
    AnyAudioBytesCarrier,
    NpArrayCarrier,
    PydubSegmentCarrier,
    TensorCarrier,
    WavBytesCarrier,
)
from modelbest_audio_dataset.utils.audio.schema import AudioNpArray, AudioTensor


class AnyAudioBytesToPydubSegmentOperator(
    ProcessOperator[AnyAudioBytesCarrier, PydubSegmentCarrier]
):
    """将任意格式的音频字节流转换为 Pydub AudioSegment。"""

    @add_impl
    def pydub(self, source: AnyAudioBytesCarrier) -> PydubSegmentCarrier:
        audio_bytes = source.data
        # pydub's from_file can often infer the format from the content
        file_like = io.BytesIO(audio_bytes)
        segment = AudioSegment.from_file(file_like)
        return PydubSegmentCarrier(data=segment)


class TensorToPydubSegmentOperator(ProcessOperator[TensorCarrier, PydubSegmentCarrier]):
    """将 TensorCarrier 转换为 PydubSegmentCarrier。"""

    @add_impl
    def pydub(self, source: TensorCarrier) -> PydubSegmentCarrier:
        tensor_data = source.data.data
        np_array = tensor_data.numpy()

        # Convert float [-1, 1] to int16
        np_array = (np_array * 32767).astype("int16")

        # From (channels, length) to raw bytes suitable for pydub
        # Pydub expects interleaved samples for stereo
        if np_array.shape[0] > 1:
            np_array = np_array.T.ravel()

        segment = AudioSegment(
            np_array.tobytes(),
            frame_rate=source.data.sr,
            sample_width=2,  # 16-bit
            channels=source.data.n_channels,
        )
        return PydubSegmentCarrier(data=segment)


class PydubSegmentToWavBytesOperator(ProcessOperator[PydubSegmentCarrier, WavBytesCarrier]):
    """将 Pydub AudioSegment 导出为 WAV 格式的字节流。"""

    @add_impl
    def pydub(self, source: PydubSegmentCarrier) -> WavBytesCarrier:
        segment = source.data
        file_like = io.BytesIO()
        segment.export(file_like, format="wav")
        file_like.seek(0)
        return WavBytesCarrier(data=file_like.read())


class TensorToWavBytesOperator(ProcessOperator[TensorCarrier, WavBytesCarrier]):
    """将 TensorCarrier 直接转换为 WAV 字节流。

    说明:
    - 使用与 `TensorToPydubSegmentOperator` 同样的张量->PCM16 转换逻辑，
      然后通过 pydub 导出为 WAV 字节。
    - 之所以提供直达算子，是为了避免只能一步转换的执行器在 `Tensor -> WAV` 时抛出
      “No direct conversion operator” 的错误，同时也减少一次中间对象创建。
    """

    @add_impl
    def pydub(self, source: TensorCarrier) -> WavBytesCarrier:
        tensor_data = source.data.data
        np_array = tensor_data.numpy()

        # 转换为 int16 PCM
        np_array = (np_array * 32767).astype("int16")

        # (channels, length) -> 交错排列的字节序列（pydub 对立体声的预期）
        if np_array.shape[0] > 1:
            np_array = np_array.T.ravel()

        segment = AudioSegment(
            np_array.tobytes(),
            frame_rate=source.data.sr,
            sample_width=2,  # 16-bit
            channels=source.data.n_channels,
        )

        buf = io.BytesIO()
        segment.export(buf, format="wav")
        buf.seek(0)
        return WavBytesCarrier(data=buf.read())


class PydubSegmentToTensorOperator(ProcessOperator[PydubSegmentCarrier, TensorCarrier]):
    """将 Pydub AudioSegment 转换为 TensorCarrier。"""

    @add_impl
    def pydub(self, source: PydubSegmentCarrier) -> TensorCarrier:
        segment = source.data
        samples = np.array(segment.get_array_of_samples())

        # Reshape for multi-channel
        if segment.channels > 1:
            samples = samples.reshape((-1, segment.channels)).T

        # Normalize to float and convert to tensor
        tensor = torch.from_numpy(samples.copy()).float() / 32768.0
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)

        return TensorCarrier(data=AudioTensor(data=tensor, sr=segment.frame_rate))


class PydubSegmentToNpArrayOperator(ProcessOperator[PydubSegmentCarrier, NpArrayCarrier]):
    """将 Pydub AudioSegment 转换为 NpArrayCarrier。"""

    @add_impl
    def pydub(self, source: PydubSegmentCarrier) -> NpArrayCarrier:
        segment = source.data
        samples = np.array(segment.get_array_of_samples())
        sr = segment.frame_rate

        # Reshape for multi-channel
        if segment.channels > 1:
            samples = samples.reshape((-1, segment.channels)).T

        if samples.ndim == 1:
            samples = np.expand_dims(samples, axis=0)

        return NpArrayCarrier(data=AudioNpArray(data=samples, sr=sr))
