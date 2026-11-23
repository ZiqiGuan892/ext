from __future__ import annotations
from typing import cast

import librosa
import numpy as np
import torch
# [data-audio migration - Plan C] torchaudio 顶层 import 在 msadapter 下会崩
# （加载 C++ 原生库 libtorchaudio）。改为惰性代理：import 期零副作用，
# 真正调用 torchaudio 功能时才导入并抛清晰错误。见
# docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md（方案 C）。
from minicpmo_lazy_torchaudio import torchaudio

from modelbest_audio_dataset.utils.audio.internal.datatypes.carriers import (
    NpArrayCarrier,
    TensorCarrier,
)
from modelbest_audio_dataset.utils.audio.internal.operators.base import (
    ProcessOperator,
    add_impl,
)
from modelbest_audio_dataset.utils.audio.schema import AudioNpArray, AudioTensor


class ResampleTensorOperator(ProcessOperator[TensorCarrier, TensorCarrier]):
    """对 TensorCarrier 中的音频数据进行重采样。"""

    @add_impl
    def torchaudio(self, source: TensorCarrier, target_sr: int) -> TensorCarrier:
        audio = source.data
        if audio.sr == target_sr:
            return source
        resampler = torchaudio.transforms.Resample(
            orig_freq=audio.sr, new_freq=target_sr
        )
        resampled_tensor = resampler(audio.data)
        return TensorCarrier(data=AudioTensor(data=resampled_tensor, sr=target_sr))

    def __call__(self, source: TensorCarrier, **kwargs) -> TensorCarrier:
        return self.execute(source, **kwargs)


class ToMonoTensorOperator(ProcessOperator[TensorCarrier, TensorCarrier]):
    """将 TensorCarrier 中的多声道音频转换为单声道。"""

    @add_impl
    def torchaudio(self, source: TensorCarrier, **kwargs) -> TensorCarrier:
        audio = source.data
        if audio.n_channels == 1:
            return source
        mono_tensor = torch.mean(audio.data, dim=0, keepdim=True)
        return TensorCarrier(data=AudioTensor(data=mono_tensor, sr=audio.sr))

    def __call__(self, source: TensorCarrier, **kwargs) -> TensorCarrier:
        return self.execute(source, **kwargs)


class ResampleNpArrayOperator(ProcessOperator[NpArrayCarrier, NpArrayCarrier]):
    """对 NpArrayCarrier 中的音频数据进行重采样。"""

    @add_impl
    def librosa(self, source: NpArrayCarrier, target_sr: int) -> NpArrayCarrier:
        audio = source.data
        if audio.sr == target_sr:
            return source

        # librosa.resample works on the last dimension
        resampled_np = librosa.resample(
            y=audio.data, orig_sr=audio.sr, target_sr=target_sr)
        return NpArrayCarrier(data=AudioNpArray(data=resampled_np, sr=target_sr))

    def __call__(self, source: NpArrayCarrier, **kwargs) -> NpArrayCarrier:
        return self.execute(source, **kwargs)


class ToMonoNpArrayOperator(ProcessOperator[NpArrayCarrier, NpArrayCarrier]):
    """将 NpArrayCarrier 中的多声道音频转换为单声道。"""

    @add_impl
    def librosa(self, source: NpArrayCarrier, **kwargs) -> NpArrayCarrier:
        audio = source.data
        if audio.n_channels == 1:
            return source
        mono_np = librosa.to_mono(y=audio.data)
        # Ensure shape is (1, length) for our AudioNpArray model
        reshaped_mono_np = mono_np.reshape(1, -1)
        return NpArrayCarrier(data=AudioNpArray(data=reshaped_mono_np, sr=audio.sr))

    def __call__(self, source: NpArrayCarrier, **kwargs) -> NpArrayCarrier:
        return self.execute(source, **kwargs)
