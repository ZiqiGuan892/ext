from __future__ import annotations
import io

import torch
# [data-audio migration - Plan C] torchaudio 顶层 import 在 msadapter 下会崩
# （加载 C++ 原生库 libtorchaudio）。改为惰性代理：import 期零副作用，
# 真正调用 torchaudio 功能时才导入并抛清晰错误。见
# docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md（方案 C）。
from minicpmo_lazy_torchaudio import torchaudio
import soundfile as sf
import numpy as np
from typing import Any

from modelbest_audio_dataset.utils.audio.internal.datatypes.carriers import (
    AnyAudioBytesCarrier,
    TensorCarrier,
    WavBytesCarrier,
)
from modelbest_audio_dataset.utils.audio.internal.operators.base import (
    ProcessOperator,
    add_impl,
)
from modelbest_audio_dataset.utils.audio.schema import AudioTensor


class WavBytesToTensorOperator(ProcessOperator[WavBytesCarrier, TensorCarrier]):
    """将 WAV 格式的字节流转换为张量。"""

    @add_impl
    def torchaudio(self, source: WavBytesCarrier, **kwargs) -> TensorCarrier:
        """使用 Torchaudio 实现。"""
        file_like = io.BytesIO(source.data)
        tensor, loaded_sr = torchaudio.load(file_like, format="wav")
        return TensorCarrier(data=AudioTensor(data=tensor.float(), sr=loaded_sr))

    @add_impl
    def soundfile(self, source: WavBytesCarrier, **kwargs) -> TensorCarrier:
        """使用 Soundfile 实现。"""
        file_like = io.BytesIO(source.data)
        float_array, loaded_sr = sf.read(
            file_like, dtype="float32", always_2d=True
        )
        tensor = torch.from_numpy(float_array.T)
        return TensorCarrier(data=AudioTensor(data=tensor.float(), sr=loaded_sr))

    @add_impl
    def wave(self, source: WavBytesCarrier, **kwargs) -> TensorCarrier:
        """使用 Python 内置的 wave 模块实现。"""
        import wave
        file_like = io.BytesIO(source.data)
        with wave.open(file_like, 'rb') as f:
            framerate = f.getframerate()
            n_channels = f.getnchannels()
            sampwidth = f.getsampwidth()

            block_align = n_channels * sampwidth
            if block_align > 0:
                raw_frames = f.readframes(-1)
            else:
                raw_frames = b''

            dtype: Any
            if sampwidth == 1:
                dtype = np.uint8
                norm_factor = 128.0
            elif sampwidth == 2:
                dtype = np.int16
                norm_factor = 32768.0
            elif sampwidth == 4:
                dtype = np.int32
                norm_factor = 2147483648.0
            elif sampwidth == 3:
                raise ValueError(
                    "Unsupported sample width: 3 bytes (24-bit). "
                    "Please use a different backend like 'soundfile' for 24-bit WAV files."
                )
            else:
                raise ValueError(
                    f"Unsupported sample width: {sampwidth} bytes ({sampwidth*8}-bit)")

            int_array = np.frombuffer(raw_frames, dtype=dtype)

        if int_array.size % n_channels != 0:
            raise ValueError(
                "The total number of samples is not divisible by the number of channels, the file may be corrupted.")

        reshaped_array = int_array.reshape(-1, n_channels)
        transposed_array = reshaped_array.T

        float_tensor = torch.from_numpy(transposed_array.astype(np.float32))

        if sampwidth == 1:
            tensor = (float_tensor - norm_factor) / norm_factor
        else:
            tensor = float_tensor / norm_factor

        return TensorCarrier(data=AudioTensor(data=tensor.float(), sr=framerate))

    def __call__(self, source: WavBytesCarrier, **kwargs) -> TensorCarrier:
        # The `execute` method in the base class will handle the dispatch.
        return self.execute(source, **kwargs)


class AnyAudioBytesToTensorOperator(ProcessOperator[AnyAudioBytesCarrier, TensorCarrier]):
    """将任意格式的音频字节流转换为张量。"""

    @add_impl
    def torchaudio(self, source: AnyAudioBytesCarrier, **kwargs) -> TensorCarrier:
        """使用 Torchaudio 实现，自动检测格式。"""
        file_like = io.BytesIO(source.data)
        tensor, loaded_sr = torchaudio.load(file_like)
        return TensorCarrier(data=AudioTensor(data=tensor.float(), sr=loaded_sr))

    def __call__(self, source: AnyAudioBytesCarrier, **kwargs) -> TensorCarrier:
        return self.execute(source, **kwargs)
