#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: numpy_torch_conversions.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-31
描述: 包含 NumPy 和 PyTorch Tensor 之间的核心转换算子。
"""
from __future__ import annotations

import torch

from modelbest_audio_dataset.utils.audio.internal.operators.base import (
    ProcessOperator,
    add_impl,
)
from modelbest_audio_dataset.utils.audio.internal.datatypes.carriers import (
    NpArrayCarrier,
    TensorCarrier,
)
from modelbest_audio_dataset.utils.audio.schema import AudioNpArray, AudioTensor


class TensorToNpArrayOperator(ProcessOperator[TensorCarrier, NpArrayCarrier]):
    """将 AudioTensor 转换为 AudioNpArray。"""

    @add_impl
    def numpy(self, source: TensorCarrier) -> NpArrayCarrier:
        """使用 .numpy() 方法进行直接转换。"""
        audio = source.data
        return NpArrayCarrier(
            data=AudioNpArray(data=audio.data.numpy(), sr=audio.sr)
        )


class NpArrayToTensorOperator(ProcessOperator[NpArrayCarrier, TensorCarrier]):
    """将 AudioNpArray 转换为 AudioTensor。"""

    @add_impl
    def torch(self, source: NpArrayCarrier) -> TensorCarrier:
        """使用 torch.from_numpy() 进行直接转换。"""
        audio = source.data
        return TensorCarrier(
            data=AudioTensor(data=torch.from_numpy(audio.data), sr=audio.sr)
        )
