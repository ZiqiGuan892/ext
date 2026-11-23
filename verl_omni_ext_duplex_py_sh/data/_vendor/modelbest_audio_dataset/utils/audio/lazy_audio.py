#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: lazy_audio.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-31
描述:
    提供 LazyAudio 类，一个惰性加载的音频对象，用于高效处理大型音频数据集。

    设计哲学：两层分离——“何时计算” vs “如何计算”
    ----------------------------------------------------

    本框架的核心设计思想是将音频处理分为两个独立的层次，由两个核心类代表：
    `LazyAudio` 和 `SmartAudio`。

    1.  **LazyAudio (懒加载层 - 决定“何时”计算)**:
        -   **核心职责**: `LazyAudio` 是一个轻量级的元数据代理。它的所有操作
            （如 `.slice()`, `.concat()`, `.resample()`）都只修改操作计划
            （`TimelineRefSequence`），而不会触发任何实际的 I/O 或 CPU 密集型
            计算。
        -   **计算触发**: 真正的计算被延迟到最后一刻，即当用户调用
            `.get_tensor()` 或 `.get_wav_bytes()` 等方法时才发生。
        -   **通用数据源**: 通过 `from_create_fn`，`LazyAudio` 可以从任意
            数据源创建。`creator` 函数是一个约定，它封装了从特定数据后端
            （如专有数据库、网络流）获取原始音频数据（通常是 `bytes`）并
            将其包装为 `SmartAudio` 实例的逻辑。这种设计提供了极大的灵活性，
            以适应多样化的数据底层。

    2.  **SmartAudio (及物处理层 - 决定“如何”高效计算)**:
        -   **核心职责**: 一旦 `LazyAudio` 决定需要加载数据并调用了 `creator` 函数，
            返回的 `SmartAudio` 对象就接管了后续所有在内存中的处理任务。
        -   **性能优化**: `SmartAudio` 内部利用 `AudioEngine` 和多格式载体缓存
            (`CarrierCache`)，来确保所有格式转换和音频变换（如重采样）都
            沿着性能最优的路径执行，并缓存结果以避免重复计算。

    **总结**:
    `LazyAudio` 关注的是 **“延迟执行”** 的策略，它让用户可以先构建一个完整的、
    复杂的操作流水线，然后再决定是否以及如何触发它。这对于处理可能被过滤掉的数据
    尤其高效。而 `SmartAudio` 则关注 **“高效执行”** 的策略，确保一旦数据被加载
    到内存中，后续所有操作都尽可能快速和节省资源。

    这种分离的设计，使得框架既能灵活地对接各种数据源，又能保证最终计算的性能。

    LazyAudio 通过组合 SmartAudio 和 TimelineRef 来实现：
    - SmartAudio: (被 LazyAudio 委托) 负责格式转换和音频处理
    - TimelineRef: (被 LazyAudio 持有) 负责时间维度的操作（切片、拼接）
    - LazyAudio: 负责懒加载策略和用户接口
"""
from __future__ import annotations
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union
import numpy as np
import torch
# [data-audio migration - Plan C] torchaudio 顶层 import 在 msadapter 下会崩
# （加载 C++ 原生库 libtorchaudio）。改为惰性代理：import 期零副作用，
# 真正调用 torchaudio 功能时才导入并抛清晰错误。见
# docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md（方案 C）。
from minicpmo_lazy_torchaudio import torchaudio
from pydub import AudioSegment

from modelbest_audio_dataset.utils.audio.internal.core.smart_audio import SmartAudio
from modelbest_audio_dataset.utils.audio.internal.core.timeline_ref import TimelineRef, TimelineRefSequence
from modelbest_audio_dataset.utils.audio.schema import AudioMetaData, AudioTensor

# LazySource 可以是一个已加载的 SmartAudio 对象，也可以是一个可以创建 SmartAudio 对象的函数
LazySource = Union[SmartAudio, Callable[[], SmartAudio]]


class LazyAudio:
    """
    一个智能音频对象，它将元数据操作与实际的I/O和计算分离。

    所有对 LazyAudio 对象的操作（如切片、拼接、重采样）都只是在构建一个
    操作计划（元数据），而不会立即执行。真正的计算只在最后调用 .get_tensor()
    或 .get_bytes() 等方法时才触发。

    对象的“懒惰”性由其创建方式决定：
    - from_path / from_create_fn: 创建一个懒加载实例，音频内容在需要时才从源读取。
    - from_bytes / from_tensor: 创建一个已加载实例，音频内容立即从内存中的数据生成。
    """

    def __init__(
        self,
        sequence: TimelineRefSequence[LazySource],
        metadata: AudioMetaData,
        target_sr: Optional[int] = None,
        target_channels: Optional[int] = None,
    ) -> None:
        """
        不应直接调用此构造函数，请使用 from_path 等类方法。

        Args:
            sequence: 指向 SmartAudio 对象或其构造器的时间线引用序列
            metadata: 与音频相关的元数据
            target_sr: 懒加载重采样的目标采样率
        """
        self._sequence = sequence
        self._metadata = metadata
        self._target_sr = target_sr
        self._target_channels = target_channels
        self._cache: Optional[AudioTensor] = None

    def _do_real_computation(self) -> AudioTensor:
        """
        执行真正的音频计算，包括I/O、解码、处理、重采样等。
        """
        if self._cache is not None:
            return self._cache

        tensors: List[torch.Tensor] = []
        # 使用 creator 的 id 作为 key 来缓存已加载的 SmartAudio
        loaded_smart_audios: Dict[int, SmartAudio] = {}

        final_sr = self._target_sr or self._metadata.sample_rate or 16000

        for ref_in_sequence in self._sequence.refs_in_sequence:
            ref = ref_in_sequence.ref
            root_obj = ref.root.obj

            smart_audio_source: SmartAudio
            if isinstance(root_obj, SmartAudio):
                smart_audio_source = root_obj
            elif callable(root_obj):
                creator_id = id(root_obj)
                if creator_id not in loaded_smart_audios:
                    loaded_smart_audios[creator_id] = root_obj()
                smart_audio_source = loaded_smart_audios[creator_id]
            else:
                raise TypeError(
                    f"Unexpected type in TimelineRef: {type(root_obj)}")

            # 如果设置了目标采样率，则在此处进行懒加载重采样
            if self._target_sr is not None:
                smart_audio_source = smart_audio_source.resample(
                    self._target_sr)

            # 如果设置了目标声道（当前仅支持 1 声道），则在此处进行懒加载声道转换
            if self._target_channels is not None:
                if self._target_channels == 1:
                    smart_audio_source = smart_audio_source.to_mono()
                elif self._target_channels == 2:
                    # 目前不支持从单声道扩展为多声道
                    raise NotImplementedError(
                        "Conversion to 2 channels is not supported yet.")
                else:
                    raise ValueError(
                        f"Unsupported target_channels: {self._target_channels}")

            source_tensor = smart_audio_source.get_tensor()

            start_sample = int(ref.start_of_content * source_tensor.sr)
            end_sample = int(ref.end_of_content * source_tensor.sr)
            sliced_data = source_tensor.data[:, start_sample:end_sample]
            tensors.append(sliced_data)

        if tensors:
            concatenated_data = torch.cat(tensors, dim=1)
            result = AudioTensor(data=concatenated_data, sr=final_sr)
        else:
            result = AudioTensor(data=torch.empty(
                (1, 0)), sr=final_sr)

        self._cache = result
        return result

    @staticmethod
    def _get_metadata_from_path(path: Path) -> AudioMetaData:
        """通过读取文件头安全地获取音频元数据。读取失败则立刻抛出错误（Fail-Fast）。"""
        info = torchaudio.info(str(path))
        return AudioMetaData(
            duration=info.num_frames / info.sample_rate,
            sample_rate=info.sample_rate,
            channels=info.num_channels,
            path=str(path),
        )

    @classmethod
    def from_create_fn(
        cls,
        creator: Callable[[], SmartAudio],
        metadata: AudioMetaData
    ) -> "LazyAudio":
        """
        从一个创建函数（creator）创建一个懒加载的 LazyAudio 实例。
        """
        timeline_ref: TimelineRef[LazySource] = TimelineRef(
            creator, 0, metadata.duration)
        sequence = TimelineRefSequence([timeline_ref])
        return cls(sequence, metadata)

    @classmethod
    def from_path(cls, path: Path) -> LazyAudio:
        """
        从文件路径创建一个懒加载的 LazyAudio 实例。
        此操作仅读取文件头获取元数据，不加载音频内容。
        """
        metadata = cls._get_metadata_from_path(path)

        def creator() -> SmartAudio:
            return SmartAudio.from_bytes(path.read_bytes())
        return cls.from_create_fn(creator, metadata)

    @classmethod
    def from_smart_audio(cls, smart_audio: SmartAudio) -> "LazyAudio":
        """
        从一个已加载的 SmartAudio 对象创建一个 LazyAudio 实例。
        """
        tensor = smart_audio.get_tensor()
        metadata = AudioMetaData(
            duration=tensor.duration,
            sample_rate=tensor.sr,
            channels=tensor.n_channels,
            path="from_memory",
        )
        timeline_ref: TimelineRef[LazySource] = TimelineRef(
            smart_audio, 0, metadata.duration)
        sequence = TimelineRefSequence([timeline_ref])
        return cls(sequence, metadata)

    @classmethod
    def from_bytes(cls, audio_bytes: bytes) -> "LazyAudio":
        """
        从内存中的字节数据创建一个已加载的 LazyAudio 实例。
        """
        smart_audio = SmartAudio.from_bytes(audio_bytes)
        return cls.from_smart_audio(smart_audio)

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor, sr: int) -> "LazyAudio":
        """
        从内存中的 Tensor 创建一个已加载的 LazyAudio 实例。
        """
        smart_audio = SmartAudio.from_tensor(tensor, sr)
        return cls.from_smart_audio(smart_audio)

    @classmethod
    def from_pydub(cls, segment: AudioSegment) -> "LazyAudio":
        """
        从 pydub.AudioSegment 创建一个已加载的 LazyAudio 实例。
        """
        smart_audio = SmartAudio.from_pydub(segment)
        return cls.from_smart_audio(smart_audio)

    def slice(self, start: float, end: float) -> LazyAudio:
        """
        定义一个切片操作，这是一个元数据操作，不会立即执行。
        """
        new_sequence = self._sequence.slice(start, end)
        new_metadata = self._metadata.model_copy(deep=True)
        new_metadata.duration = end - start
        new_metadata.path = f"slice({new_metadata.path or '...'}, {start}, {end})"
        return LazyAudio(new_sequence, new_metadata, self._target_sr)

    def resample(self, target_sr: int) -> LazyAudio:
        """
        定义一个懒加载的重采样操作。
        这只会更新元数据，返回一个新实例，计算将在需要时执行。
        """
        if self._target_sr == target_sr:
            return self

        new_metadata = self._metadata.model_copy(deep=True)
        new_metadata.sample_rate = target_sr
        # 返回一个带有目标采样率的新 LazyAudio 实例
        return LazyAudio(self._sequence.copy(), new_metadata, target_sr, self._target_channels)

    def to_mono(self) -> "LazyAudio":
        """
        定义一个懒加载的声道转换（转单声道）操作。
        这只会更新元数据与目标声道，计算将在需要时执行。
        """
        if self._target_channels == 1:
            return self

        new_metadata = self._metadata.model_copy(deep=True)
        new_metadata.channels = 1
        return LazyAudio(self._sequence.copy(), new_metadata, self._target_sr, 1)

    def concat(self, other: LazyAudio) -> LazyAudio:
        """
        定义一个拼接操作，这是一个元数据操作，不会立即执行。
        """
        if self._target_sr != other._target_sr:
            raise ValueError(
                "Cannot concatenate LazyAudio objects with different target sample rates. "
                f"Got {self._target_sr} and {other._target_sr}. "
                "Please resample one of them to match the other before concatenation."
            )

        if self._target_channels != other._target_channels:
            raise ValueError(
                "Cannot concatenate LazyAudio objects with different target channels. "
                f"Got {self._target_channels} and {other._target_channels}. "
                "Please convert one of them to mono (or same channels) before concatenation."
            )

        new_sequence = self._sequence.concat(other._sequence)
        new_metadata = self._metadata.model_copy(deep=True)
        other_metadata = other.metadata

        new_metadata.duration += other_metadata.duration
        # sample_rate 和 channels 已经通过 target_sr 保证一致或在 a a.resample(sr).concat(b.resample(sr)) 场景下被统一
        new_metadata.path = f"concat({new_metadata.path or '...'}, {other_metadata.path or '...'})"

        return LazyAudio(new_sequence, new_metadata, self._target_sr, self._target_channels)

    @property
    def metadata(self) -> AudioMetaData:
        return self._metadata.model_copy(deep=True)

    def get_tensor(self) -> AudioTensor:
        return self._do_real_computation()

    def get_wav_bytes(self) -> bytes:
        audio_tensor = self._do_real_computation()
        # 使用 from_tensor 来确保 SmartAudio 内部的缓存是最新的
        return SmartAudio.from_tensor(
            audio_tensor.data, audio_tensor.sr).get_wav_bytes()

    def get_numpy(self) -> np.ndarray:
        return self._do_real_computation().data.numpy()

    def get_pydub_segment(self) -> AudioSegment:
        """
        获取 pydub.AudioSegment 表示。
        """
        audio_tensor = self._do_real_computation()
        return SmartAudio.from_tensor(audio_tensor.data, audio_tensor.sr).get_pydub_segment()

    def __add__(self, other: "LazyAudio") -> "LazyAudio":
        """等价于 concat。"""
        return self.concat(other)
