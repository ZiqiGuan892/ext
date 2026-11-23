#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: __init__.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-10-30
创建时间: 12:14:35
描述:
    音频处理框架的统一入口。

    核心接口:
    ----------
    - `LazyAudio`: 
        这是与本库交互的主要入口点。它用于构建高效、懒加载的音频处理流水线。
        所有操作（切片、拼接、重采样）都只在元数据层面进行，真正的计算被延迟到
        最后获取数据时才触发。

    数据模型:
    ----------
    - `AudioInfo`, `AudioFormat`, `AudioMetaData`:
        定义了贯穿整个库的核心数据结构。

    旧版 API (Deprecated):
    ---------------------
    为了后向兼容，旧的扁平函数仍然被导出，但已被标记为废弃。
    新的代码应该【始终】优先使用 `LazyAudio` 的 API。
    这些旧函数已被重构，其内部实现现在依赖于 `LazyAudio`。

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from .misc import *
from .schema import AudioMetaData
# --- 核心 API ---
# from modelbest_audio_dataset.utils.audio.lazy_audio import LazyAudio
# from modelbest_audio_dataset.utils.audio.schema import (
#     AudioMetaData,
#     AudioFormat,
#     AudioInfo,
#     AudioTensor,
#     AudioNpArray,
# )

# # --- 旧版 API (向后兼容) ---
# from modelbest_audio_dataset.utils.audio.legacy import (
#     # conversion
#     convert_array_to_audio_bytes,
#     convert_array_to_audio_bytes_soundfile,
#     convert_to_wav,
#     convert_bytes_to_format,
#     get_audio_array,
#     get_audio_array_using_pydub,
#     # info
#     get_audio_info_custom,
#     get_audio_info_torchaudio,
#     get_audio_info_custom_from_file,
#     identify_audio_format,
#     get_audio_duration,
#     get_metadata_of_wav_bytes,
#     get_audio_segment_duration,
#     # io
#     read_audio_file_to_bytes,
#     read_mp3_file_to_wav_bytes,
#     read_file_to_audio_segment,
#     save_bytes_to_mp3,
#     save_bytes,
#     # manipulation
#     construct_audio_segment,
#     concat_audio_bytes,
#     generate_noise_audio_bytes,
#     slice_audio_segment,
#     slice_audio_bytes_use_librosa,
#     slice_audio_bytes,
#     pad_audio_to_1s,
#     resample_audio,
#     trim_audio,
#     slice_audio_per_window,
# )


# __all__ = [
#     # --- 核心 API ---
#     "LazyAudio",
#     "AudioMetaData",
#     "AudioFormat",
#     "AudioInfo",
#     "AudioTensor",
#     "AudioNpArray",

#     # --- 旧版 API (Deprecated) ---
#     # conversion
#     "convert_array_to_audio_bytes",
#     "convert_array_to_audio_bytes_soundfile",
#     "convert_to_wav",
#     "convert_bytes_to_format",
#     "get_audio_array",
#     "get_audio_array_using_pydub",
#     # info
#     "get_audio_info_custom",
#     "get_audio_info_torchaudio",
#     "get_audio_info_custom_from_file",
#     "identify_audio_format",
#     "get_audio_duration",
#     "get_metadata_of_wav_bytes",
#     "get_audio_segment_duration",
#     # io
#     "read_audio_file_to_bytes",
#     "read_mp3_file_to_wav_bytes",
#     "read_file_to_audio_segment",
#     "save_bytes_to_mp3",
#     "save_bytes",
#     # manipulation
#     "construct_audio_segment",
#     "concat_audio_bytes",
#     "generate_noise_audio_bytes",
#     "slice_audio_segment",
#     "slice_audio_bytes_use_librosa",
#     "slice_audio_bytes",
#     "pad_audio_to_1s",
#     "resample_audio",
#     "trim_audio",
#     "slice_audio_per_window",
# ]
