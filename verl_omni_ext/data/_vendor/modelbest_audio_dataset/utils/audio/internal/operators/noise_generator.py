#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_create.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-20
描述: 提供了用于从Numpy数组创建WAV和MP3格式音频数据的实用函数。
"""
from __future__ import annotations
import io
import wave
from typing import Literal

import numpy as np
from pydub import AudioSegment

from modelbest_audio_dataset.utils.audio.schema import AudioFormat


def create_wav_bytes(samples: np.ndarray, sample_rate: int, channels: int = 1, bit_depth: int = 16) -> bytes:
    """
    根据给定的整数样本、采样率和声道数，创建一个WAV格式字节流。
    对于多声道音频，样本数据必须是交错(interleaved)格式。

    Args:
        samples (np.ndarray): 包含音频采样点的NumPy数组, 其 dtype 应与 bit_depth 匹配
            (e.g., np.int16 for 16-bit, np.uint8 for 8-bit).
            - 单声道: 1D array [s1, s2, s3, ...]
            - 双声道: 2D array [[L1, L2, ...], [R1, R2, ...]] or 1D interleaved array [L1, R1, L2, R2, ...]
        sample_rate (int): 音频的采样率 (Hz)。
        channels (int): 声道数 (1 for mono, 2 for stereo)。
        bit_depth (int): 位深度 (e.g., 8, 16, 24, 32)。

    Returns:
        bytes: WAV格式的音频字节流。
    """
    assert sample_rate > 0
    assert channels in [1, 2]
    assert bit_depth in [8, 16, 32]
    assert samples.dtype == np.dtype(f'int{bit_depth}'), \
        f"Sample dtype {samples.dtype} size ({samples.dtype.itemsize} bytes) does not match bit_depth ({bit_depth}-bit)"

    # If the input is a 2D array for stereo, flatten it to interleaved format.
    if channels > 1 and samples.ndim == 2:
        # Expected shape: (n_samples, n_channels)
        assert samples.shape[1] == channels, f"Expected {channels} columns for stereo data, but got {samples.shape[1]}"
        samples = samples.flatten()

    assert len(samples) % channels == 0
    assert samples.ndim == 1, "Samples must be a 1D (interleaved) array before writing"

    # 使用BytesIO在内存中构建文件
    buffer = io.BytesIO()

    # 使用wave库写入WAV头和数据
    with wave.open(buffer, 'wb') as wav_file:
        # 设置参数: 声道数, 采样宽度, 采样率, 帧数, 无压缩
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(bit_depth // 8)
        wav_file.setframerate(sample_rate)

        # 写入帧数据
        wav_file.writeframes(samples.tobytes())

    # 获取完整的WAV字节流
    wav_bytes = buffer.getvalue()
    buffer.close()
    return wav_bytes


def create_random_wav_bytes(duration: float, sample_rate: int, channels: int = 1, bit_depth: int = 16) -> bytes:
    """
    创建一个随机生成的WAV字节流。
    这是 `create_random_audio_bytes` 的一个便捷包装。
    """
    return create_random_audio_bytes(duration=duration, sample_rate=sample_rate, channels=channels, bit_depth=bit_depth, format=AudioFormat.WAV)


def create_mp3_bytes(samples: np.ndarray, sample_rate: int, channels: int = 1, bitrate: str | None = None) -> bytes:
    """
    根据给定的PCM样本、采样率和声道数，创建一个MP3格式的字节流。
    此功能依赖于pydub库, 它需要ffmpeg或libav在您的系统路径中。
    对于多声道音频，样本数据必须是交错(interleaved)格式。

    Args:
        samples (np.ndarray): 包含音频采样点的NumPy数组。常见的dtype是np.int16。
            - 单声道: [s1, s2, s3, ...]
            - 双声道: [L1, R1, L2, R2, ...]
        sample_rate (int): 音频的采样率 (Hz)。
        channels (int): 声道数 (1 for mono, 2 for stereo)。
        bitrate (str | None): MP3编码的比特率, e.g., "128k", "192k", "320k"。
            如果为None, 则使用默认比特率192k。

    Returns:
        bytes: MP3格式的音频字节流。
    """
    assert sample_rate > 0, "Sample rate must be positive."
    assert channels in [1, 2], "Channels must be 1 (mono) or 2 (stereo)."
    assert samples.ndim == 1, "Samples must be a 1D array."
    assert len(
        samples) % channels == 0, "The number of samples must be divisible by the number of channels."

    # 如果未指定比特率，则使用默认值
    effective_bitrate = bitrate if bitrate is not None else "192k"

    # 使用pydub的AudioSegment进行处理
    audio_segment = AudioSegment(
        data=samples.tobytes(),
        sample_width=samples.dtype.itemsize,
        frame_rate=sample_rate,
        channels=channels
    )

    # 使用BytesIO在内存中导出MP3
    buffer = io.BytesIO()
    audio_segment.export(buffer, format="mp3", bitrate=effective_bitrate)

    mp3_bytes = buffer.getvalue()
    buffer.close()
    return mp3_bytes


def create_random_audio_bytes(
    duration: float,
    sample_rate: int,
    channels: int = 1,
    bit_depth: Literal[8, 16, 32] = 16,
    format: AudioFormat = AudioFormat.WAV,
    bitrate: str | None = None,
) -> bytes:
    """
    根据指定格式创建一个随机生成的音频字节流。

    Args:
        duration (float): 音频时长（秒）。
        sample_rate (int): 采样率 (Hz)。
        channels (int): 声道数 (1 for mono, 2 for stereo)。
        bit_depth (int): 位深度 (e.g., 8, 16, 32)，主要影响原始PCM数据的精度。
        format (AudioFormat): 目标音频格式。
        bitrate (str | None): 对于有损格式（如MP3），可以指定比特率 (e.g., "128k")。

    Returns:
        bytes: 指定格式的音频字节流。

    Raises:
        NotImplementedError: 如果请求的格式尚不支持。
    """
    # 1. 生成原始 PCM 采样数据
    # 根据位深度确定整数范围
    if bit_depth == 16:
        min_val, max_val, dtype = -32768, 32767, np.int16
    elif bit_depth == 8:
        min_val, max_val, dtype = 0, 255, np.uint8  # 8-bit is usually unsigned
    elif bit_depth == 32:
        min_val, max_val, dtype = -2147483648, 2147483647, np.int32
    else:
        raise ValueError("Unsupported bit_depth. Must be 8, 16, or 32.")

    # 使用四舍五入得到帧数，避免浮点误差导致样本总数无法被声道数整除
    num_frames = int(round(duration * sample_rate))
    num_samples = num_frames * channels
    samples = np.random.randint(min_val, max_val + 1, num_samples, dtype=dtype)

    # 2. 根据格式进行编码
    if format == AudioFormat.WAV:
        return create_wav_bytes(samples, sample_rate, channels, bit_depth)

    # 对于非WAV格式，我们使用pydub进行转换
    # 首先，创建一个pydub的AudioSegment
    audio_segment = AudioSegment(
        data=samples.tobytes(),
        sample_width=samples.dtype.itemsize,
        frame_rate=sample_rate,
        channels=channels
    )

    buffer = io.BytesIO()
    export_params = {}
    if format == AudioFormat.MP3:
        export_params['bitrate'] = bitrate if bitrate is not None else "192k"

    try:
        audio_segment.export(buffer, format=format.value, **export_params)
        return buffer.getvalue()
    except Exception as e:
        raise NotImplementedError(
            f"Failed to create audio with format '{format.value}'. "
            f"It might not be supported by the backend (pydub/ffmpeg). "
            f"Original error: {e}"
        ) from e
    finally:
        buffer.close()


if __name__ == "__main__":
    # --- WAV 示例 ---
    print("生成 WAV 文件...")
    wav_bytes = create_random_audio_bytes(
        10, 16000, channels=1, bit_depth=16, format=AudioFormat.WAV)
    with open("test.wav", "wb") as f:
        f.write(wav_bytes)
    print("test.wav 已创建。")

    # --- MP3 示例 ---
    print("\n生成 MP3 文件...")
    mp3_bytes = create_random_audio_bytes(
        10, 16000, channels=2, format=AudioFormat.MP3, bitrate="128k")
    with open("test.mp3", "wb") as f:
        f.write(mp3_bytes)
    print("test.mp3 已创建。")

    # --- FLAC 示例 ---
    print("\n生成 FLAC 文件...")
    flac_bytes = create_random_audio_bytes(
        5, 44100, channels=1, format=AudioFormat.FLAC)
    with open("test.flac", "wb") as f:
        f.write(flac_bytes)
    print("test.flac 已创建。")
