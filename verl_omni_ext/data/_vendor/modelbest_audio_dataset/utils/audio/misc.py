#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-10-30
创建时间: 12:14:35
描述: 与音频操作相关的工具函数

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import os
import logging
import unittest
from typing import Optional
import wave
import numpy as np
import io
from typing import List, Union, Tuple

from pydub import AudioSegment
import librosa
import soundfile as sf
from pydantic import BaseModel
from pydub.exceptions import CouldntDecodeError
from deprecated import deprecated
from moviepy import VideoFileClip

logger = logging.getLogger(__name__)


class WavMetadata(BaseModel):
    """
    表示 WAV 音频文件的元数据。
    """
    sample_rate: int
    num_channels: int
    bit_depth: int
    num_frames: int

    @property
    def duration(self) -> float:
        """
        获取音频的持续时间（秒）。

        Returns:
            float: 音频的持续时间（秒）。
        """
        return self.num_frames / self.sample_rate


def convert_to_wav(audio_bytes: bytes) -> bytes:
    """
    将任意格式的音频（如 MP3）转换为 WAV 字节流。
    """
    try:
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
    except CouldntDecodeError as e:
        raise ValueError("Unsupported or corrupted audio format.") from e

    wav_io = io.BytesIO()
    audio.export(wav_io, format="wav")
    return wav_io.getvalue()


def get_metadata_of_wav_bytes(audio_bytes: bytes) -> WavMetadata:
    """
    支持任意格式音频的元数据提取（自动转为 WAV）。

    参数:
        audio_bytes (bytes): 音频字节流（WAV/MP3/OGG/M4A等）

    返回:
        WavMetadata: 标准化后的 WAV 元数据。
    """
    try:
        # 尝试直接按 WAV 处理
        with io.BytesIO(audio_bytes) as wav_io:
            with wave.open(wav_io, 'rb') as wav_file:
                sample_rate = wav_file.getframerate()
                num_channels = wav_file.getnchannels()
                bit_depth = wav_file.getsampwidth() * 8
                num_frames = wav_file.getnframes()
                return WavMetadata(
                    sample_rate=sample_rate,
                    num_channels=num_channels,
                    bit_depth=bit_depth,
                    num_frames=num_frames,
                )
    except wave.Error:
        # 如果不是 WAV，则尝试转码为 WAV 再提取
        wav_bytes = convert_to_wav(audio_bytes)
        return get_metadata_of_wav_bytes(wav_bytes)

def concat_audio_bytes(audio_bytes_list: List[bytes], format: str = "wav") -> bytes:
    """
    将多个音频字节流拼接为一个音频字节流。

    Args:
        audio_bytes_list (List[bytes]): 要拼接的音频字节流列表。
        format (str): 输入音频的格式（如 "wav", "mp3" 等）。

    Returns:
        bytes: 拼接后的音频字节流。
    """
    # 创建一个空的 AudioSegment 对象
    for audio_bytes in audio_bytes_list:
        identified_format = identify_audio_format(audio_bytes)
        if identified_format != format:
            raise ValueError(
                f"Input audio format is not {format}, got: {identified_format}")

    combined_audio = AudioSegment.empty()

    for audio_bytes in audio_bytes_list:
        # 将字节流转换为 AudioSegment
        audio_segment = AudioSegment.from_file(
            io.BytesIO(audio_bytes), format=format)
        # 拼接到总音频中
        combined_audio += audio_segment

    # 将拼接后的音频转换为字节流
    output_io = io.BytesIO()
    combined_audio.export(output_io, format=format)

    audio_bytes = output_io.getvalue()
    output_io.close()
    return audio_bytes


def get_audio_duration(audio_bytes: bytes, format: str = "wav", wav_metadata: bool = False) -> float:
    """
    Calculate the duration of audio bytes.

    Parameters:
    audio_bytes (bytes): The audio data in bytes.
    format (str): The format of the audio file (e.g., "wav", "mp3").

    Returns:
    float: Duration in seconds.
    """
    if not audio_bytes:
        return 0.0    
    try:
        identified_format = identify_audio_format(audio_bytes)
        if identified_format == "wav" and wav_metadata: # meta有时候错误
            return get_metadata_of_wav_bytes(audio_bytes).duration

        if os.environ.get("OMNI_DATALOADER") == "1":
            try:
                import soundfile as _sf
                _bio = io.BytesIO(audio_bytes)
                _info = _sf.info(_bio)
                _bio.close()
                return _info.duration
            except Exception:
                pass

        # NOTE(minicpm-o 迁移 2026-07-29): 此处曾改为「落地临时文件让 ffmpeg 读文件」，
        # 用于绕开 pydub 用 BytesIO 喂 ffmpeg 时 `cache:pipe:0` 子进程死锁
        # （dataloader 从 iter>=2 起静默 hang）。该死锁已随并发 fork 竞态修复而消失
        # （见 docs/MiniCPM-O三条fork雷与terminate根因总结.md），故**恢复上游原版逻辑**。
        # 若日后 hang 复现：症状是 ffmpeg 子进程 0% CPU、栈停在 subprocess.communicate→select，
        # 临时文件写法可作为应急回退。
        audio_bytes_io = io.BytesIO(audio_bytes)
        audio_segment = AudioSegment.from_file(
            audio_bytes_io, format=identified_format)
        duration_ms = len(audio_segment)
        duration_seconds = duration_ms / 1000.0  # Convert to seconds
        audio_bytes_io.close()
        return duration_seconds
    except Exception as e:
        try:
            # 如果pydub失败，尝试使用librosa
            audio_bytes_io = io.BytesIO(audio_bytes)
            y, sr = librosa.load(audio_bytes_io, sr=None)
            duration = librosa.get_duration(y=y, sr=sr)
            audio_bytes_io.close()
            return duration
        except Exception as e:
            return 0.0


def get_audio_segment_duration(audio_segment: AudioSegment) -> float:
    """
    Calculate the duration of an audio segment.

    Parameters:
    audio_segment (AudioSegment): The audio segment.

    Returns:
    float: Duration in seconds.
    """
    duration_ms = len(audio_segment)
    return duration_ms / 1000.0  # Convert to seconds


def slice_audio_segment(audio_segment: AudioSegment, start_second: float, end_second: float) -> bytes:
    """
    从音频片段中提取指定时间段的音频切片，并返回切片的字节数据。

    :param audio_segment: 原始音频片段。
    :param start_second: 切片开始的时间（秒）。
    :param end_second: 切片结束的时间（秒）。
    :return: 切片后的音频字节数据。
    """
    # 根据秒数切片
    sliced_audio = audio_segment[start_second * 1000:end_second * 1000]

    # 将切片转换回 bytes
    sliced_bytes_io = io.BytesIO()
    sliced_audio.export(sliced_bytes_io, format='wav')  # 或者其他格式
    audio_bytes = sliced_bytes_io.getvalue()
    sliced_bytes_io.close()
    return audio_bytes


def convert_array_to_audio_bytes(audio_array: np.ndarray, sr: int, sample_width: int = 4, output_format: str = "wav") -> bytes:
    """
    将 NumPy 数组转换为音频字节流。

    Args:
        audio_array (np.ndarray): 音频数组，形状为 (C, T)，C 是通道数（1 或 2），T 是采样点数。
        sr (int): 采样率。
        sample_width (int): 采样宽度，以字节为单位，支持 1 (8-bit), 2 (16-bit), 4 (32-bit)。
        output_format (str): 输出音频的格式。
    Returns:
        bytes: 音频数据的字节流，格式为 WAV。
    """
    assert audio_array.ndim == 2, "audio_array 应为二维数组"
    assert audio_array.shape[0] in (1, 2), "audio_array 应为单声道或双声道"
    assert sample_width in (1, 2, 4), "仅支持 sample_width 为 1, 2 或 4 字节"

    # 检查数据类型
    if audio_array.dtype not in [np.float16, np.float32, np.float64]:
        raise ValueError(
            f"Unsupported audio array dtype: {audio_array.dtype}, supported dtypes: np.float16, np.float32, np.float64"
        )

    # 根据 sample_width 转换数据类型并规范化
    max_val = {1: 127, 2: 32767, 4: 2147483647}[sample_width]
    audio_array = np.clip(audio_array, -1.0, 1.0)  # 限制在 [-1, 1]
    int_audio = (
        audio_array * max_val).astype({1: np.int8, 2: np.int16, 4: np.int32}[sample_width])

    # 转置为 (T, C)，并转换为字节流
    int_audio = int_audio.T.flatten().tobytes()

    # 使用 pydub 的 AudioSegment 创建音频段
    audio_segment = AudioSegment(
        data=int_audio,
        sample_width=sample_width,
        frame_rate=sr,
        channels=audio_array.shape[0]
    )

    # 导出为 WAV 格式字节流
    buffer = io.BytesIO()
    audio_segment.export(buffer, format=output_format)
    audio_bytes = buffer.getvalue()
    buffer.close()
    return audio_bytes


def convert_array_to_audio_bytes_soundfile(audio_array: np.ndarray, sr: int) -> bytes:
    """
    使用 soundfile 将 WAV 数组转换为音频字节流。
    """
    buffer = io.BytesIO()
    sf.write(buffer, audio_array.T, sr, format='WAV')
    audio_bytes = buffer.getvalue()
    buffer.close()
    return audio_bytes


def convert_bytes_to_format(audio_bytes: bytes, format: str, bitrate: Optional[str] = None) -> bytes:
    """
    Convert audio bytes to the specified format with a specified bitrate.

    Parameters:
    audio_bytes (bytes): The audio data in bytes.
    format (str): The target format (e.g., "wav", "mp3").
    bitrate (str): The target bitrate for MP3 (default is "192k").

    Returns:
    bytes: The audio data in the target format.
    """
    audio_bytes_io = io.BytesIO(audio_bytes)
    audio_segment = AudioSegment.from_file(audio_bytes_io)
    output_io = io.BytesIO()
    if format == "mp3":
        audio_segment.export(output_io, format=format, bitrate=bitrate)
    elif format == "wma":
        if bitrate is None:
            audio_segment.export(output_io, format="asf", parameters=[
                                 "-c:a", "wmav2"])
        else:
            audio_segment.export(output_io, format="asf", parameters=[
                                 "-c:a", "wmav2", "-b:a", bitrate])
    else:
        audio_segment.export(output_io, format=format)
    output_bytes = output_io.getvalue()
    output_io.close()
    return output_bytes


def construct_audio_segment(audio_bytes: bytes) -> AudioSegment:
    """
    将音频字节数据转换为 AudioSegment 对象。

    :param audio_bytes: 音频的字节数据。
    :param format: 音频的格式（如 "wav", "mp3" 等）。
    :return: AudioSegment 对象。
    """
    audio_bytes_io = io.BytesIO(audio_bytes)
    audio_segment = AudioSegment.from_file(audio_bytes_io)
    audio_bytes_io.close()
    return audio_segment


def concat_audio_bytes(audio_bytes_list: List[bytes], output_format: str = "wav") -> bytes:
    """
    将多个音频字节流拼接为一个音频字节流。

    Args:
        audio_bytes_list (List[bytes]): 要拼接的音频字节流列表。
        output_format (str): 输出音频的格式（如 "wav", "mp3" 等）。

    Returns:
        bytes: 拼接后的音频字节流。
    """
    # 创建一个空的 AudioSegment 对象
    combined_audio = AudioSegment.empty()

    for audio_bytes in audio_bytes_list:
        # 将字节流转换为 AudioSegment
        format = identify_audio_format(audio_bytes)
        audio_segment = AudioSegment.from_file(
            io.BytesIO(audio_bytes), format=format)
        # 拼接到总音频中
        combined_audio += audio_segment

    # 将拼接后的音频转换为字节流
    output_io = io.BytesIO()
    combined_audio.export(output_io, format=output_format)

    audio_bytes = output_io.getvalue()
    output_io.close()
    return audio_bytes


def generate_noise_audio_bytes(duration_seconds: float = 5, sample_rate: float = 44100):
    """
    Generate random noise as audio data in WAV format and return as bytes.

    Args:
        duration_seconds (int): Duration of the audio in seconds. Default is 5 seconds.
        sample_rate (int): Sampling rate in Hz. Default is 44100 Hz.

    Returns:
        bytes: The generated noise audio in WAV format.
    """
    # Number of samples
    num_samples = int(duration_seconds * sample_rate)

    # Generate random noise
    noise = np.random.uniform(low=-1.0, high=1.0, size=num_samples)

    # Normalize to 16-bit integer range
    noise_int16 = np.int16(noise * 32767)

    # Create an in-memory bytes buffer
    audio_buffer = io.BytesIO()

    # Write noise to buffer in WAV format
    with wave.open(audio_buffer, 'wb') as noise_file:
        noise_file.setnchannels(1)  # Mono audio
        noise_file.setsampwidth(2)  # 2 bytes per sample (16 bits)
        noise_file.setframerate(sample_rate)
        noise_file.writeframes(noise_int16.tobytes())

    # Retrieve the WAV byte data
    audio_bytes = audio_buffer.getvalue()

    # Close the buffer
    audio_buffer.close()

    return audio_bytes


def get_audio_array(audio_bytes: bytes, sr: Optional[int] = None, mono: bool = True) -> Tuple[np.ndarray, int]:
    """
    Convert audio bytes to a numpy array.
    mono: 是否将音频转换为单声道

    Parameters:
    audio_bytes (bytes): The audio data in bytes.
    sr (int): The audio sample rate to get.

    Returns:
    np.ndarray: The audio data as a numpy array.
    """
    audio_bytes_io = io.BytesIO(audio_bytes)
    if sr is None:
        audio_array, ret_sr = librosa.load(
            audio_bytes_io, sr=None, mono=mono)
    else:
        audio_array, ret_sr = librosa.load(audio_bytes_io, sr=sr, mono=mono)
    audio_bytes_io.close()

    if audio_array.ndim == 1:
        audio_array = audio_array.reshape(1, -1)

    return audio_array, int(ret_sr)


def get_audio_array_using_pydub(audio_bytes: bytes) -> np.ndarray:
    """
    Convert audio bytes to a numpy array using PyDub.

    Parameters:
    audio_bytes (bytes): The audio data in bytes.

    Returns:
    np.ndarray: The audio data as a numpy array.
    """
    audio_bytes_io = io.BytesIO(audio_bytes)
    audio_segment = AudioSegment.from_file(audio_bytes_io)
    audio_array = np.array(audio_segment.get_array_of_samples())
    bit_depth = audio_segment.sample_width * 8  # 位深度
    max_val = float(2 ** (bit_depth - 1))  # 最大绝对值（如 16-bit 是 32768）

    # 将样本值归一化到 [-1.0, 1.0]
    normalized_audio_array = audio_array / max_val
    audio_bytes_io.close()
    return normalized_audio_array


def get_metadata_of_wav_bytes(audio_bytes: bytes) -> WavMetadata:
    """
    获取音频字节流的元数据。

    通过解析WAV文件头获取采样率、声道数和位深度。
    为了解决大文件头信息错误的问题，帧数是通过文件总长度减去头大小来计算的，
    而不是直接读取头中的帧数信息。

    Args:
        audio_bytes (bytes): wav格式的音频字节流。

    Returns:
        WavMetadata: 包含音频元数据的对象。

    Raises:
        ValueError: 如果在音频流中找不到 'data' 块。
    """
    try:
        with io.BytesIO(audio_bytes) as wav_io:
            with wave.open(wav_io, 'rb') as wav_file:
                sample_rate = wav_file.getframerate()
                num_channels = wav_file.getnchannels()
                sampwidth = wav_file.getsampwidth()
                bit_depth = sampwidth * 8

                # 正确的计算方法：忽略头中的帧数，自己计算
                # 每一帧的字节数 = 声道数 * 采样宽度
                block_align = num_channels * sampwidth
                if block_align == 0:
                    # 避免除以零错误
                    num_frames = 0
                else:
                    # 寻找 'data' chunk 的起始位置
                    # 'data' 标识符(4字节) + 块大小(4字节) = 8字节
                    data_chunk_pos = audio_bytes.find(b'data')
                    if data_chunk_pos == -1:
                        # 这个检查理论上可以被 wave.Error 覆盖，但作为双重保险保留
                        raise ValueError("无法在WAV字节流中找到 'data' 块。")

                    # 头的大小就是 data chunk 数据开始的位置
                    header_size = data_chunk_pos + 8

                    # 真实数据大小 = 总字节数 - 头大小
                    actual_data_size = len(audio_bytes) - header_size

                    # 真实帧数 = 真实数据大小 / 每一帧的大小
                    num_frames = actual_data_size // block_align

                return WavMetadata(sample_rate=sample_rate, num_channels=num_channels, bit_depth=bit_depth, num_frames=num_frames)
    except (wave.Error) as e:
        # 捕获 wave 库的错误，统一抛出 ValueError
        raise ValueError(f"不是有效的WAV字节流，或缺少 'data'/'fmt' 块: {e}") from e


def identify_audio_format(audio_bytes: bytes) -> str:
    # WAV 文件的标识符是 "RIFF" 和 "WAVE"
    if audio_bytes[:4] == b'RIFF' and audio_bytes[8:12] == b'WAVE':
        return 'wav'

    # MP3 文件的标识符通常以 ID3 标签开头，ID3v2 标签以 "ID3" 开头
    if audio_bytes[:3] == b'ID3':
        return 'mp3'

    # MP3 文件的音频帧以 0xFF 开头，后面跟着一个 0xFB 或 0xF3
    if audio_bytes[:3] == b'\xFF\xFB' or audio_bytes[:3] == b'\xFF\xF3':
        return 'mp3'

    # OGG 文件的标识符是 "OggS"
    if audio_bytes[:4] == b'OggS':
        return 'ogg'

    # FLAC 文件的标识符是 "fLaC"
    if audio_bytes[:4] == b'fLaC':
        return 'flac'

    # AAC 文件的标识符通常为 ADTS 格式，以 0xFF 开头，后面一个字节为 0xF1
    if audio_bytes[:3] == b'\xFF\xF1':
        return 'acc'

    # WMA 文件的标识符是 "asf "
    if audio_bytes[:4] == b'asf ':
        return 'wma'

    # APE 文件的标识符是 "APETAGEX"
    if audio_bytes[0:8] == b'APETAGEX':
        return 'ape'

    # 其他格式可以继续添加...

    return 'Unknown format'


def read_audio_file_to_bytes(file_path: str, output_format: str = "wav") -> bytes:
    """
    读取音频文件并返回字节数据。

    :param file_path: 音频文件的路径。
    :param output_format: 输出音频的格式（如 "wav", "mp3" 等）。
    :return: 音频的字节数据。
    """
    audio_segment = AudioSegment.from_file(file_path)
    return audio_segment.export(format=output_format).read()


def read_mp3_file_to_wav_bytes(mp3_file_path: str) -> bytes:
    audio_segment = AudioSegment.from_file(mp3_file_path)
    return audio_segment.export(format="wav").read()


def read_file_to_audio_segment(file_path: str) -> AudioSegment:
    return AudioSegment.from_file(file_path)


def save_bytes_to_mp3(audio_bytes: bytes, output_path: str) -> None:
    """
    将音频字节数据保存为 MP3 文件。

    :param audio_bytes: 音频的字节数据。任意类型
    :param output_path: 保存的文件路径。
    """
    audio_bytes_io = io.BytesIO(audio_bytes)
    audio_segment = AudioSegment.from_file(audio_bytes_io)
    audio_segment.export(output_path, format="mp3")
    audio_bytes_io.close()


def save_bytes(audio_bytes: bytes, output_path: str, format: str = "wav") -> None:
    """
    将音频字节数据保存为指定格式的文件。

    :param audio_bytes: 音频的字节数据。
    :param output_path: 保存的文件路径。
    :param format: 保存的文件格式（如 "wav", "mp3" 等）。
    """
    input_format = identify_audio_format(audio_bytes)
    if input_format == format:
        with open(output_path, "wb") as f:
            f.write(audio_bytes)
        return

    audio_bytes_io = io.BytesIO(audio_bytes)
    audio_segment = AudioSegment.from_file(audio_bytes_io)
    if format == 'wma':
        audio_segment.export(output_path, format="asf", parameters=[
                             "-c:a", "wmav2"])
    else:
        audio_segment.export(output_path, format=format)
    audio_bytes_io.close()


def slice_audio_segment(audio_segment: AudioSegment, start_second: float, end_second: float, output_format: str = "wav") -> bytes:
    """
    从音频片段中提取指定时间段的音频切片，并返回切片的字节数据。

    :param audio_segment: 原始音频片段。
    :param start_second: 切片开始的时间（秒）。
    :param end_second: 切片结束的时间（秒）。
    :param output_format: 输出音频的格式。
    :return: 切片后的音频字节数据。
    """
    # 根据秒数切片
    sliced_audio = audio_segment[start_second * 1000:end_second * 1000]

    # 将切片转换回 bytes
    sliced_bytes_io = io.BytesIO()
    sliced_audio.export(sliced_bytes_io, format=output_format)
    audio_bytes = sliced_bytes_io.getvalue()
    sliced_bytes_io.close()
    return audio_bytes

import math

def pad_audio_to_1s(audio_bytes, target_duration=0.6, target_sample_rate=16000):
    """
    从输入的 WAV 字节流中读取音频数据，
    转换为单通道，如果不足 target_duration 秒，
    则在末尾填充静音数据直至达到 1 秒，并输出 WAV 字节流。
    
    参数:
        audio_bytes (bytes): 输入的 WAV 格式音频字节流
        target_duration (float): 目标时长（秒），默认 0.6 秒
        target_sample_rate (int): 采样率（Hz），默认 16000
        
    返回:
        bytes: 补齐后至少达到 target_duration 秒的单通道 WAV 音频字节流
    """
    # 读取音频数据和采样率
    byte_io = io.BytesIO(audio_bytes)
    audio_data, sr = sf.read(byte_io)
    byte_io.close()

    # 如果读取的音频是多通道，则转换为单通道（这里只取第一个通道）
    if audio_data.ndim > 1:
        audio_data = audio_data[:, 0]

    # 计算目标所需样本数，使用 math.ceil 避免不足
    target_samples = int(math.ceil(target_duration * target_sample_rate))
    current_samples = audio_data.shape[0]

    # 如果当前样本数不足，则生成静音样本进行填充
    if current_samples < target_samples:
        padding_length = target_samples - current_samples
        pad_array = np.zeros(padding_length, dtype=audio_data.dtype)
        padded_audio = np.concatenate([audio_data, pad_array])
    else:
        padded_audio = audio_data

    # 写入补齐后的音频数据到字节流，并返回
    out_io = io.BytesIO()
    sf.write(out_io, padded_audio, target_sample_rate, format='WAV')
    wav_bytes = out_io.getvalue()
    out_io.close()
    return wav_bytes

def resample_audio(audio_bytes: bytes, target_sr: int) -> Tuple[np.ndarray, int]:
    """
    Resample audio data to the target sample rate using librosa.
    
    Parameters:
    audio_bytes (bytes): The audio data in bytes.
    target_sr (int): The target sample rate to resample to.
    
    Returns:
    Tuple[np.ndarray, int]: The resampled audio data as a numpy array and the original sample rate.
    """
    # First load the audio to get the original sample rate
    audio_array, orig_sr = get_audio_array(audio_bytes, sr=None)
    
    # If the original sample rate is already the target, return as is
    if orig_sr == target_sr:
        return audio_array, orig_sr
    
    # Otherwise, resample using librosa
    resampled_audio = librosa.resample(audio_array, orig_sr=orig_sr, target_sr=target_sr)
    
    return resampled_audio, target_sr

def slice_audio_bytes_use_librosa(audio_bytes: bytes, start_second: float, end_second: float,
                                  sample_rate: int = 16000) -> bytes:
    """
    使用 librosa 库从音频字节中提取指定时间段的音频切片，并返回切片的字节数据。

    :param audio_bytes: 原始音频的字节数据。
    :param start_second: 切片开始的时间（秒）。
    :param end_second: 切片结束的时间（秒）。
    :param sample_rate: 音频的采样率。
    :return: 切片后的音频字节数据。
    """
    # 将字节数据转换为 numpy 数组
    audio_bytes_io = io.BytesIO(audio_bytes)
    audio_array, _ = librosa.load(audio_bytes_io, sr=sample_rate,
                                  mono=True, offset=start_second, duration=end_second-start_second,
                                  **({"res_type": "soxr_hq"} if os.environ.get("OMNI_DATALOADER") == "1" else {}))
    audio_bytes_io.close()
    # 将切片转换回 bytes
    sliced_bytes_io = io.BytesIO()
    # write using soundfile
    sf.write(sliced_bytes_io, audio_array, sample_rate, format='wav')
    audio_bytes = sliced_bytes_io.getvalue()
    sliced_bytes_io.close()
    return audio_bytes


def slice_audio_bytes(audio_bytes: bytes, start_second: float, end_second: float, sample_rate: int = 16000) -> bytes:
    """
    从音频字节中提取指定时间段的音频切片，并返回切片的字节数据。

    :param audio_bytes: 原始音频的字节数据。
    :param start_second: 切片开始的时间（秒）。
    :param end_second: 切片结束的时间（秒）。
    :param sample_width: 采样宽度（以字节为单位）。
    :param frame_rate: 音频的帧率。
    :param channels: 声道数。
    :return: 切片后的音频字节数据。
    """
    if os.environ.get("OMNI_DATALOADER") == "1":
        # Match the GPU sample-accurate path. Pydub clamps the end to its
        # millisecond-rounded duration and can discard a fractional-ms tail.
        try:
            return slice_audio_bytes_use_librosa(
                audio_bytes, start_second, end_second, sample_rate=sample_rate)
        except Exception as error:
            logger.warning("slice_audio_bytes librosa failed: %s, fallback to pydub", error)
    audio_segment = construct_audio_segment(audio_bytes)
    return slice_audio_segment(audio_segment, start_second, end_second)


def trim_audio(audio_bytes, lowerbound=5, upperbound=10):
    with io.BytesIO(audio_bytes) as buf:
        audio, sr = librosa.load(buf, sr=None)
    audio_length_seconds = len(audio) / sr
    if audio_length_seconds <= lowerbound:
        return audio_bytes
    target_length_seconds = np.random.uniform(lowerbound, min(upperbound, audio_length_seconds))
    target_length_samples = int(target_length_seconds * sr)
    max_start_sample = len(audio) - target_length_samples
    start_sample = np.random.randint(0, max_start_sample + 1)
    end_sample = start_sample + target_length_samples
    trimmed_audio = audio[start_sample:end_sample]
    with io.BytesIO() as output_buffer:
        sf.write(output_buffer, trimmed_audio, sr, format='WAV')
        trimmed_audio_bytes = output_buffer.getvalue()
    return trimmed_audio_bytes

def get_video_duration(path: str) -> float:
    """
    获取指定视频文件的时长（单位：秒）

    参数:
        path (str): 视频文件路径

    返回:
        float: 视频时长，单位为秒
    """
    with VideoFileClip(path) as clip:
        return clip.duration

def slice_audio_per_window(audio_bytes: Union[bytes, AudioSegment], 
                            window_duration: float = 30):
    """
    将音频按window_duration进行切片，返回切片后的音频列表
    """
    input_audio_list = []
    if isinstance(audio_bytes, bytes):
        raw_audio_segment = construct_audio_segment(audio_bytes)
        duration = get_audio_duration(audio_bytes)
    else:
        raw_audio_segment = audio_bytes
        duration = get_audio_segment_duration(raw_audio_segment)
    if duration < window_duration:
        # print(f"audio duration {duration} < window_duration {window_duration}, return audio_bytes")
        if isinstance(audio_bytes, bytes):
            return [audio_bytes]
        else:
            sliced_bytes_io = io.BytesIO()
            raw_audio_segment.export(sliced_bytes_io, format='wav')
            audio_bytes = sliced_bytes_io.getvalue()
            sliced_bytes_io.close()
            return [audio_bytes]
    start_time = 0
    while start_time < duration:
        end_time = min(start_time + window_duration, duration)
        audio_segment = slice_audio_segment(raw_audio_segment, start_time, end_time)
        input_audio_list.append(audio_segment)
        start_time += window_duration
    return input_audio_list

def guess_audio_format(audio_bytes: bytes) -> str:
    if len(audio_bytes) < 4:
        return "unknown"
    header_4 = audio_bytes[:4]
    header_2 = audio_bytes[:2]
    # WAV: b'RIFF'
    if header_4 == b'RIFF':
        return "wav"
    # MP3: b'ID3' or 0xFF 0xFB
    if audio_bytes[:3] == b'ID3':
        return "mp3"
    if header_2 == b'\xff\xfb':
        return "mp3"
    return "unknown"

def convert_to_mp3_bytes(audio_bytes: bytes) -> bytes:
    """将未知格式（WAV / MP3）音频转换为 MP3，并返回 MP3 二进制。"""
    file_format = guess_audio_format(audio_bytes)
    
    # 如果通过文件头没能判断出来，先尝试不指定 format，捕获异常再说
    try:
        if file_format == 'wav':
            audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format='wav')
        elif file_format == 'mp3':
            # audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format='mp3')
            return audio_bytes
        else:
            # 尝试让 pydub 自动识别
            audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes))
    except Exception as e:
        print(f"Auto detect failed: {e}")
        # 这里可以再做一次"从 WAV 转" "从 MP3 转"等操作，或直接 raise
        raise

    # 导出为 MP3
    mp3_buffer = io.BytesIO()
    audio_segment.export(mp3_buffer, format='mp3')
    return mp3_buffer.getvalue()


def speed_up_audio_to_target_duration(audio_bytes: bytes, target_duration: float) -> bytes:
    """
    将音频快进缩放到目标时长。如果原始音频时长大于目标时长，会加速播放。
    
    参数:
        audio_bytes (bytes): 原始音频字节流
        target_duration (float): 目标时长（秒）
        
    返回:
        bytes: 快进后的音频字节流
    """
    # 获取原始音频时长
    original_duration = get_audio_duration(audio_bytes)
    
    if original_duration <= target_duration:
        # 如果音频本身就不长于目标时长，直接返回
        return audio_bytes
    
    # 计算速度倍数
    speed_factor = original_duration / target_duration
    
    try:
        # 使用librosa进行变速处理
        audio_array, sr = get_audio_array(audio_bytes, sr=None, mono=False)
        
        # 确保音频数组是二维的 (C, T) 格式
        if audio_array.ndim == 1:
            audio_array = audio_array.reshape(1, -1)  # 将1D数组转为2D格式 (1, T)
        
        # 使用librosa的time_stretch进行变速，speed_factor > 1 表示加速
        if audio_array.shape[0] == 1:
            # 单声道
            sped_up_audio = librosa.effects.time_stretch(audio_array[0], rate=speed_factor)
            sped_up_audio = sped_up_audio.reshape(1, -1)  # 保持2D格式
        else:
            # 多声道，分别处理每个声道
            sped_up_audio = np.zeros((audio_array.shape[0], int(audio_array.shape[1] / speed_factor)))
            for channel in range(audio_array.shape[0]):
                sped_up_audio[channel] = librosa.effects.time_stretch(audio_array[channel], rate=speed_factor)
        
        # 转换回音频字节流
        sped_up_bytes = convert_array_to_audio_bytes(sped_up_audio, sr)
        
        # 验证结果时长
        result_duration = get_audio_duration(sped_up_bytes)
        #print(f'Audio sped up from {original_duration:.3f}s to {result_duration:.3f}s (target: {target_duration:.1f}s, speed: {speed_factor:.2f}x)')
        
        return sped_up_bytes
        
    except Exception as e:
        print(f'Error in speed_up_audio_to_target_duration: {e}')
        # 如果变速失败，回退到简单裁剪
        return slice_audio_bytes(audio_bytes, 0, target_duration)
    
class TestAudio(unittest.TestCase):
    def test_audio_duration_calculation(self):
        """测试生成的音频时长计算是否准确"""
        # 测试WAV格式
        duration = 10.0
        wav_bytes = generate_noise_audio_bytes(duration_seconds=duration)
        calculated_duration = get_audio_duration(wav_bytes)
        self.assertEqual(calculated_duration, duration)

        # 测试MP3格式
        # 先生成WAV格式音频，然后转换为MP3
        wav_segment = AudioSegment.from_file(
            io.BytesIO(wav_bytes), format="wav")
        mp3_buffer = io.BytesIO()
        wav_segment.export(mp3_buffer, format="mp3")
        mp3_bytes = mp3_buffer.getvalue()
        mp3_buffer.close()

        # 计算MP3时长
        mp3_duration = get_audio_duration(mp3_bytes)
        self.assertEqual(mp3_duration, duration)

    def test_audio_slicing(self):
        """测试音频切片功能是否准确保留指定时间段的音频"""
        # 生成测试用的噪声音频
        total_duration = 5.0
        wav_bytes = generate_noise_audio_bytes(duration_seconds=total_duration)

        # 定义切片时间范围
        start_second = 1.0
        end_second = 3.0
        expected_duration = end_second - start_second

        # 测试WAV格式切片
        sliced_wav = slice_audio_bytes(
            wav_bytes, start_second=start_second, end_second=end_second)
        sliced_wav_duration = get_audio_duration(sliced_wav)
        self.assertEqual(sliced_wav_duration,
                         expected_duration)

        # 测试MP3格式切片
        # 先将WAV转换为MP3
        wav_segment = AudioSegment.from_file(
            io.BytesIO(wav_bytes), format="wav")
        mp3_buffer = io.BytesIO()
        wav_segment.export(mp3_buffer, format="mp3")
        mp3_bytes = mp3_buffer.getvalue()
        mp3_buffer.close()

        # 切片MP3
        sliced_mp3 = slice_audio_bytes(
            mp3_bytes, start_second=start_second, end_second=end_second)
        sliced_mp3_duration = get_audio_duration(sliced_mp3)
        self.assertEqual(sliced_mp3_duration, expected_duration)

    def test_audio_format_identification(self):
        """测试音频格式识别功能是否准确"""
        # 测试WAV格式
        wav_bytes = generate_noise_audio_bytes(duration_seconds=10)
        self.assertEqual(identify_audio_format(wav_bytes), 'wav')

        # 测试MP3格式
        wav_segment = AudioSegment.from_file(
            io.BytesIO(wav_bytes), format="wav")
        mp3_buffer = io.BytesIO()
        wav_segment.export(mp3_buffer, format="mp3")
        mp3_bytes = mp3_buffer.getvalue()
        mp3_buffer.close()

        self.assertEqual(identify_audio_format(mp3_bytes), 'mp3')

        # 测试其他格式（如果需要）

    def test_audio_concatenation(self):
        """测试音频拼接功能是否准确"""
        # 生成两个测试用的噪声音频
        duration = 5.0
        wav_bytes1 = generate_noise_audio_bytes(duration_seconds=duration)
        wav_bytes2 = generate_noise_audio_bytes(duration_seconds=duration)

        # 拼接音频
        concatenated_wav = concat_audio_bytes(
            [wav_bytes1, wav_bytes2], output_format="wav")
        concatenated_wav_duration = get_audio_duration(concatenated_wav)
        self.assertEqual(concatenated_wav_duration, duration * 2)

        # 测试MP3格式拼接
        # 将WAV转换为MP3
        wav_segment1 = AudioSegment.from_file(
            io.BytesIO(wav_bytes1), format="wav")
        wav_segment2 = AudioSegment.from_file(
            io.BytesIO(wav_bytes2), format="wav")

        mp3_buffer1 = io.BytesIO()
        mp3_buffer2 = io.BytesIO()
        wav_segment1.export(mp3_buffer1, format="mp3")
        wav_segment2.export(mp3_buffer2, format="mp3")

        mp3_bytes1 = mp3_buffer1.getvalue()
        mp3_bytes2 = mp3_buffer2.getvalue()
        mp3_buffer1.close()
        mp3_buffer2.close()

        # 拼接MP3音频
        concatenated_mp3 = concat_audio_bytes(
            [mp3_bytes1, mp3_bytes2], output_format="mp3")
        concatenated_mp3_duration = get_audio_duration(concatenated_mp3)

        # 验证拼接后的时长
        self.assertEqual(concatenated_mp3_duration, duration * 2)


if __name__ == "__main__":
    unittest.main()
