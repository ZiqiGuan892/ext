"""
文件名: legacy.py
描述: 包含所有待废弃的旧版音频处理函数。
这些函数将被保留以实现后向兼容，但其内部实现会逐步重构为调用新的 LazyAudio API。
新的代码不应该再使用此模块中的任何函数。
"""
from __future__ import annotations

import io
from typing import List, Union, Optional, Tuple
from pathlib import Path
import os
import wave
import math

import librosa
import numpy as np
import soundfile as sf  # type: ignore
# [data-audio migration - Plan C] torchaudio 顶层 import 在 msadapter 下会崩
# （加载 C++ 原生库 libtorchaudio）。改为惰性代理：import 期零副作用，
# 真正调用 torchaudio 功能时才导入并抛清晰错误。见
# docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md（方案 C）。
from minicpmo_lazy_torchaudio import torchaudio
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
# [data-audio migration - Plan C] 原为 `from torchaudio import AudioMetaData as
# TorchaudioAudioMetaData` —— 全树扫描确认该名字**从未被使用**（dead import），
# 且它会在 import 期触发 torchaudio 加载而崩。直接移除，不影响任何逻辑。

import warnings
import torch

from modelbest_audio_dataset.utils.audio.lazy_audio import LazyAudio
from modelbest_audio_dataset.utils.audio.schema import AudioFormat, AudioMetaData, AudioInfo
from modelbest_audio_dataset.utils.audio.internal.operators.mp3_info_parser import get_mp3_info_fast_from_bytes, get_mp3_info_fast_from_file


def convert_array_to_audio_bytes(
        audio_array: np.ndarray, sr: int,
        sample_width: int = 4, output_format: str = "wav") -> bytes:
    """
    [DEPRECATED] 将 NumPy 数组转换为音频字节流。

    .. deprecated:: 0.1.0
        此函数已被废弃，并将在未来版本中移除。
        请使用 `LazyAudio.from_tensor(torch.from_numpy(audio_array), sr).get_wav_bytes()` 代替。

    Args:
        audio_array (np.ndarray): 音频数组。
        sr (int): 采样率。
        sample_width (int): (已忽略) 采样宽度。
        output_format (str): (部分支持) 输出格式。目前主要支持 'wav'。

    Returns:
        bytes: 音频数据的字节流。
    """
    warnings.warn(
        "convert_array_to_audio_bytes is deprecated and will be removed in a future version. "
        "Use `LazyAudio.from_tensor(torch.from_numpy(audio_array), sr).get_wav_bytes()` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if output_format != "wav":
        # The new API can be extended to support this, but for now, we focus on WAV
        # which is the most common use case for this legacy function.
        raise NotImplementedError(
            f"Conversion to '{output_format}' from array is not yet refactored in the new API. "
            "Please use the old implementation if needed, or contribute to its refactoring."
        )

    # The old function assumed float arrays. The new API works with Tensors.
    tensor = torch.from_numpy(audio_array)

    # Ensure tensor is float
    if not torch.is_floating_point(tensor):
        tensor = tensor.float()  # Convert to float

    lazy_audio = LazyAudio.from_tensor(tensor, sr)
    return lazy_audio.get_wav_bytes()


def convert_array_to_audio_bytes_soundfile(audio_array: np.ndarray, sr: int) -> bytes:
    """
    [DEPRECATED] 使用 soundfile 将 WAV 数组转换为音频字节流。

    .. deprecated:: 0.1.0
        此函数已被废弃，并将在未来版本中移除。
        请使用 `LazyAudio.from_tensor(torch.from_numpy(audio_array), sr).get_wav_bytes()` 代替。
        新 API 会自动选择包括 soundfile 在内的最佳后端。
    """
    warnings.warn(
        "convert_array_to_audio_bytes_soundfile is deprecated and will be removed in a future version. "
        "Use `LazyAudio.from_tensor(torch.from_numpy(audio_array), sr).get_wav_bytes()` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    # The underlying implementation of LazyAudio may use soundfile if it's benchmarked as the fastest.
    tensor = torch.from_numpy(audio_array)
    if not torch.is_floating_point(tensor):
        tensor = tensor.float()

    lazy_audio = LazyAudio.from_tensor(tensor, sr)
    return lazy_audio.get_wav_bytes()


def convert_to_wav(audio_bytes: bytes) -> bytes:
    """
    [DEPRECATED] 将任意格式的音频（如 MP3）转换为 WAV 字节流。

    .. deprecated:: 0.1.0
        此函数已被废弃，并将在未来版本中移除。
        请使用 `LazyAudio.from_bytes(audio_bytes).get_wav_bytes()` 代替。
    """
    warnings.warn(
        "convert_to_wav is deprecated and will be removed in a future version. "
        "Use `LazyAudio.from_bytes(audio_bytes).get_wav_bytes()` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return LazyAudio.from_bytes(audio_bytes).get_wav_bytes()


def convert_bytes_to_format(
        audio_bytes: bytes, output_format: str,
        bitrate: Optional[str] = None) -> bytes:
    """
    [DEPRECATED] Convert audio bytes to the specified format.

    .. deprecated:: 0.1.0
        此函数已被废弃。对于 WAV 输出，请使用 `LazyAudio.from_bytes(audio_bytes).get_wav_bytes()`。
        对其他格式的支持将在新 API 中提供。
    """
    warnings.warn(
        "convert_bytes_to_format is deprecated and will be removed in a future version. "
        "For WAV output, use `LazyAudio.from_bytes(audio_bytes).get_wav_bytes()`. "
        "Support for other formats in the new API is forthcoming.",
        DeprecationWarning,
        stacklevel=2,
    )

    if output_format.lower() == "wav":
        return LazyAudio.from_bytes(audio_bytes).get_wav_bytes()

    # --- Legacy implementation for other formats ---
    audio_bytes_io = io.BytesIO(audio_bytes)
    try:
        audio_segment = AudioSegment.from_file(audio_bytes_io)
    except CouldntDecodeError as e:
        raise ValueError("Unsupported or corrupted audio format.") from e

    output_io = io.BytesIO()
    # Note: Special handling for 'wma' might be needed if it uses different params
    # For now, we use a simple export.
    if output_format.lower() == "mp3" and bitrate:
        audio_segment.export(output_io, format=output_format, bitrate=bitrate)
    else:
        audio_segment.export(output_io, format=output_format)

    output_bytes = output_io.getvalue()
    output_io.close()
    return output_bytes


def get_audio_array(audio_bytes: bytes, sr: Optional[int] = None, mono: bool = True) -> Tuple[np.ndarray, int]:
    """
    [DEPRECATED] Convert audio bytes to a numpy array.

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio` 的链式调用代替，例如：
        `lazy_audio = LazyAudio.from_bytes(audio_bytes)`
        `resampled = lazy_audio.resample(sr)`
        `numpy_array = resampled.get_numpy()`

    Args:
        audio_bytes (bytes): The audio data in bytes.
        sr (int, optional): The target sample rate. Defaults to None (no resampling).
        mono (bool): Whether to convert to mono. Defaults to True.

    Returns:
        Tuple[np.ndarray, int]: A tuple containing the audio array and its sample rate.
    """
    warnings.warn(
        "get_audio_array is deprecated and will be removed in a future version. "
        "Please use the `LazyAudio` API directly for more control.",
        DeprecationWarning,
        stacklevel=2,
    )

    lazy_audio = LazyAudio.from_bytes(audio_bytes)

    if mono:
        lazy_audio = lazy_audio.to_mono()

    if sr is not None:
        lazy_audio = lazy_audio.resample(sr)

    audio_tensor = lazy_audio.get_tensor()
    return audio_tensor.data.numpy(), audio_tensor.sr


def get_audio_array_using_pydub(audio_bytes: bytes) -> np.ndarray:
    """
    [DEPRECATED] Convert audio bytes to a numpy array.

    .. deprecated:: 0.1.0
        此函数已被废弃，功能与 `get_audio_array` 完全重叠。
        请直接使用 `get_audio_array(audio_bytes)[0]` 或新的 `LazyAudio` API。
    """
    warnings.warn(
        "get_audio_array_using_pydub is deprecated and is functionally identical to get_audio_array. "
        "It will be removed in a future version.",
        DeprecationWarning,
        stacklevel=2,
    )
    # This function is now just a wrapper around the refactored get_audio_array.
    audio_array, _ = get_audio_array(audio_bytes, sr=None, mono=True)
    return audio_array


# 优先使用 sox_io 后端（如果可用），其对 MP3 的支持更好
# [data-audio migration - Plan C] 这是一次 torchaudio **能力探测**（原意：拿不到就
# 用空列表降级）。惰性代理在 torchaudio 不可用时抛 ImportError（而非 AttributeError），
# getattr 的 default 不会兜住，会让整个模块 import 失败。这里显式 try/except 兜底，
# **完全保留原意**：torchaudio 不可用 → 后端列表为空 → 不设 sox_io 后端。
try:
    _available_backends: list[str] = getattr(
        torchaudio, 'list_audio_backends', lambda: [])()
except ImportError:
    _available_backends: list[str] = []
if 'sox_io' in _available_backends:
    torchaudio.set_audio_backend('sox_io')


def get_audio_info_custom(audio_bytes: bytes) -> AudioInfo:
    """
    [DEPRECATED] 一个统一的接口，用于从音频字节流中提取元数据。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_bytes(audio_bytes).metadata`。
    """
    warnings.warn(
        "get_audio_info_custom is deprecated. Use `LazyAudio.from_bytes(audio_bytes).metadata` instead.",
        DeprecationWarning,
        stacklevel=2
    )
    # The new API provides metadata directly. We create a LazyAudio object
    # which will efficiently read the header, and then we access its metadata.
    lazy_audio = LazyAudio.from_bytes(audio_bytes)
    metadata = lazy_audio.metadata

    # We need to identify the format for the legacy AudioInfo object.
    # The new API doesn't prioritize format identification in the same way,
    # so we do it here for compatibility.
    audio_format = identify_audio_format(audio_bytes)

    return AudioInfo(
        sample_rate=metadata.sample_rate,
        channels=metadata.channels,
        duration_s=metadata.duration,
        format=audio_format,
    )


def _get_info_with_pydub(
    audio_bytes: bytes, audio_format: AudioFormat
) -> AudioInfo:
    """[INTERNAL & DEPRECATED] This function is now obsolete."""
    # This was a helper for the old get_audio_info_custom.
    # Its logic is now superseded by LazyAudio's metadata capabilities.
    # We can point it to the new implementation.
    return get_audio_info_custom(audio_bytes)


def get_audio_info_custom_from_file(file_path: Path) -> AudioInfo:
    """
    [DEPRECATED] 高效地从文件路径提取元数据。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_path(file_path).metadata`。
    """
    warnings.warn(
        "get_audio_info_custom_from_file is deprecated. Use `LazyAudio.from_path(file_path).metadata` instead.",
        DeprecationWarning,
        stacklevel=2
    )
    lazy_audio = LazyAudio.from_path(file_path)
    metadata = lazy_audio.metadata

    # For backward compatibility, we still identify the format.
    # This might involve reading the file header again, but this is acceptable for a legacy function.
    audio_format = identify_audio_format_from_file(file_path)

    return AudioInfo(
        sample_rate=metadata.sample_rate,
        channels=metadata.channels,
        duration_s=metadata.duration,
        format=audio_format,
    )


def _get_info_with_pydub_from_file(
    file_path: Path, audio_format: AudioFormat
) -> AudioInfo:
    """[INTERNAL & DEPRECATED] This function is now obsolete."""
    return get_audio_info_custom_from_file(file_path)


def get_audio_info_torchaudio(source: Path | bytes) -> AudioInfo:
    """
    [DEPRECATED] 使用 torchaudio.info 获取元数据。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_bytes()` 或 `LazyAudio.from_path()`。
        新 API 会自动选择包括 torchaudio 在内的最佳后端。
    """
    warnings.warn(
        "get_audio_info_torchaudio is deprecated. Use `LazyAudio` API instead.",
        DeprecationWarning,
        stacklevel=2
    )
    if isinstance(source, Path):
        return get_audio_info_custom_from_file(source)
    else:
        return get_audio_info_custom(source)


def get_audio_segment_duration(audio_segment: AudioSegment) -> float:
    """
    [DEPRECATED] Calculate the duration of an audio segment.

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_pydub(audio_segment).metadata.duration`。
    """
    warnings.warn(
        "get_audio_segment_duration is deprecated. Use `LazyAudio.from_pydub(audio_segment).metadata.duration` instead.",
        DeprecationWarning,
        stacklevel=2
    )
    return LazyAudio.from_pydub(audio_segment).metadata.duration


def get_metadata_of_wav_bytes(audio_bytes: bytes) -> AudioMetaData:
    """
    [DEPRECATED] 获取WAV字节流的元数据。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_bytes(audio_bytes).metadata`。
    """
    warnings.warn(
        "get_metadata_of_wav_bytes is deprecated. Use `LazyAudio.from_bytes(audio_bytes).metadata` instead.",
        DeprecationWarning,
        stacklevel=2
    )
    return LazyAudio.from_bytes(audio_bytes).metadata


def get_audio_duration(audio_bytes: bytes) -> float:
    """
    [DEPRECATED] 获取音频字节流的时长（秒）。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_bytes(audio_bytes).metadata.duration`。
    """
    warnings.warn(
        "get_audio_duration is deprecated. Use `LazyAudio.from_bytes(audio_bytes).metadata.duration` instead.",
        DeprecationWarning,
        stacklevel=2
    )
    return LazyAudio.from_bytes(audio_bytes).metadata.duration


# pylint: disable=too-many-return-statements
def identify_audio_format(audio_bytes: bytes) -> AudioFormat:
    """
    通过检查文件头中的魔法数字（magic numbers）来识别音频文件的格式。

    Args:
        audio_bytes (bytes): 音频文件的字节数据。

    Returns:
        str: 音频的格式（如 'wav', 'mp3' 等），如果无法识别则返回 'Unknown format'。
    """
    # WAV 文件的标识符是 "RIFF" 和 "WAVE"
    if audio_bytes[:4] == b'RIFF' and audio_bytes[8:12] == b'WAVE':
        return AudioFormat.WAV

    # MP3 can start with ID3 or a frame sync header
    if audio_bytes.startswith(b'ID3') or \
       audio_bytes.startswith(b'\xFF\xFB') or \
       audio_bytes.startswith(b'\xFF\xF3'):
        return AudioFormat.MP3

    # OGG 文件的标识符是 "OggS"
    if audio_bytes.startswith(b'OggS'):
        return AudioFormat.OGG

    # FLAC 文件的标识符是 "fLaC"
    if audio_bytes.startswith(b'fLaC'):
        return AudioFormat.FLAC

    # AAC (ADTS) 文件的同步字是12个1 (0xFFF)，并且 layer 字段是 00
    # 这意味着第一个字节是 0xFF，第二个字节是 0b1111X00X (例如 0xFFF1 for MPEG-4, 0xFFF9 for MPEG-2)
    # 通过掩码 0xF6 (11110110) 可以检查这些固定位
    if len(audio_bytes) > 1 and audio_bytes[0] == 0xFF and (
            audio_bytes[1] & 0xF6) == 0xF0:
        return AudioFormat.AAC

    # WMA 文件通常封装在 ASF (Advanced Systems Format) 容器中，其标识符是
    # 30 26 B2 75 8E 66 CF 11 A6 D9 00 AA 00 62 CE 6C
    if audio_bytes.startswith(
            b'\x30\x26\xb2\x75\x8e\x66\xcf\x11'
            b'\xa6\xd9\x00\xaa\x00\x62\xce\x6c'):
        return AudioFormat.WMA

    # APE 文件的标识符是 "APETAGEX"
    if audio_bytes.startswith(b'APETAGEX'):
        return AudioFormat.APE

    # 其他格式可以继续添加...

    return AudioFormat.UNKNOWN


def identify_audio_format_from_file(file_path: Path | str) -> AudioFormat:
    """
    通过从文件头部读取少量字节来识别音频格式，从而避免读取整个文件。

    Args:
        file_path (Path | str): 音频文件的路径。

    Returns:
        AudioFormat: 检测到的音频格式。
    """
    # 读取32个字节足以识别所有支持的格式。
    # - WAV 需要 12 字节
    # - WMA 需要 16 字节
    # - 其他格式需要更少。
    try:
        with open(file_path, 'rb') as f:
            header = f.read(32)
        return identify_audio_format(header)
    except FileNotFoundError:
        return AudioFormat.UNKNOWN
    except Exception:
        return AudioFormat.UNKNOWN


def read_audio_file_to_bytes(file_path: str, output_format: str = "wav") -> bytes:
    """
    [DEPRECATED] 读取音频文件并返回指定格式的字节数据。

    .. deprecated:: 0.1.0
        此函数已被废弃。对于 WAV，请使用 `LazyAudio.from_path(Path(file_path)).get_wav_bytes()`。
    """
    warnings.warn(
        "read_audio_file_to_bytes is deprecated. For WAV output, use `LazyAudio.from_path(Path(file_path)).get_wav_bytes()`.",
        DeprecationWarning,
        stacklevel=2
    )
    if output_format.lower() != 'wav':
        raise NotImplementedError(
            "Refactored version currently only supports WAV output.")

    return LazyAudio.from_path(Path(file_path)).get_wav_bytes()


def read_mp3_file_to_wav_bytes(mp3_file_path: str) -> bytes:
    """
    [DEPRECATED] 将MP3文件读取为WAV格式的字节流。

     .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_path(Path(mp3_file_path)).get_wav_bytes()`。
    """
    warnings.warn(
        "read_mp3_file_to_wav_bytes is deprecated. Use `LazyAudio.from_path(Path(mp3_file_path)).get_wav_bytes()` instead.",
        DeprecationWarning,
        stacklevel=2
    )
    return LazyAudio.from_path(Path(mp3_file_path)).get_wav_bytes()


def read_file_to_audio_segment(file_path: str) -> AudioSegment:
    """
    [DEPRECATED] 从文件读取并返回一个AudioSegment对象。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_path(Path(file_path)).get_pydub_segment()`。
    """
    warnings.warn(
        "read_file_to_audio_segment is deprecated. Use `LazyAudio.from_path(Path(file_path)).get_pydub_segment()` instead.",
        DeprecationWarning,
        stacklevel=2
    )
    return LazyAudio.from_path(Path(file_path)).get_pydub_segment()


def save_bytes_to_mp3(audio_bytes: bytes, output_path: str) -> None:
    """
    [DEPRECATED] 将音频字节数据保存为 MP3 文件。

    .. deprecated:: 0.1.0
        此函数已被废弃。新的 `LazyAudio` API 将会提供 `.save()` 方法。
        在此之前，请暂时继续使用此函数或手动处理。
    """
    warnings.warn(
        "save_bytes_to_mp3 is deprecated and will be replaced by a LazyAudio.save() method in the future.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Retain old implementation until LazyAudio.save() is available
    save_bytes(audio_bytes, output_path, output_format="mp3")


def save_bytes(audio_bytes: bytes, output_path: str, output_format: str = "wav") -> None:
    """
    [DEPRECATED] 将音频字节数据保存为指定格式的文件。

    .. deprecated:: 0.1.0
        此函数已被废弃。新的 `LazyAudio` API 将会提供 `.save()` 方法。
    """
    warnings.warn(
        "save_bytes is deprecated and will be replaced by a LazyAudio.save() method in the future.",
        DeprecationWarning,
        stacklevel=2,
    )

    if output_format.lower() == "wav":
        wav_bytes = LazyAudio.from_bytes(audio_bytes).get_wav_bytes()
        with open(output_path, "wb") as f:
            f.write(wav_bytes)
        return

    # --- Legacy implementation for other formats ---
    input_format = identify_audio_format(audio_bytes)
    if input_format.value == output_format:
        with open(output_path, "wb") as f:
            f.write(audio_bytes)
        return

    with io.BytesIO(audio_bytes) as audio_bytes_io:
        audio_segment = AudioSegment.from_file(
            audio_bytes_io, format=input_format.value if input_format != AudioFormat.UNKNOWN else None)
        with io.BytesIO() as buffer:
            if output_format.lower() == 'mp3':
                audio_segment.export(buffer, format=output_format)
            else:
                audio_segment.export(buffer, format=output_format)
            with open(output_path, 'wb') as f:
                f.write(buffer.getvalue())


def construct_audio_segment(audio_bytes: bytes) -> AudioSegment:
    """
    [DEPRECATED] 将音频字节数据转换为 AudioSegment 对象。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_bytes(audio_bytes).get_pydub_segment()`。
    """
    warnings.warn(
        "construct_audio_segment is deprecated. Use `LazyAudio.from_bytes(audio_bytes).get_pydub_segment()` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return LazyAudio.from_bytes(audio_bytes).get_pydub_segment()


def concat_audio_bytes(audio_bytes_list: List[bytes], output_format: str = "wav") -> bytes:
    """
    [DEPRECATED] 将多个音频字节流拼接为一个音频字节流。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio` 的 `concat` 方法。
    """
    warnings.warn(
        "concat_audio_bytes is deprecated. Use the `LazyAudio.concat()` method instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    if not audio_bytes_list:
        return b''

    if output_format.lower() != 'wav':
        raise NotImplementedError(
            "Refactored version currently only supports WAV output.")

    lazy_audios = [LazyAudio.from_bytes(b) for b in audio_bytes_list]

    # Ensure all audios have the same sample rate before concatenation
    first_sr_opt = lazy_audios[0].metadata.sample_rate
    if first_sr_opt is None:
        # 理论上不会发生；兜底以满足类型与健壮性
        first_sr = lazy_audios[0].get_tensor().sr
    else:
        first_sr = first_sr_opt
    resampled_audios = [
        audio.resample(
            first_sr) if audio.metadata.sample_rate != first_sr else audio
        for audio in lazy_audios
    ]

    combined = resampled_audios[0]
    for i in range(1, len(resampled_audios)):
        combined = combined.concat(resampled_audios[i])

    return combined.get_wav_bytes()


def generate_noise_audio_bytes(duration_seconds: float = 5, sample_rate: int = 44100) -> bytes:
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
        # pylint: disable=no-member
        noise_file.setnchannels(1)  # Mono audio
        noise_file.setsampwidth(2)  # 2 bytes per sample (16 bits)
        noise_file.setframerate(sample_rate)
        noise_file.writeframes(noise_int16.tobytes())

    # Retrieve the WAV byte data
    audio_bytes = audio_buffer.getvalue()

    # Close the buffer
    audio_buffer.close()

    return audio_bytes


def slice_audio_segment(audio_segment: AudioSegment, start_second: float, end_second: float, output_format: str = "wav") -> bytes:
    """
    [DEPRECATED] 从音频片段中提取指定时间段的音频切片。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_pydub(audio_segment).slice(...)`。
    """
    warnings.warn(
        "slice_audio_segment is deprecated. Use `LazyAudio.from_pydub(audio_segment).slice(...)` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if output_format.lower() != 'wav':
        raise NotImplementedError(
            "Refactored version currently only supports WAV output.")

    lazy_audio = LazyAudio.from_pydub(audio_segment)
    sliced_audio = lazy_audio.slice(start_second, end_second)
    return sliced_audio.get_wav_bytes()


def slice_audio_bytes_use_librosa(
        audio_bytes: bytes, start_second: float, end_second: float,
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
    audio_array, _ = librosa.load(
        audio_bytes_io, sr=sample_rate,
        mono=True, offset=start_second,
        duration=end_second-start_second
    )
    audio_bytes_io.close()
    # 将切片转换回 bytes
    sliced_bytes_io = io.BytesIO()
    # write using soundfile
    sf.write(sliced_bytes_io, audio_array, sample_rate, format='wav')
    audio_bytes = sliced_bytes_io.getvalue()
    sliced_bytes_io.close()
    return audio_bytes


def slice_audio_bytes(audio_bytes: bytes, start_second: float, end_second: float) -> bytes:
    """
    [DEPRECATED] 从音频字节中提取指定时间段的音频切片。

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_bytes(audio_bytes).slice(...)`。
    """
    warnings.warn(
        "slice_audio_bytes is deprecated. Use `LazyAudio.from_bytes(audio_bytes).slice(...)` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    lazy_audio = LazyAudio.from_bytes(audio_bytes)
    sliced_audio = lazy_audio.slice(start_second, end_second)
    return sliced_audio.get_wav_bytes()


def pad_audio_to_1s(audio_bytes: bytes, target_duration: float = 0.6, target_sample_rate: int = 16000) -> bytes:
    """
    [DEPRECATED] 从输入的 WAV 字节流中读取音频数据并填充静音。

    .. deprecated:: 0.1.0
        此函数已被废弃。新的 `LazyAudio` API 可能会在未来版本中提供 `.pad()` 方法。
    """
    warnings.warn(
        "pad_audio_to_1s is deprecated. A `.pad()` method may be added to LazyAudio in the future.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Retain old implementation for now, as padding is not yet in the new API.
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
    [DEPRECATED] Resample audio data to the target sample rate.

    .. deprecated:: 0.1.0
        此函数已被废弃。请使用 `LazyAudio.from_bytes(audio_bytes).resample(target_sr).get_numpy()`。
    """
    warnings.warn(
        "resample_audio is deprecated. Use `LazyAudio.from_bytes(audio_bytes).resample(target_sr).get_numpy()` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    lazy_audio = LazyAudio.from_bytes(audio_bytes).resample(target_sr)
    audio_tensor = lazy_audio.get_tensor()
    return audio_tensor.data.numpy(), audio_tensor.sr


def trim_audio(audio_bytes: bytes, lowerbound: float = 5, upperbound: float = 10) -> bytes:
    """
    [DEPRECATED] Randomly trims audio to a length between lowerbound and upperbound seconds.

    .. deprecated:: 0.1.0
        此函数已被废弃。请直接使用 `LazyAudio` 和 `random` 模块实现。
    """
    warnings.warn(
        "trim_audio is deprecated. Please implement this logic directly using the `LazyAudio.slice()` method.",
        DeprecationWarning,
        stacklevel=2,
    )
    import random

    lazy_audio = LazyAudio.from_bytes(audio_bytes)
    duration = lazy_audio.metadata.duration

    if duration <= lowerbound:
        return audio_bytes

    target_duration = random.uniform(lowerbound, min(upperbound, duration))

    max_start_time = duration - target_duration
    start_time = random.uniform(0, max_start_time)
    end_time = start_time + target_duration

    return lazy_audio.slice(start_time, end_time).get_wav_bytes()


def slice_audio_per_window(audio_bytes: Union[bytes, AudioSegment],
                           window_duration: float = 30) -> List[bytes]:
    """
    [DEPRECATED] 将音频按window_duration进行切片，返回切片后的音频列表。

    .. deprecated:: 0.1.0
        此函数已被废弃。请直接使用 `LazyAudio` 和循环实现。
    """
    warnings.warn(
        "slice_audio_per_window is deprecated. Please implement this logic directly using `LazyAudio.slice()` in a loop.",
        DeprecationWarning,
        stacklevel=2,
    )

    if isinstance(audio_bytes, AudioSegment):
        lazy_audio = LazyAudio.from_pydub(audio_bytes)
    else:
        lazy_audio = LazyAudio.from_bytes(audio_bytes)

    duration = lazy_audio.metadata.duration
    if duration <= window_duration:
        return [lazy_audio.get_wav_bytes()]

    chunks = []
    start_time = 0.0
    while start_time < duration:
        end_time = min(start_time + window_duration, duration)
        # Avoid creating a tiny sliver at the end
        if end_time - start_time < 0.001:
            break
        chunk = lazy_audio.slice(start_time, end_time)
        chunks.append(chunk.get_wav_bytes())
        start_time += window_duration

    return chunks
