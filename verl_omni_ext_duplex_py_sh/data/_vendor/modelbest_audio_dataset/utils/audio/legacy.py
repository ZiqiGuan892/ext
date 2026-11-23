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


from modelbest_audio_dataset.utils.audio.schema import AudioFormat, AudioMetaData, AudioInfo


def convert_array_to_audio_bytes(
        audio_array: np.ndarray, sr: int,
        sample_width: int = 4, output_format: str = "wav") -> bytes:
    """
    将 NumPy 数组转换为音频字节流。

    Args:
        audio_array (np.ndarray): 音频数组，形状为 (C, T)，
                                C 是通道数（1 或 2），T 是采样点数。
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
            f"Unsupported audio array dtype: {audio_array.dtype}, "
            f"supported dtypes: np.float16, np.float32, np.float64"
        )

    # 根据 sample_width 转换数据类型并规范化
    max_val = {1: 127, 2: 32767, 4: 2147483647}[sample_width]
    audio_array = np.clip(audio_array, -1.0, 1.0)  # 限制在 [-1, 1]
    int_audio = (
        audio_array * max_val).astype({1: np.int8, 2: np.int16, 4: np.int32}[sample_width])

    # 转置为 (T, C)，并转换为字节流
    audio_bytes_data = int_audio.T.flatten().tobytes()

    # 使用 pydub 的 AudioSegment 创建音频段
    audio_segment = AudioSegment(
        data=audio_bytes_data,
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


def convert_to_wav(audio_bytes: bytes) -> bytes:
    """
    将任意格式的音频（如 MP3）转换为 WAV 字节流。
    """
    return convert_bytes_to_format(audio_bytes, "wav")


def convert_bytes_to_format(
        audio_bytes: bytes, output_format: str,
        bitrate: Optional[str] = None) -> bytes:
    """
    Convert audio bytes to the specified format with a specified bitrate.

    Parameters:
    audio_bytes (bytes): The audio data in bytes.
    output_format (str): The target format (e.g., "wav", "mp3").
    bitrate (str): The target bitrate for MP3 (default is "192k").

    Returns:
    bytes: The audio data in the target format.
    """
    audio_bytes_io = io.BytesIO(audio_bytes)
    try:
        audio_segment = AudioSegment.from_file(audio_bytes_io)
    except CouldntDecodeError as e:
        raise ValueError("Unsupported or corrupted audio format.") from e

    output_io = io.BytesIO()
    if output_format == "mp3":
        audio_segment.export(output_io, format=output_format, bitrate=bitrate)
    elif output_format == "wma":
        if bitrate is None:
            audio_segment.export(
                output_io, format="asf", parameters=["-c:a", "wmav2"])
        else:
            audio_segment.export(
                output_io, format="asf",
                parameters=["-c:a", "wmav2", "-b:a", bitrate])
    else:
        audio_segment.export(output_io, format=output_format)
    output_bytes = output_io.getvalue()
    output_io.close()
    return output_bytes


def get_audio_array(audio_bytes: bytes, sr: Optional[int] = None, mono: bool = True) -> Tuple[np.ndarray, int]:
    """
    将音频字节解码为 NumPy 数组，返回统一形状为 (C, T)。

    - 当 mono=True 时，返回形状 (1, T)
    - 当 mono=False 时，返回形状 (C, T)，单通道文件也规范化为 (1, T)

    参数:
        audio_bytes: 音频字节
        sr: 目标采样率；为 None 则保持原采样率
        mono: 是否转为单声道

    返回:
        (audio_array, sample_rate): 形状为 (C, T) 的数组与采样率
    """
    audio_bytes_io = io.BytesIO(audio_bytes)
    if sr is None:
        audio_array, ret_sr = librosa.load(audio_bytes_io, sr=None, mono=mono)
    else:
        audio_array, ret_sr = librosa.load(audio_bytes_io, sr=sr, mono=mono)
    audio_bytes_io.close()

    # librosa 在 mono=True 时通常返回 1D (T,)，这里统一整理为 (C, T)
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
    # 最大绝对值（如 16-bit 是 32768）
    max_val = float(2 ** (bit_depth - 1))

    # 将样本值归一化到 [-1.0, 1.0]
    normalized_audio_array = audio_array / max_val
    audio_bytes_io.close()
    return normalized_audio_array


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
    一个统一的接口，用于从音频字节流中提取元数据。

    它首先识别音频格式，然后调用特定于格式的解析器。
    目前主要针对WAV格式进行了优化，可以高效地从文件头解析信息。

    Args:
        audio_bytes (bytes): 音频文件的字节数据。

    Returns:
        AudioInfo: 一个包含所有可用元数据的标准化对象。

    Raises:
        ValueError: 如果音频格式不是 'wav' 或无法解析。
    """
    audio_format = identify_audio_format(audio_bytes)
    if audio_format == AudioFormat.WAV:
        try:
            with io.BytesIO(audio_bytes) as wav_io:
                with wave.open(wav_io, 'rb') as wav_file:
                    sample_rate = wav_file.getframerate()
                    num_channels = wav_file.getnchannels()
                    sampwidth = wav_file.getsampwidth()

                    block_align = num_channels * sampwidth
                    if block_align == 0:
                        num_frames = 0
                    else:
                        data_chunk_pos = audio_bytes.find(b'data')
                        if data_chunk_pos == -1:
                            raise ValueError("无法在WAV字节流中找到 'data' 块。")

                        header_size = data_chunk_pos + 8
                        actual_data_size = len(audio_bytes) - header_size
                        num_frames = actual_data_size // block_align

                    duration = num_frames / sample_rate if sample_rate > 0 else 0.0

                    return AudioInfo(
                        duration_s=duration,
                        sample_rate=sample_rate,
                        channels=num_channels,
                        format=audio_format,
                    )
        except wave.Error as e:
            # wave 模块不支持某些 WAV 格式（如 WAVE_FORMAT_EXTENSIBLE，format code 65534）
            # fallback 到 soundfile
            if "unknown format" in str(e):
                try:
                    import soundfile as sf
                    with io.BytesIO(audio_bytes) as wav_io:
                        info = sf.info(wav_io)
                        return AudioInfo(
                            duration_s=info.duration,
                            sample_rate=info.samplerate,
                            channels=info.channels,
                            format=audio_format,
                        )
                except ImportError:
                    raise ValueError(
                        f"解析WAV字节流失败: {e}。"
                        "此 WAV 文件使用扩展格式（如 24-bit WAVE_FORMAT_EXTENSIBLE），"
                        "需要安装 soundfile: pip install soundfile"
                    ) from e
                except Exception as sf_e:
                    raise ValueError(
                        f"解析WAV字节流失败（soundfile fallback）: {sf_e}") from sf_e
            else:
                raise ValueError(f"解析WAV字节流失败: {e}") from e
        except ValueError as e:
            raise
    else:
        return _get_info_with_pydub(audio_bytes, audio_format)


def _get_info_with_pydub(
    audio_bytes: bytes, audio_format: AudioFormat
) -> AudioInfo:
    """
    使用pydub从音频字节中提取信息。
    """
    if not audio_bytes:
        raise ValueError("音频字节不能为空。")

    try:
        segment = AudioSegment.from_file(
            io.BytesIO(audio_bytes), format=audio_format.value
        )
        duration_s = len(segment) / 1000.0
        return AudioInfo(
            duration_s=duration_s,
            sample_rate=segment.frame_rate,
            channels=segment.channels,
            format=audio_format,
        )
    except Exception as e:
        raise ValueError(
            f"使用pydub解析格式为 '{audio_format.value}' 的音频字节流失败"
        ) from e


def get_audio_info_custom_from_file(file_path: Path) -> AudioInfo:
    """
    高效地从WAV文件路径提取元数据，仅读取文件头部分。

    此函数通过直接操作文件IO，避免将整个大文件读入内存，
    因此在处理大文件时比 get_audio_info_custom(file_path.read_bytes()) 更快。

    Args:
        file_path (Path): WAV文件的路径。

    Returns:
        AudioInfo: 一个包含所有可用元数据的标准化对象。

    Raises:
        ValueError: 如果文件不是有效的WAV格式。
    """
    audio_format = identify_audio_format_from_file(file_path)
    if audio_format == AudioFormat.WAV:
        try:
            with open(file_path, 'rb') as pcmfile:
                with wave.open(pcmfile, 'rb') as wav_file:
                    sample_rate = wav_file.getframerate()
                    num_channels = wav_file.getnchannels()
                    sampwidth = wav_file.getsampwidth()

                    header_size = pcmfile.tell()
                    total_size = os.fstat(pcmfile.fileno()).st_size
                    data_size = total_size - header_size

                    block_align = num_channels * sampwidth
                    if block_align == 0:
                        num_frames = 0
                    else:
                        num_frames = data_size // block_align

                    duration = num_frames / sample_rate if sample_rate > 0 else 0.0

                    return AudioInfo(
                        duration_s=duration,
                        sample_rate=sample_rate,
                        channels=num_channels,
                        format=AudioFormat.WAV,
                    )
        except (wave.Error, EOFError) as e:
            raise ValueError(f"解析WAV文件 {file_path} 失败: {e}") from e
    else:
        return _get_info_with_pydub_from_file(file_path, audio_format)


def _get_info_with_pydub_from_file(
    file_path: Path, audio_format: AudioFormat
) -> AudioInfo:
    """
    使用pydub从文件路径中提取信息。
    """
    try:
        segment = AudioSegment.from_file(file_path, format=audio_format.value)
        duration_s = len(segment) / 1000.0
        return AudioInfo(
            duration_s=duration_s,
            sample_rate=segment.frame_rate,
            channels=segment.channels,
            format=audio_format,
        )
    except Exception as e:
        raise ValueError(
            f"使用pydub解析文件 '{file_path}' (格式: {audio_format.value}) 失败"
        ) from e


def get_audio_info_torchaudio(source: Path | bytes) -> AudioInfo:
    """
    使用 torchaudio.info 获取元数据，并将其包装在统一的 AudioInfo 对象中。

    此函数依赖 torchaudio 的内置格式检测和解码能力，不做额外的格式推断。

    Args:
        source (Path | bytes): 音频文件的路径或字节流。

    Returns:
        AudioInfo: 一个包含所有可用元数据的标准化对象。
    """
    if isinstance(source, bytes):
        info = torchaudio.info(io.BytesIO(source))
    else:
        info = torchaudio.info(str(source))
    # 根据 torchaudio 的编码信息映射到我们的 AudioFormat 枚举
    # 参考: torchaudio._backend.common.AudioMetaData 的文档
    encoding_str = info.encoding.upper() if info.encoding else ""

    if encoding_str.startswith('PCM_'):
        # PCM_S, PCM_U, PCM_F 都映射到 WAV
        audio_format = AudioFormat.WAV
    elif encoding_str == 'FLAC':
        audio_format = AudioFormat.FLAC
    elif encoding_str == 'MP3':
        audio_format = AudioFormat.MP3
    elif encoding_str == 'VORBIS':
        audio_format = AudioFormat.OGG
    else:
        # 对于 ULAW, ALAW, AMR_WB, AMR_NB, OPUS, HTK, UNKNOWN 等
        # 我们映射为 UNKNOWN，因为它们不在我们的 AudioFormat 枚举中
        audio_format = AudioFormat.UNKNOWN

    # 不做任何额外兜底，保持对 torchaudio 行为的如实反映

    duration_s = info.num_frames / info.sample_rate if info.sample_rate > 0 else 0.0

    return AudioInfo(
        sample_rate=info.sample_rate,
        channels=info.num_channels,
        duration_s=duration_s,
        format=audio_format,
    )


def get_audio_segment_duration(audio_segment: AudioSegment) -> float:
    """
    Calculate the duration of an audio segment.
    """
    duration_ms = len(audio_segment)
    return duration_ms / 1000.0


def get_metadata_of_wav_bytes(audio_bytes: bytes) -> AudioMetaData:
    """
    获取WAV字节流的元数据（向后兼容版本）。

    此函数现在是 `get_audio_info_custom` 的一个包装器，
    用于确保与依赖旧 `AudioMetaData` 格式的代码的兼容性。
    """
    info = get_audio_info_custom(audio_bytes)
    return AudioMetaData(
        duration=info.duration_s or 0.0,
        sample_rate=info.sample_rate,
        channels=info.channels,
        path=None,
    )


def get_audio_duration(audio_bytes: bytes) -> float:
    """
    获取音频字节流的时长（秒）。

    这是一个向后兼容的函数。它通过调用新的统一接口 `get_audio_info_custom`
    来获取详细信息，然后只返回时长。

    Args:
        audio_bytes (bytes): 音频文件的字节数据。

    Returns:
        float: 音频时长（秒）。如果无法确定，则返回 0.0。
    """
    if not audio_bytes:
        return 0.0
    try:
        info = get_audio_info_custom(audio_bytes)
        return info.duration_s if info.duration_s is not None else 0.0
    except (ValueError, IndexError):
        # 捕获解析失败或字节流过短的错误
        return 0.0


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
    读取音频文件并返回字节数据。

    :param file_path: 音频文件的路径。
    :param output_format: 输出音频的格式（如 "wav", "mp3" 等）。
    :return: 音频的字节数据。
    """
    with open(file_path, 'rb') as f:
        audio_segment = AudioSegment.from_file(f)
        with io.BytesIO() as buffer:
            audio_segment.export(buffer, format=output_format)
            return buffer.getvalue()


def read_mp3_file_to_wav_bytes(mp3_file_path: str) -> bytes:
    """
    将MP3文件读取为WAV格式的字节流。
    """
    with open(mp3_file_path, 'rb') as f:
        audio_segment = AudioSegment.from_file(f)
        with io.BytesIO() as buffer:
            audio_segment.export(buffer, format="wav")
            return buffer.getvalue()


def read_file_to_audio_segment(file_path: str) -> AudioSegment:
    """
    从文件读取并返回一个AudioSegment对象。
    """
    with open(file_path, 'rb') as f:
        return AudioSegment.from_file(f)


def save_bytes_to_mp3(audio_bytes: bytes, output_path: str) -> None:
    """
    将音频字节数据保存为 MP3 文件。

    :param audio_bytes: 音频的字节数据。任意类型
    :param output_path: 保存的文件路径。
    """
    with io.BytesIO(audio_bytes) as audio_bytes_io:
        audio_segment = AudioSegment.from_file(audio_bytes_io)
        with io.BytesIO() as buffer:
            audio_segment.export(buffer, format="mp3")
            with open(output_path, 'wb') as f:
                f.write(buffer.getvalue())


def save_bytes(audio_bytes: bytes, output_path: str, output_format: str = "wav") -> None:
    """
    将音频字节数据保存为指定格式的文件。

    :param audio_bytes: 音频的字节数据。
    :param output_path: 保存的文件路径。
    :param output_format: 保存的文件格式（如 "wav", "mp3" 等）。
    """
    input_format = identify_audio_format(audio_bytes)
    if input_format.value == output_format:
        with open(output_path, "wb") as f:
            f.write(audio_bytes)
        return

    with io.BytesIO(audio_bytes) as audio_bytes_io:
        audio_segment = AudioSegment.from_file(
            audio_bytes_io, format=input_format.value)
        with io.BytesIO() as buffer:
            if output_format == 'wma':
                audio_segment.export(buffer, format="asf", parameters=[
                    "-c:a", "wmav2"])
            else:
                audio_segment.export(buffer, format=output_format)
            with open(output_path, 'wb') as f:
                f.write(buffer.getvalue())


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
        identified_format = identify_audio_format(audio_bytes)
        audio_segment = AudioSegment.from_file(
            io.BytesIO(audio_bytes), format=identified_format.value)
        # 拼接到总音频中
        combined_audio += audio_segment

    # 将拼接后的音频转换为字节流
    output_io = io.BytesIO()
    combined_audio.export(output_io, format=output_format)

    audio_bytes = output_io.getvalue()
    output_io.close()
    return audio_bytes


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
    从音频片段中提取指定时间段的音频切片，并返回切片的字节数据。

    :param audio_segment: 原始音频片段。
    :param start_second: 切片开始的时间（秒）。
    :param end_second: 切片结束的时间（秒）。
    :param output_format: 输出音频的格式。
    :return: 切片后的音频字节数据。
    """
    # 根据秒数切片
    # 这里pydub内部会处理浮点数，不必要取整, 因此ignore类型检查
    sliced_audio = audio_segment[start_second *
                                 1000:end_second * 1000]  # type: ignore

    # 将切片转换回 bytes
    sliced_bytes_io = io.BytesIO()
    sliced_audio.export(sliced_bytes_io, format=output_format)
    audio_bytes = sliced_bytes_io.getvalue()
    sliced_bytes_io.close()
    return audio_bytes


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
    从音频字节中提取指定时间段的音频切片，并返回切片的字节数据。

    :param audio_bytes: 原始音频的字节数据。
    :param start_second: 切片开始的时间（秒）。
    :param end_second: 切片结束的时间（秒）。
    :param sample_width: 采样宽度（以字节为单位）。
    :param frame_rate: 音频的帧率。
    :param channels: 声道数。
    :return: 切片后的音频字节数据。
    """
    audio_segment = construct_audio_segment(audio_bytes)
    return slice_audio_segment(audio_segment, start_second, end_second)


def pad_audio_to_1s(audio_bytes: bytes, target_duration: float = 0.6, target_sample_rate: int = 16000) -> bytes:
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
    resampled_audio = librosa.resample(
        audio_array, orig_sr=orig_sr, target_sr=target_sr)

    return resampled_audio, target_sr


def trim_audio(audio_bytes: bytes, lowerbound: float = 5, upperbound: float = 10) -> bytes:
    with io.BytesIO(audio_bytes) as buf:
        audio, sr = librosa.load(buf, sr=None)
    audio_length_seconds = len(audio) / sr
    if audio_length_seconds <= lowerbound:
        return audio_bytes
    target_length_seconds = np.random.uniform(
        lowerbound, min(upperbound, audio_length_seconds))
    target_length_samples = int(target_length_seconds * sr)
    max_start_sample = len(audio) - target_length_samples
    start_sample = np.random.randint(0, max_start_sample + 1)
    end_sample = start_sample + target_length_samples
    trimmed_audio = audio[start_sample:end_sample]
    with io.BytesIO() as output_buffer:
        sf.write(output_buffer, trimmed_audio, sr, format='WAV')
        trimmed_audio_bytes = output_buffer.getvalue()
    return trimmed_audio_bytes


def slice_audio_per_window(audio_bytes: Union[bytes, AudioSegment],
                           window_duration: float = 30) -> List[bytes]:
    """
    将音频按window_duration进行切片，返回切片后的音频列表
    """
    input_audio_list = []
    if isinstance(audio_bytes, bytes):
        raw_audio_segment = construct_audio_segment(audio_bytes)
        duration = get_audio_duration(audio_bytes)
    else:
        raw_audio_segment = audio_bytes
        duration = len(raw_audio_segment) / 1000.0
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
    start_time = 0.0
    while start_time < duration:
        end_time = min(start_time + window_duration, duration)
        audio_segment = slice_audio_segment(
            raw_audio_segment, start_time, end_time)
        input_audio_list.append(audio_segment)
        start_time += window_duration
    return input_audio_list
