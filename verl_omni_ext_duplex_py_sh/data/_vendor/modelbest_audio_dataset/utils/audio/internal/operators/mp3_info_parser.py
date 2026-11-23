#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: mp3_info_parser.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-01-09
创建时间: 00:00:00
描述: 通过直接解析 MP3 帧头（不解码 PCM）来获取元数据/帧数；提供“快速（FAST）”与“精确（PRECISE）”两种模式。

模式对比（核心区别）：
- FAST（近似 O(1)）：
  - 定位首个有效帧 → 优先解析 Xing/Info 或 VBRI（若含 total_frames，可直接精确时长/帧数）；
  - 若无上述头，抽样若干位置比特率：
    - CBR：用首帧参数估算帧长与时长；
    - VBR：按平均码率估算时长；
  - 仅少量 I/O 与计算，速度极快；有头时精确，无头时为近似估算。
- PRECISE（O(n_frames) 但很快）：
  - 自首帧开始，逐帧仅读取 4 字节帧头并按帧长跳步遍历，统计 total_frames 与 samples_total；
  - 同时尝试解析 LAME Info Tag 的 gapless（enc_delay/enc_padding）；
  - 不解码，CPU 和 I/O 负担远小于完整解码，但与音频长度线性相关；名义帧累计样本精确，gapless 可通过属性换算“可听样本数/时长”。

可用 API（简要）：
- get_mp3_info_fast_from_bytes / get_mp3_info_fast_from_file → AudioInfo（FAST）
- get_mp3_info_precise_from_bytes / get_mp3_info_precise_from_file → AudioInfo（PRECISE）
- get_mp3_frame_count_fast → MP3FrameCountInfo（FAST；若有 total_frames 则 exact=True，否则估算）
- get_mp3_frame_count_precise → MP3FrameCountInfo（PRECISE；逐帧精确，含 gapless 原始元信息）

注意事项：
- 会自动跳过 ID3v2（文件头）与 ID3v1（文件尾）；
- Layer III 每帧采样点数与 MPEG 版本相关：MPEG-1 为 1152，MPEG-2/2.5 为 576；
- LAME gapless（如存在）通过 enc_delay/enc_padding 提供，可在 `MP3FrameCountInfo` 的属性中得到 `samples_gapless` 与 `gapless_duration_s`；
- FAST 模式有 VBR 头时可与解码器统计一致；若无头则为近似值；PRECISE 模式的名义值与帧累计一致，并可用 gapless 属性与 pydub/librosa 结果对齐。

对外时长/样本数统一策略：
- 推荐使用 `MP3FrameCountInfo.num_samples_per_channel` 与 `MP3FrameCountInfo.duration_s`；
- 若解析到 LAME gapless（encoder_delay/encoder_padding），则使用 gapless 校正后的样本数/时长；
- 若文件不含 gapless 元信息，则回退为名义样本数/时长（按帧累计），其效果与 librosa/pydub 的解码对齐；
- 若无法确定采样率，访问 `duration_s` 会抛出 ValueError（请先确保采样率可解析）。

使用示例：
>>> from pathlib import Path
>>> info = get_mp3_info_fast_from_file(Path('example.mp3'))
>>> print(info.sample_rate, info.channels, info.duration_s, info.format)
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional, Union
from enum import Enum

from modelbest_audio_dataset.utils.audio.schema import AudioFormat, AudioInfo, MP3FrameCountInfo


# MPEG版本映射
MPEG_VERSION_MAP = {
    0b00: "2.5",
    0b01: "reserved",
    0b10: "2",
    0b11: "1"
}

# Layer映射
LAYER_MAP = {
    0b00: "reserved",
    0b01: "III",
    0b10: "II",
    0b11: "I"
}

# 比特率表 (kbps) - [MPEG版本][Layer][比特率索引]
BITRATE_TABLE = {
    "1": {  # MPEG-1
        "I": [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0],
        "II": [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0],
        "III": [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0]
    },
    "2": {  # MPEG-2 & MPEG-2.5
        "I": [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0],
        "II": [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0],
        "III": [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0]
    },
    "2.5": {  # MPEG-2.5
        "I": [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0],
        "II": [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0],
        "III": [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0]
    }
}

# 采样率表 (Hz) - [MPEG版本][采样率索引]
SAMPLE_RATE_TABLE = {
    "1": [44100, 48000, 32000, 0],      # MPEG-1
    "2": [22050, 24000, 16000, 0],      # MPEG-2
    "2.5": [11025, 12000, 8000, 0]     # MPEG-2.5
}

# 每帧采样数
SAMPLES_PER_FRAME = {
    "I": 384,    # Layer I
    "II": 1152,  # Layer II
    # Layer III 在 MPEG-1 为 1152，在 MPEG-2/2.5 为 576；此处仅作默认值，具体在方法中按版本修正
    "III": 1152
}

# 声道模式
CHANNEL_MODE = {
    0b00: "Stereo",
    0b01: "Joint Stereo",
    0b10: "Dual Channel",
    0b11: "Mono"
}


class MP3FrameHeader:
    """MP3帧头解析结果"""

    def __init__(self, header_bytes: bytes):
        """
        解析MP3帧头

        Args:
            header_bytes: 4字节的帧头数据
        """
        if len(header_bytes) != 4:
            raise ValueError("MP3帧头必须是4字节")

        # 转换为32位整数 (大端序)
        header_int = struct.unpack('>I', header_bytes)[0]

        # 提取各个字段 (位序从左到右，从31到0)
        # bits 31-21 (11 bits)
        self.frame_sync = (header_int >> 21) & 0x7FF
        # bits 20-19 (2 bits)
        self.mpeg_version = (header_int >> 19) & 0x3
        # bits 18-17 (2 bits)
        self.layer = (header_int >> 17) & 0x3
        self.protection = (header_int >> 16) & 0x1          # bit 16 (1 bit)
        # bits 15-12 (4 bits)
        self.bitrate_index = (header_int >> 12) & 0xF
        self.sample_rate_index = (
            header_int >> 10) & 0x3   # bits 11-10 (2 bits)
        self.padding = (header_int >> 9) & 0x1              # bit 9 (1 bit)
        self.private = (header_int >> 8) & 0x1              # bit 8 (1 bit)
        self.channel_mode = (header_int >> 6) & 0x3         # bits 7-6 (2 bits)
        self.mode_extension = (header_int >> 4) & 0x3       # bits 5-4 (2 bits)
        self.copyright = (header_int >> 3) & 0x1            # bit 3 (1 bit)
        self.original = (header_int >> 2) & 0x1             # bit 2 (1 bit)
        self.emphasis = header_int & 0x3                    # bits 1-0 (2 bits)

    def is_valid(self) -> bool:
        """检查帧头是否有效"""
        # 检查帧同步字 (11位全为1)
        if self.frame_sync != 0x7FF:
            return False

        # 检查MPEG版本 (不能是reserved)
        if self.mpeg_version == 0b01:
            return False

        # 检查Layer (不能是reserved)
        if self.layer == 0b00:
            return False

        # 检查比特率索引 (不能是free或bad)
        if self.bitrate_index in [0x0, 0xF]:
            return False

        # 检查采样率索引 (不能是reserved)
        if self.sample_rate_index == 0b11:
            return False

        return True

    def get_mpeg_version(self) -> str:
        """获取MPEG版本字符串"""
        return MPEG_VERSION_MAP[self.mpeg_version]

    def get_layer(self) -> str:
        """获取Layer字符串"""
        return LAYER_MAP[self.layer]

    def get_bitrate(self) -> int:
        """获取比特率 (kbps)"""
        mpeg_version = self.get_mpeg_version()
        layer = self.get_layer()

        # MPEG-2.5使用MPEG-2的比特率表
        if mpeg_version == "2.5":
            mpeg_version = "2"

        return BITRATE_TABLE[mpeg_version][layer][self.bitrate_index]

    def get_sample_rate(self) -> int:
        """获取采样率 (Hz)"""
        mpeg_version = self.get_mpeg_version()
        return SAMPLE_RATE_TABLE[mpeg_version][self.sample_rate_index]

    def get_channels(self) -> int:
        """获取声道数"""
        return 1 if self.channel_mode == 0b11 else 2

    def get_frame_length(self) -> int:
        """计算帧长度 (字节)"""
        bitrate = self.get_bitrate() * 1000  # 转换为bps
        sample_rate = self.get_sample_rate()
        layer = self.get_layer()

        if layer == "I":
            # Layer I: FrameLength = (12 * BitRate / SampleRate + Padding) * 4
            return int((12 * bitrate // sample_rate + self.padding) * 4)
        elif layer == "II":
            # Layer II: 144
            return int(144 * bitrate // sample_rate + self.padding)
        else:  # Layer III
            # Layer III: MPEG-1 使用 144，MPEG-2/2.5 使用 72
            mpeg_version = self.get_mpeg_version()
            factor = 144 if mpeg_version == "1" else 72
            return int(factor * bitrate // sample_rate + self.padding)

    def get_samples_per_frame(self) -> int:
        """获取每帧采样数。

        注意：Layer III 的每帧采样数与 MPEG 版本有关：
        - MPEG-1: 1152
        - MPEG-2/2.5: 576
        """
        layer = self.get_layer()
        if layer == "III":
            mpeg_version = self.get_mpeg_version()
            if mpeg_version in {"2", "2.5"}:
                return 576
        return SAMPLES_PER_FRAME[layer]

    def get_side_info_size(self) -> int:
        """计算 Layer III 首帧 side info 大小（单位：字节）。

        该值用于定位紧随其后的 Xing/Info 头位置。
        规则参考：
        - MPEG-1: 立体声 32 字节，单声道 17 字节
        - MPEG-2/2.5: 立体声 17 字节，单声道 9 字节
        非 Layer III 时该值不适用，返回 0。
        """
        if self.get_layer() != "III":
            return 0
        is_mpeg1 = self.get_mpeg_version() == "1"
        is_mono = self.get_channels() == 1
        if is_mpeg1:
            return 17 if is_mono else 32
        return 9 if is_mono else 17


def find_mp3_frame_sync(data: bytes, start_offset: int = 0) -> Optional[int]:
    """
    寻找MP3帧同步字节

    Args:
        data: 要搜索的数据
        start_offset: 开始搜索的偏移量

    Returns:
        找到的帧同步位置，如果没找到返回None
    """
    # 寻找0xFF字节
    pos = start_offset
    while pos < len(data) - 1:
        if data[pos] == 0xFF:
            # 检查下一个字节的高3位是否为111 (即 >= 0xE0)
            if data[pos + 1] >= 0xE0:
                return pos
        pos += 1
    return None


def _read_from_source(source: Union[bytes, str, Path], offset: int, length: int) -> bytes:
    """从 bytes 或文件中读取指定位置的一段数据。

    Args:
        source: 输入字节或文件路径
        offset: 读取起始偏移
        length: 读取长度

    Returns:
        bytes: 读取到的数据（可能短于 length，如果越界或不可读则为空）。
    """
    if isinstance(source, (str, Path)):
        try:
            with open(source, 'rb') as f:
                f.seek(offset)
                return f.read(length)
        except Exception:
            return b""
    # bytes 情况
    if offset >= len(source):
        return b""
    return source[offset: offset + length]


def _maybe_read_tail(source: Union[bytes, str, Path], length: int) -> bytes:
    """读取文件或字节末尾的若干字节，用于检测 ID3v1。

    若 source 为 bytes，则直接截尾；若为文件，则从尾部 seek 读取。
    """
    if isinstance(source, (str, Path)):
        try:
            with open(source, 'rb') as f:
                try:
                    f.seek(-length, 2)
                except OSError:
                    f.seek(0)
                return f.read(length)
        except Exception:
            return b""
    # bytes
    return source[-length:]


def _detect_id3v1_size(source: Union[bytes, str, Path]) -> int:
    """检测并返回 ID3v1 标签大小（若存在则为 128，否则为 0）。"""
    tail = _maybe_read_tail(source, 128)
    if len(tail) >= 3 and tail[:3] == b'TAG':
        return 128
    return 0


def _parse_xing_or_info_total_frames(source: Union[bytes, str, Path], frame_abs_offset: int, header: MP3FrameHeader) -> Optional[int]:
    """尝试解析 Xing/Info 头中的总帧数。

    Xing/Info 头位于首帧头后，跨过 side info 的位置。
    返回总帧数，若解析失败返回 None。
    """
    side_info_size = header.get_side_info_size()
    if side_info_size <= 0:
        return None
    crc_skip = 0 if header.protection == 1 else 2
    xing_offset = frame_abs_offset + 4 + crc_skip + side_info_size
    blob = _read_from_source(source, xing_offset, 512)
    if len(blob) < 12:
        return None
    tag = blob[0:4]
    if tag not in (b'Xing', b'Info'):
        return None
    flags = struct.unpack('>I', blob[4:8])[0]
    has_frames = (flags & 0x01) != 0
    if not has_frames:
        return None
    total_frames = struct.unpack('>I', blob[8:12])[0]
    return total_frames if total_frames > 0 else None


def _parse_vbri_total_frames(source: Union[bytes, str, Path], frame_abs_offset: int) -> Optional[int]:
    """尝试解析 VBRI 头中的总帧数。

    VBRI 通常位于首帧头后 32 字节处。
    结构：'VBRI'(4) + version(2) + delay(2) + quality(2) + bytes(4) + frames(4) + ...
    """
    vbri_offset = frame_abs_offset + 4 + 32
    blob = _read_from_source(source, vbri_offset, 26)
    if len(blob) < 18:
        return None
    if blob[0:4] != b'VBRI':
        return None
    total_frames = struct.unpack('>I', blob[14:18])[0]
    return total_frames if total_frames > 0 else None


def _parse_lame_gapless(
    source: Union[bytes, str, Path],
    frame_abs_offset: int,
    header: MP3FrameHeader,
) -> tuple[Optional[int], Optional[int]]:
    """
    解析 LAME Info Tag 中的 gapless 信息（encoder delay 与 padding）。

    实现依据（业界通用资料）：
    - LAME Tag 紧随 Xing/Info 区域之后；
    - 其内部在偏移 0x15（十进制 21）处有 3 字节，包含 12-bit enc_delay 与 12-bit enc_padding；
      组合方式：value = (b0<<16)|(b1<<8)|b2，enc_delay = value>>12，enc_padding = value & 0xFFF。

    Returns:
        (encoder_delay, encoder_padding)，若无法解析则返回 (None, None)。
    """
    side_info_size = header.get_side_info_size()
    if side_info_size <= 0:
        return (None, None)
    crc_skip = 0 if header.protection == 1 else 2
    xing_offset = frame_abs_offset + 4 + crc_skip + side_info_size
    blob = _read_from_source(source, xing_offset, 1024)
    if len(blob) < 36:
        return (None, None)
    tag = blob[0:4]
    if tag not in (b"Xing", b"Info"):
        return (None, None)
    # 解析 Xing/Info flags 以确定可选字段长度，从而定位 LAME 开始位置
    flags = struct.unpack(">I", blob[4:8])[0]
    pos = 8
    if flags & 0x01:  # frames
        pos += 4
    if flags & 0x02:  # bytes
        pos += 4
    if flags & 0x04:  # toc
        pos += 100
    if flags & 0x08:  # quality
        pos += 4
    if pos + 32 > len(blob):
        return (None, None)
    # LAME/Lavc 版本字符串通常以 'LAME'/'Lavc' 开头（9字节版本串）
    # 在此我们放宽检查，不强制要求 LAME 签名，以兼容 ffmpeg
    lame_pos = pos
    enc_field_pos = lame_pos + 0x15
    if enc_field_pos + 3 > len(blob):
        return (None, None)
    b0, b1, b2 = blob[enc_field_pos: enc_field_pos+3]
    combined = (b0 << 16) | (b1 << 8) | b2
    enc_delay = (combined >> 12) & 0xFFF
    enc_padding = combined & 0xFFF
    # 合理性检查：典型量级在 0..~1000 多
    if enc_delay == 0 and enc_padding == 0:
        return (None, None)
    return (int(enc_delay), int(enc_padding))


class MP3ParseMode(Enum):
    """MP3 解析模式。"""
    FAST = "fast"       # 头信息 + VBR头 + CBR/抽样估算（最快）
    PRECISE = "precise"  # 全文件逐帧（仅读帧头）统计；可选gapless校正


def parse_mp3_header_fast(source: Union[bytes, str, Path]) -> AudioInfo:
    """
    快速解析MP3文件元数据，不依赖第三方库

    Args:
        source: MP3文件字节流或文件路径

    Returns:
        AudioInfo: 包含元数据的统一对象

    Raises:
        ValueError: 如果文件不是有效的MP3或无法解析
    """
    # 读取数据（扩大窗口，提升稳定性）
    head_window = 65536
    if isinstance(source, (str, Path)):
        with open(source, 'rb') as f:
            data = f.read(head_window)
    else:
        data = source[:head_window] if len(source) > head_window else source

    if len(data) < 4:
        raise ValueError("数据太短，无法包含MP3帧头")

    # 跳过可能的ID3v2标签
    offset = 0
    base_offset = 0  # data 当前窗口相对于文件起始的位置（bytes 源保持 0）
    if data.startswith(b'ID3') and len(data) >= 10:
        size_bytes = data[6:10]
        tag_size = 0
        for byte in size_bytes:
            tag_size = (tag_size << 7) | (byte & 0x7F)
        offset = 10 + tag_size

        # 若窗口不足，针对文件源扩充读取；bytes 源若不足则后续在已有窗口内继续搜索
        if isinstance(source, (str, Path)) and offset >= len(data):
            with open(source, 'rb') as f:
                f.seek(offset)
                data = f.read(head_window)
                base_offset = offset
                offset = 0

    # 寻找第一个有效的MP3帧
    max_search = max(0, len(data) - 4)
    frame_pos = None

    for search_offset in range(offset, max_search, 1):
        sync_pos = find_mp3_frame_sync(data, search_offset)
        if sync_pos is None:
            break

        if sync_pos + 4 > len(data):
            break

        try:
            header = MP3FrameHeader(data[sync_pos:sync_pos+4])
            # 放宽首帧校验（允许 free bitrate 的首帧，以便识别 Xing/Info/LAME 区）
            cond = (
                header.frame_sync == 0x7FF and header.mpeg_version != 0b01 and header.layer != 0b00 and header.sample_rate_index != 0b11
            )
            if cond:
                frame_pos = sync_pos
                break
        except Exception:
            continue

    if frame_pos is None:
        raise ValueError("未找到有效的MP3帧头")

    # 解析找到的帧头
    header = MP3FrameHeader(data[frame_pos:frame_pos+4])
    abs_frame_offset = base_offset + frame_pos

    # 计算文件总时长 (如果有文件大小信息)
    duration_s: Optional[float] = None

    # 优先尝试解析 VBR 头（无需全读）
    total_frames: Optional[int] = None
    total_frames = _parse_xing_or_info_total_frames(
        source, abs_frame_offset, header)
    if total_frames is None:
        total_frames = _parse_vbri_total_frames(source, abs_frame_offset)

    if total_frames is not None:
        spf = header.get_samples_per_frame()
        sr = header.get_sample_rate()
        if sr > 0:
            duration_s = (total_frames * spf) / sr
    else:
        # 无 VBR 头：
        # 优先进行小样本比特率抽样，若一致则按 CBR，若不一致则按平均比特率估算（无需全读）。
        if isinstance(source, (str, Path)):
            try:
                file_size = Path(source).stat().st_size
                id3v1_tail = _detect_id3v1_size(source)
                audio_data_size = max(
                    0, file_size - abs_frame_offset - id3v1_tail)
                # 采样若干位置的比特率

                def _sample_bitrates(num_samples: int = 6, window: int = 4096) -> list[int]:
                    results: list[int] = []
                    if audio_data_size <= 0:
                        return results
                    step = max(1, audio_data_size // (num_samples + 1))
                    for i in range(1, num_samples + 1):
                        probe_offset = abs_frame_offset + i * step
                        chunk = _read_from_source(source, probe_offset, window)
                        if len(chunk) < 4:
                            continue
                        # 在小窗口内寻找下一个帧头
                        sync_local = find_mp3_frame_sync(chunk, 0)
                        if sync_local is None or sync_local + 4 > len(chunk):
                            continue
                        try:
                            hdr = MP3FrameHeader(
                                chunk[sync_local: sync_local + 4])
                            if hdr.is_valid():
                                results.append(hdr.get_bitrate() * 1000)
                        except Exception:
                            continue
                    return results

                samples = _sample_bitrates()
                if len(samples) == 0:
                    # 回退：按首帧比特率（CBR 假设）
                    bitrate_bps = header.get_bitrate() * 1000
                    if bitrate_bps > 0:
                        duration_s = (audio_data_size * 8) / bitrate_bps
                else:
                    # 判断是否稳定 CBR
                    first_bps = header.get_bitrate() * 1000
                    all_bps = samples + [first_bps]
                    is_cbr = (max(all_bps) - min(all_bps)) == 0
                    avg_bps = sum(all_bps) / len(all_bps)
                    duration_s = (audio_data_size * 8) / \
                        (first_bps if is_cbr else avg_bps)
            except Exception:
                duration_s = None
        else:
            # bytes 源：无法准确扣除尾部 ID3v1，仅按平均帧长估计
            avg_frame_size = header.get_frame_length()
            if avg_frame_size > 0:
                audio_data_size = max(0, len(source) - frame_pos)
                estimated_frames = audio_data_size // avg_frame_size
                spf = header.get_samples_per_frame()
                sr = header.get_sample_rate()
                if sr > 0:
                    duration_s = (estimated_frames * spf) / sr

    return AudioInfo(
        sample_rate=header.get_sample_rate(),
        channels=header.get_channels(),
        duration_s=duration_s,
        format=AudioFormat.MP3,
    )


def get_mp3_frame_count_fast(source: Union[bytes, str, Path]) -> MP3FrameCountInfo:
    """
    快速获取 MP3 帧数（O(1) 复杂度，独立于音频长度）。

    策略：
    1) 优先读取 Xing/Info 或 VBRI 的 total_frames（若存在，则为精确值 exact=True）。
    2) 否则在固定数量位置抽样比特率，判断 CBR/VBR：
       - CBR：基于首帧参数计算帧长，frames ≈ audio_bytes // frame_len。
       - VBR：按平均比特率估算时长，再换算为帧数（exact=False）。
    """
    head_window = 65536
    if isinstance(source, (str, Path)):
        with open(source, 'rb') as f:
            data = f.read(head_window)
    else:
        data = source[:head_window] if len(source) > head_window else source

    if len(data) < 4:
        raise ValueError("数据太短，无法包含MP3帧头")

    offset = 0
    base_offset = 0
    if data.startswith(b'ID3') and len(data) >= 10:
        size_bytes = data[6:10]
        tag_size = 0
        for byte in size_bytes:
            tag_size = (tag_size << 7) | (byte & 0x7F)
        offset = 10 + tag_size
        if isinstance(source, (str, Path)) and offset >= len(data):
            with open(source, 'rb') as f:
                f.seek(offset)
                data = f.read(head_window)
                base_offset = offset
                offset = 0

    max_search = max(0, len(data) - 4)
    frame_pos: Optional[int] = None
    header: Optional[MP3FrameHeader] = None
    for search_offset in range(offset, max_search, 1):
        sync_pos = find_mp3_frame_sync(data, search_offset)
        if sync_pos is None:
            break
        if sync_pos + 4 > len(data):
            break
        try:
            h = MP3FrameHeader(data[sync_pos:sync_pos+4])
            if h.is_valid():
                frame_pos = sync_pos
                header = h
                break
        except Exception:
            continue
    if frame_pos is None or header is None:
        raise ValueError("未找到有效的MP3帧头")

    abs_frame_offset = base_offset + frame_pos

    # 1) 尝试 VBR 头中的总帧数（精确）
    total_frames = _parse_xing_or_info_total_frames(
        source, abs_frame_offset, header)
    if total_frames is None:
        total_frames = _parse_vbri_total_frames(source, abs_frame_offset)
    if total_frames is not None and total_frames > 0:
        enc_delay, enc_padding = _parse_lame_gapless(
            source, abs_frame_offset, header)
        return MP3FrameCountInfo(
            total_frames=int(total_frames),
            sample_rate=header.get_sample_rate(),
            channels=header.get_channels(),
            exact=True,
            encoder_delay=enc_delay,
            encoder_padding=enc_padding,
            bitrate_bps=None,
            format=AudioFormat.MP3,
        )

    # 2) 无 VBR 头：固定抽样，O(1) 估算
    if isinstance(source, (str, Path)):
        try:
            file_size = Path(source).stat().st_size
            id3v1_tail = _detect_id3v1_size(source)
            audio_data_size = max(0, file_size - abs_frame_offset - id3v1_tail)

            def _sample_bitrates(num_samples: int = 6, window: int = 4096) -> list[int]:
                results: list[int] = []
                if audio_data_size <= 0:
                    return results
                step = max(1, audio_data_size // (num_samples + 1))
                for i in range(1, num_samples + 1):
                    probe_offset = abs_frame_offset + i * step
                    chunk = _read_from_source(source, probe_offset, window)
                    if len(chunk) < 4:
                        continue
                    sync_local = find_mp3_frame_sync(chunk, 0)
                    if sync_local is None or sync_local + 4 > len(chunk):
                        continue
                    try:
                        hdr = MP3FrameHeader(chunk[sync_local: sync_local + 4])
                        if hdr.is_valid():
                            results.append(hdr.get_bitrate() * 1000)
                    except Exception:
                        continue
                return results

            samples_bps = _sample_bitrates()
            first_bps = header.get_bitrate() * 1000
            spf = header.get_samples_per_frame()
            sr = header.get_sample_rate()

            if len(samples_bps) == 0:
                # 回退：按首帧 CBR 假设
                frame_len = header.get_frame_length()
                frames_est = audio_data_size // frame_len if frame_len > 0 else 0
                return MP3FrameCountInfo(
                    total_frames=int(frames_est),
                    sample_rate=sr,
                    channels=header.get_channels(),
                    exact=False,
                    encoder_delay=None,
                    encoder_padding=None,
                    bitrate_bps=int(first_bps) if first_bps > 0 else None,
                    format=AudioFormat.MP3,
                )

            all_bps = samples_bps + [first_bps]
            is_cbr = (max(all_bps) - min(all_bps)) == 0
            if is_cbr:
                frame_len = header.get_frame_length()
                frames_est = audio_data_size // frame_len if frame_len > 0 else 0
                return MP3FrameCountInfo(
                    total_frames=int(frames_est),
                    sample_rate=sr,
                    channels=header.get_channels(),
                    exact=False,
                    encoder_delay=None,
                    encoder_padding=None,
                    bitrate_bps=int(first_bps) if first_bps > 0 else None,
                    format=AudioFormat.MP3,
                )

            avg_bps = int(sum(all_bps) / len(all_bps))
            # 估算时长，再换算帧数（避免与音频长度成比例的扫描）
            est_duration = (audio_data_size * 8) / \
                avg_bps if avg_bps > 0 else 0.0
            frames_est = int(round(est_duration * sr / spf)
                             ) if sr > 0 and spf > 0 else 0
            return MP3FrameCountInfo(
                total_frames=int(frames_est),
                sample_rate=sr,
                channels=header.get_channels(),
                exact=False,
                encoder_delay=None,
                encoder_padding=None,
                bitrate_bps=None,
                format=AudioFormat.MP3,
            )
        except Exception:
            # bytes 源或异常：返回最小信息
            pass

    # bytes 源兜底：给出 0
    return MP3FrameCountInfo(
        total_frames=0,
        sample_rate=header.get_sample_rate(),
        channels=header.get_channels(),
        exact=False,
        encoder_delay=None,
        encoder_padding=None,
        bitrate_bps=None,
        format=AudioFormat.MP3,
    )


def _scan_precise_duration(
    source: Union[bytes, str, Path],
    *,
    start_abs_offset: int,
    end_abs_offset: Optional[int] = None,
) -> tuple[Optional[float], Optional[int], Optional[int]]:
    """逐帧扫描计算精确时长（无需解码为PCM，仅读帧头）。

    返回 (duration_s, sample_rate, channels)。若扫描失败返回 (None, None, None)。
    """
    # 文件源：流式读取；字节源：直接切片遍历
    def _scan_bytes(blob: bytes, start: int, end: int) -> tuple[Optional[float], Optional[int], Optional[int]]:
        pos = start
        duration_acc_s = 0.0
        sr0: Optional[int] = None
        ch0: Optional[int] = None
        while pos + 4 <= end:
            header = MP3FrameHeader(blob[pos:pos+4])
            if not header.is_valid():
                pos += 1
                continue
            # 以每帧自身的采样率计算该帧时长，以增强鲁棒性
            sr = header.get_sample_rate()
            spf = header.get_samples_per_frame()
            if sr > 0:
                duration_acc_s += spf / sr
            frame_len = header.get_frame_length()
            if frame_len <= 0:
                pos += 1
                continue
            if sr0 is None:
                sr0 = sr
            if ch0 is None:
                ch0 = header.get_channels()
            pos += frame_len
        return (duration_acc_s if duration_acc_s > 0 else None, sr0, ch0)

    try:
        if isinstance(source, (str, Path)):
            file_size = Path(source).stat().st_size
            end = end_abs_offset if end_abs_offset is not None else file_size
            if end <= start_abs_offset:
                return (None, None, None)
            duration_acc_s = 0.0
            sr0: Optional[int] = None
            ch0: Optional[int] = None
            with open(source, 'rb') as f:
                pos = start_abs_offset
                while pos + 4 <= end:
                    f.seek(pos)
                    header_bytes = f.read(4)
                    if len(header_bytes) < 4:
                        break
                    hdr = MP3FrameHeader(header_bytes)
                    if not hdr.is_valid():
                        pos += 1
                        continue
                    sr = hdr.get_sample_rate()
                    spf = hdr.get_samples_per_frame()
                    if sr > 0:
                        duration_acc_s += spf / sr
                    frame_len = hdr.get_frame_length()
                    if frame_len <= 0:
                        pos += 1
                        continue
                    if sr0 is None:
                        sr0 = sr
                    if ch0 is None:
                        ch0 = hdr.get_channels()
                    pos += frame_len
            return (duration_acc_s if duration_acc_s > 0 else None, sr0, ch0)
        else:
            blob = source
            end = end_abs_offset if end_abs_offset is not None else len(blob)
            return _scan_bytes(blob, start_abs_offset, end)
    except Exception:
        return (None, None, None)


def get_mp3_frame_count_precise(source: Union[bytes, str, Path]) -> MP3FrameCountInfo:
    """
    逐帧精确统计 MP3 帧数与总采样数（不解码PCM）。

    - 跳过 ID3v2 起始与 ID3v1 末尾；
    - 自首个有效帧开始，按帧长跳步遍历，严格计数；
    - samples_total = Σ(samples_per_frame)，与播放器“实际解码样本数”一致（未做 gapless 扣除）。
    """
    head_window = 65536
    if isinstance(source, (str, Path)):
        with open(source, 'rb') as f:
            data = f.read(head_window)
    else:
        data = source[:head_window] if len(source) > head_window else source

    if len(data) < 4:
        raise ValueError("数据太短，无法包含MP3帧头")

    offset = 0
    base_offset = 0
    if data.startswith(b'ID3') and len(data) >= 10:
        size_bytes = data[6:10]
        tag_size = 0
        for byte in size_bytes:
            tag_size = (tag_size << 7) | (byte & 0x7F)
        offset = 10 + tag_size
        if isinstance(source, (str, Path)) and offset >= len(data):
            with open(source, 'rb') as f:
                f.seek(offset)
                data = f.read(head_window)
                base_offset = offset
                offset = 0

    max_search = max(0, len(data) - 4)
    frame_pos: Optional[int] = None
    header0: Optional[MP3FrameHeader] = None
    for search_offset in range(offset, max_search, 1):
        sync_pos = find_mp3_frame_sync(data, search_offset)
        if sync_pos is None:
            break
        if sync_pos + 4 > len(data):
            break
        try:
            h = MP3FrameHeader(data[sync_pos:sync_pos+4])
            # 放宽首帧校验条件以捕获带 Xing/Info/LAME 的首帧
            cond = (
                h.frame_sync == 0x7FF and h.mpeg_version != 0b01 and h.layer != 0b00 and h.sample_rate_index != 0b11
            )
            if cond:
                frame_pos = sync_pos
                header0 = h
                break
        except Exception:
            continue
    if frame_pos is None or header0 is None:
        raise ValueError("未找到有效的MP3帧头")

    abs_frame_offset = base_offset + frame_pos

    # 末尾去除 ID3v1（如存在）
    if isinstance(source, (str, Path)):
        try:
            file_size = Path(source).stat().st_size
            end_abs = max(0, file_size - _detect_id3v1_size(source))
        except Exception:
            end_abs = None
    else:
        end_abs = max(0, len(source) - _detect_id3v1_size(source))

    total_frames = 0
    samples_total = 0

    if isinstance(source, (str, Path)):
        with open(source, 'rb') as f:
            pos = abs_frame_offset
            limit = end_abs if end_abs is not None else None
            while True:
                if limit is not None and (pos + 4 > limit):
                    break
                f.seek(pos)
                header_bytes = f.read(4)
                if len(header_bytes) < 4:
                    break
                hdr = MP3FrameHeader(header_bytes)
                if not hdr.is_valid():
                    pos += 1
                    continue
                spf = hdr.get_samples_per_frame()
                frame_len = hdr.get_frame_length()
                if frame_len <= 0:
                    pos += 1
                    continue
                samples_total += spf
                total_frames += 1
                pos += frame_len
    else:
        blob = source
        pos = abs_frame_offset
        limit = end_abs if end_abs is not None else len(blob)
        while pos + 4 <= limit:
            hdr = MP3FrameHeader(blob[pos:pos+4])
            if not hdr.is_valid():
                pos += 1
                continue
            spf = hdr.get_samples_per_frame()
            frame_len = hdr.get_frame_length()
            if frame_len <= 0:
                pos += 1
                continue
            samples_total += spf
            total_frames += 1
            pos += frame_len

    # 逐帧模式下：也尝试读取 LAME gapless 信息
    enc_delay, enc_padding = _parse_lame_gapless(
        source, abs_frame_offset, header0)
    return MP3FrameCountInfo(
        total_frames=int(total_frames),
        sample_rate=header0.get_sample_rate(),
        channels=header0.get_channels(),
        exact=True,
        encoder_delay=enc_delay,
        encoder_padding=enc_padding,
        bitrate_bps=None,
        format=AudioFormat.MP3,
    )


def get_mp3_info(
    source: Union[bytes, str, Path],
    *,
    mode: MP3ParseMode = MP3ParseMode.FAST,
    gapless: bool = False,
) -> AudioInfo:
    """统一入口：获取 MP3 元数据。

    Args:
        source: MP3 字节或文件路径
        mode: FAST 为最快（头信息 + VBR头 + CBR/抽样估算）；PRECISE 为逐帧扫描（仅读帧头）
        gapless: 预留参数，PRECISE 模式下可用于 LAME gapless 校正（当前未启用）

    Returns:
        AudioInfo

    说明：
    - FAST 模式通常无需全读；若存在 VBR 头，可精准；无头则估算。
    - PRECISE 模式会遍历所有帧，耗时更长，但能得到与播放器一致的帧级时长。
    """
    if mode == MP3ParseMode.FAST:
        return parse_mp3_header_fast(source)

    # PRECISE：复用 FAST 前置步骤以定位首帧和采集 sr/ch
    # 借用 parse_mp3_header_fast 的首帧定位逻辑，但不直接返回其 duration
    # 复制必要的前置读取逻辑
    head_window = 65536
    if isinstance(source, (str, Path)):
        with open(source, 'rb') as f:
            data = f.read(head_window)
    else:
        data = source[:head_window] if len(source) > head_window else source

    if len(data) < 4:
        raise ValueError("数据太短，无法包含MP3帧头")

    # 跳过可能的ID3v2标签
    offset = 0
    base_offset = 0
    if data.startswith(b'ID3') and len(data) >= 10:
        size_bytes = data[6:10]
        tag_size = 0
        for byte in size_bytes:
            tag_size = (tag_size << 7) | (byte & 0x7F)
        offset = 10 + tag_size
        if isinstance(source, (str, Path)) and offset >= len(data):
            with open(source, 'rb') as f:
                f.seek(offset)
                data = f.read(head_window)
                base_offset = offset
                offset = 0

    max_search = max(0, len(data) - 4)
    frame_pos = None
    header: Optional[MP3FrameHeader] = None
    for search_offset in range(offset, max_search, 1):
        sync_pos = find_mp3_frame_sync(data, search_offset)
        if sync_pos is None:
            break
        if sync_pos + 4 > len(data):
            break
        try:
            h = MP3FrameHeader(data[sync_pos:sync_pos+4])
            if h.is_valid():
                frame_pos = sync_pos
                header = h
                break
        except Exception:
            continue
    if frame_pos is None or header is None:
        raise ValueError("未找到有效的MP3帧头")

    abs_frame_offset = base_offset + frame_pos
    id3v1_tail = _detect_id3v1_size(source)
    end_abs = None
    if isinstance(source, (str, Path)):
        try:
            file_size = Path(source).stat().st_size
            end_abs = max(0, file_size - id3v1_tail)
        except Exception:
            end_abs = None
    else:
        end_abs = max(0, len(source) - id3v1_tail)

    duration_s, sr0, ch0 = _scan_precise_duration(
        source, start_abs_offset=abs_frame_offset, end_abs_offset=end_abs
    )

    return AudioInfo(
        sample_rate=sr0 if sr0 is not None else header.get_sample_rate(),
        channels=ch0 if ch0 is not None else header.get_channels(),
        duration_s=duration_s,
        format=AudioFormat.MP3,
    )


def get_mp3_info_fast_from_bytes(mp3_bytes: bytes) -> AudioInfo:
    """
    从MP3字节流快速获取元数据

    Args:
        mp3_bytes: MP3文件的字节数据

    Returns:
        AudioInfo: 包含元数据的统一对象
    """
    return parse_mp3_header_fast(mp3_bytes)


def get_mp3_info_fast_from_file(file_path: Path | str) -> AudioInfo:
    """
    从MP3文件快速获取元数据

    Args:
        file_path: MP3文件路径

    Returns:
        AudioInfo: 包含元数据的统一对象
    """
    return parse_mp3_header_fast(file_path)


def get_mp3_info_precise_from_bytes(mp3_bytes: bytes, *, gapless: bool = False) -> AudioInfo:
    """逐帧扫描获取精确时长（字节流入口）。"""
    return get_mp3_info(mp3_bytes, mode=MP3ParseMode.PRECISE, gapless=gapless)


def get_mp3_info_precise_from_file(file_path: Path | str, *, gapless: bool = False) -> AudioInfo:
    """逐帧扫描获取精确时长（文件入口）。"""
    return get_mp3_info(file_path, mode=MP3ParseMode.PRECISE, gapless=gapless)


def get_mp3_num_samples_gapless_precise(source: Union[bytes, str, Path]) -> Optional[int]:
    """
    获取每声道“gapless 校正后”的样本数（精确版）。

    - 解析 LAME encoder_delay / encoder_padding；
    - 若无法获取 gapless 信息，则返回 None；
    - 结果与 pydub/librosa 的解码样本数严格一致（同一采样率配置下）。
    """
    fc = get_mp3_frame_count_precise(source)
    return fc.num_samples_per_channel


def get_mp3_num_samples_gapless_fast(source: Union[bytes, str, Path]) -> Optional[int]:
    """
    获取每声道“gapless 校正后”的样本数（快速版）。

    - 优先从 VBR 头捕获总帧数并解析 LAME gapless；
    - 若缺失 gapless 信息则返回 None（不暴露未校正的名义值）。
    """
    fc = get_mp3_frame_count_fast(source)
    return fc.num_samples_per_channel


if __name__ == "__main__":
    # 测试代码
    print("=== MP3快速解析器测试 ===")

    # 首先创建一个测试MP3文件
    from modelbest_audio_dataset.utils.audio.internal.operators.noise_generator import create_random_audio_bytes
    from modelbest_audio_dataset.utils.audio.schema import AudioFormat

    print("\n创建测试MP3文件...")
    mp3_data = create_random_audio_bytes(
        duration=5.0,
        sample_rate=44100,
        channels=2,
        format=AudioFormat.MP3,
        bitrate="192k"
    )

    print(f"测试MP3文件大小: {len(mp3_data)} 字节")

    try:
        # 测试字节流解析 (FAST模式，获取名义时长)
        print("\n--- 测试快速解析 (FAST) ---")
        info_fast = get_mp3_info_fast_from_bytes(mp3_data)
        print(f"模式: FAST")
        print(f"采样率: {info_fast.sample_rate} Hz")
        print(f"声道数: {info_fast.channels}")
        print(
            f"名义估算时长: {info_fast.duration_s:.4f} 秒" if info_fast.duration_s else "时长: 未知")
        print(f"格式: {info_fast.format}")

        # 测试精确帧计数与Gapless信息
        print("\n--- 测试精确解析 (PRECISE) ---")
        info_precise = get_mp3_frame_count_precise(mp3_data)
        print(f"模式: PRECISE")
        print(f"总帧数 (逐帧统计): {info_precise.total_frames}")
        print(f"名义总时长 (帧累计): {info_precise.nominal_duration_s:.4f} 秒")
        print(f"Encoder Delay (LAME): {info_precise.encoder_delay} samples")
        print(
            f"Encoder Padding (LAME): {info_precise.encoder_padding} samples")
        print(f"可靠可听时长 (Gapless校正后): {info_precise.gapless_duration_s:.4f} 秒")

        # 保存到临时文件测试
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp:
            tmp.write(mp3_data)
            tmp_path = tmp.name

        print(f"\n--- 测试文件解析 (对比) ---")
        info_file_fast = get_mp3_info_fast_from_file(tmp_path)
        print(f"文件-FAST-名义估算时长: {info_file_fast.duration_s:.4f} 秒")

        info_file_precise = get_mp3_frame_count_precise(tmp_path)
        print(
            f"文件-PRECISE-名义总时长: {info_file_precise.nominal_duration_s:.4f} 秒")
        print(
            f"文件-PRECISE-可靠可听时长: {info_file_precise.gapless_duration_s:.4f} 秒")

        # 清理临时文件
        import os
        os.unlink(tmp_path)

    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
