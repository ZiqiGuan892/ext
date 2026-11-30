"""
FFmpeg 音频处理器

提供基于 ffmpeg 的通用音频处理功能：
- 采样率重采样
- 声道数转换（mono/stereo）
- 比特深度转换（WAV）
- 格式转换（WAV/MP3）
- LUFS 响度归一化（可选，支持两种方法）
  - linear_gain（默认）：线性增益 + sox limiter，保持动态范围
  - loudnorm：ffmpeg loudnorm 滤镜，会改变动态范围
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Literal


class AudioFFmpegProcessor:
    """
    音频通用处理器（使用 ffmpeg）

    输入：音频文件路径
    输出：处理后的音频文件路径

    支持功能：
    - 采样率重采样
    - 声道数转换（mono/stereo）
    - 比特深度转换（WAV）
    - 格式转换（WAV/MP3）
    - LUFS 响度归一化（可选，使用 ffmpeg loudnorm 滤镜）

    使用示例：
        >>> from modelbest_audio_dataset.utils.audio import AudioFFmpegProcessor
        >>> processor = AudioFFmpegProcessor(sr=16000, format='wav')
        >>> processor(Path('in.wav'), Path('out.wav'))
    """

    def __init__(
        self,
        sr: int,
        format: Literal["wav", "mp3"],
        mono: bool = True,
        wav_bit_depth: int = 16,
        mp3_bitrate: Literal["64k", "96k", "128k"] = "128k",
        # 音量归一化参数
        normalize: bool = False,
        normalize_method: Literal["linear_gain", "loudnorm"] = "linear_gain",
        target_lufs: float = -23.0,
        target_tp: float = -1.5,
        target_lra: float = 11.0,
    ) -> None:
        """
        初始化音频处理器

        Args:
            sr: 目标音频采样率（如 16000, 44100）
            format: 目标音频格式（"wav" 或 "mp3"）
            mono: 是否转为单声道（默认 True）
            wav_bit_depth: WAV 格式的比特深度（8, 16, 24, 32，默认 16）
            mp3_bitrate: MP3 格式的比特率（"64k", "96k", "128k"，默认 "128k"）
            normalize: 是否启用 LUFS 响度归一化（默认 False）
            normalize_method: 归一化方法（默认 "linear_gain"）
                - "linear_gain": 线性增益 + sox limiter，保持动态范围，不放大噪声
                - "loudnorm": ffmpeg loudnorm 滤镜，会改变动态范围（可能放大噪声）
            target_lufs: 目标响度（LUFS-I），默认 -23.0（EBU R128 标准）
            target_tp: True Peak 上限（dBTP），默认 -1.5（防止削波）
            target_lra: 响度范围（LU），默认 11.0（对话音频典型值，仅 loudnorm 使用）
        """
        if format not in ["wav", "mp3"]:
            raise ValueError(f"format must be 'wav' or 'mp3', got {format}")
        if normalize_method not in ["linear_gain", "loudnorm"]:
            raise ValueError(
                f"normalize_method must be 'linear_gain' or 'loudnorm', got {normalize_method}"
            )

        self.sr = sr
        self.format = format
        self.mono = mono
        self.wav_bit_depth = wav_bit_depth
        self.mp3_bitrate = mp3_bitrate
        # 归一化参数
        self.normalize = normalize
        self.normalize_method = normalize_method
        self.target_lufs = target_lufs
        self.target_tp = target_tp
        self.target_lra = target_lra

    def __call__(self, input_path: Path, output_path: Path) -> None:
        """
        使用 ffmpeg 对音频进行统一处理：采样率重采样、声道数设置、目标格式转码。

        - format = 'wav': 使用 PCM 编码，按 `wav_bit_depth` 选择具体编码（pcm_s16le 等）
        - format = 'mp3': 使用 libmp3lame，并按 `mp3_bitrate` 设定码率
        - normalize = True: 进行 LUFS 响度归一化
          - normalize_method = 'linear_gain': 线性增益 + sox limiter（保持动态范围）
          - normalize_method = 'loudnorm': ffmpeg loudnorm 滤镜（会改变动态范围）
        - 始终使用 `-y` 覆盖输出，`-vn` 去除视频流，`-ar` 设置采样率。

        Args:
            input_path: 输入音频文件路径
            output_path: 输出音频文件路径

        Raises:
            FileNotFoundError: 如果输入文件不存在
            RuntimeError: 如果 ffmpeg/sox 处理失败

        Example:
            >>> # 基础用法：重采样 + 格式转换
            >>> processor = AudioFFmpegProcessor(sr=16000, format='wav')
            >>> processor(Path('in.wav'), Path('out.wav'))

            >>> # 线性增益归一化（默认，保持动态范围）
            >>> processor = AudioFFmpegProcessor(
            ...     sr=16000, format='wav', normalize=True
            ... )
            >>> processor(Path('in.wav'), Path('out.wav'))

            >>> # loudnorm 归一化（会改变动态范围）
            >>> processor = AudioFFmpegProcessor(
            ...     sr=16000, format='wav', normalize=True, normalize_method='loudnorm'
            ... )
            >>> processor(Path('in.wav'), Path('out.wav'))
        """
        if not input_path.exists():
            raise FileNotFoundError(f"输入音频不存在: {input_path}")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 如果需要 linear_gain 归一化，走专门流程
        if self.normalize and self.normalize_method == "linear_gain":
            self._process_with_linear_gain(input_path, output_path)
            return

        # 否则用 ffmpeg 一步处理（包括 loudnorm）
        self._process_with_ffmpeg(input_path, output_path)

    def _process_with_ffmpeg(self, input_path: Path, output_path: Path) -> None:
        """使用 ffmpeg 处理（支持 loudnorm 归一化）"""
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("未找到 ffmpeg 可执行文件，请先安装并加入 PATH")

        cmd: list[str] = [
            ffmpeg_bin, "-y", "-i", str(input_path), "-vn",
            "-ar", str(self.sr),
        ]

        if self.mono:
            cmd += ["-ac", "1"]

        # loudnorm 归一化
        if self.normalize and self.normalize_method == "loudnorm":
            cmd += [
                "-af",
                f"loudnorm=I={self.target_lufs}:TP={self.target_tp}:LRA={self.target_lra}"
            ]

        # 设置输出格式
        cmd += self._get_output_codec_args()
        cmd.append(str(output_path))

        self._run_cmd(cmd, output_path, "ffmpeg")

    def _process_with_linear_gain(self, input_path: Path, output_path: Path) -> None:
        """使用线性增益 + sox limiter 归一化（保持动态范围）

        流程：
        1. ffmpeg 做基础处理（重采样 + 声道转换）→ 临时 WAV
        2. ffmpeg 测量当前 LUFS
        3. sox 应用线性增益 + limiter
        4. 如果目标格式是 mp3，再用 ffmpeg 转码
        """
        ffmpeg_bin = shutil.which("ffmpeg")
        sox_bin = shutil.which("sox")
        if ffmpeg_bin is None:
            raise RuntimeError("未找到 ffmpeg 可执行文件，请先安装并加入 PATH")
        if sox_bin is None:
            raise RuntimeError("未找到 sox 可执行文件，请先安装并加入 PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            temp_wav = tmp_path / "temp.wav"
            temp_normalized = tmp_path / "normalized.wav"

            # Step 1: ffmpeg 基础处理（重采样 + 声道转换）→ 临时 WAV
            cmd_base: list[str] = [
                ffmpeg_bin, "-y", "-i", str(input_path), "-vn",
                "-ar", str(self.sr),
            ]
            if self.mono:
                cmd_base += ["-ac", "1"]
            cmd_base += ["-c:a", "pcm_s16le", str(temp_wav)]
            self._run_cmd(cmd_base, temp_wav, "ffmpeg (base)")

            # Step 2: 测量当前 LUFS
            current_lufs = self._measure_lufs(temp_wav)
            if current_lufs is None:
                # 测量失败，直接输出（不归一化）
                self._convert_to_output_format(temp_wav, output_path)
                return

            # Step 3: 计算增益并应用
            gain_db = self.target_lufs - current_lufs

            if gain_db > 0:
                # 正增益：sox gain -l（带 limiter）+ gain <target_tp>（留 headroom）
                cmd_sox: list[str] = [
                    sox_bin, str(temp_wav), str(temp_normalized),
                    "gain", "-l", str(gain_db),
                    "gain", str(self.target_tp),
                ]
            else:
                # 负增益：直接线性衰减（无削波风险）
                cmd_sox = [
                    sox_bin, str(temp_wav), str(temp_normalized),
                    "gain", str(gain_db),
                ]
            self._run_cmd(cmd_sox, temp_normalized, "sox")

            # Step 4: 转换到目标格式
            self._convert_to_output_format(temp_normalized, output_path)

    def _measure_lufs(self, wav_path: Path) -> float | None:
        """使用 ffmpeg 测量音频的 LUFS-I"""
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            return None

        cmd: list[str] = [
            ffmpeg_bin, "-i", str(wav_path),
            "-af", "loudnorm=print_format=json",
            "-f", "null", "-"
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return None

        # 从 stderr 解析 JSON（loudnorm 输出在 stderr）
        json_match = re.search(r'\{[^}]+\}', proc.stderr, re.DOTALL)
        if not json_match:
            return None

        try:
            lufs_data = json.loads(json_match.group())
            return float(lufs_data.get('input_i', 0))
        except (json.JSONDecodeError, ValueError, KeyError):
            return None

    def _convert_to_output_format(self, input_wav: Path, output_path: Path) -> None:
        """将 WAV 转换到目标格式"""
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("未找到 ffmpeg 可执行文件")

        fmt = self.format.lower()
        if fmt == "wav":
            # WAV 格式：直接复制或转换比特深度
            cmd: list[str] = [
                ffmpeg_bin, "-y", "-i", str(input_wav), "-vn",
            ]
            cmd += self._get_output_codec_args()
            cmd.append(str(output_path))
        else:
            # MP3 格式：转码
            cmd = [
                ffmpeg_bin, "-y", "-i", str(input_wav), "-vn",
            ]
            cmd += self._get_output_codec_args()
            cmd.append(str(output_path))

        self._run_cmd(cmd, output_path, "ffmpeg (output)")

    def _get_output_codec_args(self) -> list[str]:
        """获取输出格式的编码参数"""
        fmt = self.format.lower()
        if fmt == "wav":
            bit_depth_to_codec: dict[int, str] = {
                8: "pcm_u8",
                16: "pcm_s16le",
                24: "pcm_s24le",
                32: "pcm_s32le",
            }
            codec = bit_depth_to_codec.get(self.wav_bit_depth)
            if codec is None:
                raise RuntimeError(f"暂不支持的 WAV 比特深度: {self.wav_bit_depth}")
            return ["-c:a", codec]
        elif fmt == "mp3":
            return ["-c:a", "libmp3lame", "-b:a", str(self.mp3_bitrate)]
        else:
            raise RuntimeError(f"暂不支持的目标格式: {self.format}")

    def _run_cmd(self, cmd: list[str], output_path: Path, step_name: str) -> None:
        """执行命令并处理错误"""
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            log_path = output_path.with_suffix(output_path.suffix + ".log")
            try:
                log_path.write_bytes(proc.stderr)
            except Exception:
                pass
            raise RuntimeError(
                f"{step_name} 处理失败 (code={proc.returncode})，详情见日志: {log_path}"
            )


    def process_bytes(self, audio_bytes: bytes) -> bytes:
        """处理音频 bytes（使用 pipe 模式，无需临时文件）
        
        Args:
            audio_bytes: 输入音频 bytes（任意格式，ffmpeg 可解码即可）
        
        Returns:
            处理后的音频 bytes（WAV 格式，16kHz, 16bit, mono）
        
        Note:
            - 此方法仅支持 WAV 输出格式
            - 归一化方法同 __call__（默认 linear_gain）
        """
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("未找到 ffmpeg 可执行文件")
        
        if len(audio_bytes) < 44:
            return audio_bytes  # 太短，直接返回
        
        # Step 1: 转换为标准 WAV 格式
        cmd_convert: list[str] = [
            ffmpeg_bin, "-y",
            "-i", "pipe:0",
            "-ar", str(self.sr),
            "-ac", "1" if self.mono else "2",
            "-c:a", "pcm_s16le",
            "-f", "wav",
            "pipe:1"
        ]
        proc = subprocess.run(cmd_convert, input=audio_bytes, capture_output=True)
        if proc.returncode != 0:
            return audio_bytes  # 转换失败，返回原始数据
        
        wav_bytes = proc.stdout
        
        if not self.normalize:
            return wav_bytes
        
        # 归一化处理
        if self.normalize_method == "loudnorm":
            return self._normalize_bytes_loudnorm(wav_bytes, ffmpeg_bin)
        else:  # linear_gain
            return self._normalize_bytes_linear_gain(wav_bytes, ffmpeg_bin)
    
    def _normalize_bytes_loudnorm(self, wav_bytes: bytes, ffmpeg_bin: str) -> bytes:
        """使用 loudnorm 归一化（bytes 版本）"""
        cmd: list[str] = [
            ffmpeg_bin, "-y",
            "-f", "wav", "-i", "pipe:0",
            "-af", f"loudnorm=I={self.target_lufs}:TP={self.target_tp}:LRA={self.target_lra}",
            "-ar", str(self.sr),
            "-ac", "1" if self.mono else "2",
            "-c:a", "pcm_s16le",
            "-f", "wav",
            "pipe:1"
        ]
        proc = subprocess.run(cmd, input=wav_bytes, capture_output=True)
        if proc.returncode != 0:
            return wav_bytes
        return proc.stdout
    
    def _normalize_bytes_linear_gain(self, wav_bytes: bytes, ffmpeg_bin: str) -> bytes:
        """使用 linear_gain + sox limiter 归一化（bytes 版本）"""
        sox_bin = shutil.which("sox")
        if sox_bin is None:
            # sox 不可用，回退到 loudnorm
            return self._normalize_bytes_loudnorm(wav_bytes, ffmpeg_bin)
        
        # Step 1: 测量 LUFS
        current_lufs = self._measure_lufs_from_bytes(wav_bytes, ffmpeg_bin)
        if current_lufs is None:
            return wav_bytes  # 测量失败，返回原数据
        
        # Step 2: 计算增益
        gain_db = self.target_lufs - current_lufs
        
        # Step 3: 使用 sox pipe 模式应用增益
        if gain_db > 0:
            # 正增益：gain -l（limiter）+ gain <target_tp>（headroom）
            cmd_sox: list[str] = [
                sox_bin,
                "-t", "wav", "-",  # stdin
                "-t", "wav", "-",  # stdout
                "gain", "-l", str(gain_db),
                "gain", str(self.target_tp),
            ]
        else:
            # 负增益：直接线性衰减
            cmd_sox = [
                sox_bin,
                "-t", "wav", "-",
                "-t", "wav", "-",
                "gain", str(gain_db),
            ]
        
        proc = subprocess.run(cmd_sox, input=wav_bytes, capture_output=True)
        if proc.returncode != 0:
            return wav_bytes
        return proc.stdout
    
    def _measure_lufs_from_bytes(self, wav_bytes: bytes, ffmpeg_bin: str) -> float | None:
        """从 bytes 测量 LUFS（使用 pipe）"""
        cmd: list[str] = [
            ffmpeg_bin,
            "-f", "wav", "-i", "pipe:0",
            "-af", "loudnorm=print_format=json",
            "-f", "null", "-"
        ]
        proc = subprocess.run(cmd, input=wav_bytes, capture_output=True)
        if proc.returncode != 0:
            return None
        
        stderr_text = proc.stderr.decode("utf-8", errors="ignore")
        json_match = re.search(r'\{[^}]+\}', stderr_text, re.DOTALL)
        if not json_match:
            return None
        
        try:
            lufs_data = json.loads(json_match.group())
            return float(lufs_data.get('input_i', 0))
        except (json.JSONDecodeError, ValueError, KeyError):
            return None


# 向后兼容别名
AudioCommonProcess = AudioFFmpegProcessor

