#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: video.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-06-12
创建时间: 10:00:00
描述: 视频处理工具

包含：
- MockVideoGenerator: Mock 视频生成器（为无原始视频的数据集生成占位视频，仅需 ffmpeg）

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations
import subprocess
from pathlib import Path
from typing import Literal


class MockVideoGenerator:
    """
    Mock 视频生成器（使用 ffmpeg）

    用于在数据接入阶段，为没有原始视频的数据集生成占位视频：
    - 时长与输入音频相同
    - 纯黑画面
    - fps=5, 448x448（与 VideoObProcessor 输出一致）
    - 最小文件体积（crf=51, ultrafast preset）

    这是一个独立的数据准备工具，不是 Pipeline 处理器。
    用于在接入数据源时，为没有视频的数据集创建 mock 视频作为 video_raw。

    设计考虑：
    - 生成的视频尺寸为 448x448，VideoObProcessor 处理时几乎不需要缩放
    - 纯黑画面 + 高 CRF 值确保文件极小（84s 音频 → ~9KB 视频）
    - 统一流程：有/无原始视频的数据集都走相同的 video_raw → video_ob 流程

    使用示例：
        from modelbest_audio_dataset.utils.video import MockVideoGenerator
        from pathlib import Path

        # 单文件处理
        generator = MockVideoGenerator()
        generator(
            audio_input_path=Path("user_audio.wav"),
            output_path=Path("mock_video.mp4")
        )

        # 批量处理（为整个数据集生成 mock 视频）
        audio_dir = Path("/path/to/user_audio/")
        output_dir = Path("/path/to/video_raw/")
        output_dir.mkdir(exist_ok=True)

        for audio_file in audio_dir.glob("*.wav"):
            sample_id = audio_file.stem.split(".")[0]  # 如 "001.user_audio.wav" → "001"
            output_file = output_dir / f"{sample_id}.video_raw.mp4"
            generator(audio_file, output_file)

    ffmpeg 命令参考：
        ffmpeg -y -f lavfi -i color=c=black:s=448x448:r=5:d=10.5 \\
               -c:v libx264 -crf 51 -preset ultrafast -pix_fmt yuv420p output.mp4
    """

    def __init__(
        self,
        fps: int = 5,
        width: int = 448,
        height: int = 448,
        video_codec: Literal["libx264", "libx265"] = "libx264",
        crf: int = 51,  # 最低质量，最小文件
    ) -> None:
        """
        初始化 Mock 视频生成器

        Args:
            fps: 帧率（默认 5，与 VideoObProcessor 一致）
            width: 视频宽度（默认 448）
            height: 视频高度（默认 448）
            video_codec: 视频编码器（默认 libx264）
            crf: 视频质量（默认 51，最低质量，最小文件）
        """
        self.fps = fps
        self.width = width
        self.height = height
        self.video_codec = video_codec
        self.crf = crf

    def _get_audio_duration(self, audio_path: Path) -> float:
        """获取音频时长（秒）"""
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            str(audio_path)
        ]
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            text=True
        )
        return float(result.stdout.strip())

    def __call__(
        self,
        audio_input_path: Path,
        output_path: Path
    ) -> None:
        """
        生成 mock 视频（时长与音频相同）

        Args:
            audio_input_path: 音频文件路径（用于获取时长）
            output_path: 输出视频文件路径

        Raises:
            FileNotFoundError: 如果音频文件不存在
            subprocess.CalledProcessError: 如果 ffmpeg 执行失败
        """
        if not audio_input_path.exists():
            raise FileNotFoundError(
                f"Audio input file not found: {audio_input_path}")

        # 获取音频时长
        duration = self._get_audio_duration(audio_input_path)

        # 确保输出目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # ffmpeg 命令：生成纯黑视频
        # -f lavfi -i color=black:s=WxH:r=FPS:d=DURATION
        cmd = [
            "ffmpeg",
            "-y",  # 覆盖输出文件
            "-f", "lavfi",
            "-i", f"color=c=black:s={self.width}x{self.height}:r={self.fps}:d={duration}",
            "-c:v", self.video_codec,
            "-crf", str(self.crf),
            "-preset", "ultrafast",  # 最快编码
            "-pix_fmt", "yuv420p",   # 兼容性最好的像素格式
            str(output_path)
        ]

        try:
            subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                text=True
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"ffmpeg failed (exit code {e.returncode}): {e.stderr}"
            )
