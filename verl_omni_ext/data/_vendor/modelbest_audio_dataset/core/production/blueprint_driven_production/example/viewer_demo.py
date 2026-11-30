#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: viewer_demo.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-24
描述: Dataset Viewer 最小示例 - 展示 DatasetBlueprint.serve() 功能

演示内容：
- bytes Feature（音频）
- CommonAudioAnnotation Feature（可编辑标注）
- 启动 Web Viewer

使用方法：
    PYTHONPATH=. .venv/base/bin/python -m \
        modelbest_audio_dataset.core.production.blueprint_driven_production.example.viewer_demo

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import json

from modelbest_audio_dataset.core.production.blueprint_driven_production import (
    DatasetBlueprint,
    Feature,
    as_blueprint_processor,
)
from modelbest_audio_dataset.utils.html_visualize.common_audio_annotation import (
    CommonAudioAnnotation,
    AnnotationInterval,
    Color,
)


# ==================== 简单处理器（用于演示） ====================

class DummyProcessor:
    """空处理器（用于演示纯源数据集）

    注意：Framework 要求至少有一个处理器，所以添加这个空操作
    """

    def __call__(self, audio: bytes) -> bytes:
        return audio


DummyProcessor_BP = as_blueprint_processor(DummyProcessor)


# ==================== 数据集定义 ====================

class ViewerDemoDataset(DatasetBlueprint):
    """Dataset Viewer 演示数据集

    包含：
    - audio: 音频文件（bytes, media）
    - vad: VAD 标注（CommonAudioAnnotation, anno, 可编辑）
    - asr: ASR 标注（CommonAudioAnnotation, anno, 只读）
    - audio_copy: 音频副本（用于满足框架的计算图要求，实际不使用）
    """

    # 源数据：音频
    audio = Feature(bytes, suffix="wav")

    # 标注数据：VAD（可编辑）
    vad = Feature(CommonAudioAnnotation, suffix="json", editable=True)

    # 标注数据：ASR（只读）
    asr = Feature(CommonAudioAnnotation, suffix="json", editable=False)

    # 添加一个虚拟处理器（框架要求）
    audio_copy = Feature(bytes, suffix="wav", tag="copy")
    audio_copy = DummyProcessor_BP()(audio)


# ==================== 数据生成 ====================

def generate_test_audio(duration: float, sample_rate: int = 16000) -> np.ndarray:
    """生成测试音频（模拟语音信号）

    Args:
        duration: 时长（秒）
        sample_rate: 采样率

    Returns:
        音频数据（int16）
    """
    t = np.linspace(0, duration, int(sample_rate * duration))

    # 模拟语音：基频 + 泛音 + 包络调制
    signal = np.zeros_like(t)

    # 多段语音（不同音调）
    segments = [
        (0.0, 2.0, 180),   # 第一段
        (2.0, 2.5, 0),     # 停顿
        (2.5, 4.5, 200),   # 第二段
        (4.5, 5.0, 0),     # 停顿
        (5.0, 7.0, 160),   # 第三段
    ]

    for start, end, freq in segments:
        mask = (t >= start) & (t < end)
        if freq > 0:
            # 基频 + 2 次泛音
            signal[mask] += np.sin(2 * np.pi * freq * t[mask])
            signal[mask] += 0.3 * np.sin(2 * np.pi * 2 * freq * t[mask])

            # 包络调制（模拟音节起伏）
            envelope = 0.5 * (1 + np.sin(2 * np.pi * 4 * (t[mask] - start)))
            signal[mask] *= envelope

    # 归一化到 int16 范围（80% 避免削波）
    signal = signal / np.max(np.abs(signal)) * 0.8
    return (signal * 32767).astype(np.int16)


def create_demo_data(data_dir: Path) -> None:
    """创建 Demo 数据集

    Args:
        data_dir: 数据目录
    """
    data_dir.mkdir(parents=True, exist_ok=True)

    # 创建 3 个样本
    samples = [
        ("sample_001", 7.0),
        ("sample_002", 6.0),
        ("sample_003", 5.0),
    ]

    for sample_id, duration in samples:
        print(f"  生成样本: {sample_id} ({duration}秒)")

        # 1. 生成音频
        audio_data = generate_test_audio(duration)
        audio_dir = data_dir / "ViewerDemo" / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        audio_file = audio_dir / f"{sample_id}.audio.wav"
        wavfile.write(audio_file, 16000, audio_data)

        # 2. 生成 VAD 标注（可编辑）
        vad_intervals = []
        if duration >= 2.0:
            vad_intervals.append(AnnotationInterval(
                start=0.0,
                end=2.0,
                text="Speech",
                bg_color=Color(r=173, g=216, b=230)  # 浅蓝色
            ))
        if duration >= 4.5:
            vad_intervals.append(AnnotationInterval(
                start=2.5,
                end=4.5,
                text="Speech",
                bg_color=Color(r=173, g=216, b=230)
            ))
        if duration >= 7.0:
            vad_intervals.append(AnnotationInterval(
                start=5.0,
                end=7.0,
                text="Speech",
                bg_color=Color(r=173, g=216, b=230)
            ))

        vad_anno = CommonAudioAnnotation(
            anno_name="vad",
            intervals=vad_intervals
        )

        vad_dir = data_dir / "ViewerDemo" / "vad"
        vad_dir.mkdir(parents=True, exist_ok=True)
        vad_file = vad_dir / f"{sample_id}.vad.json"
        with open(vad_file, "w", encoding="utf-8") as f:
            f.write(vad_anno.model_dump_json(indent=2))

        # 3. 生成 ASR 标注（只读）
        asr_intervals = []
        if duration >= 2.0:
            asr_intervals.append(AnnotationInterval(
                start=0.0,
                end=2.0,
                text="Hello world",
                bg_color=Color(r=221, g=160, b=221)  # 浅紫色
            ))
        if duration >= 4.5:
            asr_intervals.append(AnnotationInterval(
                start=2.5,
                end=4.5,
                text="How are you",
                bg_color=Color(r=221, g=160, b=221)
            ))
        if duration >= 7.0:
            asr_intervals.append(AnnotationInterval(
                start=5.0,
                end=7.0,
                text="Nice to meet you",
                bg_color=Color(r=221, g=160, b=221)
            ))

        asr_anno = CommonAudioAnnotation(
            anno_name="asr",
            intervals=asr_intervals
        )

        asr_dir = data_dir / "ViewerDemo" / "asr"
        asr_dir.mkdir(parents=True, exist_ok=True)
        asr_file = asr_dir / f"{sample_id}.asr.json"
        with open(asr_file, "w", encoding="utf-8") as f:
            f.write(asr_anno.model_dump_json(indent=2))


# ==================== 主函数 ====================

def main(open_browser: bool = True):
    """Dataset Viewer 演示

    Args:
        open_browser: 是否自动打开浏览器，默认 True
    """
    print("\n" + "=" * 60)
    print("Dataset Viewer 演示")
    print("=" * 60)

    # 数据目录（使用 resources 会被 gitignore 自动忽略）
    data_dir = Path(__file__).parent / "resources"

    # 检查数据是否存在
    if not (data_dir / "ViewerDemo" / "audio").exists():
        print("\n📦 生成测试数据...")
        create_demo_data(data_dir)
        print("✅ 数据生成完成！")
    else:
        print("\n✅ 使用已有数据")

    # 创建数据集实例
    dataset = ViewerDemoDataset(
        dataset_name="ViewerDemo",
        base_dir=str(data_dir)
    )

    # 显示数据集信息
    samples = dataset.list_samples()
    feature_types = dataset.get_feature_types()

    print(f"\n📊 数据集统计:")
    print(f"  样本数量: {len(samples)}")
    print(f"  样本 ID: {', '.join(samples)}")

    print(f"\n🎯 Feature 类型:")
    for name, info in feature_types.items():
        editable_mark = " [可编辑]" if info.get("editable") else ""
        print(
            f"  - {name}: {info['category']}.{info['suffix']}{editable_mark}")

    # 启动 Dataset Viewer
    print("\n" + "=" * 60)
    print("🚀 启动 Dataset Viewer...")
    print("=" * 60)
    print("\n💡 提示:")
    print("  1. 浏览器将自动打开 http://127.0.0.1:8000")
    print("  2. 可以在线编辑 VAD 标注（黄色徽章）")
    print("  3. ASR 标注为只读（灰色徽章）")
    print("  4. 按 Ctrl+C 停止服务")
    print()

    dataset.serve(
        port=8000,
        host="127.0.0.1",
        open_browser=open_browser,
        dataset_name="Dataset Viewer 演示"
    )


if __name__ == "__main__":
    import sys
    # 如果有命令行参数 --no-browser，则不打开浏览器
    open_browser = "--no-browser" not in sys.argv
    main(open_browser=open_browser)
