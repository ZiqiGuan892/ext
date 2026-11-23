#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: demo_dataset.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-23
创建时间: 19:05:00
描述: Demo Dataset 实现，用于测试 Dataset Viewer

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from modelbest_audio_dataset.utils.dataset_viewer.protocol import DatasetViewerProtocol
from modelbest_audio_dataset.utils.html_visualize.common_audio_annotation import (
    CommonAudioAnnotation,
)


class DemoDataset(DatasetViewerProtocol):
    """
    Demo Dataset 实现，提供两个测试数据集：
    - demo_dataset1: 2个样本，每个有 audio + vad
    - demo_dataset2: 1个样本，有 audio + vad + asr + manual
    """

    def __init__(self, dataset_name: str = "demo_dataset1"):
        """
        初始化 Demo Dataset

        Args:
            dataset_name: 数据集名称 ("demo_dataset1" 或 "demo_dataset2")
        """
        self.dataset_name = dataset_name
        self.dataset_root = Path(__file__).parent / "datasets" / dataset_name

        if not self.dataset_root.exists():
            raise ValueError(f"数据集不存在: {self.dataset_root}")

        # 自动扫描样本
        audio_dir = self.dataset_root / "audio"
        if audio_dir.exists():
            self._samples = sorted([f.stem for f in audio_dir.glob("*.mp3")])
        else:
            self._samples = []

    def list_samples(
        self, page: int = 1, limit: int = 100, search: Optional[str] = None
    ) -> List[str]:
        """列出样本 ID"""
        samples = self._samples

        # 搜索过滤
        if search:
            samples = [s for s in samples if search.lower() in s.lower()]

        # 分页
        start = (page - 1) * limit
        end = start + limit
        return samples[start:end]

    def get_sample_count(self, search: Optional[str] = None) -> int:
        """获取样本总数"""
        samples = self._samples
        if search:
            samples = [s for s in samples if search.lower() in s.lower()]
        return len(samples)

    def get_feature_types(self) -> Dict[str, Dict[str, Any]]:
        """
        获取 Feature 类型信息

        返回格式：
        {
            "audio": {"category": "media", "suffix": "mp3", "editable": False},
            "vad": {"category": "anno", "suffix": "json", "editable": False},
            ...
        }
        """
        features: Dict[str, Dict[str, Any]] = {}

        # 扫描所有子目录作为 Feature
        for feature_dir in self.dataset_root.iterdir():
            if not feature_dir.is_dir():
                continue

            feature_name = feature_dir.name

            # 判断 Feature 类型
            if feature_name == "audio":
                features[feature_name] = {
                    "category": "media",
                    "suffix": "mp3",
                    "editable": False,
                }
            else:
                # 其他都是标注类型
                features[feature_name] = {
                    "category": "anno",
                    "suffix": "json",
                    "editable": (feature_name == "manual"),  # 只有 manual 可编辑
                }

        return features

    def get_feature_path(self, sample_id: str, feature_name: str) -> Path:
        """获取指定样本和 Feature 的文件路径"""
        feature_types = self.get_feature_types()

        if feature_name not in feature_types:
            raise ValueError(f"未知 Feature: {feature_name}")

        feature_info = feature_types[feature_name]
        suffix = feature_info["suffix"]

        return self.dataset_root / feature_name / f"{sample_id}.{suffix}"

    def random_sample(self) -> Optional[str]:
        """随机选择一个样本 ID"""
        if not self._samples:
            return None
        return random.choice(self._samples)

    def save_annotation(
        self, sample_id: str, feature_name: str, data: CommonAudioAnnotation
    ) -> None:
        """保存标注数据到文件系统

        Args:
            sample_id: 样本 ID
            feature_name: Feature 名称
            data: 标注数据（CommonAudioAnnotation 模型，自动验证）
        """
        feature_path = self.get_feature_path(sample_id, feature_name)

        # 检查是否可编辑
        feature_types = self.get_feature_types()
        if not feature_types[feature_name].get("editable", False):
            raise ValueError(f"Feature '{feature_name}' 不可编辑")

        # 保存 JSON（Pydantic 模型自动序列化）
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        with open(feature_path, "w", encoding="utf-8") as f:
            f.write(data.model_dump_json(indent=2))


if __name__ == "__main__":
    # 测试 demo_dataset1
    print("=" * 60)
    print("Demo Dataset 1 测试")
    print("=" * 60)

    dataset1 = DemoDataset("demo_dataset1")
    print(f"样本列表: {dataset1.list_samples()}")
    print(f"样本数量: {dataset1.get_sample_count()}")
    print(f"Feature 类型: {dataset1.get_feature_types()}")
    print(f"随机样本: {dataset1.random_sample()}")

    # 测试获取文件路径
    sample_id = "sample_001"
    for feature_name in dataset1.get_feature_types().keys():
        path = dataset1.get_feature_path(sample_id, feature_name)
        print(f"{feature_name} 路径: {path} (存在: {path.exists()})")

    print()

    # 测试 demo_dataset2
    print("=" * 60)
    print("Demo Dataset 2 测试")
    print("=" * 60)

    dataset2 = DemoDataset("demo_dataset2")
    print(f"样本列表: {dataset2.list_samples()}")
    print(f"样本数量: {dataset2.get_sample_count()}")
    print(f"Feature 类型: {dataset2.get_feature_types()}")
    print(f"随机样本: {dataset2.random_sample()}")

    # 测试获取文件路径
    sample_id = "sample_001"
    for feature_name in dataset2.get_feature_types().keys():
        path = dataset2.get_feature_path(sample_id, feature_name)
        editable = dataset2.get_feature_types(
        )[feature_name].get("editable", False)
        print(f"{feature_name} 路径: {path} (存在: {path.exists()}, 可编辑: {editable})")
