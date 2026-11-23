#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: example.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-23
描述: Dataset Viewer 示例实现 - 验证 Protocol 接口

演示如何实现 DatasetViewerProtocol 并使用 DatasetViewer。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

from .protocol import DatasetViewerProtocol
from .server import DatasetViewer
from modelbest_audio_dataset.utils.html_visualize.common_audio_annotation import (
    CommonAudioAnnotation,
)


class DemoDataset(DatasetViewerProtocol):
    """示例数据集实现

    演示如何实现 DatasetViewerProtocol 接口。
    使用虚拟数据，不依赖真实文件系统。
    """

    def __init__(self):
        # 模拟数据
        self._samples = [f"sample_{i:03d}" for i in range(1, 21)]  # 20 个样本

        # 模拟 Feature 类型
        self._features = {
            "audio": {"category": "media", "suffix": "mp3"},
            "video": {"category": "media", "suffix": "mp4"},
            "vad_result": {"category": "anno", "suffix": "json", "editable": "false"},
            "asr_result": {"category": "anno", "suffix": "json", "editable": "false"},
            "manual_label": {"category": "anno", "suffix": "json", "editable": "true"},
        }

        # 数据目录（使用临时目录）
        self._data_dir = Path("/tmp/dataset_viewer_demo")
        self._data_dir.mkdir(parents=True, exist_ok=True)

        # 创建模拟数据
        self._create_mock_data()

    def _create_mock_data(self) -> None:
        """创建模拟数据文件"""
        for sample_id in self._samples:
            # 创建标注 JSON
            for feature_name in ["vad_result", "asr_result", "manual_label"]:
                feature_dir = self._data_dir / feature_name
                feature_dir.mkdir(exist_ok=True)

                file_path = feature_dir / f"{sample_id}.json"
                if not file_path.exists():
                    mock_data = {
                        "sample_id": sample_id,
                        "feature": feature_name,
                        "data": f"模拟数据 for {sample_id}"
                    }
                    with open(file_path, "w", encoding="utf-8") as f:
                        json.dump(mock_data, f, ensure_ascii=False, indent=2)

    def list_samples(self) -> List[str]:
        """返回样本列表"""
        return self._samples

    def get_feature_types(self) -> Dict[str, Dict[str, str]]:
        """返回 Feature 类型"""
        return self._features

    def get_feature_path(self, sample_id: str, feature_name: str) -> Path:
        """返回 Feature 文件路径"""
        if sample_id not in self._samples:
            raise FileNotFoundError(f"Sample not found: {sample_id}")

        if feature_name not in self._features:
            raise FileNotFoundError(f"Feature not found: {feature_name}")

        # 媒体文件（不存在，仅演示）
        if self._features[feature_name]["category"] == "media":
            return self._data_dir / feature_name / f"{sample_id}.{self._features[feature_name]['suffix']}"

        # 标注文件
        return self._data_dir / feature_name / f"{sample_id}.json"

    def random_sample(self) -> Optional[str]:
        """随机返回一个样本 ID"""
        if not self._samples:
            return None
        return random.choice(self._samples)

    def save_annotation(
        self,
        sample_id: str,
        feature_name: str,
        data: CommonAudioAnnotation
    ) -> None:
        """保存标注数据"""
        # 检查是否可编辑
        feature_info = self._features.get(feature_name)
        if not feature_info:
            raise ValueError(f"Feature not found: {feature_name}")

        if feature_info.get("editable", "false") != "true":
            raise ValueError(f"Feature {feature_name} is not editable")

        # 保存文件
        file_path = self.get_feature_path(sample_id, feature_name)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        # 原子写入
        temp_path = file_path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data.model_dump(), f, indent=2, ensure_ascii=False)
        temp_path.rename(file_path)

        print(f"✅ 保存成功: {file_path}")


def main():
    """示例主函数"""
    print("=" * 60)
    print("Dataset Viewer 示例")
    print("=" * 60)

    # 创建示例数据集
    dataset = DemoDataset()

    # 验证 Protocol 接口
    print("\n验证 Protocol 接口：")
    print(f"✅ list_samples(): {len(dataset.list_samples())} 个样本")
    print(
        f"✅ get_feature_types(): {len(dataset.get_feature_types())} 个 Features")
    print(f"✅ random_sample(): {dataset.random_sample()}")

    sample_id = dataset.list_samples()[0]
    feature_name = "vad_result"
    feature_path = dataset.get_feature_path(sample_id, feature_name)
    print(
        f"✅ get_feature_path('{sample_id}', '{feature_name}'): {feature_path}")

    # 测试保存
    try:
        dataset.save_annotation(sample_id, "manual_label", '{"test": "data"}')
        print("✅ save_annotation(): 保存成功")
    except Exception as e:
        print(f"❌ save_annotation(): {e}")

    # 创建 DatasetViewer
    print("\n" + "=" * 60)
    print("启动 DatasetViewer Web 服务")
    print("=" * 60)
    print("\n访问: http://127.0.0.1:8000")
    print("按 Ctrl+C 退出\n")

    # 包装为 Dict（强制命名）
    datasets = {"示例数据集": dataset}
    viewer = DatasetViewer(datasets)
    viewer.serve(port=8000, host="127.0.0.1", open_browser=False)


if __name__ == "__main__":
    main()
