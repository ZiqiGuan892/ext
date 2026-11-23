#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: protocol.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-23
描述: DatasetViewerProtocol - 数据集可视化服务的抽象接口

任何数据集只需实现此 Protocol，即可使用 DatasetViewer 提供的 Web 可视化服务。
这是依赖倒置原则的体现：底层框架（DatasetViewer）依赖抽象接口（Protocol），
而不依赖具体实现（如 DatasetBlueprint）。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Dict, List, Optional

from modelbest_audio_dataset.utils.html_visualize.common_audio_annotation import (
    CommonAudioAnnotation,
)


class DatasetViewerProtocol(Protocol):
    """数据集可视化服务的抽象接口

    任何实现此 Protocol 的数据集都可以使用 DatasetViewer。

    设计原则：
    - 最小接口：只定义必需的方法
    - 通用性：不假设数据集的内部实现
    - 可扩展性：支持任意类型的 Feature

    Example:
        >>> class MyDataset(DatasetViewerProtocol):
        ...     def list_samples(self) -> List[str]:
        ...         return ["sample_001", "sample_002"]
        ...     
        ...     def get_feature_types(self) -> Dict[str, List[str]]:
        ...         return {
        ...             "media": ["audio", "video"],
        ...             "anno": ["vad_result", "asr_result"]
        ...         }
        ...     
        ...     def get_feature_path(self, sample_id: str, feature_name: str) -> Path:
        ...         return Path(f"data/{feature_name}/{sample_id}.json")
        ...     
        ...     def random_sample(self) -> Optional[str]:
        ...         import random
        ...         return random.choice(self.list_samples()) if self.list_samples() else None
        ...
        >>> # 现在可以使用 DatasetViewer
        >>> from modelbest_audio_dataset.utils.dataset_viewer import DatasetViewer
        >>> viewer = DatasetViewer(MyDataset())
        >>> viewer.serve(port=8000)
    """

    def list_samples(self) -> List[str]:
        """返回数据集中所有样本的 ID 列表

        Returns:
            样本 ID 列表，例如 ["sample_001", "sample_002", ...]

        Note:
            - 样本 ID 应该是唯一的字符串标识符
            - 顺序无关紧要（UI 会提供排序功能）
            - 建议按字母顺序或时间顺序排序
        """
        ...

    def get_feature_types(self) -> Dict[str, Dict[str, str]]:
        """返回数据集的 Feature 类型信息

        Returns:
            Feature 类型字典，格式：
            {
                "feature_name": {
                    "category": "media" | "anno",
                    "suffix": "mp3" | "json" | ...,
                    "editable": "true" | "false"  # 可选，默认 false
                }
            }

        Example:
            >>> {
            ...     "audio": {"category": "media", "suffix": "mp3"},
            ...     "vad_viz": {"category": "anno", "suffix": "json", "editable": "false"},
            ...     "vad_viz_manual": {"category": "anno", "suffix": "json", "editable": "true"}
            ... }

        Note:
            - category: "media" (音频/视频/图像) 或 "anno" (标注 JSON)
            - suffix: 文件扩展名，用于前端判断如何渲染
            - editable: 是否可编辑（默认 false）
        """
        ...

    def get_feature_path(self, sample_id: str, feature_name: str) -> Path:
        """返回指定样本的指定 Feature 的文件路径

        Args:
            sample_id: 样本 ID
            feature_name: Feature 名称

        Returns:
            文件的绝对路径或相对路径

        Raises:
            FileNotFoundError: 如果文件不存在

        Note:
            - 返回的路径必须是实际存在的文件
            - 可以是绝对路径或相对于当前工作目录的相对路径
            - DatasetViewer 会使用此路径读取文件内容
        """
        ...

    def random_sample(self) -> Optional[str]:
        """随机返回一个样本 ID

        Returns:
            随机选择的样本 ID，如果数据集为空则返回 None

        Note:
            - 默认实现可以使用 random.choice(self.list_samples())
            - 上层应用可以自定义抽样策略（如加权抽样、分层抽样）
            - 如果数据集为空，返回 None
        """
        ...

    def save_annotation(
        self,
        sample_id: str,
        feature_name: str,
        data: CommonAudioAnnotation
    ) -> None:
        """保存编辑后的标注数据

        Args:
            sample_id: 样本 ID
            feature_name: Feature 名称
            data: 标注数据（CommonAudioAnnotation 模型）

        Raises:
            ValueError: 如果 feature 不可编辑
            FileNotFoundError: 如果目标路径不存在

        Note:
            - 只有 editable=True 的 Feature 才能保存
            - 上层应用负责验证 feature_name 的 editable 属性
            - 保存时应该使用原子写入（写临时文件 + 重命名）
            - 可以覆盖原文件（由上层应用提供备份机制）
            - 使用 Pydantic 模型提供类型安全和自动验证
        """
        ...
