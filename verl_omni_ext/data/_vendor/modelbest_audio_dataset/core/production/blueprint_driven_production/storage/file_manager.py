#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: file_manager.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-14
创建时间: 02:58:55
描述: 文件路径管理器，负责管理数据集文件的路径结构

文件结构规范：
<dataset_name>/<feature_name>/<file_id>.<tag>.<suffix>
<dataset_name>/<feature_name>/<file_id>.<tag>.<suffix>.log  # 错误日志

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from pathlib import Path
from typing import Set
import re


class FilePathManager:
    """
    文件路径管理器

    负责：
    - 生成标准的文件路径
    - 扫描已有的file_id
    - 创建必要的目录
    """

    def __init__(self, base_dir: str | Path = "."):
        """
        初始化文件路径管理器

        参数:
            base_dir: 基础目录，默认为当前目录
        """
        self.base_dir = Path(base_dir)

    def get_feature_dir(self, dataset_name: str, feature_name: str) -> Path:
        """
        获取特征目录路径

        参数:
            dataset_name: 数据集名称
            feature_name: 特征名称

        返回:
            特征目录的Path对象
        """
        return self.base_dir / dataset_name / feature_name

    def get_feature_path(
        self,
        dataset_name: str,
        feature_name: str,
        file_id: str,
        tag: str | None,
        suffix: str
    ) -> Path:
        """
        获取特征文件路径

        参数:
            dataset_name: 数据集名称
            feature_name: 特征名称
            file_id: 文件ID
            tag: 标签（None时默认为feature_name）
            suffix: 文件后缀

        返回:
            完整的文件路径
        """
        # 如果tag为None，使用feature_name
        actual_tag = tag if tag is not None else feature_name

        # 移除suffix前导的点（如果有）
        suffix = suffix.lstrip('.')

        # 构造文件名：<file_id>.<tag>.<suffix>
        filename = f"{file_id}.{actual_tag}.{suffix}"

        return self.get_feature_dir(dataset_name, feature_name) / filename

    def get_error_log_path(
        self,
        dataset_name: str,
        feature_name: str,
        file_id: str,
        tag: str | None,
        suffix: str
    ) -> Path:
        """
        获取错误日志文件路径

        参数:
            dataset_name: 数据集名称
            feature_name: 特征名称
            file_id: 文件ID
            tag: 标签
            suffix: 文件后缀

        返回:
            错误日志文件路径（原文件名 + .log）
        """
        data_path = self.get_feature_path(
            dataset_name, feature_name, file_id, tag, suffix)
        return data_path.with_suffix(data_path.suffix + '.log')

    def scan_file_ids(
        self,
        dataset_name: str,
        feature_name: str,
        tag: str | None = None,
        suffix: str | None = None
    ) -> Set[str]:
        """
        扫描特征目录，获取所有已有的file_id

        参数:
            dataset_name: 数据集名称
            feature_name: 特征名称
            tag: 标签（可选，用于过滤）
            suffix: 后缀（可选，用于过滤）

        返回:
            file_id的集合
        """
        feature_dir = self.get_feature_dir(dataset_name, feature_name)

        if not feature_dir.exists():
            return set()

        # 统一处理tag默认值
        actual_tag = tag if tag is not None else feature_name

        file_ids: Set[str] = set()

        # 遍历目录中的所有文件
        for file_path in feature_dir.iterdir():
            if not file_path.is_file():
                continue

            # 跳过日志文件
            if file_path.name.endswith('.log'):
                continue

            # 解析文件名：<file_id>.<tag>.<suffix>
            # 从右往左解析，支持 file_id 中包含点号（如 BH-D0823-chat-1.11）
            parts = file_path.name.split('.')
            if len(parts) < 3:
                continue

            # suffix 是最后一段，tag 是倒数第二段，file_id 是剩余部分（可能包含点号）
            file_suffix = parts[-1]
            file_tag = parts[-2]
            file_id = '.'.join(parts[:-2])

            # 如果指定了tag，检查是否匹配
            if tag is not None:
                if file_tag != actual_tag:
                    continue

            # 如果指定了suffix，检查是否匹配
            if suffix is not None:
                if file_suffix != suffix.lstrip('.'):
                    continue

            file_ids.add(file_id)

        return file_ids

    def ensure_feature_dir(self, dataset_name: str, feature_name: str) -> None:
        """
        确保特征目录存在，如果不存在则创建

        参数:
            dataset_name: 数据集名称
            feature_name: 特征名称
        """
        feature_dir = self.get_feature_dir(dataset_name, feature_name)
        feature_dir.mkdir(parents=True, exist_ok=True)

    def get_dataset_dir(self, dataset_name: str) -> Path:
        """
        获取数据集根目录

        参数:
            dataset_name: 数据集名称

        返回:
            数据集根目录的Path对象
        """
        return self.base_dir / dataset_name
