#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: metadata.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-06-25
创建时间: 14:16:43
描述: 针对metadata进行的操作。
     采用简洁的类封装，集中管理路径拼接逻辑，避免魔法字符串，
     同时保持实现的极致简单。

PathStorageRoot: 存储根目录 = <storage_root_path> 
PathGroup: 组文件夹 = <storage_root_path> / <group_name>
PathMetadataColumn: metadata列文件夹 = <storage_root_path> / <group_name> / metadata
PathMetadataDataset: 数据集文件夹 = <storage_root_path> / <group_name> / metadata / <dataset_name>
PathMetadataFile: metadata文件 = <storage_root_path> / <group_name> / metadata / <dataset_name> / metadata.json

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Union


METADATA_COLUMN_NAME = "metadata"
METADATA_FILE_NAME = "metadata.json"


class PathStorageRoot:
    """存储根目录"""

    def __init__(self, root_path: Union[str, Path]):
        self.path = str(root_path)

    def group(self, group_name: str) -> "PathGroup":
        """获取组文件夹路径"""
        return PathGroup(os.path.join(self.path, group_name))

    def __str__(self) -> str:
        return self.path


class PathGroup:
    """组文件夹"""

    def __init__(self, group_path: str):
        self.path = group_path
        # 保留组件用于下一级构建
        self._group_path = group_path

    def metadata_column(self, metadata_dir: str = None) -> "PathMetadataColumn":
        """
        获取metadata列文件夹路径。
        优先使用传入的`metadata_dir`，否则使用默认结构。
        """
        if metadata_dir:
            path = metadata_dir
        else:
            path = os.path.join(self.path, METADATA_COLUMN_NAME)
        return PathMetadataColumn(path)

    def __str__(self) -> str:
        return self.path


class PathMetadataColumn:
    """metadata列文件夹"""

    def __init__(self, path: str):
        self.path = path

    def dataset(self, dataset_name: str) -> "PathMetadataDataset":
        """获取数据集文件夹路径"""
        return PathMetadataDataset(os.path.join(self.path, dataset_name))

    def __str__(self) -> str:
        return self.path


class PathMetadataDataset:
    """metadata数据集文件夹"""

    def __init__(self, path: str):
        self.path = path

    def metadata_file(self) -> str:
        """
        获取最终的metadata文件路径字符串。
        这是链式调用的终点。
        """
        return os.path.join(self.path, METADATA_FILE_NAME)

    def __str__(self) -> str:
        return self.path


if __name__ == "__main__":
    # 使用示例

    # 1. 初始化和链式调用
    root = PathStorageRoot("/tmp/storage_root")

    # 场景A: 使用默认的metadata目录结构
    default_metadata_file = root.group(
        "my_group").metadata_column().dataset("my_dataset").metadata_file()
    print(f"Default path: {default_metadata_file}")
    print(f"Type: {type(default_metadata_file)}")

    # 场景B: 传入一个自定义的metadata目录 (来自配置)
    custom_metadata_dir = "/etc/config/metadata_storage"
    custom_metadata_file = root.group("my_group").metadata_column(
        custom_metadata_dir).dataset("my_dataset").metadata_file()
    print(f"Custom path:  {custom_metadata_file}")

    # 验证路径的正确性
    assert default_metadata_file == "/tmp/storage_root/my_group/metadata/my_dataset/metadata.json"
    assert custom_metadata_file == "/etc/config/metadata_storage/my_dataset/metadata.json"

    print("\nAll paths constructed correctly.")
