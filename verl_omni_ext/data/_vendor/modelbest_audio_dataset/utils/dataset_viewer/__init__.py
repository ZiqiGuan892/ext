#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: __init__.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-23
描述: Dataset Viewer - 通用 Web 可视化服务

提供数据集的在线查看和编辑功能。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from .protocol import DatasetViewerProtocol
from .server import DatasetViewer, ViewerConfig

__all__ = [
    "DatasetViewerProtocol",
    "DatasetViewer",
    "ViewerConfig",
]

