#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: __init__.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-04
创建时间: 12:00:00
描述: 配置加载器

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations
import os
from modelbest_audio_dataset.core.shared import MBDatasetCenter


def load_storage_setting() -> None:
    """加载 audio_turn_based 的 storage_setting.yaml 配置"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "storage_setting.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件未找到: {config_path}")
    MBDatasetCenter.load_storage_setting(config_path)

