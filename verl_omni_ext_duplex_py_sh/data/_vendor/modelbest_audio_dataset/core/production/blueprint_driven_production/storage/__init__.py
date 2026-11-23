#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: __init__.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 存储层导出

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from modelbest_audio_dataset.core.production.blueprint_driven_production.storage.file_manager import FilePathManager
from modelbest_audio_dataset.core.production.blueprint_driven_production.storage.serializer import (
    # 序列化器类（面向对象接口）
    Serializer,
    RawBytesSerializer,
    JSONSerializer,
    MsgpackSerializer,
    get_serializer,
    # 向后兼容函数式接口
    save_data,
    load_data,
)

__all__ = [
    # 文件管理
    'FilePathManager',
    # 序列化器类
    'Serializer',
    'RawBytesSerializer',
    'JSONSerializer',
    'MsgpackSerializer',
    'get_serializer',
    # 向后兼容接口
    'save_data',
    'load_data',
]
