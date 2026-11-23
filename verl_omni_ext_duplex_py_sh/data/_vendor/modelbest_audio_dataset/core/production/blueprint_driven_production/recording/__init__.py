#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: __init__.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 记录层导出

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.processor_call import ProcessorCall
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.dataset_definition import DatasetDefinition
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.metaclass import (
    Assignment,
    DatasetBlueprint,
    DatasetBlueprintMeta,
    BlueprintNamespace,
)
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.wrapper import (
    as_blueprint_processor,
    DatasetProcessorBase,
)

__all__ = [
    # 核心类
    'Assignment',
    'Feature',
    'ProcessorCall',
    'DatasetDefinition',
    'DatasetBlueprint',
    'DatasetBlueprintMeta',
    'BlueprintNamespace',
    # 包装函数
    'as_blueprint_processor',
    'DatasetProcessorBase',
]
