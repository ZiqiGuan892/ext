#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: __init__.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: Blueprint Driven Production 主模块导出

四层架构：
1. 记录层（recording）：Feature, DatasetBlueprint, as_blueprint_processor
2. 验证层（validation）：DefinitionValidator, ConfigMerger
3. 图构建层（graph）：ComputationGraph, GraphBuilder, GraphValidator
4. 执行层（execution）：ExecutionPlan, ExecutionPlanner

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

# 第一层：记录层
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording import (
    Feature,
    ProcessorCall,
    DatasetDefinition,
    DatasetBlueprint,
    DatasetBlueprintMeta,
    as_blueprint_processor,
    DatasetProcessorBase,
)

# 第二层：验证层
# 注意：validation 层的类（DefinitionValidator, ConfigMerger）是内部实现，
# 不导出到公开 API，仅在 metaclass 内部使用

# 第三层：图构建层
from modelbest_audio_dataset.core.production.blueprint_driven_production.graph import (
    DataNode,
    ProcessorNode,
    ComputationGraph,
    GraphBuilder,
    GraphValidator,
    GraphValidationResult,
)

# 第四层：执行层
from modelbest_audio_dataset.core.production.blueprint_driven_production.execution import (
    ExecutionPlan,
    ExecutionPlanner,
    DatasetExecutor,
    ProcessorRunner,
)

# 存储层
from modelbest_audio_dataset.core.production.blueprint_driven_production.storage import (
    FilePathManager,
    save_data,
    load_data,
)

__all__ = [
    # 第一层：记录层
    'Feature',
    'ProcessorCall',
    'DatasetDefinition',
    'DatasetBlueprint',
    'DatasetBlueprintMeta',
    'as_blueprint_processor',
    'DatasetProcessorBase',

    # 第二层：验证层（内部实现，不导出）

    # 第三层：图构建层
    'DataNode',
    'ProcessorNode',
    'ComputationGraph',
    'GraphBuilder',
    'GraphValidator',
    'GraphValidationResult',

    # 第四层：执行层
    'ExecutionPlan',
    'ExecutionPlanner',
    'DatasetExecutor',
    'ProcessorRunner',

    # 存储层
    'FilePathManager',
    'save_data',
    'load_data',
]
