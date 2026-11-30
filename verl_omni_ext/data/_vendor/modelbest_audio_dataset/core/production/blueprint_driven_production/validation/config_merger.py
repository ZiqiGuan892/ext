#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: config_merger.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-14
创建时间: 13:56:26
描述: 配置合并器 - 将声明的配置合并到输出Feature

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing import Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.dataset_definition import DatasetDefinition
    from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature


class ConfigMerger:
    """
    配置合并器：将声明的配置合并到输出Feature

    工作流程：
    1. 找到所有纯Feature声明（第一次赋值）
    2. 找到所有ProcessorCall输出（第二次赋值）
    3. 将声明的配置（suffix、tag、alias、description、editable）合并到输出Feature
    """

    def __init__(self, definition: DatasetDefinition):
        self.definition = definition

    def merge_configs(self) -> None:
        """执行配置合并"""
        # 构建变量名到声明Feature的映射
        declared_configs: Dict[str, Feature[Any]] = {}

        for assignment in self.definition.assignments:
            from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature

            if not isinstance(assignment.value, Feature):
                continue

            # 判断是否是纯声明（不是ProcessorCall输出）
            is_declaration = True
            for call in self.definition.processor_calls:
                if assignment.value in call.output_features:
                    is_declaration = False
                    break

            if is_declaration:
                # 这是纯声明，记录配置
                declared_configs[assignment.variable_name] = assignment.value

        # 合并配置到ProcessorCall输出
        for call in self.definition.processor_calls:
            for output_feat in call.output_features:
                var_name = output_feat.variable_name
                if var_name and var_name in declared_configs:
                    declared = declared_configs[var_name]

                    # 检查类型一致性（通过类型名称比较，因为动态创建的类对象可能不同）
                    declared_type_name = f"{declared.dtype.__module__}.{declared.dtype.__name__}"
                    output_type_name = f"{output_feat.dtype.__module__}.{output_feat.dtype.__name__}"
                    
                    if declared_type_name != output_type_name:
                        from modelbest_audio_dataset.core.production.blueprint_driven_production.validation.definition_validator import ValidationError
                        raise ValidationError(
                            f"Feature '{var_name}' 的声明类型 {declared_type_name} "
                            f"与处理器返回类型 {output_type_name} 不匹配"
                        )

                    # 合并配置
                    output_feat.suffix = declared.suffix
                    output_feat.tag = declared.tag
                    output_feat.alias = declared.alias
                    output_feat.description = declared.description
                    output_feat.editable = declared.editable
