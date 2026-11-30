#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: definition_validator.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-14
创建时间: 13:56:26
描述: 定义验证器 - 检查DatasetDefinition的合法性

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.dataset_definition import DatasetDefinition
    from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.metaclass import Assignment
    from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature


class ValidationError(Exception):
    """定义验证错误"""
    pass


class DefinitionValidator:
    """
    定义验证器：检查DatasetDefinition的合法性

    验证规则：
    1. 双赋值规则：变量要么单次赋值（源数据），要么双赋值（声明+绑定）
    2. 第一次赋值必须是纯Feature声明
    3. 第二次赋值必须是ProcessorCall结果
    4. 不允许超过两次赋值
    """

    def __init__(self, definition: DatasetDefinition):
        self.definition = definition
        self.errors: List[str] = []

    def validate(self) -> None:
        """执行所有验证，失败时抛出ValidationError"""
        self._validate_double_assignment_rules()
        self._validate_feature_processor_matching()

        if self.errors:
            raise ValidationError("\n".join(self.errors))

    def _validate_double_assignment_rules(self) -> None:
        """验证双赋值规则"""
        # 按变量名分组赋值
        var_assignments: Dict[str, List[Assignment]] = {}
        for assignment in self.definition.assignments:
            var_name = assignment.variable_name
            # 跳过私有变量和特殊变量
            if var_name.startswith('_') or var_name in ('__module__', '__qualname__', '__doc__', '__annotations__'):
                continue
            if var_name not in var_assignments:
                var_assignments[var_name] = []
            var_assignments[var_name].append(assignment)

        # 检查每个变量的赋值序列
        for var_name, assignments in var_assignments.items():
            if len(assignments) == 1:
                # 单次赋值：只能是纯Feature声明（源数据）或 Path 模式输出
                assignment = assignments[0]
                if self._is_processor_output(assignment.value):
                    # 检查是否是 Path 模式（Feature 有 _producer）
                    from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature
                    is_path_mode_output = (
                        isinstance(assignment.value, Feature) and
                        hasattr(assignment.value, '_producer') and
                        assignment.value._producer is not None
                    )
                    
                    if not is_path_mode_output:
                        # Data 模式：需要双赋值
                        self.errors.append(
                            f"变量 '{var_name}' 必须先通过 Feature(...) 声明配置，"
                            f"再绑定ProcessorCall结果"
                        )
                    # Path 模式：允许单次赋值（Feature 通过 _producer 关联）
            elif len(assignments) == 2:
                # 双赋值：检查模式（声明+绑定）
                first, second = assignments

                if not self._is_pure_feature(first.value):
                    self.errors.append(
                        f"变量 '{var_name}' 的第一次赋值必须是纯Feature声明，"
                        f"不能是ProcessorCall结果或其他类型"
                    )

                if not self._is_processor_output(second.value):
                    self.errors.append(
                        f"变量 '{var_name}' 的第二次赋值必须是ProcessorCall结果"
                    )
            else:
                # 超过两次赋值
                self.errors.append(
                    f"变量 '{var_name}' 被赋值{len(assignments)}次，"
                    f"只允许1次（源数据）或2次（声明+绑定）"
                )

    def _is_pure_feature(self, value: object) -> bool:
        """
        判断是否是纯Feature声明（无ProcessorCall）

        纯Feature = Feature实例 且 不是任何ProcessorCall的输出
        """
        from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature

        if not isinstance(value, Feature):
            return False

        # 检查是否来自ProcessorCall
        for call in self.definition.processor_calls:
            if value in call.output_features:
                return False
        return True

    def _is_processor_output(self, value: object) -> bool:
        """
        判断是否是ProcessorCall的输出

        ProcessorCall输出 = Feature实例 且 是某个ProcessorCall的输出
        """
        from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature

        if not isinstance(value, Feature):
            return False

        for call in self.definition.processor_calls:
            if value in call.output_features:
                return True
        return False

    def _validate_feature_processor_matching(self) -> None:
        """
        验证多返回值时Feature配置数量匹配

        确保每个ProcessorCall的输出Feature都有对应的声明
        
        支持两种模式：
        1. Data 模式（双赋值）：通过 assignments 检查
        2. Path 模式（反向收集）：通过 Feature._producer 检查
        """
        # 按ProcessorCall检查
        for call in self.definition.processor_calls:
            # 找到这些输出Feature对应的声明
            for output_feat in call.output_features:
                var_name = output_feat.variable_name
                if not var_name:
                    continue

                # 查找该变量的声明（纯Feature赋值）
                declarations = [
                    a for a in self.definition.assignments
                    if a.variable_name == var_name and self._is_pure_feature(a.value)
                ]

                if not declarations:
                    # 检查是否是 Path 模式（Feature._producer 指向此 call）
                    is_path_mode = (hasattr(output_feat, '_producer') and 
                                   output_feat._producer == call)
                    
                    if not is_path_mode:
                        # Data 模式：需要双赋值（先声明后绑定）
                        self.errors.append(
                            f"ProcessorCall的输出Feature '{var_name}' 缺少配置声明，"
                            f"请先声明 {var_name} = Feature(...)"
                        )
                    # Path 模式：Feature 已通过单次赋值声明，不需要双赋值，跳过验证
