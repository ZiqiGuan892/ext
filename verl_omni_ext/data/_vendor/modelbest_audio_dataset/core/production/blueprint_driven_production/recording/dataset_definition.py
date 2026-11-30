#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: dataset_definition.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: DatasetDefinition 类定义（原始数据集定义）

DatasetDefinition 对应原型中的 RawBlueprintData，是记录层的输出。

特点：
- 纯数据结构
- 不包含图结构
- 持有对象引用（不是ID）

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing import Any, List, TYPE_CHECKING
from dataclasses import dataclass, field

from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.processor_call import ProcessorCall

if TYPE_CHECKING:
    from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.metaclass import Assignment


@dataclass
class DatasetDefinition:
    """
    原始数据集定义（记录层的输出）

    由元类收集的原始记录：
    - features: 所有特征（按定义顺序）
    - processor_calls: 所有处理器调用（按调用顺序）
    - assignments: 所有赋值操作（按赋值顺序）
    """
    features: List[Feature[Any]]
    processor_calls: List[ProcessorCall]
    assignments: List[Assignment] = field(default_factory=list)

    def __post_init__(self) -> None:
        """后处理：过滤掉纯声明的Feature（双赋值语法中的第一个赋值）"""
        # 收集所有ProcessorCall输出的Feature的variable_name
        output_var_names = set()
        for call in self.processor_calls:
            for output_feat in call.output_features:
                if output_feat.variable_name:
                    output_var_names.add(output_feat.variable_name)

        # 过滤features：移除那些只是声明（不是ProcessorCall输出）但有同名ProcessorCall输出的Feature
        filtered_features = []
        for feat in self.features:
            # 检查是否是ProcessorCall的输出
            is_processor_output = any(
                feat in call.output_features for call in self.processor_calls
            )

            # 如果是ProcessorCall输出，保留
            if is_processor_output:
                filtered_features.append(feat)
            # 如果不是ProcessorCall输出，但没有同名的ProcessorCall输出，也保留（这是真正的输入特征）
            elif feat.variable_name not in output_var_names:
                filtered_features.append(feat)
            # 否则，这是纯声明的Feature，过滤掉

        self.features = filtered_features

    def show_definition(self) -> None:
        """展示原始定义数据"""
        print("\n" + "=" * 70)
        print("数据集定义 (Dataset Definition)")
        print("=" * 70)

        # 分类特征
        input_features = [f for f in self.features if self._is_input(f)]
        output_features = [f for f in self.features if self._is_output(f)]
        intermediate_features = [f for f in self.features
                                 if not self._is_input(f) and not self._is_output(f)]

        print(f"\n[输入特征] (共 {len(input_features)} 个)")
        for feat in input_features:
            self._print_feature(feat)

        print(f"\n[处理器调用] (共 {len(self.processor_calls)} 个)")
        for call in self.processor_calls:
            print(f"  {call}")

        if intermediate_features:
            print(f"\n[中间特征] (共 {len(intermediate_features)} 个)")
            for feat in intermediate_features:
                self._print_feature(feat)

        print(f"\n[输出特征] (共 {len(output_features)} 个)")
        for feat in output_features:
            self._print_feature(feat)

        print("=" * 70)

    def get_input_features(self) -> List[Feature[Any]]:
        """获取输入特征（源特征）"""
        return [f for f in self.features if self._is_input(f)]

    def get_output_features(self) -> List[Feature[Any]]:
        """获取输出特征"""
        return [f for f in self.features if self._is_output(f)]

    def _print_feature(self, feat: Feature[Any]) -> None:
        """打印特征信息"""
        alias_str = f" aka '{feat.alias}'" if feat.alias else ""
        suffix_str = f" [{feat.suffix}]" if feat.suffix else ""
        var_str = feat.variable_name or "<unnamed>"
        print(f"  • {var_str}: {feat.dtype.__name__}{suffix_str}{alias_str}")

    def _is_input(self, feat: Feature[Any]) -> bool:
        """
        是否为输入（源数据）

        判断逻辑：
        1. 不是任何ProcessorCall的输出
        2. 如果有同名变量是ProcessorCall的输出，则这个Feature是纯声明（不是输入）
        """
        # 检查是否是ProcessorCall的输出
        for call in self.processor_calls:
            if feat in call.output_features:
                return False

        # 检查是否有同名变量是ProcessorCall的输出（双赋值情况）
        var_name = feat.variable_name
        if var_name:
            for call in self.processor_calls:
                for output_feat in call.output_features:
                    if output_feat.variable_name == var_name:
                        # 有同名的ProcessorCall输出，所以这个feat只是声明
                        return False

        return True

    def _is_output(self, feat: Feature[Any]) -> bool:
        """
        是否为输出（最终结果）

        判断逻辑：
        1. 不是任何ProcessorCall的输入
        2. 必须是ProcessorCall的输出（排除纯声明）
        """
        # 必须是ProcessorCall的输出
        is_processor_output = False
        for call in self.processor_calls:
            if feat in call.output_features:
                is_processor_output = True
                break

        if not is_processor_output:
            # 不是ProcessorCall输出，可能是源数据或纯声明
            return False

        # 不能是任何ProcessorCall的输入
        for call in self.processor_calls:
            if feat in call.input_features:
                return False

        return True
