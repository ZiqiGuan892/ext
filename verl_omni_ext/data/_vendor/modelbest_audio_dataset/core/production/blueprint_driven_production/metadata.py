#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: metadata.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-12
创建时间: 02:38:44
描述: 数据集元信息的数据结构定义，用于表示从 DatasetDefinition 提取的元数据

适配新架构：
- 从 DatasetDefinition（记录层）提取元数据
- ProcessorMetadata 存储处理器类和初始化参数
- 提供 build_metadata() 工具函数

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing import Any, Type, Tuple, Dict
from pydantic import BaseModel, Field, ConfigDict, field_serializer

from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.dataset_definition import DatasetDefinition


class FeatureMetadata(BaseModel):
    """特征声明的元信息

    表示数据集中的一个特征，可以是源特征（用户直接声明的）或计算特征（由处理器生成的）。
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(..., description="特征的唯一名称")
    dtype: Type[Any] = Field(..., description="特征的数据类型")
    suffix: str | None = Field(None, description="文件后缀，如 .txt, .wav")
    description: str | None = Field(None, description="特征的描述信息")
    is_source: bool = Field(..., description="True=源特征，False=计算得到的特征")

    @field_serializer('dtype')
    def serialize_dtype(self, dtype: Type[Any]) -> str:
        """序列化类型为字符串"""
        if hasattr(dtype, '__name__'):
            return dtype.__name__
        return str(dtype)


class ProcessorMetadata(BaseModel):
    """处理器实例的元信息

    记录一个处理器的类型和初始化参数。
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    processor_cls: Type[Any] = Field(..., description="处理器的类")
    init_args: Tuple[object, ...] = Field(
        default_factory=tuple, description="初始化位置参数")
    init_kwargs: Dict[str, object] = Field(
        default_factory=dict, description="初始化关键字参数")

    @field_serializer('processor_cls')
    def serialize_processor_cls(self, processor_cls: Type[Any]) -> str:
        """序列化处理器类为字符串"""
        return processor_cls.__name__

    def __repr__(self) -> str:
        args_str = ", ".join(repr(arg) for arg in self.init_args)
        kwargs_str = ", ".join(
            f"{k}={v!r}" for k, v in self.init_kwargs.items())
        params = ", ".join(filter(None, [args_str, kwargs_str]))
        if params:
            return f"{self.processor_cls.__name__}({params})"
        return f"{self.processor_cls.__name__}()"


class DependencyEdge(BaseModel):
    """依赖边：表示一个计算依赖关系

    表示：output_feature = processor(input_features)
    """
    output_feature_name: str = Field(..., description="输出特征的名称")
    processor_metadata: ProcessorMetadata = Field(..., description="执行转换的处理器")
    input_feature_names: list[str] = Field(..., description="输入特征的名称列表")

    def __repr__(self) -> str:
        inputs_str = ", ".join(self.input_feature_names)
        return f"{self.output_feature_name} = {self.processor_metadata.processor_cls.__name__}({inputs_str})"


class DatasetMetadata(BaseModel):
    """数据集的完整元信息

    这是元类收集的最终结果，包含：
    - 数据集名称
    - 所有特征的元信息
    - 所有依赖关系
    """
    dataset_name: str = Field(..., description="数据集的类名")
    features: dict[str,
                   FeatureMetadata] = Field(..., description="特征名 -> 特征元信息的映射")
    dependencies: list[DependencyEdge] = Field(..., description="所有的依赖边")

    def show(self) -> None:
        """打印数据集信息，用于调试和验证"""
        print("=" * 70)
        print(f"Dataset: {self.dataset_name}")
        print("=" * 70)

        # 打印特征
        print("\n[Features]")
        source_features = [f for f in self.features.values() if f.is_source]
        computed_features = [
            f for f in self.features.values() if not f.is_source]

        if source_features:
            print("  Source Features:")
            for feat in source_features:
                dtype_name = feat.dtype.__name__ if hasattr(
                    feat.dtype, '__name__') else str(feat.dtype)
                suffix_str = f", suffix={feat.suffix}" if feat.suffix else ""
                desc_str = f" - {feat.description}" if feat.description else ""
                print(
                    f"    • {feat.name}: dtype={dtype_name}{suffix_str}{desc_str}")

        if computed_features:
            print("  Computed Features:")
            for feat in computed_features:
                dtype_name = feat.dtype.__name__ if hasattr(
                    feat.dtype, '__name__') else str(feat.dtype)
                suffix_str = f", suffix={feat.suffix}" if feat.suffix else ""
                desc_str = f" - {feat.description}" if feat.description else ""
                print(
                    f"    • {feat.name}: dtype={dtype_name}{suffix_str}{desc_str}")

        # 打印依赖关系
        if self.dependencies:
            print("\n[Dependencies]")
            for i, dep in enumerate(self.dependencies, 1):
                print(f"  {i}. {dep}")
        else:
            print("\n[Dependencies]")
            print("  (None)")

        print("=" * 70)


# ============================================================================
# 工具函数：从 DatasetDefinition 构建元数据
# ============================================================================

def build_metadata(definition: DatasetDefinition, dataset_name: str) -> DatasetMetadata:
    """
    从 DatasetDefinition（记录层）构建 DatasetMetadata

    参数:
        definition: 数据集定义（来自记录层）
        dataset_name: 数据集名称

    返回:
        完整的数据集元数据
    """
    # 1. 构建特征元数据字典
    features_dict: dict[str, FeatureMetadata] = {}

    # 确定哪些特征是源特征
    input_features = definition.get_input_features()
    input_feature_ids = {id(feat) for feat in input_features}

    for feat in definition.features:
        is_source = id(feat) in input_feature_ids

        feat_metadata = FeatureMetadata(
            name=feat.variable_name or feat.display_name,
            dtype=feat.dtype,
            suffix=feat.suffix,
            description=feat.description,
            is_source=is_source
        )
        features_dict[feat_metadata.name] = feat_metadata

    # 2. 构建依赖边列表
    dependencies: list[DependencyEdge] = []

    for call in definition.processor_calls:
        # 构建处理器元数据
        processor_metadata = ProcessorMetadata(
            processor_cls=call.processor_class,
            init_args=call.processor_init_args,
            init_kwargs=call.processor_init_kwargs
        )

        # 获取输入特征名称
        input_feature_names = [
            feat.variable_name or feat.display_name
            for feat in call.input_features
        ]

        # 为每个输出特征创建一个依赖边
        for output_feat in call.output_features:
            output_feature_name = output_feat.variable_name or output_feat.display_name

            dep = DependencyEdge(
                output_feature_name=output_feature_name,
                processor_metadata=processor_metadata,
                input_feature_names=input_feature_names
            )
            dependencies.append(dep)

    # 3. 创建数据集元数据
    return DatasetMetadata(
        dataset_name=dataset_name,
        features=features_dict,
        dependencies=dependencies
    )
