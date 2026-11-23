#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: core.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-09-28
创建时间: 13:27:08
描述: 基于工厂函数+overload的pipeline核心组件，提供类型安全的Stage和Feature创建接口

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing import overload
from typing_extensions import TypeVarTuple, Unpack, TypeAlias
from pathlib import Path
from typing import TypeVar, Type, List, Generic
from abc import ABC, abstractmethod
from pydantic import BaseModel

AllowedDtypes: TypeAlias = bytes | BaseModel | Path
TSampleDtype = TypeVar("TSampleDtype", bound=AllowedDtypes)


class _FeatureDeclaration(Generic[TSampleDtype]):
    """特征声明的内部实现类，用户通过Feature工厂函数创建实例。"""

    def __init__(
        self,
        name: str,
        dtype: Type[TSampleDtype],
        suffix: str | None = None,
        description: str | None = None,
    ) -> None:
        self.name = name
        self.dtype = dtype
        if dtype is bytes:
            if suffix is None:
                raise ValueError("suffix must be provided for dtype=bytes")
            self.suffix = suffix
        elif issubclass(dtype, BaseModel):
            self.suffix = suffix or ".json"
            if self.suffix != ".json":
                raise ValueError(
                    f"suffix must be .json for BaseModel, but got {suffix}")
        elif issubclass(dtype, Path):
            if suffix is not None:
                self.suffix = suffix
            else:
                self.suffix = ""
        else:
            # This check is primarily for static analysis and developer guidance.
            raise TypeError(
                f"dtype must be bytes or a subclass of BaseModel, but got {dtype}")

        self.description = description

    def as_path(self) -> _FeatureDeclaration[Path]:
        """将当前特征声明转换为Path类型的特征声明，用于文件路径传递。"""
        return _FeatureDeclaration(
            name=self.name,
            dtype=Path,
            suffix=self.suffix,
            description=self.description
        )


TSampleProcessorConfig = TypeVar("TSampleProcessorConfig", bound=BaseModel)

TSampleProcessorCallArgs = TypeVarTuple("TSampleProcessorCallArgs")
TCallArg1 = TypeVar("TCallArg1", bound=AllowedDtypes)
TCallArg2 = TypeVar("TCallArg2", bound=AllowedDtypes)
TCallArg3 = TypeVar("TCallArg3", bound=AllowedDtypes)
TCallOutput = TypeVar("TCallOutput", bound=AllowedDtypes | None)
TOutputNonNone = TypeVar("TOutputNonNone", bound=AllowedDtypes)


class BaseSampleBasedProcessor(ABC, Generic[TSampleProcessorConfig, Unpack[TSampleProcessorCallArgs], TCallOutput]):
    """处理器基类，定义了处理器的基本接口。"""

    def __init__(self, config: TSampleProcessorConfig) -> None:
        self.config = config

    @abstractmethod
    def __call__(self, *args: Unpack[TSampleProcessorCallArgs]) -> TCallOutput:
        raise RuntimeError(
            "BaseSampleBasedProcessor.__call__ should never be reached")  # pragma: no cover


class _StageDeclaration(Generic[TSampleProcessorConfig, Unpack[TSampleProcessorCallArgs], TCallOutput]):
    """阶段声明的内部实现类，用户通过Stage工厂函数创建实例。"""

    def __init__(self,
                 processor_cls: Type[BaseSampleBasedProcessor[TSampleProcessorConfig, Unpack[TSampleProcessorCallArgs], TCallOutput]],
                 process_config: TSampleProcessorConfig,
                 input_features: tuple[_FeatureDeclaration, ...],
                 output_features: tuple[_FeatureDeclaration, ...],
                 python_executable_path: Path
                 ) -> None:
        self.processor_cls = processor_cls
        self.process_config = process_config
        self.input_features = input_features
        self.output_features = output_features
        self.python_executable_path = python_executable_path


# ==================== 公共工厂函数接口 ====================

def Feature(
    name: str,
    dtype: Type[TSampleDtype],
    suffix: str | None = None,
    description: str | None = None,
) -> _FeatureDeclaration[TSampleDtype]:
    """创建特征声明的工厂函数，保持泛型推断能力。

    Args:
        name: 特征名称
        dtype: 特征数据类型，支持 bytes | BaseModel | Path
        suffix: 文件后缀，bytes类型必须提供
        description: 特征描述

    Returns:
        特征声明实例

    Example:
        >>> audio_feature = Feature(name="audio", dtype=bytes, suffix=".wav")
        >>> config_feature = Feature(name="config", dtype=MyConfig)
    """
    return _FeatureDeclaration(name=name, dtype=dtype, suffix=suffix, description=description)


# Stage工厂函数的overload定义 - 覆盖常见的输入输出组合

@overload
def Stage(
    *,
    processor_cls: Type[BaseSampleBasedProcessor[TSampleProcessorConfig, TCallArg1, None]],
    process_config: TSampleProcessorConfig,
    input_features: tuple[_FeatureDeclaration[TCallArg1]],
    output_features: tuple[()],
    python_executable_path: Path,
) -> _StageDeclaration[TSampleProcessorConfig, TCallArg1, None]:
    """1输入，无输出的处理阶段。"""
    ...


@overload
def Stage(
    *,
    processor_cls: Type[BaseSampleBasedProcessor[TSampleProcessorConfig, TCallArg1, TCallArg2, None]],
    process_config: TSampleProcessorConfig,
    input_features: tuple[_FeatureDeclaration[TCallArg1], _FeatureDeclaration[TCallArg2]],
    output_features: tuple[()],
    python_executable_path: Path,
) -> _StageDeclaration[TSampleProcessorConfig, TCallArg1, TCallArg2, None]:
    """2输入，无输出的处理阶段。"""
    ...


@overload
def Stage(
    *,
    processor_cls: Type[BaseSampleBasedProcessor[TSampleProcessorConfig, TCallArg1, TCallArg2, TCallArg3, None]],
    process_config: TSampleProcessorConfig,
    input_features: tuple[_FeatureDeclaration[TCallArg1], _FeatureDeclaration[TCallArg2], _FeatureDeclaration[TCallArg3]],
    output_features: tuple[()],
    python_executable_path: Path,
) -> _StageDeclaration[TSampleProcessorConfig, TCallArg1, TCallArg2, TCallArg3, None]:
    """3输入，无输出的处理阶段。"""
    ...


@overload
def Stage(
    *,
    processor_cls: Type[BaseSampleBasedProcessor[TSampleProcessorConfig, TCallArg1, TOutputNonNone]],
    process_config: TSampleProcessorConfig,
    input_features: tuple[_FeatureDeclaration[TCallArg1]],
    output_features: tuple[_FeatureDeclaration[TOutputNonNone]],
    python_executable_path: Path,
) -> _StageDeclaration[TSampleProcessorConfig, TCallArg1, TOutputNonNone]:
    """1输入，1输出的处理阶段。"""
    ...


@overload
def Stage(
    *,
    processor_cls: Type[BaseSampleBasedProcessor[TSampleProcessorConfig, TCallArg1, TCallArg2, TOutputNonNone]],
    process_config: TSampleProcessorConfig,
    input_features: tuple[_FeatureDeclaration[TCallArg1], _FeatureDeclaration[TCallArg2]],
    output_features: tuple[_FeatureDeclaration[TOutputNonNone]],
    python_executable_path: Path,
) -> _StageDeclaration[TSampleProcessorConfig, TCallArg1, TCallArg2, TOutputNonNone]:
    """2输入，1输出的处理阶段。"""
    ...


def Stage(
    *,
    processor_cls: Type[BaseSampleBasedProcessor],
    process_config: TSampleProcessorConfig,
    input_features: tuple[_FeatureDeclaration, ...],
    output_features: tuple[()] | tuple[_FeatureDeclaration, ...],
    python_executable_path: Path,
) -> _StageDeclaration:
    """创建处理阶段的工厂函数，使用overload提供类型安全。

    Args:
        processor_cls: 处理器类
        process_config: 处理器配置
        input_features: 输入特征列表
        output_features: 输出特征列表，空元组表示无输出
        python_executable_path: Python可执行文件路径

    Returns:
        阶段声明实例

    Example:
        >>> stage = Stage(
        ...     processor_cls=AudioProcessor,
        ...     process_config=AudioConfig(sr=16000),
        ...     input_features=(input_audio,),
        ...     output_features=(output_audio,),
        ...     python_executable_path=Path(".venv/base/bin/python")
        ... )
    """
    return _StageDeclaration(
        processor_cls=processor_cls,
        process_config=process_config,
        input_features=input_features,
        output_features=output_features,
        python_executable_path=python_executable_path,
    )
