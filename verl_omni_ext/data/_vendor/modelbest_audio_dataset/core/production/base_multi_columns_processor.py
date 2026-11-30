#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: base_multi_columns_processor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-16
描述: 支持多列输入输出的处理器基类

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import Dict, TypeVar, Type, List, Any, Tuple, Generic
from abc import ABC, abstractmethod
from modelbest_audio_dataset.modelbest_sdk_toolkits import IdxTrace

from modelbest_audio_dataset.core.shared import BaseStaticColumn, TBaseStaticColumnData, ColumnsDictData
from modelbest_audio_dataset.core.production.base_processor import BaseProcessor
from modelbest_audio_dataset.core.production.log_info import LogInfo, OutputWithLog


class BaseMultiColumnsProcessor(BaseProcessor[Tuple[IdxTrace, ColumnsDictData], OutputWithLog[ColumnsDictData]]):
    """支持多列输入输出的处理器基类"""

    @classmethod
    @abstractmethod
    def input_columns(cls) -> List[Type[BaseStaticColumn]]:
        """定义输入列类型列表"""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def output_columns(cls) -> List[Type[BaseStaticColumn]]:
        """定义输出列类型列表"""
        raise NotImplementedError

    @abstractmethod
    def initialize(self) -> None:
        """初始化处理器，加载模型等资源"""
        raise NotImplementedError

    @classmethod
    def validate_inputs(cls, inputs: ColumnsDictData) -> None:
        """验证输入数据的完整性"""
        for column_type in cls.input_columns():
            if not inputs.has_column(column_type):
                raise ValueError(
                    f"Missing required input column: {column_type.column_name()}")

    def process(self, inputs: Tuple[IdxTrace, ColumnsDictData]) -> OutputWithLog[ColumnsDictData]:
        """处理数据"""
        idx_trace, inputs_columns_data = inputs
        self.validate_inputs(inputs_columns_data)
        outputs, log_info = self.core_process(idx_trace, inputs_columns_data)
        self.validate_outputs(outputs)
        return OutputWithLog(output=outputs, log_info=log_info)

    @classmethod
    def validate_outputs(cls, outputs: ColumnsDictData) -> None:
        """验证输出数据的完整性"""
        for column_type in cls.output_columns():
            if not outputs.has_column(column_type):
                raise ValueError(
                    f"Missing required output column: {column_type.column_name()}")

    @abstractmethod
    def core_process(self, idx_trace: IdxTrace, inputs: ColumnsDictData) -> Tuple[ColumnsDictData, LogInfo]:
        """实际的处理逻辑，需要子类实现"""
        raise NotImplementedError

    @classmethod
    def processor_name(cls) -> str:
        """处理器名称"""
        return cls.__name__
