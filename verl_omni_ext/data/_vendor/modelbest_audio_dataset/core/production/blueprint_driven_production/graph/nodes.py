#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: nodes.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 计算图节点定义

包含：
- DataNode: 数据节点（表示特征）
- ProcessorNode: 处理器节点（表示处理器调用）

二部图结构：
- DataNode ←→ ProcessorNode（输入输出关系）

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Any, List, Optional, Type
from dataclasses import dataclass, field

from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.processor_call import ProcessorCall


@dataclass
class DataNode:
    """
    数据节点（点）

    表示计算图中的数据，如输入特征、中间特征、输出特征
    """
    feature_ref: Feature[Any]  # 对应的 Feature

    # 图连接（通过边连接）
    incoming_edge: Optional['ProcessorNode'] = None  # 输入边（产生此数据的处理器）
    outgoing_edges: List['ProcessorNode'] = field(
        default_factory=list)  # 输出边（使用此数据的处理器）

    @property
    def display_name(self) -> str:
        return self.feature_ref.display_name

    @property
    def dtype(self) -> Type:
        return self.feature_ref.dtype

    def is_input(self) -> bool:
        """是否为输入节点"""
        return self.incoming_edge is None

    def is_output(self) -> bool:
        """是否为输出节点"""
        return len(self.outgoing_edges) == 0

    def __repr__(self) -> str:
        return f"DataNode({self.display_name}: {self.dtype.__name__})"


@dataclass(eq=False)
class ProcessorNode:
    """
    处理器节点（点）

    表示计算图中的处理器（一次调用）
    """
    processor_call: ProcessorCall  # 对应的 ProcessorCall

    # 图连接
    input_data_nodes: List[DataNode] = field(default_factory=list)   # 输入数据节点
    output_data_nodes: List[DataNode] = field(default_factory=list)  # 输出数据节点

    def __hash__(self) -> int:
        """使用对象ID作为哈希"""
        return id(self)

    def __eq__(self, other: object) -> bool:
        """基于对象identity判断相等"""
        return self is other

    @property
    def processor_name(self) -> str:
        return self.processor_call.processor_name

    @property
    def call_id(self) -> int:
        return self.processor_call.call_id

    def create_processor_instance(self) -> object:
        """创建处理器实例"""
        return self.processor_call.processor_class(
            *self.processor_call.processor_init_args,
            **self.processor_call.processor_init_kwargs
        )

    def __repr__(self) -> str:
        input_names = ', '.join(
            node.display_name for node in self.input_data_nodes)
        output_names = ', '.join(
            node.display_name for node in self.output_data_nodes)

        if len(self.output_data_nodes) > 1:
            outputs_str = f"({output_names})"
        else:
            outputs_str = output_names

        return f"[ProcNode {self.call_id}] {outputs_str} = {self.processor_name}({input_names})"
