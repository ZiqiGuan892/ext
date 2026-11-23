#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: computation_graph.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 计算图定义

ComputationGraph 是二部图结构：
- 数据节点（DataNode）
- 处理器节点（ProcessorNode）
- 隐式边（通过节点间的引用表示）

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import List

from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.nodes import DataNode, ProcessorNode


class ComputationGraph:
    """
    计算图（二部图）

    包含：
    - 数据节点（DataNode）
    - 处理器节点（ProcessorNode）
    - 隐式边（通过节点间的引用表示）
    """

    def __init__(
        self,
        data_nodes: List[DataNode],
        processor_nodes: List[ProcessorNode]
    ):
        self.data_nodes = data_nodes
        self.processor_nodes = processor_nodes

    def get_input_nodes(self) -> List[DataNode]:
        """获取输入节点"""
        return [node for node in self.data_nodes if node.is_input()]

    def get_output_nodes(self) -> List[DataNode]:
        """获取输出节点"""
        return [node for node in self.data_nodes if node.is_output()]

    def show_graph(self) -> None:
        """展示计算图"""
        print("\n" + "=" * 70)
        print("计算图 (Computation Graph - Bipartite)")
        print("=" * 70)

        input_nodes = self.get_input_nodes()
        output_nodes = self.get_output_nodes()

        print(f"\n[统计信息]")
        print(f"  • 数据节点: {len(self.data_nodes)}")
        print(f"  • 处理器节点: {len(self.processor_nodes)}")
        print(f"  • 输入节点: {len(input_nodes)}")
        print(f"  • 输出节点: {len(output_nodes)}")

        print(f"\n[输入数据节点]")
        for node in input_nodes:
            alias_str = f" aka '{node.feature_ref.alias}'" if node.feature_ref.alias else ""
            suffix_str = f" [{node.feature_ref.suffix}]" if node.feature_ref.suffix else ""
            var_str = node.feature_ref.variable_name or "<unnamed>"
            print(f"  • {var_str}: {node.dtype.__name__}{suffix_str}{alias_str}")

        print(f"\n[处理器节点]")
        for proc_node in self.processor_nodes:
            print(f"  {proc_node}")

        print(f"\n[输出数据节点]")
        for node in output_nodes:
            var_str = node.feature_ref.variable_name or "<unnamed>"
            print(f"  • {var_str}: {node.dtype.__name__}")

        print("=" * 70)
