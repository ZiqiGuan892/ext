#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: builder.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 图构建器

GraphBuilder 从 DatasetDefinition 构建 ComputationGraph：
- 为每个 Feature 创建 DataNode
- 为每个 ProcessorCall 创建 ProcessorNode
- 建立节点间的连接

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Any, Dict, List

from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.dataset_definition import DatasetDefinition
from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.nodes import DataNode, ProcessorNode
from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.computation_graph import ComputationGraph


class GraphBuilder:
    """
    图构建器（从记录构建二部图）

    职责：
    - 从 DatasetDefinition 构建 ComputationGraph
    - 创建数据节点和处理器节点
    - 建立节点间的连接
    """

    def __init__(self, definition: DatasetDefinition):
        self.definition = definition

    def build(self) -> ComputationGraph:
        """构建计算图"""
        # 1. 为每个 Feature 创建 DataNode
        feature_to_datanode: Dict[Feature[Any], DataNode] = {}
        for feature_ref in self.definition.features:
            data_node = DataNode(feature_ref=feature_ref)
            feature_to_datanode[feature_ref] = data_node

        # 2. 为每个 ProcessorCall 创建 ProcessorNode
        processor_nodes: List[ProcessorNode] = []
        for call in self.definition.processor_calls:
            proc_node = ProcessorNode(processor_call=call)

            # 连接输入数据节点
            for inp_feat in call.input_features:
                inp_data_node = feature_to_datanode[inp_feat]
                proc_node.input_data_nodes.append(inp_data_node)
                inp_data_node.outgoing_edges.append(proc_node)

            # 连接输出数据节点
            for out_feat in call.output_features:
                out_data_node = feature_to_datanode[out_feat]

                # 检查是否已经有输入边（一个DataNode只能有一个生产者）
                if out_data_node.incoming_edge is not None:
                    raise RuntimeError(
                        f"DataNode '{out_data_node.display_name}' 已经有输入边 "
                        f"(来自 {out_data_node.incoming_edge.processor_name})，"
                        f"不能再次设置输入边 (来自 {proc_node.processor_name})"
                    )

                proc_node.output_data_nodes.append(out_data_node)
                out_data_node.incoming_edge = proc_node

            processor_nodes.append(proc_node)

        # 3. 创建图
        data_nodes = list(feature_to_datanode.values())
        return ComputationGraph(data_nodes, processor_nodes)
