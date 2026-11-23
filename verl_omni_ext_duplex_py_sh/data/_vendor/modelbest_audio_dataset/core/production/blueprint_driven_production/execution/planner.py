#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: planner.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 执行计划生成器

ExecutionPlanner 生成执行计划：
- 拓扑排序：确定处理器的执行顺序
- 并行分组：识别可以并行执行的处理器

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Dict, Set

from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.computation_graph import ComputationGraph
from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.nodes import ProcessorNode
from modelbest_audio_dataset.core.production.blueprint_driven_production.execution.plan import ExecutionPlan


class ExecutionPlanner:
    """执行计划生成器"""

    def __init__(self, graph: ComputationGraph):
        self.graph = graph

    def create_plan(self) -> ExecutionPlan:
        """创建执行计划"""
        ordered = self._topological_sort()
        groups = self._create_parallel_groups(ordered)
        return ExecutionPlan(ordered, groups)

    def _topological_sort(self) -> List[ProcessorNode]:
        """拓扑排序（Kahn 算法）"""
        # 计算入度
        in_degree: Dict[ProcessorNode, int] = {}
        for proc_node in self.graph.processor_nodes:
            degree = 0
            for inp_data_node in proc_node.input_data_nodes:
                if inp_data_node.incoming_edge is not None:
                    degree += 1
            in_degree[proc_node] = degree

        # Kahn 算法
        queue = [node for node, degree in in_degree.items() if degree == 0]
        result: List[ProcessorNode] = []

        while queue:
            proc_node = queue.pop(0)
            result.append(proc_node)

            # 更新后继节点的入度
            for out_data_node in proc_node.output_data_nodes:
                for next_proc_node in out_data_node.outgoing_edges:
                    in_degree[next_proc_node] -= 1
                    if in_degree[next_proc_node] == 0:
                        queue.append(next_proc_node)

        if len(result) != len(self.graph.processor_nodes):
            # 找出未被处理的节点
            unprocessed = set(self.graph.processor_nodes) - set(result)
            unprocessed_names = [node.processor_name for node in unprocessed]
            raise RuntimeError(
                f"计算图存在环路，无法进行拓扑排序。"
                f"涉及的处理器: {unprocessed_names}"
            )

        return result

    def _create_parallel_groups(self, ordered: List[ProcessorNode]) -> List[List[ProcessorNode]]:
        """创建并行分组"""
        groups: List[List[ProcessorNode]] = []
        remaining = set(ordered)

        while remaining:
            executed = set(ordered) - remaining
            current_group = []

            for proc_node in remaining:
                # 检查所有依赖是否已执行
                can_execute = True
                for inp_data_node in proc_node.input_data_nodes:
                    if inp_data_node.incoming_edge is not None:
                        if inp_data_node.incoming_edge in remaining:
                            can_execute = False
                            break

                if can_execute:
                    current_group.append(proc_node)

            if not current_group:
                # 如果无法继续分组但还有剩余节点，说明存在问题
                if remaining:
                    remaining_names = [
                        node.processor_name for node in remaining]
                    raise RuntimeError(
                        f"并行分组失败，无法处理剩余处理器: {remaining_names}。"
                        f"可能存在循环依赖或图结构错误。"
                    )
                break

            groups.append(current_group)
            remaining -= set(current_group)

        return groups
