#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: validator.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 图验证器

GraphValidator 验证 ComputationGraph 的合法性：
- 检查空图
- 检查未使用的输入
- 检测环路

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Set
from dataclasses import dataclass, field

from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.computation_graph import ComputationGraph
from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.nodes import ProcessorNode


@dataclass
class GraphValidationResult:
    """图验证结果"""
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    num_inputs: int = 0
    num_outputs: int = 0
    num_processors: int = 0

    def __bool__(self) -> bool:
        return self.is_valid


class GraphValidator:
    """图验证器"""

    def __init__(self, graph: ComputationGraph):
        self.graph = graph

    def validate(self) -> GraphValidationResult:
        """验证计算图"""
        result = GraphValidationResult(is_valid=True)

        input_nodes = self.graph.get_input_nodes()
        output_nodes = self.graph.get_output_nodes()

        result.num_inputs = len(input_nodes)
        result.num_outputs = len(output_nodes)
        result.num_processors = len(self.graph.processor_nodes)

        # 检查空图
        if not self.graph.processor_nodes:
            result.errors.append("计算图为空")
            result.is_valid = False
            return result

        # 检查未使用的输入
        for node in input_nodes:
            if len(node.outgoing_edges) == 0:
                result.warnings.append(f"输入 '{node.display_name}' 未被使用")

        # 检测环路
        has_cycle = self._detect_cycle()
        if has_cycle:
            result.errors.append("检测到环路")
            result.is_valid = False

        return result

    def _detect_cycle(self) -> bool:
        """检测环路（DFS）"""
        visited: Set[ProcessorNode] = set()
        in_stack: Set[ProcessorNode] = set()

        def dfs(proc_node: ProcessorNode) -> bool:
            if proc_node in in_stack:
                return True  # 发现环路
            if proc_node in visited:
                return False

            visited.add(proc_node)
            in_stack.add(proc_node)

            # 遍历后继处理器节点
            for out_data_node in proc_node.output_data_nodes:
                for next_proc_node in out_data_node.outgoing_edges:
                    if dfs(next_proc_node):
                        return True

            in_stack.remove(proc_node)
            return False

        for proc_node in self.graph.processor_nodes:
            if proc_node not in visited:
                if dfs(proc_node):
                    return True

        return False

    def show_validation_result(self, result: GraphValidationResult) -> None:
        """展示验证结果"""
        print("\n" + "=" * 70)
        print("图验证结果 (Validation Result)")
        print("=" * 70)

        print(f"\n[统计信息]")
        print(f"  • 输入节点: {result.num_inputs}")
        print(f"  • 输出节点: {result.num_outputs}")
        print(f"  • 处理器节点: {result.num_processors}")

        if result.errors:
            print(f"\n[错误] ❌")
            for error in result.errors:
                print(f"  • {error}")

        if result.warnings:
            print(f"\n[警告] ⚠️")
            for warning in result.warnings:
                print(f"  • {warning}")

        if result.is_valid:
            print(f"\n✅ 验证通过")
        else:
            print(f"\n❌ 验证失败")

        print("=" * 70)
