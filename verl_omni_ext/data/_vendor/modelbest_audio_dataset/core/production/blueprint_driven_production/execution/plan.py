#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: plan.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 执行计划定义

ExecutionPlan 包含：
- ordered_processors: 拓扑排序后的处理器执行顺序
- parallel_groups: 可并行执行的处理器分组

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import List
from dataclasses import dataclass

from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.nodes import ProcessorNode


@dataclass
class ExecutionPlan:
    """执行计划"""
    ordered_processors: List[ProcessorNode]
    parallel_groups: List[List[ProcessorNode]]

    def show(self) -> None:
        """展示执行计划"""
        print("\n" + "=" * 70)
        print("执行计划 (Execution Plan)")
        print("=" * 70)

        print(f"\n总处理器数: {len(self.ordered_processors)}")
        print(f"并行组数: {len(self.parallel_groups)}")

        print("\n[拓扑排序后的执行顺序]")
        for i, proc_node in enumerate(self.ordered_processors, 1):
            print(f"  {i}. {proc_node}")

        print("\n[可并行执行的分组]")
        for i, group in enumerate(self.parallel_groups, 1):
            print(f"  组 {i} (可并行 {len(group)} 个处理器):")
            for proc_node in group:
                print(f"    - {proc_node}")

        print("=" * 70)
