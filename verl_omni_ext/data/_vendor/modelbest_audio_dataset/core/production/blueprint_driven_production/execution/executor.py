#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: executor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-14
创建时间: 02:58:55
描述: 数据集执行器，负责执行完整的数据集生产流程

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Dict
from pathlib import Path

from modelbest_audio_dataset.core.production.blueprint_driven_production.storage.file_manager import FilePathManager
from modelbest_audio_dataset.core.production.blueprint_driven_production.execution.processor_runner import ProcessorRunner
from modelbest_audio_dataset.core.production.blueprint_driven_production.execution.planner import ExecutionPlanner

if TYPE_CHECKING:
    from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.computation_graph import ComputationGraph


class DatasetExecutor:
    """
    数据集执行器

    负责：
    - 按拓扑排序顺序执行所有处理器
    - 提供dry_run功能分析待处理数据
    """

    def __init__(
        self,
        graph: 'ComputationGraph',
        dataset_name: str,
        base_dir: str | Path = "."
    ):
        """
        初始化数据集执行器

        参数:
            graph: 计算图
            dataset_name: 数据集名称
            base_dir: 基础目录
        """
        self.graph = graph
        self.dataset_name = dataset_name
        self.file_manager = FilePathManager(base_dir)

        # 创建执行计划
        planner = ExecutionPlanner(graph)
        self.execution_plan = planner.create_plan()

    def run(
        self,
        max_retries: int = 1,
        cpu_workers: int | None = None,
        gpu_workers: int | None = None
    ) -> None:
        """
        运行数据集生产流程

        参数:
            max_retries: 单个样本的最大重试次数（默认 1）
            cpu_workers: CPU 任务的并行进程数（默认 1）
            gpu_workers: GPU 任务的并行进程数（默认根据 gpu_per_worker 和可用 GPU 数量自动计算）
        """
        print("\n" + "=" * 70)
        print(f"开始执行数据集生产: {self.dataset_name}")
        print("=" * 70)

        # 检查源特征是否有数据
        input_nodes = self.graph.get_input_nodes()
        if not input_nodes:
            print("错误: 没有输入特征")
            return

        for input_node in input_nodes:
            feature = input_node.feature_ref
            feature_name = feature.variable_name or feature.display_name
            suffix = feature.suffix or "bin"
            tag = feature.tag

            file_ids = self.file_manager.scan_file_ids(
                self.dataset_name, feature_name, tag=tag, suffix=suffix
            )

            if len(file_ids) == 0:
                print(f"错误: 源特征 '{feature_name}' 没有找到任何数据")
                print(
                    f"  预期路径: {self.file_manager.get_feature_dir(self.dataset_name, feature_name)}")
                print(f"  预期文件格式: <file_id>.{tag or feature_name}.{suffix}")
                return
            else:
                print(f"源特征 '{feature_name}': 找到 {len(file_ids)} 个文件")

        print()

        # 按拓扑排序顺序执行每个处理器
        total_processors = len(self.execution_plan.ordered_processors)

        for i, processor_node in enumerate(self.execution_plan.ordered_processors, 1):
            print(f"[{i}/{total_processors}] 处理器: {processor_node.processor_name}")

            # 创建runner并执行
            runner = ProcessorRunner(
                processor_node=processor_node,
                dataset_name=self.dataset_name,
                file_manager=self.file_manager,
                max_retries=max_retries
            )

            stats = runner.run(cpu_workers=cpu_workers,
                               gpu_workers=gpu_workers)

            # 如果全部失败，提示用户
            if stats["total"] > 0 and stats["success"] == 0:
                print(f"  警告: 所有样本处理失败")

            print()

        print("=" * 70)
        print("数据集生产完成")
        print("=" * 70)

    def _compute_predicted_counts(self) -> Dict[int, int]:
        """
        计算预测的文件数量（假设每个处理器 100% 成功）

        返回:
            Dict[data_node_id, predicted_count]
        """
        predicted_counts: Dict[int, int] = {}

        # 1. 初始化：扫描源节点的实际文件数
        input_nodes = self.graph.get_input_nodes()
        for input_node in input_nodes:
            feature = input_node.feature_ref
            feature_name = feature.variable_name or feature.display_name
            suffix = feature.suffix or "bin"
            tag = feature.tag

            file_ids = self.file_manager.scan_file_ids(
                self.dataset_name, feature_name, tag=tag, suffix=suffix
            )
            node_id = id(input_node)
            predicted_counts[node_id] = len(file_ids)

        # 2. 按拓扑顺序传播
        for processor_node in self.execution_plan.ordered_processors:
            # 2.1 计算输入的交集（最小值）
            input_counts = []
            for data_node in processor_node.input_data_nodes:
                node_id = id(data_node)
                if node_id in predicted_counts:
                    input_counts.append(predicted_counts[node_id])

            if not input_counts:
                continue

            # 输入交集 = min(所有输入的数量)
            min_input_count = min(input_counts)

            # 2.2 计算已完成的输出（取交集）
            completed_counts = []
            for data_node in processor_node.output_data_nodes:
                feature = data_node.feature_ref
                feature_name = feature.variable_name or feature.display_name
                suffix = feature.suffix or "bin"
                tag = feature.tag

                file_ids = self.file_manager.scan_file_ids(
                    self.dataset_name, feature_name, tag=tag, suffix=suffix
                )
                completed_counts.append(len(file_ids))

            completed_count = min(completed_counts) if completed_counts else 0

            # 2.3 预期待处理 = 输入交集 - 已完成
            predicted_pending = max(0, min_input_count - completed_count)

            # 2.4 假设 100% 成功，传播到输出节点
            predicted_output_count = completed_count + predicted_pending
            for data_node in processor_node.output_data_nodes:
                node_id = id(data_node)
                predicted_counts[node_id] = predicted_output_count

        return predicted_counts

    def dry_run(self) -> None:
        """
        Dry run模式：预测性分析（假设每个处理器100%成功）
        """
        print("\n" + "=" * 70)
        print(f"Dry Run 分析: {self.dataset_name}")
        print("=" * 70)

        # 计算预测的文件数量
        predicted_counts = self._compute_predicted_counts()

        # 检查输入特征
        print("\n[源特征状态]")
        input_nodes = self.graph.get_input_nodes()

        if not input_nodes:
            print("  错误: 没有输入特征")
            return

        for input_node in input_nodes:
            feature = input_node.feature_ref
            feature_name = feature.variable_name or feature.display_name
            suffix = feature.suffix or "bin"
            tag = feature.tag

            file_ids = self.file_manager.scan_file_ids(
                self.dataset_name, feature_name, tag=tag, suffix=suffix
            )

            if len(file_ids) == 0:
                print(f"  ✗ '{feature_name}': 无数据")
            else:
                print(f"  ✓ '{feature_name}': {len(file_ids)} 个文件")

        # 分析每个处理器（使用预测数量）
        print(f"\n[处理器分析]")
        total_processors = len(self.execution_plan.ordered_processors)

        for i, processor_node in enumerate(self.execution_plan.ordered_processors, 1):
            print(
                f"\n  [{i}/{total_processors}] {processor_node.processor_name}")

            # 输入统计（区分已有和预计新增）
            input_displays = []
            for data_node in processor_node.input_data_nodes:
                feature = data_node.feature_ref
                feature_name = feature.variable_name or feature.display_name
                suffix = feature.suffix or "bin"
                tag = feature.tag

                # 当前已有的数量
                current_file_ids = self.file_manager.scan_file_ids(
                    self.dataset_name, feature_name, tag=tag, suffix=suffix
                )
                current_count = len(current_file_ids)

                # 预测的总数量
                node_id = id(data_node)
                predicted_count = predicted_counts.get(node_id, 0)

                # 预计上游生产的数量
                expected_new = max(0, predicted_count - current_count)

                if expected_new > 0:
                    input_displays.append(
                        f"{data_node.display_name}({current_count}+{expected_new})")
                else:
                    input_displays.append(
                        f"{data_node.display_name}({current_count})")

            # 输出统计（当前实际值）
            output_displays = []
            for data_node in processor_node.output_data_nodes:
                feature = data_node.feature_ref
                feature_name = feature.variable_name or feature.display_name
                suffix = feature.suffix or "bin"
                tag = feature.tag

                file_ids = self.file_manager.scan_file_ids(
                    self.dataset_name, feature_name, tag=tag, suffix=suffix
                )
                output_displays.append(
                    f"{data_node.display_name}({len(file_ids)})")

            # 计算预期待处理数量
            input_counts = [predicted_counts.get(id(dn), 0)
                            for dn in processor_node.input_data_nodes]
            min_input = min(input_counts) if input_counts else 0

            completed_counts = []
            for data_node in processor_node.output_data_nodes:
                feature = data_node.feature_ref
                feature_name = feature.variable_name or feature.display_name
                suffix = feature.suffix or "bin"
                tag = feature.tag
                file_ids = self.file_manager.scan_file_ids(
                    self.dataset_name, feature_name, tag=tag, suffix=suffix
                )
                completed_counts.append(len(file_ids))

            completed = min(completed_counts) if completed_counts else 0
            predicted_pending = max(0, min_input - completed)

            print(f"    输入特征: {', '.join(input_displays)}")
            print(f"    输出特征: {', '.join(output_displays)}")
            print(f"    预期待处理: {predicted_pending} 个样本")

            if predicted_pending == 0:
                print(f"    状态: ✓ 已完成")
            else:
                print(f"    状态: → 待处理")

        print("\n" + "=" * 70)
        print("Dry Run 分析完成")
        print("=" * 70)
