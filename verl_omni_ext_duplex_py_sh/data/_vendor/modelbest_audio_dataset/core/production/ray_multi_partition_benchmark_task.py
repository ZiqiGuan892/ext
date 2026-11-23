#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ray_multi_partition_benchmark_task.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-09-21
创建时间: 00:00:00
描述: 多列分区生产流程的纯测速实现（不落盘）。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Dict, Type
from ray import logger

from modelbest_audio_dataset.modelbest_sdk_toolkits import MbTablePartition
from modelbest_audio_dataset.core.production.parallel_ray_manager import (
    ParallelTaskManager,
    TaskConfig,
)
from modelbest_audio_dataset.core.production.base_multi_columns_processor import (
    BaseMultiColumnsProcessor,
    ColumnsDictData,
)
from modelbest_audio_dataset.core.production.ray_multi_partition_task import (
    MultiPartitionTaskIterator,
    MultiPartitionTaskDataConfig,
    check_partitions_aligned,
)
from modelbest_audio_dataset.core.production.ray_partition_task import (
    distribute_sstable_list,
    get_file_count_list,
    TaskWriterBase,
    ProgressMonitor,
)
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn
from modelbest_audio_dataset.utils.fold_distribution import FoldDistribution
from modelbest_audio_dataset.core.production.log_info import OutputWithLog


class RayMultiPartitionBenchmarkTask:
    """多列分区任务（Benchmark 版本）

    - 读取已有存储（src_folders）
    - 基于 fold 配置选择本次要处理的文件子集
    - 不落盘；仅使用 No-Op Writer 统计速率与日志
    """

    def __init__(
        self,
        processor: BaseMultiColumnsProcessor,
        data_config: MultiPartitionTaskDataConfig,
        task_config: TaskConfig,
        n_task: int,
    ) -> None:
        # 初始化partition
        self.partitions: Dict[Type[BaseStaticColumn], MbTablePartition] = {
            column_type: MbTablePartition(src_folder)
            for column_type, src_folder in data_config.src_folders.items()
        }
        # 校验对齐
        check_partitions_aligned(self.partitions)

        # 基于 fold 切分全部文件，忽略目标是否已完成
        first_partition = next(iter(self.partitions.values()))
        all_files = first_partition.file_name_list
        fold_distribution = FoldDistribution.get_fold_distribution(
            len(all_files), data_config.total_fold
        )
        fold_range = fold_distribution.fold_range_list[data_config.fold_idx]
        self.todo_list = all_files[fold_range.start: fold_range.end]

        logger.info(f"[benchmark] todo_list: {self.todo_list}")
        self.subtask_lists = distribute_sstable_list(self.todo_list, n_task)

        # 迭代器
        self.iterators = [
            MultiPartitionTaskIterator(self.partitions, subtask_list)
            for subtask_list in self.subtask_lists
        ]

        # 处理器
        self.processor = processor
        self.processors = [processor for _ in range(n_task)]

        # No-Op 写入器（仅统计）
        self.writers = [
            MultiPartitionTaskNoOpWriter(
                expected_total_count=sum(
                    get_file_count_list(first_partition, subtask_list)
                ),
                subtask_id=i,
            )
            for i, subtask_list in enumerate(self.subtask_lists)
        ]

        self.task_config = task_config
        self.n_task = n_task

    def run(self) -> None:
        if not self.todo_list:
            logger.info("[benchmark] no files to process under current fold")
            return

        manager = ParallelTaskManager(
            self.task_config, self.n_task, self.iterators, self.processors, self.writers
        )
        manager.run()


class MultiPartitionTaskNoOpWriter(TaskWriterBase[OutputWithLog[ColumnsDictData]]):
    """多列分区任务写入器（No-Op 版本）

    不进行任何落盘，仅做计数与日志合并，用于测速 benchmark-only 场景。
    """

    def __init__(self, expected_total_count: int, subtask_id: int = 0):
        self.total_count = 0
        self.expected_total_count = expected_total_count
        self.subtask_id = subtask_id
        self.progress_monitor = ProgressMonitor(
            self.expected_total_count, subtask_id=subtask_id)

    def save(self, output_with_log: OutputWithLog[ColumnsDictData]) -> None:
        self.total_count += 1
        self.progress_monitor.update(
            count=1, log_info=output_with_log.log_info)

    def finish(self) -> None:
        if self.total_count != self.expected_total_count:
            raise ValueError(
                f"[subtask_id: {self.subtask_id}] total count mismatch (noop writer): expected {self.expected_total_count}, got {self.total_count}")

    def log(self) -> None:
        self.progress_monitor.log()
