#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ray_multi_partition_task.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-16
描述: 构建一个通用的mbpartition的分布式处理任务，支持多列输入输出

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import os
from typing import List, Optional, Dict, Type, Tuple, Any, TypeVar
from typing_extensions import Self
from pydantic import BaseModel, Field, model_validator
from ray import logger

from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    IdxTrace,
    MbTablePartition,
    Messages
)
from modelbest_audio_dataset.core.production.parallel_ray_manager import (
    ParallelTaskManager,
    TaskConfig,
)
from modelbest_audio_dataset.core.production.base_multi_columns_processor import (
    BaseMultiColumnsProcessor,
    ColumnsDictData
)
from modelbest_audio_dataset.core.production.log_info import (
    LogInfo,
    OutputWithLog
)
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn, BaseStaticColumnData, TBaseStaticColumnData
from modelbest_audio_dataset.core.production.ray_partition_task import (
    get_todo_sstable_list,
    distribute_sstable_list,
    get_file_count_list,
    SingleFilePartitionTaskWriter,
    TaskWriterBase,
    ProgressMonitor,
    PartitionTaskIterator,
    PartitionTaskWriter
)


class MultiPartitionTaskIterator:
    """多列分区任务迭代器

    基于单列迭代器PartitionTaskIterator实现，负责同步读取多个列的数据。

    Attributes:
        iterators: 各列的迭代器
        file_name_list: 需要处理的文件列表
    """

    def __init__(self, partitions: Dict[Type[BaseStaticColumn], MbTablePartition], file_name_list: List[str]) -> None:
        self.iterators = {
            column_type: PartitionTaskIterator(partition, file_name_list)
            for column_type, partition in partitions.items()
        }
        self.file_name_list = file_name_list

    def __iter__(self):
        return self

    def __next__(self) -> Tuple[IdxTrace, ColumnsDictData]:
        try:
            # 从所有迭代器获取数据
            columns_data = ColumnsDictData()
            idx_trace: Optional[IdxTrace] = None

            for column_type, iterator in self.iterators.items():
                cur_idx_trace, record = next(iterator)
                if idx_trace is None:
                    idx_trace = cur_idx_trace
                else:
                    if cur_idx_trace != idx_trace:
                        raise RuntimeError(
                            f"idx_trace不一致: {cur_idx_trace} != {idx_trace}")

                messages = Messages.deserialize(record)
                data_kclass: Type[BaseStaticColumnData] = column_type.data_kclass(
                )
                data = data_kclass.from_messages(messages)
                columns_data.set(column_type, data)

            if idx_trace is None:
                raise StopIteration

            return (idx_trace, columns_data)
        except StopIteration:
            raise StopIteration
        except Exception as e:
            raise RuntimeError(f"Error reading data: {e}")

    def __enter__(self):
        for iterator in self.iterators.values():
            iterator.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for iterator in self.iterators.values():
            iterator.__exit__(exc_type, exc_val, exc_tb)


class MultiPartitionTaskWriter(TaskWriterBase[OutputWithLog[ColumnsDictData]]):
    """多列分区任务写入器

    基于单列写入器PartitionTaskWriter实现，负责同步写入多个列的数据。
    """

    def __init__(self, tgt_folders: Dict[Type[BaseStaticColumn], str], file_name_list: List[str],
                 file_count_list: List[int], subtask_id: int = 0):
        self.writers = {
            column_type: PartitionTaskWriter(
                tgt_folder, file_name_list, file_count_list, subtask_id)
            for column_type, tgt_folder in tgt_folders.items()
        }
        self.total_count = 0
        self.expected_total_count = sum(file_count_list)
        self.progress_monitor = ProgressMonitor(
            self.expected_total_count, subtask_id=subtask_id)

    def save(self, output_with_log: OutputWithLog[ColumnsDictData]) -> None:
        columns_data = output_with_log.output

        # 写入所有列的数据
        for column_type, writer in self.writers.items():
            data: BaseStaticColumnData = columns_data.get(column_type)
            messages = data.to_messages()
            writer.save(OutputWithLog(output=messages,
                        log_info=output_with_log.log_info.deepcopy()))
            # TODO deepcopy 防止 metric 被多次update，这里为了复用底层，而实际上这里底层可以不log了

        self.total_count += 1
        self.progress_monitor.update(
            count=1, log_info=output_with_log.log_info)

    def finish(self) -> None:
        """确保所有写入器都正确完成"""
        for writer in self.writers.values():
            writer.finish()

    def log(self) -> None:
        """打印当前处理进度"""
        self.progress_monitor.log()


class MultiPartitionTaskDataConfig(BaseModel):
    src_folders: Dict[Type[BaseStaticColumn], str]
    tgt_folders: Dict[Type[BaseStaticColumn], str]
    total_fold: int = Field(..., gt=0)
    fold_idx: int = Field(..., ge=0)

    @model_validator(mode="after")
    def check_fold_idx(self) -> Self:
        if self.fold_idx >= self.total_fold:
            raise ValueError(
                f"fold_idx {self.fold_idx} is greater than or equal to total_fold {self.total_fold}")
        return self

    @model_validator(mode="after")
    def check_columns(self) -> Self:
        """输入的和输出的列放在一起看必须都是unique的"""
        all_columns = list(self.src_folders.keys()) + \
            list(self.tgt_folders.keys())
        if len(all_columns) != len(set(all_columns)):
            raise ValueError("输入的和输出的列放在一起看必须都是unique的")
        return self


def check_partitions_aligned(partitions_dict: Dict[Type[BaseStaticColumn], MbTablePartition]) -> None:
    """检查partition是否对齐
    1. 文件总数一致，文件名一致
    2. 总行数一致
    3. 每个文件的行数对应一致
    """
    column_types = list(partitions_dict.keys())
    column_names = [column_type.column_name() for column_type in column_types]
    partitions = list(partitions_dict.values())

    # 1. 文件总数一致，文件名一致
    file_name_lists = [partition.file_name_list for partition in partitions]
    file_counts = [len(file_name_list) for file_name_list in file_name_lists]
    if len(set(file_counts)) != 1:
        raise ValueError(
            f"partition 下文件数量不一致: names: {column_names}, counts: {file_counts}, 文件名: {file_name_lists}")
    gt_file_name_set = set(file_name_lists[0])
    gt_column_name = column_names[0]
    for column_name, file_name_list in zip(column_names, file_name_lists):
        file_name_set = set(file_name_list)
        if gt_file_name_set != file_name_set:
            more_file_names = file_name_set - gt_file_name_set
            less_file_names = gt_file_name_set - file_name_set
            raise ValueError(
                f"以 {gt_column_name} 为基准，{column_name} 下文件名不一致: more_file_names: {more_file_names}, less_file_names: {less_file_names}")

    # 2. 总行数一致
    total_row_counts = [partition.get_total_count()
                        for partition in partitions]
    if len(set(total_row_counts)) != 1:
        raise ValueError(
            f"partition 下总行数不一致: names: {column_names}, counts: {total_row_counts}")

    # 3. 每个文件的行数对应一致
    gt_file_row_counts = partitions[0].file_row_counts
    for column_name, partition in zip(column_names, partitions):
        file_row_counts = partition.file_row_counts
        file_name_list = partition.file_name_list
        for file_name, gt_file_row_count, file_row_count in zip(file_name_list, gt_file_row_counts, file_row_counts):
            if gt_file_row_count != file_row_count:
                raise ValueError(
                    f"以 {gt_column_name} 为基准，{column_name} 下文件行数不一致: file_name: {file_name}, gt_file_row_count: {gt_file_row_count}, file_row_count: {file_row_count}")


def get_multi_todo_sstable_list(partition: MbTablePartition, tgt_folders: Dict[Type[BaseStaticColumn], str],
                                fold_idx: int, total_fold: int) -> List[str]:
    """获取多列任务的待处理文件列表

    Args:
        partition: 源分区对象
        tgt_folders: 目标文件夹字典，key为列类型，value为文件夹路径
        fold_idx: 当前处理的fold索引
        total_fold: 总fold数

    Returns:
        待处理的文件列表

    只有当一个文件在所有目标列都完成时，才认为这个文件是完成的。
    如果文件在某些目标列中存在但不是全部存在，会给出警告并重新处理该文件。
    """
    # 获取每个目标文件夹的todo列表
    todo_lists = [
        set(get_todo_sstable_list(partition, tgt_folder, fold_idx, total_fold))
        for tgt_folder in tgt_folders.values()
    ]

    # 合并所有todo列表（取并集）
    if todo_lists:
        multi_todo_set = set.union(*todo_lists)
    else:
        multi_todo_set = set()

    # 检查部分完成的情况
    for column_type, todo_list in zip(tgt_folders.keys(), todo_lists):
        column_name = column_type.column_name()
        todo_set = set(todo_list)
        if todo_set != multi_todo_set:
            more_file_names = todo_set - multi_todo_set
            if more_file_names:
                raise RuntimeError(
                    f"{column_name} 存在超过 multi_todo_set 的文件: {more_file_names}, 这不可能发生")
            less_file_names = multi_todo_set - todo_set
            if less_file_names:
                print(
                    f"warning: {column_name} 的以下文件会被覆盖，因为其他列该文件未做: {less_file_names}")
    return sorted(list(multi_todo_set))  # 排序以保持确定性


class RayMultiPartitionTask:
    def __init__(self, processor: BaseMultiColumnsProcessor, data_config: MultiPartitionTaskDataConfig,
                 task_config: TaskConfig, n_task: int) -> None:
        # 创建目标文件夹
        for tgt_folder in data_config.tgt_folders.values():
            os.makedirs(tgt_folder, exist_ok=True)

        # 初始化partition
        self.partitions = {
            column_type: MbTablePartition(src_folder)
            for column_type, src_folder in data_config.src_folders.items()
        }
        # 检查partition是否对齐，对齐之后后面可以使用第一个作为filename的基准
        check_partitions_aligned(self.partitions)

        # 获取待处理文件列表
        first_partition = next(iter(self.partitions.values()))
        self.todo_list = get_multi_todo_sstable_list(
            first_partition, data_config.tgt_folders,
            data_config.fold_idx, data_config.total_fold)

        logger.info(f"todo_list: {self.todo_list}")
        self.subtask_lists = distribute_sstable_list(self.todo_list, n_task)

        # 创建迭代器和写入器
        self.iterators = [
            MultiPartitionTaskIterator(self.partitions, subtask_list)
            for subtask_list in self.subtask_lists
        ]

        self.processor = processor
        self.processors = [processor for _ in range(n_task)]

        self.writers = [
            MultiPartitionTaskWriter(
                data_config.tgt_folders,
                subtask_list,
                get_file_count_list(first_partition, subtask_list),
                subtask_id=i
            ) for i, subtask_list in enumerate(self.subtask_lists)
        ]

        self.task_config = task_config
        self.n_task = n_task

    def run(self):
        if not self.todo_list:
            logger.info("all sstable done")
            return

        parallel_task_manager = ParallelTaskManager(
            self.task_config, self.n_task, self.iterators, self.processors, self.writers)
        parallel_task_manager.run()
