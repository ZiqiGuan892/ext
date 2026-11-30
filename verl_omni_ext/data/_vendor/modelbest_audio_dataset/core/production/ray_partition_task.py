#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ray_partition_task.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-12
创建时间: 12:28:46
描述: 构建一个通用的mbpartition的分布式处理任务
调用parallel_ray_manager
将设置src和tgt的partition folder
执行后为了保证行对应，sstable都是对应的，也就是src下的一个{name}文件，经过read/process/write之后要写到 tgt的{name}文件中，行数相同
首先根据待转的，和卡数，平均分配每个卡转哪几个文件。
此外额外传入处理器

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple, Type
from typing_extensions import Self
from pydantic import BaseModel, Field, model_validator
from ray import logger

from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    IdxTrace,
    MbTablePartition,
    MbTableBuilder,
    MbTableIterator,
    MbTablePartitionIterator,
    Messages,
)
from modelbest_audio_dataset.core.production.parallel_ray_manager import (
    TaskWriterBase,
)
from modelbest_audio_dataset.core.production.log_info import (
    LogInfo,
    OutputWithLog,
)
from modelbest_audio_dataset.utils.fold_distribution import FoldDistribution


@dataclass
class ProgressMonitor:
    """进度监控类，用于监控处理进度和速率"""
    total_count: int
    log_interval: int = 10  # 每处理多少个样本打印一次日志
    subtask_id: int = 0  # 子任务ID，从0开始编号

    def __init__(self, total_count: int, log_interval: int = 10, subtask_id: int = 0):
        self.total_count = total_count
        self.log_interval = log_interval
        self.subtask_id = subtask_id
        self.current_count = 0
        self.start_time = time.time()
        self.last_log_time = self.start_time
        self.log_info = LogInfo(metrics={})

    def update(self, count: int = 1, log_info: Optional[LogInfo] = None) -> None:
        """更新处理计数和度量信息"""
        self.current_count += count
        if log_info:
            self.log_info = self.log_info.merge(log_info)
        if self.should_log():
            self.log()

    def should_log(self) -> bool:
        """判断是否应该打印日志"""
        return self.current_count % self.log_interval == 0

    def get_progress(self) -> float:
        """获取处理进度百分比"""
        return (self.current_count / self.total_count) * 100 if self.total_count > 0 else 0

    def get_estimated_remaining_time(self) -> float:
        """获取预估剩余时间（秒）"""
        elapsed_time = time.time() - self.start_time
        if elapsed_time <= 0:
            return float('inf')
        rate = self.current_count / elapsed_time
        if rate <= 0:
            return float('inf')
        remaining_count = self.total_count - self.current_count
        return remaining_count / rate

    def log(self) -> None:
        """打印进度日志"""
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        remaining_time = self.get_estimated_remaining_time()

        # 基础信息
        log_parts = [
            f"[Task-{self.subtask_id}]",
            f"Progress: {self.current_count}/{self.total_count}",
            f"({self.get_progress():.2f}%)",
            f"Elapsed: {elapsed_time:.2f}s",
            f"Remaining: {remaining_time:.2f}s"
        ]

        # 添加所有度量的显示值
        metrics_display = self.log_info.get_display_items()
        for name, value in metrics_display.items():
            if name.endswith('_rate'):
                log_parts.append(f"{name}: {value:.2f}/s")
            else:
                str_value = f"{value:.4f}" if value != 0 else "0"
                if str_value == "0.0000":
                    str_value = "<0.0001"
                log_parts.append(f"{name}: {str_value}")

        print(" | ".join(log_parts), flush=True)

        if self.log_info.has_error_to_display():
            print(self.log_info.get_display_errors(), flush=True)
        self.last_log_time = current_time


def get_todo_sstable_list(partition: MbTablePartition, tgt_folder: str, fold_idx: int, total_fold: int) -> List[str]:
    """
    获取需要转的sstable列表
    1. 获取所有sstable列表
    2. 获取已经转好的sstable列表
    3. 检查已经转好的sstable列表是否是所有sstable列表的子集
    4. 将所有sstable列表分成total_fold份，选取第fold_idx份
    5. 返回所有sstable列表中未被转好的sstable列表
    """
    todo_list = []
    all_sstable_list = partition.file_name_list
    done_sstable_list = [file for file in os.listdir(tgt_folder)]
    # 排除以.sstmp结尾的
    done_sstable_list = [
        file for file in done_sstable_list if not file.endswith(".sstmp")]
    # 排除以.开头的结构
    done_sstable_list = [
        file for file in done_sstable_list if not file.startswith(".")]
    # check done必须是all的subset
    for file in done_sstable_list:
        if file not in all_sstable_list:
            raise ValueError(
                f"done_sstable_list contains file that is not in all_sstable_list: {file}")

    # 将all_sstable_list分成total_fold份，选取第fold_idx份
    fold_distribution = FoldDistribution.get_fold_distribution(
        len(all_sstable_list), total_fold)
    fold_range = fold_distribution.fold_range_list[fold_idx]
    all_sstable_list = all_sstable_list[fold_range.start:fold_range.end]

    for sstable in all_sstable_list:
        if sstable not in done_sstable_list:
            todo_list.append(sstable)
    return todo_list


def distribute_sstable_list(todo_list: List[str], n_task: int) -> List[List[str]]:
    """
    将todo_list平均分配到n_task个列表中
    追求分的更均匀，避免最后一个太长太短
    如此分法，不同subtask的list长度最多差1
    """
    fold_distribution = FoldDistribution.get_fold_distribution(
        len(todo_list), n_task)
    result = [todo_list[fold_range.start:fold_range.end]
              for fold_range in fold_distribution.fold_range_list]
    assert len(result) == n_task
    assert max(len(subtask) for subtask in result) - min(len(subtask)
                                                         for subtask in result) <= 1
    assert set(sum(result, [])) == set(todo_list)
    return result


def get_file_count_list(partition: MbTablePartition, file_name_list: List[str]) -> List[int]:
    return [partition.file_row_counts[partition.file_name_list.index(file_name)] for file_name in file_name_list]


class PartitionTaskIterator:
    """单列分区任务迭代器

    基于单列迭代器PartitionTaskIterator实现，负责同步读取多个列的数据。

    Attributes:
        iterators: 各列的迭代器
        file_name_list: 需要处理的文件列表
    """

    def __init__(self, partition: MbTablePartition, file_name_list: List[str]):
        self.partition = partition
        self.file_name_list = file_name_list
        self.current_file_idx = 0
        self.current_iterator: Optional[MbTableIterator] = None
        self.cur_idx_in_file = 0

    def __iter__(self):
        return self

    def __next__(self) -> Tuple[IdxTrace, Messages]:
        if self.current_iterator is None:
            if self.current_file_idx >= len(self.file_name_list):
                raise StopIteration
            file_name = self.file_name_list[self.current_file_idx]
            sstable_path = os.path.join(
                self.partition.partition_path, file_name)
            self.current_iterator = MbTableIterator(sstable_path)
            self.current_iterator.__enter__()
            self.cur_idx_in_file = 0
            print(f"enter MbTableIterator for {file_name}", flush=True)

        try:
            record = next(self.current_iterator)

            idx_trace = IdxTrace.construct_from_file_name_and_idx_in_file(
                self.partition, self.cur_file_name, self.cur_idx_in_file)
            self.cur_idx_in_file += 1
            return (idx_trace, record)
        except StopIteration:
            self.current_iterator.__exit__(None, None, None)
            self.current_iterator = None
            self.current_file_idx += 1
            return self.__next__()

    @property
    def cur_file_name(self) -> str:
        return self.file_name_list[self.current_file_idx]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.current_iterator is not None:
            self.current_iterator.__exit__(exc_type, exc_val, exc_tb)


class SingleFilePartitionTaskWriter:
    def __init__(self, tgt_folder: str, file_name: str, file_count: int):
        self.tgt_folder = tgt_folder
        self.file_name = file_name
        self.file_count = file_count
        file_path = os.path.join(self.tgt_folder, self.file_name)
        if os.path.exists(file_path):
            print(
                f"sstable file {file_path} already exists, will be overwritten")
        self.builder = MbTableBuilder(file_path)
        print(f"create MbTableBuilder for {self.file_name}", flush=True)
        self.current_count = 0
        self._finish = False

    def save(self, record: Messages) -> None:
        """
        写入一条记录
        当写入条数达到file_count时，自动flush并标记为finish
        如果已经标记为finish，仍写入，则抛出错误
        """
        if not isinstance(record, Messages):
            print("record should be Messages, but got", type(record))
            raise ValueError(
                f"record should be Messages, but got {type(record)}")
        if self._finish:
            raise ValueError("writer has been finished")

        self.builder.write(record.serialize())
        self.current_count += 1

        if self.current_count == self.file_count:
            print(f"sstable: {self.file_name} trying to flush", flush=True)
            self.builder.flush()
            print(f"sstable: {self.file_name} flushed", flush=True)
            self._finish = True
        elif self.current_count > self.file_count:
            raise ValueError(
                f"current_count {self.current_count} is greater than file_count {self.file_count}")

    def is_finished(self) -> bool:
        return self._finish


class PartitionTaskWriter(TaskWriterBase[Messages]):
    def __init__(self, tgt_folder: str, file_name_list: List[str], file_count_list: List[int], subtask_id: int = 0):
        self.tgt_folder = tgt_folder
        logger.info(
            f"[subtask_id: {subtask_id}] tgt_folder: {tgt_folder}, file_name_list: {file_name_list}, task_total_count: {sum(file_count_list)}")
        assert len(file_name_list) == len(
            file_count_list), f"file_name_list and file_count_list must have the same length, {len(file_name_list)} != {len(file_count_list)}"
        self.file_name_list = file_name_list
        self.file_count_list = file_count_list
        self.current_writer_idx = 0
        self.current_writer: Optional[SingleFilePartitionTaskWriter] = None
        self.total_count = 0
        self.expected_total_count = sum(file_count_list)
        self.subtask_id = subtask_id
        self.progress_monitor = ProgressMonitor(
            self.expected_total_count, subtask_id=subtask_id)

    def _get_current_writer(self) -> SingleFilePartitionTaskWriter:
        if self.current_writer is None:
            self.current_writer = SingleFilePartitionTaskWriter(
                self.tgt_folder,
                self.file_name_list[self.current_writer_idx],
                self.file_count_list[self.current_writer_idx]
            )
        return self.current_writer

    def save(self, output_with_log: OutputWithLog[Messages]) -> None:
        if self.current_writer_idx >= len(self.file_name_list):
            raise ValueError("no more file to write")

        current_writer = self._get_current_writer()
        current_writer.save(output_with_log.output)
        self.total_count += 1
        self.progress_monitor.update(
            count=1, log_info=output_with_log.log_info)

        if current_writer.is_finished():
            cum_count = sum(self.file_count_list[:self.current_writer_idx + 1])
            if self.total_count != cum_count:
                raise ValueError(
                    f"total count mismatch: expected {cum_count}, got {self.total_count}")
            self.current_writer = None
            self.current_writer_idx += 1

    def finish(self) -> None:
        # 当前writer应该写完, 所以current_writer_idx应该等于len(file_name_list)
        if self.current_writer_idx != len(self.file_name_list):
            msg = (
                f"[subtask_id: {self.subtask_id}] current writer is not finished. "
                f"current_writer_idx={self.current_writer_idx}, len(file_name_list)={len(self.file_name_list)}. "
                f"Expected total count: {self.expected_total_count}, actual total count: {self.total_count}. "
            )
            if self.current_writer_idx < len(self.file_name_list):
                msg += f"Current file being written: {self.file_name_list[self.current_writer_idx]}. "
                # Let's check self.current_writer instead
                if self.current_writer:
                    msg += (
                        f"Items written to current file: {self.current_writer.current_count}, "
                        f"items expected for current file: {self.current_writer.file_count}."
                    )
                else:  # This case should happen if the previous file was just finished
                    msg += "No active writer, was expecting to start writing to the next file."
            raise ValueError(msg)

        # 总数应该等于所有文件的行数之和
        if self.total_count != self.expected_total_count:
            raise ValueError(
                f"total count mismatch: expected {self.expected_total_count}, got {self.total_count}")

        # tgt_folder 下应该有需要转的文件
        cur_tgt_file_list = os.listdir(self.tgt_folder)
        for file_name in self.file_name_list:
            if file_name not in cur_tgt_file_list:
                raise ValueError(f"file {file_name} not found in tgt_folder")

    def log(self) -> None:
        """打印当前处理进度"""
        self.progress_monitor.log()


class PartitionTaskDataConfig(BaseModel):
    src_folder: str
    tgt_folder: str
    total_fold: int = Field(..., gt=0)
    fold_idx: int = Field(..., ge=0)  # 只会选取src文件夹的fold_idx份数据

    @model_validator(mode="after")
    def check_fold_idx(self) -> Self:
        if self.fold_idx >= self.total_fold:
            raise ValueError(
                f"fold_idx {self.fold_idx} is greater than or equal to total_fold {self.total_fold}")
        return self


def test_distribute_sstable_list() -> None:
    todo_list = [f"sstable_{i}" for i in range(99)]
    n_task = 10
    distributed_list = distribute_sstable_list(todo_list, n_task)
    logger.info(distributed_list)
    assert distributed_list == [
        [f"sstable_{i}" for i in range(0, 10)],
        [f"sstable_{i}" for i in range(10, 20)],
        [f"sstable_{i}" for i in range(20, 30)],
        [f"sstable_{i}" for i in range(30, 40)],
        [f"sstable_{i}" for i in range(40, 50)],
        [f"sstable_{i}" for i in range(50, 60)],
        [f"sstable_{i}" for i in range(60, 70)],
        [f"sstable_{i}" for i in range(70, 80)],
        [f"sstable_{i}" for i in range(80, 90)],
        [f"sstable_{i}" for i in range(90, 99)]
    ]


def test_partition_task_writer() -> None:
    src_folder = ".tmp/test_partition_src"
    tgt_folder = ".tmp/test_partition_tgt"
    os.makedirs(src_folder, exist_ok=True)
    n_files = 9
    file_count_list = [i + 1 for i in range(n_files)]
    file_name_list = [f"sstable_{i}" for i in range(n_files)]

    # 先在src_folder下创建文件
    writer = PartitionTaskWriter(src_folder, file_name_list, file_count_list)
    for i in range(sum(file_count_list)):
        messages = Messages(
            messages=[],
            metadata=None,
            reserved_column=str(i)
        )
        writer.save(OutputWithLog(output=messages, log_info=LogInfo()))
    writer.finish()

    partition = MbTablePartition(src_folder)
    assert len(partition.file_name_list) == n_files
    assert len(partition.file_row_counts) == n_files
    assert sum(partition.file_row_counts) == sum(file_count_list)
    assert partition.get_total_count() == sum(file_count_list)
    assert partition.file_name_list == file_name_list
    assert partition.file_row_counts == file_count_list
    with MbTablePartitionIterator(partition) as iterator:
        for i, record in enumerate(iterator):
            messages = Messages.deserialize(record)
            assert messages.reserved_column == str(i)


if __name__ == "__main__":
    test_distribute_sstable_list()
    test_partition_task_writer()
