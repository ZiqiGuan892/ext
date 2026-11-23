#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: sstable_folder_writer.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-10-25
创建时间: 17:49:57
描述: 用于构建sstable文件夹
一个文件夹下有若干个sstable文件，每个sstable文件中有若干个样本
sstable文件命名规则为：part-{index}，index从0开始，且通过filename_digital_pad_width进行补零
每个sstable文件中的样本数为samples_per_sstable
每次通过write方法写入一个样本，当样本数达到samples_per_sstable时，会自动刷新builder，并创建新的builder
最后通过finish方法刷新builder

partition 是文件夹，下面有若干 sstable file，每个file中包含若干个样本

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations


import os
import re
from typing import List, Any, Optional, Tuple, Union, Literal
from modelbest_sdk.file_format.mbtable_partition import MbTablePartition, MbTablePartitionIterator
from modelbest_sdk.file_format.mbtable import MbTable, MbTableIterator
from modelbest_sdk.file_format.mbtable_builder import MbTableBuilder
from modelbest_sdk.dataset.thrift_wrapper.messages import Messages
from modelbest_audio_dataset.modelbest_sdk_toolkits.idx_trace import IdxTrace
from dataclasses import dataclass
from abc import ABC, abstractmethod


class BaseMbTablePartitionWriter(ABC):
    """
    基础分区写入器类，提供分区写入的基本功能
    """

    def __init__(self, folder: str) -> None:
        """
        初始化基础分区写入器

        Args:
            folder (str): sstable文件夹路径
        """
        os.makedirs(folder, exist_ok=True)
        self.folder = folder
        self.builder: Optional[MbTableBuilder] = None
        self._finish = False

        # 计数器
        self.cur_samples_in_file = 0  # 当前文件中的样本数
        self.cur_samples_in_partition = 0  # 当前分区中的样本数（可能跨多个文件）

    @abstractmethod
    def get_next_idx_trace(self) -> IdxTrace:
        """
        获取下一个idx_trace，只读方法，不应该改变writer的状态
        """
        pass

    @property
    @abstractmethod
    def cur_sstable_path(self) -> str:
        """
        获取当前sstable文件的完整路径

        Returns:
            str: 当前sstable文件的完整路径
        """
        pass

    @abstractmethod
    def _update_builder(self) -> None:
        """
        更新builder状态。当需要切换到新的分区时，会刷新当前builder并创建新的builder。
        子类需要实现该方法来处理文件切换和分区切换的逻辑。
        """
        pass

    def write(self, messages: Messages | bytes) -> None:
        """
        将一个Messages写入当前分区中

        Args:
            messages (Messages): 要写入的Messages对象

        Raises:
            ValueError: 如果writer已经完成
            RuntimeError: 如果builder未正确初始化
        """
        if self._finish:
            raise ValueError("writer has been finished")

        self._update_builder()
        if self.builder is None:
            raise RuntimeError("builder should not be None")
        if isinstance(messages, Messages):
            self.builder.write(messages.serialize())
        elif isinstance(messages, bytes):
            self.builder.write(messages)
        else:
            raise ValueError(
                f"messages should be Messages or bytes, but got {type(messages)}")
        self.cur_samples_in_file += 1
        self.cur_samples_in_partition += 1

    def write_bytes_and_finish(self, bytes_list: List[bytes]) -> None:
        """
        将一个字节列表写入当前分区中，并刷新当前分区
        """
        for bytes_item in bytes_list:
            self.write(bytes_item)
        self.finish()

    def write_messages_and_finish(self, messages_list: List[Messages]) -> None:
        """
        将一个Messages列表写入当前分区中，并刷新当前分区
        """
        for messages_item in messages_list:
            self.write(messages_item)
        self.finish()

    def finish(self) -> None:
        """
        完成写入，确保最后一个分区被正确刷新

        Raises:
            RuntimeError: 如果builder未正确初始化
        """
        if self.builder is None:
            raise RuntimeError("builder should not be None")

        print(
            f"writer trying to finish, last sstable: {self.cur_sstable_path} trying to flush", flush=True)
        self.builder.flush()
        print(
            f"writer finished, last sstable: {self.cur_sstable_path} flushed", flush=True)
        self._finish = True


class MbTablePartitionWriter(BaseMbTablePartitionWriter):
    """
    MbTablePartitionWriter类用于写入sstable文件夹。每个sstable文件夹下有多个sstable文件，每个sstable文件中有多个样本。
    用于不知道一共有多少样本，也不需要指定每个sstable文件中的样本数
    """

    def __init__(self, folder: str, samples_per_sstable: int = 1000, filename_digital_pad_width: int = 5) -> None:
        """
        初始化MbTablePartitionWriter对象

        Args:
            folder (str): sstable文件夹路径
            samples_per_sstable (int, optional): 每个sstable文件中的样本数. Defaults to 500.
            filename_digital_pad_width (int, optional): 文件名数字部分的补零宽度. Defaults to 5.
        """
        super().__init__(folder)
        self.samples_per_sstable = samples_per_sstable
        self.cur_sstable_index = 0
        self.filename_digital_pad_width = filename_digital_pad_width

    def get_next_idx_trace(self) -> IdxTrace:
        """
        获取下一个idx_trace
        """
        sstable_index = self.cur_sstable_index
        samples_in_file = self.cur_samples_in_file

        if self.builder is not None and self.cur_samples_in_file >= self.samples_per_sstable:
            sstable_index += 1
            samples_in_file = 0

        filename = f"part-{sstable_index}"
        filename = self._pad_filename_digital(filename)

        return IdxTrace(
            sstable_file_path=filename,
            idx_in_file=samples_in_file,
            idx_in_folder=self.cur_samples_in_partition,
        )

    def _pad_filename_digital(self, filename: str) -> str:
        # filename: part-x
        # return: part-0000x
        width = self.filename_digital_pad_width
        if not re.match(r"part-\d+$", filename):
            raise ValueError(f"filename: {filename} not match part-x")
        value = int(filename.split("-")[1])
        if value > 10**width:
            raise ValueError(
                f"filename: {filename} value: {value} > 10**{width}")
        return f"part-{str(value).zfill(width)}"

    @property
    def cur_sstable_path(self) -> str:
        filename = f"part-{self.cur_sstable_index}"
        filename = self._pad_filename_digital(filename)
        return os.path.join(self.folder, filename)

    def _update_builder(self) -> None:
        # every `samples_per_sstable`, flush the cur, and create a new builder
        if self.cur_samples_in_file % self.samples_per_sstable == 0:
            if self.builder is not None:
                print(
                    f"sstable: {self.cur_sstable_path} trying to flush", flush=True)
                self.builder.flush()
                print(f"sstable: {self.cur_sstable_path} flushed", flush=True)
                self.cur_sstable_index += 1
                self.cur_samples_in_file = 0
            self.builder = MbTableBuilder(self.cur_sstable_path)


@dataclass
class PartitionConfig:
    """分区配置类，用于定义每个分区的文件名和样本数"""
    filename: str  # 分区文件名，不包含路径
    samples_count: int  # 该分区包含的样本数


class MbTablePartitionWriterWithMetadata(BaseMbTablePartitionWriter):
    """
    MbTablePartitionWriterWithMetadata类用于写入sstable文件夹，支持自定义每个分区的文件名和样本数。
    相比MbTablePartitionWriter，该类提供更灵活的配置选项。
    用于在写入之前，已经知道每个分区的文件名和样本数
    """

    def __init__(self, folder: str, partition_configs: List[PartitionConfig]) -> None:
        """
        初始化MbTablePartitionWriterWithMetadata对象

        Args:
            folder (str): sstable文件夹路径
            partition_configs (List[PartitionConfig]): 分区配置列表，每个配置定义一个分区的文件名和样本数
        """
        super().__init__(folder)
        self.partition_configs = partition_configs
        self.cur_partition_index = 0  # 当前正在写入的分区索引

    def get_next_idx_trace(self) -> IdxTrace:
        """
        获取下一个idx_trace
        """
        partition_index = self.cur_partition_index
        samples_in_file = self.cur_samples_in_file

        if self.builder is not None and self.cur_samples_in_file >= self.cur_partition_config.samples_count:
            partition_index += 1
            samples_in_file = 0

        if partition_index >= len(self.partition_configs):
            raise IndexError(
                "All partitions have been written, cannot get next idx trace.")

        filename = self.partition_configs[partition_index].filename
        return IdxTrace(
            sstable_file_path=filename,
            idx_in_file=samples_in_file,
            idx_in_folder=self.cur_samples_in_partition,
        )

    @property
    def cur_partition_config(self) -> PartitionConfig:
        """获取当前分区的配置"""
        return self.partition_configs[self.cur_partition_index]

    @property
    def cur_sstable_path(self) -> str:
        """获取当前sstable文件的完整路径"""
        return os.path.join(self.folder, self.cur_partition_config.filename)

    def _update_builder(self) -> None:
        """
        更新builder状态。当需要切换到新的分区时，会刷新当前builder并创建新的builder。
        """
        # 检查是否需要切换到新的分区
        if (self.builder is None or
                self.cur_samples_in_file >= self.cur_partition_config.samples_count):

            # 如果存在当前builder，刷新它
            if self.builder is not None:
                print(
                    f"sstable: {self.cur_sstable_path} trying to flush", flush=True)
                self.builder.flush()
                print(f"sstable: {self.cur_sstable_path} flushed", flush=True)
                self.cur_partition_index += 1
                self.cur_samples_in_file = 0

                # 检查是否已经写完所有分区
                if self.cur_partition_index >= len(self.partition_configs):
                    self._finish = True
                    return

            # 创建新的builder
            self.builder = MbTableBuilder(self.cur_sstable_path)
