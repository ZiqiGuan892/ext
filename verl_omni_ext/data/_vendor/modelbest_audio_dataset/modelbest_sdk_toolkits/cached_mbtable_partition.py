#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: cached_mbtable_partition.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-10-26
创建时间: 15:09:59
描述: 用于保存音频sstable文件夹的基本信息
1. 保存的信息包括了是文件名和行数，用于索引和查询总量
2. 无需通过文件挂载系统传输完整数据集，即可构建MbTablePartition对象

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import os
import json
import shutil
from typing import List
from typing_extensions import Self

from pydantic import BaseModel, Field, field_validator, model_validator

from modelbest_sdk.file_format.mbtable_partition import MbTablePartition
from modelbest_sdk.file_format.mbtable_partition import MbTablePartitionIterator

from modelbest_sdk.dataset.thrift_wrapper.messages import Messages, Audio, DocType

CACHE_BASE_DIR = os.environ.get("CACHE_BASE_DIR", "./.sdk_metadata_cache")
os.environ["CACHE_BASE_DIR"] = CACHE_BASE_DIR


def delete_partition_json_cache(partition_folder: str) -> None:
    """
    删除指定缓存文件夹

    Args:
        partition_folder (str): partition文件夹路径(而不是缓存文件夹路径；可以传公共祖先路径)
    """
    cache_json_folder = os.path.join(CACHE_BASE_DIR, partition_folder)
    if os.path.exists(cache_json_folder):
        print(f"删除缓存文件夹: {cache_json_folder}")
        shutil.rmtree(cache_json_folder)


class MbTablePartitionBroadcastData(BaseModel):
    partition_path: str = Field(..., title="sstable文件夹路径")
    file_name_list: List[str] = Field(...,
                                      title="sstable文件名列表, 已排序, 不能为空",
                                      min_length=1)
    file_row_counts: List[int] = Field(...,
                                       title="sstable文件行数列表， 需验证与file_name_list的len一致",
                                       min_length=1)
    cumulative_row_counts: List[int] = Field(
        ..., title="sstable文件累计行数列表, cum[i] = sum(counts[:i+1]) 需验证与file_name_list的len一致，需验证确实是file_row_counts的累加",
        min_length=1)

    @model_validator(mode="after")
    def validate_model(cls, values: Self) -> Self:
        file_name_list = values.file_name_list
        file_row_counts = values.file_row_counts
        cumulative_row_counts = values.cumulative_row_counts

        if len(file_row_counts) != len(file_name_list):
            raise ValueError("file_row_counts的长度必须与file_name_list的长度相同")

        if len(cumulative_row_counts) != len(file_name_list):
            raise ValueError("cumulative_row_counts的长度必须与file_name_list的长度相同")

        expected_cumulative_counts = [
            sum(file_row_counts[:i+1]) for i in range(len(cumulative_row_counts))]
        if cumulative_row_counts != expected_cumulative_counts:
            raise ValueError("cumulative_row_counts必须是file_row_counts的累加")
        return values

    @property
    def total_count(self) -> int:
        """
        获取总行数

        Returns:
            int: 总行数
        """
        return self.cumulative_row_counts[-1]

    @classmethod
    def load(self, path: str) -> "MbTablePartitionBroadcastData":
        """
        从文件中加载广播数据

        Args:
            path (str): 广播数据文件路径

        Returns:
            MbTablePartitionBroadcastData: 从文件中加载的广播数据
        """
        with open(path, 'r') as f:
            data = json.load(f)
        return self.model_validate(data)

    def dump(self, path: str) -> None:
        """
        将广播数据保存到文件

        Args:
            path (str): 广播数据文件路径
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.model_dump(), f)

    @classmethod
    def from_partition_path(cls, partition_path) -> "MbTablePartitionBroadcastData":
        """
        从给定的sstable文件夹路径创建MbTablePartitionBroadcastData对象。
        主要是用于获取sstable文件夹下的文件名和行数信息。

        Args:
            partition_path (str): sstable文件夹路径。

        Returns:
            MbTablePartitionBroadcastData: 根据分区路径生成的MbTablePartitionBroadcastData对象。
        """
        try:
            partition = MbTablePartition(partition_path)
            data = partition.to_broadcast_data()
            return cls.model_validate(data)
        except Exception as e:
            print(f"从partition_path创建MbTablePartitionBroadcastData对象失败: {e}")
            raise e

    def to_partition(self) -> MbTablePartition:
        """
        根据MbTablePartitionBroadcastData对象，构建MbTablePartition对象。以便于进一步读取数据
        和直接通过 ‘MbTablePartition(partition_path)’ 构建的方式的区别是，不用等待所有数据集文件挂载传输。
        这对于只需要获取数据集内单个sstable是更快速的。

        Returns:
            MbTablePartition: 根据MbTablePartitionBroadcastData对象生成的MbTablePartition对象。
        """
        return MbTablePartition.from_broadcast_data(self.model_dump())

    def get_json_cache_file_path(self, partition_path: str) -> str:
        if not partition_path.startswith("/"):
            raise ValueError(
                f"partition_path must start with '/': {partition_path}")
        if not self.partition_path == partition_path:
            raise ValueError(
                f"partition_path mismatch: {self.partition_path} != {partition_path}")
        partition_path = partition_path[1:]
        cache_json_path = os.path.join(
            CACHE_BASE_DIR, partition_path, "metadata.json")
        return cache_json_path

    def delete_json_cache_for_partition(self, partition_path: str) -> None:
        cache_json_path = self.get_json_cache_file_path(partition_path)
        if os.path.exists(cache_json_path):
            os.remove(cache_json_path)
            print(f"删除缓存文件: {cache_json_path}")
        else:
            print(f"缓存文件不存在 无需删除: {cache_json_path}")

    def save_json_cache_for_partition(self, partition_path: str, forced_update_cache: bool = False) -> None:
        cache_json_path = self.get_json_cache_file_path(partition_path)
        if os.path.exists(cache_json_path):
            if not forced_update_cache:
                print(
                    f"缓存文件存在, 在 forced_update_cache=False 情况下 无需保存: {cache_json_path}", flush=True)
            else:
                print(
                    f"缓存文件存在, 在 forced_update_cache=True 情况下 强制更新缓存文件: {cache_json_path}", flush=True)
                self.dump(cache_json_path)
        else:
            os.makedirs(os.path.dirname(cache_json_path), exist_ok=True)
            print(
                f"缓存文件不存在，保存缓存文件: {cache_json_path}", flush=True)
            self.dump(cache_json_path)

    def validate_json_cache_by_reading_partition(self) -> None:
        # 先删除本地缓存
        print(f"尝试对partition删除本地缓存json: {self.partition_path}")
        self.delete_json_cache_for_partition(self.partition_path)
        # 再从partition中读取metadata
        readed_metadata = MbTablePartitionBroadcastData.from_partition_path(
            self.partition_path)
        # 验证本地缓存和partition中的metadata是否一致
        if self != readed_metadata:
            raise ValueError(
                f"metadata mismatch: {self} != {readed_metadata}")
        else:
            print(f"metadata一致: {self}")

    def cross_column_equal(self, other: Self) -> bool:
        """
        跨列对比, 这时需要对比文件名，文件行数，文件行数累加，不对比partition_path
        """
        return self.file_name_list == other.file_name_list and \
            self.file_row_counts == other.file_row_counts and \
            self.cumulative_row_counts == other.cumulative_row_counts


class CachedMbTablePartition(MbTablePartition):
    # 如果广播数据文件存在，先从广播数据中加载metadata数据，然后使用MbTablePartitionBroadcastData验证，并用to_partition方法生成MbTablePartition对象
    # 如果广播数据文件不存在，使用MbTablePartition super方法生成MbTablePartition对象，然后使用to_broadcast_data方法生成广播数据文件，存储到指定路径
    # 此外其余方法和MbTablePartition一致
    def __init__(self, partition_path: str, broadcast_data_path: str) -> None:
        """
        初始化CachedMbTablePartition对象，根据广播数据文件的存在情况，选择不同的初始化路径。
        如果广播数据文件存在，则从中加载metadata数据，验证并生成MbTablePartition对象。
        如果广播数据文件不存在，则使用MbTablePartition的超类方法生成MbTablePartition对象，并生成广播数据文件。

        Args:
            partition_path (str): sstable folder 路径。
            broadcast_data_path (str): 广播数据文件路径(一个json文件)。
        """
        self.partition_path = partition_path
        self.broadcast_data_path = broadcast_data_path
        if os.path.exists(broadcast_data_path):
            with open(broadcast_data_path, 'r') as f:
                broadcast_data_dict = json.load(f)
            broadcast_data = MbTablePartitionBroadcastData.model_validate(
                broadcast_data_dict)
            assert broadcast_data.partition_path == partition_path
            partition = broadcast_data.to_partition()
            self.__dict__.update(partition.__dict__)
            assert self.to_broadcast_data() == broadcast_data_dict
        else:
            super().__init__(partition_path)
            broadcast_data_dict = self.to_broadcast_data()
            broadcast_data = MbTablePartitionBroadcastData.model_validate(
                broadcast_data_dict)
            with open(broadcast_data_path, 'w') as f:
                json.dump(broadcast_data_dict, f)

        self.broadcast_data = broadcast_data
