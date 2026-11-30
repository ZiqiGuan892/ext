#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: base_dynamic_column.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-04-17
创建时间: 00:12:06
描述: 抽象动态列基类

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import random
import os
from abc import ABC, abstractmethod
from typing import List, Type, Generic, TypeVar, Tuple, Callable
from pydantic import BaseModel, ConfigDict
from typing_extensions import Self
from functools import partial
from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    MbTablePartition, IdxTrace, ProcessPoolZipMbTablePartitionReader,
    ZipMbTablePartitionIterator
)
from modelbest_audio_dataset.core.shared.base_static_column import (
    BaseStaticColumn, FileConfig
)
from modelbest_audio_dataset.core.shared.static_columns_dict_data import ColumnsDictData


class BaseDynamicColumnData(ABC, BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    def convert_bins_to_dict_data(cls, bins: List[bytes]) -> ColumnsDictData:
        data = ColumnsDictData()
        if len(bins) != len(cls.static_column_types()):
            raise ValueError(
                f"bins length {len(bins)} does not match columns length {len(cls.static_column_types())}")
        for column_type, bin in zip(cls.static_column_types(), bins):
            data[column_type] = column_type.data_kclass().from_bin(bin)
        return data

    @classmethod
    def constuct_from_zip_bins(cls, bins: List[bytes]) -> Self:
        dict_data = cls.convert_bins_to_dict_data(bins)
        return cls.construct_from_dict_data(dict_data)

    @abstractmethod
    def to_column_dict_data(self) -> ColumnsDictData:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def construct_from_dict_data(cls, dict_data: ColumnsDictData) -> Self:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def static_column_types(cls) -> List[Type[BaseStaticColumn]]:
        raise NotImplementedError

    def save_using_default_save_func(self, dataset_name: str, idx_trace: IdxTrace) -> None:
        column_dict_data = self.to_column_dict_data()
        for static_column_type in self.static_column_types():
            file_config = FileConfig(
                column_name=static_column_type.column_name(), dataset_name=dataset_name)
            column = static_column_type.from_registered(dataset_name)
            column.default_save_func(
                file_config, idx_trace, column_dict_data[static_column_type])


TBaseDynamicColumnData = TypeVar(
    "TBaseDynamicColumnData", bound=BaseDynamicColumnData)

TProcessFuncResult = TypeVar("TProcessFuncResult")


class BaseDynamicColumn(ABC, Generic[TBaseDynamicColumnData]):
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self._static_columns = [
            static_column_type.from_registered(
                self.dataset_name)
            for static_column_type in self.static_column_types()
        ]

    @classmethod
    @abstractmethod
    def column_name(cls) -> str:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def data_kclass(cls) -> Type[TBaseDynamicColumnData]:
        raise NotImplementedError

    @classmethod
    def static_column_types(cls) -> List[Type[BaseStaticColumn]]:
        return cls.data_kclass().static_column_types()

    @classmethod
    def available_dataset_names(cls, compare_metadata: bool = True) -> List[str]:
        name_list = [set(static_column_kclass.available_dataset_names(compare_metadata=compare_metadata))
                     for static_column_kclass in cls.static_column_types()]
        # 取交集
        if not name_list:
            return []
        return list(set.intersection(*name_list))

    @property
    def partitions(self) -> List[MbTablePartition]:
        return [static_column.partition for static_column in self._static_columns]

    @property
    def partition_paths(self) -> List[str]:
        return [static_column.partition_path for static_column in self._static_columns]

    @property
    def static_columns(self) -> List[BaseStaticColumn]:
        return self._static_columns

    @property
    def total_num_samples(self) -> int:
        num_dict = {
            static_column.partition_path: static_column.total_num_samples
            for static_column in self.static_columns
        }
        if len(set(num_dict.values())) != 1:
            raise ValueError(f"所有分区对象的总数必须相同, 当前分区对象总数为: {num_dict}")
        return list(num_dict.values())[0]

    def pick_one_sample(self, sample_idx: int) -> TBaseDynamicColumnData:
        with ZipMbTablePartitionIterator(self.partitions, start_index=sample_idx, max_iterations=1) as iterator:
            for bin in iterator:
                data = self.data_kclass().constuct_from_zip_bins(bin)
                break
        return data

    def pick_by_idx_in_file(self, filename: str, idx_in_file: int) -> TBaseDynamicColumnData:
        raise NotImplementedError

    def pick_all_samples(self) -> List[TBaseDynamicColumnData]:
        reader = ProcessPoolZipMbTablePartitionReader(self.partitions)
        return reader.read(process_func=self._pick_process_func_bytes)

    def pick_all_samples_with_custom_process_func(self, process_func: Callable[[IdxTrace, TBaseDynamicColumnData], TProcessFuncResult], num_workers: int = 32) -> List[TProcessFuncResult]:
        reader = ProcessPoolZipMbTablePartitionReader(
            self.partitions, num_workers=num_workers)
        return reader.read(process_func=partial(self._pick_process_func_custom_from_column_data, custom_process_func=process_func))

    def _pick_process_func_bytes(self, idx_trace_bin_pairs: List[Tuple[IdxTrace, bytes]]) -> TBaseDynamicColumnData:
        return self.data_kclass().constuct_from_zip_bins([bin for _, bin in idx_trace_bin_pairs])

    def pick_multi_samples(self, sample_idxs: List[int]) -> List[TBaseDynamicColumnData]:
        reader = ProcessPoolZipMbTablePartitionReader(self.partitions)
        return reader.read_by_idxs(
            idxs=sample_idxs, process_func=self._pick_process_func_bytes)

    def pick_random_samples(self, num_samples: int) -> List[TBaseDynamicColumnData]:
        total_num_samples = self.total_num_samples
        sample_idxs = random.sample(range(total_num_samples), num_samples)
        return self.pick_multi_samples(sample_idxs)

    def pick_random_samples_with_custom_process_func_from_column_data(self, num_samples: int, process_func: Callable[[IdxTrace, TBaseDynamicColumnData], TProcessFuncResult], num_workers: int = 32) -> List[TProcessFuncResult]:
        sample_idxs = random.sample(range(self.total_num_samples), num_samples)
        return self.pick_multi_samples_with_custom_process_func_from_column_data(sample_idxs, process_func, num_workers)

    def pick_multi_samples_with_custom_process_func_from_column_data(self, sample_idxs: List[int], process_func: Callable[[IdxTrace, TBaseDynamicColumnData], TProcessFuncResult], num_workers: int = 32) -> List[TProcessFuncResult]:
        reader = ProcessPoolZipMbTablePartitionReader(
            self.partitions, num_workers=num_workers)
        return reader.read_by_idxs(
            idxs=sample_idxs,
            process_func=partial(self._pick_process_func_custom_from_column_data, custom_process_func=process_func))

    def _pick_process_func_custom_from_column_data(self, idx_trace_bin_pairs: List[Tuple[IdxTrace, bytes]], custom_process_func: Callable[[IdxTrace, TBaseDynamicColumnData], TProcessFuncResult]) -> TProcessFuncResult:
        idx_traces = [idx_trace for idx_trace, _ in idx_trace_bin_pairs]
        if not all(idx_traces[0] == idx_trace for idx_trace in idx_traces):
            raise ValueError(
                f"idx_traces must be the same, but got {idx_traces}")
        data = self.data_kclass().constuct_from_zip_bins(
            [bin for _, bin in idx_trace_bin_pairs])
        return custom_process_func(idx_traces[0], data)

    def set_column_pick_default_save_folder(self, save_folder: str) -> None:
        BaseStaticColumn.set_column_default_pick_save_folder(save_folder)

    def save_multi_samples(self, sample_idxs: List[int], save_func: Callable[[FileConfig, IdxTrace, TBaseDynamicColumnData], None]) -> None:
        reader = ProcessPoolZipMbTablePartitionReader(self.partitions)
        reader.read_by_idxs(
            idxs=sample_idxs, process_func=partial(self._save_process_func_bytes, save_func=save_func))

    def _save_process_func_bytes(self, idx_trace_bin_pairs: List[Tuple[IdxTrace, bytes]], save_func: Callable[[FileConfig, IdxTrace, TBaseDynamicColumnData], None]) -> None:
        idx_traces = [idx_trace for idx_trace, _ in idx_trace_bin_pairs]
        if not all(idx_traces[0] == idx_trace for idx_trace in idx_traces):
            raise ValueError(
                f"idx_traces must be the same, but got {idx_traces}")
        data = self.data_kclass().constuct_from_zip_bins(
            [bin for _, bin in idx_trace_bin_pairs])
        save_func(FileConfig(column_name=self.column_name(), dataset_name=self.dataset_name),
                  idx_traces[0], data)

    def save_random_samples(self, num_samples: int, save_func: Callable[[FileConfig, IdxTrace, TBaseDynamicColumnData], None]) -> None:
        sample_idxs = random.sample(range(self.total_num_samples), num_samples)
        self.save_multi_samples(sample_idxs, save_func)

    def create_subset_using_ln(self, tgt_group_folder: str, tgt_dataset_name: str, ratio: float, dry_run: bool = True) -> None:
        for static_column in self.static_columns:
            tgt_partition_path = os.path.join(
                tgt_group_folder, static_column.column_name(), tgt_dataset_name)
            static_column.create_subset_using_ln(
                tgt_partition_path, ratio, dry_run=dry_run)
