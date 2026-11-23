#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: idx_trace.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-05-14
创建时间: 19:26:48
描述: 

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


from pydantic import BaseModel, Field
from modelbest_audio_dataset.modelbest_sdk_toolkits import MbTablePartition
from typing_extensions import Self
import os


class IdxTrace(BaseModel):
    sstable_file_path: str = Field(..., description="sstable文件名(basename)")
    idx_in_file: int = Field(..., description="在文件中的索引, 从0开始")
    idx_in_folder: int = Field(..., description="在文件夹中的索引, 从0开始")

    def __str__(self) -> str:
        return f"IdxTrace(sstable_file_path={self.sstable_file_path}, idx_in_file={self.idx_in_file}, idx_in_folder={self.idx_in_folder})"

    @property
    def sample_idx(self) -> int:
        return self.idx_in_folder

    @classmethod
    def mock(cls) -> Self:
        return cls(sstable_file_path="mock.sstable", idx_in_file=0, idx_in_folder=0)

    @classmethod
    def construct_from_sample_idx(cls, partition: MbTablePartition, sample_idx: int) -> Self:
        file_idx, id_in_file = partition.get_file_index_and_position(
            sample_idx + 1)  # this API count from 1 in folder and file
        id_in_file -= 1  # this API count from 0 in file
        file_path = partition.get_file_path(file_idx)
        file_name = os.path.basename(file_path)
        return cls(sstable_file_path=file_name, idx_in_file=id_in_file, idx_in_folder=sample_idx)

    @classmethod
    def construct_from_file_name_and_idx_in_file(cls, partition: MbTablePartition, file_name: str, idx_in_file: int) -> Self:
        file_idx = partition.file_name_list.index(file_name)
        sample_idx_0 = partition.cumulative_row_counts[file_idx -
                                                       1] if file_idx > 0 else 0
        sample_idx = sample_idx_0 + idx_in_file
        return cls(sstable_file_path=file_name, idx_in_file=idx_in_file, idx_in_folder=sample_idx)
