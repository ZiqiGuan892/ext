#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_dataset_info.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-08
创建时间: 15:36:08
描述: 混合passage level, segment level 和 other 的 dataset info

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations


from typing import List, Optional
from pydantic import BaseModel, field_validator, Field, model_validator

from typing import Optional, Any, Union, Literal
from typing_extensions import Annotated

from dataclasses import dataclass

from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    BatchPacker,
    BatchPackerRegistry,
    RangedDatasetInfo,
    RowRange,
    DatasetContext,
    ModelbestDataloader,
    Messages,
    MESSAGES,
    ZIP,
    MM_DOC_SEQ,
    BASE_DOC,
)
from typing_extensions import Self

from modelbest_audio_dataset.core.dataloader.wrapped_extra_info import RegisteredWrappedExtraInfo
from modelbest_audio_dataset.core.shared import MBDatasetCenter
from modelbest_audio_dataset.core.dataloader.magic_range import MagicRange


class RegisteredDatasetInfo(BaseModel):
    dataset_group: str = Field(..., description="数据集组名称; 请使用已经准备好的数据集组")
    iterator_type: Literal["static",
                           "dynamic"] = Field(..., description="迭代器类型; 请使用已经准备好的迭代器")
    iterator_name: str = Field(..., description="迭代器名称; 请使用已经准备好的迭代器")
    dataset_name: str = Field(..., description="数据集名称; 请使用已经准备好的数据集")
    range: MagicRange | None = Field(
        default=MagicRange.all(), description="数据集的range, 如果为None, 则表示取全部数据")
    weight: float = Field(..., ge=0, description="数据集的权重, 不用归一化, >=0, 0表示不取")
    max_epoch: Optional[int] = Field(
        default=None, description="数据集的最大epoch数: 0表示不取，>0 表示取到某个epoch就不取了，None表示一直取")
    usage: Optional[str] = Field(
        default=None, description="自定义的透传字段，会传给packer中获得的DetailedDoc的usage属性")
    extra_info: Optional[str] = Field(
        default=None, description="额外信息，会传给packer中获得的DetailedDoc的extra_info属性")
    audio_root: Optional[str] = Field(
        default=None,
        description="外置音频相对路径的根目录；绝对路径不可用时使用，未配置时回退到 AL_AUDIO_ROOT",
    )
    ckpt_name: Optional[str] = Field(default=None, description="""保存ckpt的时候的name
                                     None的时候会自动赋值`<dataset_group>_<iterator_name>_<dataset_name>_<usage>`
                                     也可自己赋值，要求每个数据集的ckpt_name不同""")

    @field_validator('max_epoch')
    def validate_max_epoch(cls, value):
        if value is not None and value < 0:
            raise ValueError(f"max_epoch should be >= 0. or None, got {value}")
        return value

    @model_validator(mode="after")
    def validate_dataset_group(self) -> Self:
        dataset_group = MBDatasetCenter.get_dataset_group(self.dataset_group)
        if self.iterator_type == "static":
            static_iterator_kclass = dataset_group.get_static_iterator(
                self.iterator_name)
            static_column_kclass = static_iterator_kclass.column_kclass()
            if self.dataset_name not in static_column_kclass.available_dataset_names(compare_metadata=False):
                raise ValueError(
                    f"dataset_name '{self.dataset_name}' is not in group '{self.dataset_group}', static_column: {static_column_kclass.column_name()}")
        elif self.iterator_type == "dynamic":
            dynamic_iterator_kclass = dataset_group.get_dynamic_iterator(
                self.iterator_name)
            dynamic_column_kclass = dynamic_iterator_kclass.column_kclass()
            if self.dataset_name not in dynamic_column_kclass.available_dataset_names(compare_metadata=False):
                raise ValueError(
                    f"dataset_name '{self.dataset_name}' is not in group '{self.dataset_group}', dynamic_column: {dynamic_column_kclass.column_name()}")
        else:
            raise ValueError(f"Invalid iterator type: {self.iterator_type}")
        return self

    @model_validator(mode="after")
    def set_ckpt_name(self) -> Self:
        if self.ckpt_name is None:
            self.ckpt_name = f"{self.dataset_group}_{self.iterator_name}_{self.dataset_name}_{self.usage}"
        return self

    def to_dataset_info(self) -> RangedDatasetInfo:
        if self.iterator_type == "static":
            static_column_kclass = MBDatasetCenter.get_dataset_group(
                self.dataset_group).get_static_iterator(self.iterator_name).column_kclass()
            static_column = static_column_kclass.from_registered(
                self.dataset_name)
            total_num = static_column.total_num_samples
            partition_path = static_column.partition_path
            proto_type = MESSAGES
        elif self.iterator_type == "dynamic":
            dynamic_column_kclass = MBDatasetCenter.get_dataset_group(
                self.dataset_group).get_dynamic_iterator(self.iterator_name).column_kclass()
            dynamic_column = dynamic_column_kclass(
                self.dataset_name)
            total_num = dynamic_column.total_num_samples
            partition_paths = dynamic_column.partition_paths
            if len(partition_paths) < 2:
                raise RuntimeError(
                    f"dynamic_column {dynamic_column_kclass.column_name()} 绑定的静态列过少, 请至少绑定2个静态列，否则没有必要使用动态列: {dynamic_column_kclass.static_column_types()}")
            partition_path = ','.join(partition_paths)
            proto_type = ZIP
        else:
            raise ValueError(f"Invalid iterator type: {self.iterator_type}")

        extra_info = RegisteredWrappedExtraInfo(
            user_extra_info=self.extra_info,
            dataset_group=self.dataset_group,
            iterator_type=self.iterator_type,
            iterator_name=self.iterator_name,
            dataset_name=self.dataset_name,
            audio_root=self.audio_root,
        )
        range = self.range if self.range is not None else MagicRange.all()
        range.total_num = total_num
        row_range = RowRange(start=range.safe_start, end=range.safe_end)

        return RangedDatasetInfo(
            path=partition_path,
            weight=self.weight,
            max_epoch=self.max_epoch,
            proto_type=proto_type,
            usage=self.usage,
            extra_info=extra_info,
            name=self.ckpt_name,
            row_range=row_range
        )


class RegisteredDatasetInfoList(BaseModel):
    dataset_info_list: List[RegisteredDatasetInfo]
