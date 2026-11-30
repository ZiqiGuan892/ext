#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: other_dataset_info.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-09
创建时间: 10:00:00
描述: 定义其他数据集的信息类

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Optional, Any, Union, Literal
from pydantic import BaseModel, Field, model_validator, field_validator
from typing_extensions import Self

from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    RangedDatasetInfo,
    RangedDatasetInfoList,
    MESSAGES,
    BASE_DOC,
    RowRange,
)
from modelbest_audio_dataset.core.dataloader.wrapped_extra_info import (
    OtherWrappedExtraInfo
)
from modelbest_audio_dataset.core.dataloader.magic_range import MagicRange


class OtherDatasetInfo(BaseModel):
    dataset_path: str = Field(..., description="数据集路径")
    proto_type: Literal['MESSAGES', 'BASE_DOC'] = Field(
        ..., description="sdk 原生proto类型")
    weight: float = Field(..., ge=0, description="数据集权重")
    range: MagicRange | None = Field(
        default=MagicRange.all(), description="数据集范围")
    max_epoch: Optional[int] = Field(
        default=None, description="最大epoch数")
    usage: Optional[Any] = Field(
        default=None, description="用途标识")
    extra_info: Optional[Any] = Field(
        default=None, description="额外信息")
    ckpt_name: Optional[str] = Field(
        default=None, description="checkpoint名称")

    @classmethod
    def template_dict(cls) -> dict:
        return {
            "dataset_path": "/sstable-folder-path",
            "proto_type": "MESSAGES | BASE_DOC",
            "weight": 1,
            "max_epoch": "null or int",
            "usage": "DEFAULT_USAGE",
            "extra_info": "NO_EXTRA_INFO",
            "ckpt_name": None,
        }

    @field_validator('max_epoch')
    def validate_max_epoch(cls, value):
        if value is not None and value < 0:
            raise ValueError(f"max_epoch should be >= 0 or None, got {value}")
        return value

    @model_validator(mode="after")
    def set_ckpt_name(self) -> Self:
        if self.ckpt_name is None:
            self.ckpt_name = f"other_{self.dataset_path.split('/')[-1]}_{self.usage}"
        return self

    def to_dataset_info(self) -> RangedDatasetInfo:
        proto_type = {
            'MESSAGES': MESSAGES,
            'BASE_DOC': BASE_DOC
        }[self.proto_type]

        extra_info = OtherWrappedExtraInfo(
            user_extra_info=self.extra_info,
            dataset_path=self.dataset_path,
        )
        range = self.range if self.range is not None else MagicRange.all()
        row_range = RowRange(start=range.safe_start, end=range.safe_end)

        return RangedDatasetInfo(
            path=self.dataset_path,
            weight=self.weight,
            max_epoch=self.max_epoch,
            proto_type=proto_type,
            usage=self.usage,
            extra_info=extra_info,
            name=self.ckpt_name,
            row_range=row_range
        )


class OtherDatasetInfoList(BaseModel):
    dataset_info_list: List[OtherDatasetInfo]

    def to_dataset_info_list(self) -> RangedDatasetInfoList:
        return RangedDatasetInfoList(
            dataset_info_list=[info.to_dataset_info()
                               for info in self.dataset_info_list]
        )

    @classmethod
    def template_dict(cls) -> Self:
        return cls(
            dataset_info_list=[OtherDatasetInfo.template_dict()]
        )
