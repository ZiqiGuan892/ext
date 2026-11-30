#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: base.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-28
描述: 音频标注的基础数据结构（BaseInterval, BaseTrack）

从 passage_level 提取，作为统一数据层的基类。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing import List, TypeVar, Generic
from decimal import Decimal
from pydantic import BaseModel, Field, field_validator, field_serializer


class BaseInterval(BaseModel):
    """时间区间基类

    表示时间轴上的一个区间，所有音频标注区间的基类。
    """
    start: Decimal = Field(..., description="开始时间（秒）")
    end: Decimal = Field(..., description="结束时间（秒）")

    @property
    def duration(self) -> Decimal:
        """区间长度（秒）"""
        return self.end - self.start

    @field_serializer('start', 'end')
    def serialize_decimal(self, value: Decimal) -> float:
        """将 Decimal 序列化为 float（JSON 兼容）"""
        return float(value)


TInterval = TypeVar("TInterval", bound=BaseInterval)


class BaseTrack(BaseModel, Generic[TInterval]):
    """时间轨道基类

    表示时间轴上的一系列区间，是所有 Track 的基类。
    使用泛型支持不同类型的 Interval。
    """
    intervals: List[TInterval] = Field(..., description="时间区间列表")

    @field_validator("intervals")
    def validate_intervals(cls, v: List[TInterval]) -> List[TInterval]:
        """验证并排序区间"""
        # 按照 start 排序
        v.sort(key=lambda x: x.start)
        return v

    def __bool__(self) -> bool:
        """轨道是否非空"""
        return len(self.intervals) > 0

    @property
    def is_empty(self) -> bool:
        """轨道是否为空"""
        return len(self.intervals) == 0

    def intervals_in_range(
        self,
        start: Decimal,
        end: Decimal,
        left_overlap_ratio_threshold: Decimal = Decimal(0.5),
        right_overlap_ratio_threshold: Decimal = Decimal(0.5),
    ) -> List[TInterval]:
        """获取在指定时间范围内的区间（左闭右开）

        Args:
            start: 开始时间（秒）
            end: 结束时间（秒）
            left_overlap_ratio_threshold: 左边界重叠阈值（inclusive=True）
                某个区间跨越左端点时，若与左端点重叠的比例大于等于该阈值，则认为该区间在范围内
            right_overlap_ratio_threshold: 右边界重叠阈值（inclusive=False）
                某个区间跨越右端点时，若与右端点重叠的比例大于该阈值，则认为该区间在范围内

        Returns:
            时间范围内的区间列表
        """
        def is_interval_in_range(interval: TInterval) -> bool:
            # 区间完全在范围内
            if interval.start >= start and interval.end <= end:
                return True

            # 区间完全覆盖了范围
            if interval.start <= start and interval.end >= end:
                return True

            # 区间跨越左端点，且重叠比例大于等于阈值
            if interval.start < start and interval.end > start:
                # 重叠部分 = interval.end - start
                # 应该是：重叠部分在区间范围内的比例
                overlap_in_range = interval.end - start
                overlap_ratio = overlap_in_range / interval.duration
                if overlap_ratio >= left_overlap_ratio_threshold:
                    return True

            # 区间跨越右端点，且重叠比例大于阈值
            if interval.start < end and interval.end > end:
                # 重叠部分 = end - interval.start
                overlap_in_range = end - interval.start
                overlap_ratio = overlap_in_range / interval.duration
                if overlap_ratio > right_overlap_ratio_threshold:
                    return True

            return False

        return [interval for interval in self.intervals if is_interval_in_range(interval)]
