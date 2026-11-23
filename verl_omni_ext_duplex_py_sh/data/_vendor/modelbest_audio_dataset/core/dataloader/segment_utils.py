#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: segment_utils.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-22
创建时间: 11:19:00
描述: segment 中的通用工具函数

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from pydantic import BaseModel, model_validator, Field, field_validator
from typing import List
from pydantic import BaseModel, model_validator


class Interval(BaseModel):
    start: float
    end: float
    available: bool
    idx: int

    def __repr__(self) -> str:
        return f"Interval({self.idx}[{self.start}->{self.end}])"

    @property
    def duration(self) -> float:
        return self.end - self.start

    @model_validator(mode='after')
    def validate_interval(self):
        if self.start >= self.end:
            raise ValueError(
                f"Start {self.start} should be less than end {self.end}")
        return self


# 将[0, total] 划分为 [0, k], [k, 2k], ..., [n*k, a] 这样的区间
def split_interval_by_fix_length(total: float, fix_length: float, drop_last: bool = False) -> List[Interval]:
    """
    将[0, total] 划分为 [0, k], [k, 2k], ..., [n*k, a] 这样的区间

    Args:
        total (float): 总长度
        fix_length (float): 固定长度
        drop_last (bool): 是否丢弃最后一个区间

    Returns:
        List[Interval]: 区间列表
    """
    intervals = []
    start = 0.
    end = fix_length
    idx = 0
    while end <= total:
        intervals.append(
            Interval(start=start, end=end, available=True, idx=idx))
        start = end
        end += fix_length
        idx += 1
    if not drop_last and start < total:
        intervals.append(
            Interval(start=start, end=total, available=True, idx=idx))
    return intervals


class ContiguousIntervalGroup(BaseModel):
    intervals: List[Interval] = Field(...,
                                      title="连续区间列表, 连续指的是idx连续", min_length=1)

    def __repr__(self) -> str:
        return f"ContiguousIntervalGroup({self.intervals})"

    @property
    def idxs(self) -> List[int]:
        return [interval.idx for interval in self.intervals]

    @property
    def duration(self) -> float:
        return self.intervals[-1].end - self.intervals[0].start

    @property
    def start(self) -> float:
        return self.intervals[0].start

    @property
    def end(self) -> float:
        return self.intervals[-1].end

    @model_validator(mode='after')
    def validate_contiguous_intervals(self):
        for i in range(len(self.intervals) - 1):
            if self.intervals[i].idx + 1 != self.intervals[i + 1].idx:
                raise ValueError(
                    f"Intervals should be contiguous, but got {self}")

        return self


class MergeOutput(BaseModel):
    groups: List[ContiguousIntervalGroup] = Field(..., title="合并后的区间组")


class MergeHandler:
    def __init__(self, min_group_length: float, max_group_length: float, max_interval_gap: float):
        self.min_group_length = min_group_length
        self.max_group_length = max_group_length
        self.max_interval_gap = max_interval_gap
        self.groups: List[ContiguousIntervalGroup] = []
        self.current_group: List[Interval] = []

    def add_interval(self, interval: Interval) -> None:
        if not interval.available:
            # 不可用片段处 必须切分, 且不会加入到当前group
            self.try_flush_current_group()
            return

        if self.current_group and interval.start - self.current_group[-1].end > self.max_interval_gap:
            # 片段间隔过大处 必须切分
            self.try_flush_current_group()

        if self.will_exceed_max_group_length(interval):
            # 如果当前片段加入后会超过最大长度，必须切分
            self.try_flush_current_group()

        self.current_group.append(interval)

    def will_exceed_max_group_length(self, interval: Interval) -> bool:
        if not self.current_group:
            return False
        return interval.end - self.current_group[0].start > self.max_group_length

    def try_flush_current_group(self) -> None:
        if len(self.current_group) == 0:
            return

        group = ContiguousIntervalGroup(intervals=self.current_group)
        if self.min_group_length <= group.duration <= self.max_group_length:
            self.groups.append(group)

        self.current_group = []

    def finish(self) -> None:
        self.try_flush_current_group()


class MergeInput(BaseModel):
    intervals: List[Interval] = Field(..., title="待合并的区间列表, 需要不重叠且递增")
    min_group_length: float = Field(..., title="合并后的区间最小长度", ge=0)
    max_group_length: float = Field(..., title="合并后的区间最大长度", gt=0)
    max_interval_gap: float = Field(..., title="原始区间之间视为可合并的最大间隔, 负数意味着不会合并区间")

    @model_validator(mode="after")
    def check_model(self):
        if self.max_interval_gap > 10:
            print(
                f"max_interval_gap: {self.max_interval_gap} is too large, make sure you understand the behavior")
        if len(self.intervals) > 1:
            for interval1, interval2 in zip(self.intervals[:-1], self.intervals[1:]):
                if interval1.end > interval2.start:
                    raise ValueError(
                        f"Intervals should be non-overlapping, but got {interval1}, {interval2}")
        if self.min_group_length >= self.max_group_length:
            raise ValueError(
                f"min_group_length {self.min_group_length} should be less than max_group_length {self.max_group_length}")
        return self


def merge_intervals(input: MergeInput) -> MergeOutput:
    """
    合并区间,
    合并为group，group内区间之间满足间隔不超过max_interval_gap，group总长在[min_group_length, max_group_length] 之间
    合并策略：从前往后扫描，贪婪的合并区间，直到当前group达到最大

    Args:
        input (MergeInput): 输入

    Returns:
        MergeOutput: 输出
    """
    handler = MergeHandler(
        min_group_length=input.min_group_length,
        max_group_length=input.max_group_length,
        max_interval_gap=input.max_interval_gap)

    for interval in input.intervals:
        handler.add_interval(interval)

    handler.finish()
    return MergeOutput(groups=handler.groups)
