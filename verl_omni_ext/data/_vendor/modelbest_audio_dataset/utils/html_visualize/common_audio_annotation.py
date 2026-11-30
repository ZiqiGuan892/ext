#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: common_audio_annotation.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-04-25
创建时间: 19:06:40
描述: 一个通用化的音频标注类，用于存储音频标注信息，这些信息可以用于生成html可视化页面
通用化意味着不限定其任何含义

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


from pydantic import BaseModel, Field, model_validator
from typing import List, Tuple
from typing_extensions import Self
from modelbest_audio_dataset.utils.interval_tree import get_reverse_intervals, Interval


class Color(BaseModel):
    """
    颜色类，用于在HTML可视化中表示标注区间的颜色
    支持RGB和RGBA格式
    """
    r: int = Field(ge=0, le=255, description="红色通道值，范围0-255")
    g: int = Field(ge=0, le=255, description="绿色通道值，范围0-255")
    b: int = Field(ge=0, le=255, description="蓝色通道值，范围0-255")
    a: float = Field(default=1.0, ge=0.0, le=1.0,
                     description="透明度，范围0.0-1.0，默认为1.0（不透明）")

    def to_rgba_string(self) -> str:
        """
        将颜色转换为rgba格式的CSS字符串

        返回:
            str: 格式为'rgba(r,g,b,a)'的CSS颜色字符串
        """
        return f"rgba({self.r},{self.g},{self.b},{self.a})"

    def to_hex(self) -> str:
        """
        将颜色转换为十六进制格式的CSS字符串

        返回:
            str: 格式为'#RRGGBB'的CSS颜色字符串
        """
        return f"#{self.r:02x}{self.g:02x}{self.b:02x}"

    @classmethod
    def interpolate_color(cls, color1: 'Color', color2: 'Color', ratio1: float, ratio2: float) -> 'Color':
        """
        根据两个颜色和两个比例值，计算插值颜色

        参数:
            color1: 起始颜色
            color2: 结束颜色
            ratio1: 起始比例值
            ratio2: 结束比例值

        返回:
            Color: 插值颜色
        """
        ratio1, ratio2 = ratio1 / (ratio1 + ratio2), ratio2 / (ratio1 + ratio2)
        r = int(color1.r * ratio1 + color2.r * ratio2)
        g = int(color1.g * ratio1 + color2.g * ratio2)
        b = int(color1.b * ratio1 + color2.b * ratio2)
        a = color1.a * ratio1 + color2.a * ratio2
        return cls(r=r, g=g, b=b, a=a)


class AnnotationInterval(BaseModel):
    start: float = Field(description="一个标注区间的开始时间，单位为秒")
    end: float = Field(description="一个标注区间的结束时间，单位为秒")
    text: str = Field(description="一个标注区间的文本内容")
    bg_color: Color = Field(description="一个标注区间的背景颜色")

    @model_validator(mode="after")
    def check_interval(self) -> Self:
        """
        检查区间是否合法
        """
        if self.start > self.end:
            raise ValueError(
                f"interval {self.start} - {self.end} is not valid")
        return self


class CommonAudioAnnotation(BaseModel):
    anno_name: str = Field(description="标注的名称")
    intervals: List[AnnotationInterval] = Field(description="所有标注区间")

    def __bool__(self) -> bool:
        return bool(self.intervals)

    def intervals_in_range(
            self,
            start: float,
            end: float,
            keep_left_overlap: bool = False,
            keep_right_overlap: bool = False) -> List[AnnotationInterval]:
        """
        获取在[start, end]范围内的所有标注区间
        keep_left_overlap: 是否保留左端重叠的区间，默认不保留
        keep_right_overlap: 是否保留右端重叠的区间，默认不保留
        """
        def in_range_left_judge(interval: AnnotationInterval) -> bool:
            return start < interval.end if keep_left_overlap else start <= interval.start

        def in_range_right_judge(interval: AnnotationInterval) -> bool:
            return interval.start < end if keep_right_overlap else interval.end <= end

        return [
            interval for interval in self.intervals
            if in_range_left_judge(interval) and in_range_right_judge(interval)
        ]

    def safe_split(self, split_second: float) -> Tuple[Self, Self]:
        """
        将标注切分为2个部分
        如果 该位置跨越了某个interval 报错
        """
        if any(interval.start <= split_second <= interval.end for interval in self.intervals):
            error_intervals = [
                interval for interval in self.intervals if interval.start <= split_second <= interval.end]
            raise ValueError(
                f"split {self.anno_name} failed, because it contains interval {error_intervals} that is across the split_second {split_second}")
        first_annotation = self.__class__(
            anno_name=self.anno_name,
            intervals=[interval.model_copy()
                       for interval in self.intervals if interval.end <= split_second]
        )
        second_annotation = self.__class__(
            anno_name=self.anno_name,
            intervals=[interval.model_copy()
                       for interval in self.intervals if interval.start >= split_second]
        )
        for interval in second_annotation.intervals:
            interval.start -= split_second
        return first_annotation, second_annotation


class AnnoGroup(BaseModel):
    annotations: List[CommonAudioAnnotation] = Field(description="一组标注")
    duration: float = Field(description="组内音频时长，单位为秒")
    relative_start: float = Field(description="组内的时间相对于原始音频的开始时间，单位为秒")

    def find_safe_split_second(
            self,
            split_second_max_value: float,
            rollback_offset_second: float = 0.2) -> float:
        """
        找到一个时间点，使得 该时间点 将所有标注切分为2个部分
        时间点不能超过 split_second_max_value
        找不到则报错
        本质上就是先计算所有空白区间，然后找到空白区间中 时间点最接近 split_second_max_value 的区间，然后取该区间的中间点（不超过 split_second_max_value）
        rollback_offset_second: 切分点位于一个空白区域，理论上取其中每一个点都可以
            但为了防止interval本身的误差，切断了下一个interval的开始的音频，所以往前回退一点，最大不超过这个秒数
            同时，尽量靠后
        """
        # 1. 寻找 [0, split_second_max_value] 范围内的所有标注区间, 包含两端。再后面的区间对计算没有影响，为优化性能先去掉。
        intervals = [Interval(interval.start, interval.end)
                     for annotation in self.annotations
                     for interval in annotation.intervals_in_range(0, split_second_max_value, keep_left_overlap=True, keep_right_overlap=True)]
        # 2. 计算空白区间
        # 如果没有任何标注，说明都是空白，返回 split_second_max_value
        if not intervals:
            return split_second_max_value
        blank_right_bound = max(interval.end for interval in intervals)
        reverse_intervals = get_reverse_intervals(
            Interval(0, max(split_second_max_value, blank_right_bound)), intervals)
        if not reverse_intervals:
            raise ValueError(
                f"find_split_second failed, because there is no reverse interval")

        # 3. 保留 start < split_second_max_value 的空白区间
        reverse_intervals = [
            interval for interval in reverse_intervals if interval.begin < split_second_max_value]
        if not reverse_intervals:
            raise ValueError(
                f"find_split_second failed, because there is no reverse interval")

        # 4. 取最后一个空白区间，其重点就是我们要找的切分点
        return min(split_second_max_value, reverse_intervals[-1].end)

    def split_annotation(self, split_second: float) -> Tuple[Self, Self]:
        """
        将多个标注切分为2个部分
        """
        first_annotations: List[CommonAudioAnnotation] = []
        second_annotations: List[CommonAudioAnnotation] = []
        for annotation in self.annotations:
            first_annotation, second_annotation = annotation.safe_split(
                split_second)
            first_annotations.append(first_annotation)
            second_annotations.append(second_annotation)
        return self.__class__(
            annotations=first_annotations,
            duration=split_second,
            relative_start=self.relative_start
        ), self.__class__(
            annotations=second_annotations,
            duration=self.duration - split_second,
            relative_start=self.relative_start + split_second
        )

    def safe_split_annotation(
        self,
        split_second_max_value: float,
        rollback_offset_second: float = 0.2
    ) -> List[Self]:
        """
        将一组标注，从时间上切分为多个部分
        贪心的选择每一个safe 切分位置，使得切分左侧的总时间尽量接近但不超过 split_second_max_value
        返回一个列表，列表中的每个元素是一个列表，这个列表和输入的annotations一一对应，表示一个切分后的标注
        """
        result_groups: List[Self] = []
        remain_anno_group = self
        while remain_anno_group:
            split_second = remain_anno_group.find_safe_split_second(
                split_second_max_value, rollback_offset_second)
            left_group, right_group = remain_anno_group.split_annotation(
                split_second)
            result_groups.append(left_group)
            remain_anno_group = right_group
        return result_groups


if __name__ == "__main__":
    path = "modelbest_audio_dataset/utils/html_visualize/resources/anno/test.json"
    with open(path, "r") as f:
        data = f.read()
        common_audio_annotation = CommonAudioAnnotation.model_validate_json(
            data)
    print(common_audio_annotation)
