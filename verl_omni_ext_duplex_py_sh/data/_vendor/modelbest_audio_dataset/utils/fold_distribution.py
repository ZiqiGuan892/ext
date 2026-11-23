#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: fold_distribution.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-31
创建时间: 12:07:28
描述: 将total_items个元素均匀分配到total_fold份，要求尽量均匀，也就是每个fold的元素数量尽量相同，最多相差1
余数从fold_idx小的开始分配
返回列表slice索引
校验：
1. 有1-2种不同数量
2. 和为total_items
3. 数量最多的和数量最少的相差不超过1
4. 序列没想长度非增

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self


class FoldRange(BaseModel):
    start: int = Field(..., description="inclusive")
    end: int = Field(..., description="exclusive, 可空(>=start)")

    @property
    def n_item(self) -> int:
        return self.end - self.start

    @model_validator(mode="after")
    def check_range(self) -> Self:
        assert self.end >= self.start
        return self


class FoldDistribution(BaseModel):
    fold_range_list: List[FoldRange] = Field(...,
                                             description="fold range list, 总长度为 total_items, 需要顺次相连, 数量为total_fold")
    total_items: int = Field(..., description="total items", ge=0)
    total_fold: int = Field(..., description="number of fold", ge=1)

    @model_validator(mode="after")
    def check_fold_range_list(self) -> Self:
        assert len(self.fold_range_list) == self.total_fold
        assert self.fold_range_list[0].start == 0
        assert self.fold_range_list[-1].end == self.total_items
        assert sum(
            fold_range.n_item for fold_range in self.fold_range_list) == self.total_items
        for r1, r2 in zip(self.fold_range_list[:-1], self.fold_range_list[1:]):
            assert r1.end == r2.start
        return self

    @classmethod
    def get_fold_distribution(cls, total_items: int, total_fold: int) -> Self:
        if total_items < 0:
            raise ValueError(
                f"total_items must be greater than 0, total_items={total_items}")
        if total_fold < 1:
            raise ValueError(
                f"total_fold must be greater than 1, total_fold={total_fold}")
        # 每个fold的基础数量
        base_num = total_items // total_fold
        # 余数
        remainder = total_items % total_fold
        # 计算每个fold的n_item
        n_item_list = [base_num + 1 if i <
                       remainder else base_num for i in range(total_fold)]
        assert sum(
            n_item_list) == total_items, f"total_items != sum(n_item_list), total_items={total_items}, sum(n_item_list)={sum(n_item_list)}"
        # 计算每个fold的start
        start = 0
        fold_range_list = []
        for n_item in n_item_list:
            fold_range_list.append(FoldRange(start=start, end=start + n_item))
            start += n_item
        return cls(fold_range_list=fold_range_list, total_items=total_items, total_fold=total_fold)


def test_cases():
    case1 = (
        100,
        10,
        [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    )
    case2 = (
        99,
        10,
        [10, 10, 10, 10, 10, 10, 10, 10, 10, 9]
    )
    case3 = (
        101,
        10,
        [11, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    )
