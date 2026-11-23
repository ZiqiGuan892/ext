#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: stats_models.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-08-26
创建时间: 12:12:57
描述: 

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations
from typing import Optional
from pydantic import BaseModel


class PerUnitMark(BaseModel):
    """单个 TrainUnit 的简单标记。当前仅作为计数用途。"""
    ok: bool


class PerSampleAggregate(BaseModel):
    """样本级聚合结果。"""
    sample_idx: int
    num_units: int
    has_any_unit: bool
    error_msg: Optional[str] = None

