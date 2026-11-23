#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: path_config.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-22
描述: 定义了音频转换路径配置的 Pydantic 模型。
"""
from __future__ import annotations
from typing import Any, Dict, List

from pydantic import BaseModel, Field


class PerformancePoint(BaseModel):
    """存储单次性能测试的结果，包含上下文。"""
    context: Dict[str, Any] = Field(
        description="测试运行时的上下文条件，如 {'duration_s': 1, 'channels': 1}。")
    cost: float = Field(description="在该上下文下的性能成本（例如，每秒音频的处理时间）。")


class ImplementationPerformance(BaseModel):
    """存储一个具体实现的所有性能数据点。"""
    performance_points: List[PerformancePoint] = Field(default_factory=list)


class PerformanceModel(BaseModel):
    """
    存储所有 ProcessOperator 的性能评测数据模型。
    这是 performance_model.json 文件的顶层结构。
    """
    operators: Dict[str, Dict[str, ImplementationPerformance]] = Field(
        default_factory=dict,
        description="存储所有算子实现的性能数据点。格式: {OperatorName: {ImplName: ImplementationPerformance}}"
    )
