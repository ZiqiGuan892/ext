#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: benchmark_framework.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-08-15
创建时间: 00:15:00
描述:
    一个与领域无关的“通用基准测试框架”。

    设计要点（与具体 operator/音频等完全解耦）：
    - 用户提供一组“被测函数 targets”，这些函数的输入/输出签名应一致（框架做轻量校验）。
    - 用户提供一组“测试输入 inputs”，每个输入由 metadata(用于可视化) 与 data(实际入参) 组成。
    - 用户提供一个“校验函数 validator(input_data, actual_output) -> Optional[str]”。

    框架职责：
    - 依次对所有 (target, input) 进行执行与计时；
    - 使用 validator 对输出进行校验，记录失败信息；
    - 返回结构化的结果列表，供外部报表/绘图使用。

使用示例:
    >>> from modelbest_audio_dataset.utils.benchmark_framework import (
    ...     BenchmarkInput, run_benchmark
    ... )
    >>> def f1(x: str) -> str: return x[::-1]
    >>> def f2(x: str) -> str: return ''.join(reversed(list(x)))
    >>> inputs = [
    ...     BenchmarkInput(metadata={"length": 10}, data="abcdefghij"),
    ...     BenchmarkInput(metadata={"length": 100}, data="a"*100),
    ... ]
    >>> def validator(inp: str, out: str) -> str | None:
    ...     return None if out == inp[::-1] else "mismatch"
    >>> results = run_benchmark([f1, f2], inputs, validator)
    >>> len(results) > 0
    True

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Protocol, TypeVar
import inspect
import time

from pydantic import BaseModel, Field


# --------------------------- 类型定义 ---------------------------

MetaValue = int | float | str | bool
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class BenchmarkInput(BaseModel):
    """
    封装一个测试输入。

    - metadata: 用于绘图/报表的参数（如 {"duration_s": 10, "format": "wav"}）
    - data: 传递给被测函数的真实输入
    """

    metadata: Dict[str, MetaValue] = Field(default_factory=dict)
    data: object


class BenchmarkResult(BaseModel):
    """记录一次 (target, input) 的执行结果。"""

    target_name: str
    input_metadata: Dict[str, MetaValue]
    run_time_s: float
    validation_error: Optional[str] = None


# 校验函数签名: (input_data, actual_output) -> 错误信息或 None
Validator = Callable[[InputT, OutputT], Optional[str]]


def _ensure_targets_have_consistent_signature(targets: List[Callable[[InputT], OutputT]]) -> None:
    """
    轻量校验：所有 target 必须可调用且只接受一个必需位置参数。

    说明：不强制类型注解一致，以提升通用性；若提供了注解，将进行“参数个数一致”的校验。
    """
    if not targets:
        raise ValueError("targets 不能为空")

    first = targets[0]
    if not callable(first):
        raise TypeError("targets 内包含不可调用对象")

    def _param_spec(func: Callable) -> tuple[int, int]:
        sig = inspect.signature(func)
        required_positional = 0
        total_positional = 0
        for p in sig.parameters.values():
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                total_positional += 1
                if p.default is inspect._empty:
                    required_positional += 1
        return required_positional, total_positional

    req0, total0 = _param_spec(first)
    if req0 < 1:
        raise TypeError("每个 target 至少需要一个位置参数")

    for idx, t in enumerate(targets[1:], start=1):
        if not callable(t):
            raise TypeError(f"targets[{idx}] 不是可调用对象")
        req, total = _param_spec(t)
        if req != req0 or total != total0:
            raise TypeError(
                f"targets[{idx}] 的参数个数与 targets[0] 不一致: (required={req}, total={total}) vs (required={req0}, total={total0})"
            )


def run_benchmark(
    targets: List[Callable[[InputT], OutputT]],
    inputs: List[BenchmarkInput],
    validator: Validator[InputT, OutputT],
) -> List[BenchmarkResult]:
    """
    运行通用基准测试。

    Args:
        targets: 待测函数列表，输入/输出签名应一致（框架做轻量校验）。
        inputs: 测试输入列表（含 metadata 与 data）。
        validator: 校验函数，返回 None 表示通过，否则返回错误信息字符串。

    Returns:
        List[BenchmarkResult]: 所有 (target, input) 的执行记录。
    """
    _ensure_targets_have_consistent_signature(targets)

    results: List[BenchmarkResult] = []

    for bench_input in inputs:
        input_data: InputT = bench_input.data  # type: ignore[assignment]
        for target in targets:
            target_name = getattr(target, "__name__", repr(target))
            try:
                start = time.perf_counter()
                output: OutputT = target(input_data)  # type: ignore[misc]
                end = time.perf_counter()
                err = validator(input_data, output)
                results.append(
                    BenchmarkResult(
                        target_name=target_name,
                        input_metadata=dict(bench_input.metadata),
                        run_time_s=end - start,
                        validation_error=err,
                    )
                )
            except Exception as e:
                # 执行异常：记录为失败，并以 -1 表示时间不可用
                results.append(
                    BenchmarkResult(
                        target_name=target_name,
                        input_metadata=dict(bench_input.metadata),
                        run_time_s=-1.0,
                        validation_error=f"Exception: {e}",
                    )
                )

    return results
