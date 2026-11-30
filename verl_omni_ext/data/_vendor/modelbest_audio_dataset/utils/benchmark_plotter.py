#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: benchmark_plotter.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-08-15
创建时间: 00:20:00
描述:
    通用基准测试结果的绘图工具。

    输入为通用框架返回的 BenchmarkResult 列表，
    用户指定以哪一个 input_metadata 的键作为 X 轴，
    工具自动按 target_name 分组并绘图。

    测试要求：独立纯粹，不依赖任何业务模块，使用合成结果即可。

使用示例:
    >>> from modelbest_audio_dataset.utils.benchmark_plotter import plot_results
    >>> from modelbest_audio_dataset.utils.benchmark_framework import BenchmarkResult
    >>> results = [
    ...   BenchmarkResult(target_name="f1", input_metadata={"length": 10}, run_time_s=0.001),
    ...   BenchmarkResult(target_name="f2", input_metadata={"length": 10}, run_time_s=0.002),
    ... ]
    >>> plot_results(results, x_axis_key="length", output_path="/tmp/bench.png")

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Dict, List
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from modelbest_audio_dataset.utils.benchmark_framework import BenchmarkResult
from modelbest_audio_dataset.utils.fix_matplotlib_chinese_font import get_chinese_font_properties


def plot_results(results: List[BenchmarkResult], x_axis_key: str, output_path: str) -> None:
    if not results:
        return

    font_prop = get_chinese_font_properties()

    # 分组：target_name -> [(x, y)]
    grouped: Dict[str, List[tuple[float, float]]] = defaultdict(list)
    for r in results:
        meta = r.input_metadata
        if x_axis_key not in meta:
            continue
        try:
            x = float(meta[x_axis_key])
        except Exception:
            # 忽略无法转为数值的点
            continue
        y = float(r.run_time_s) if r.run_time_s >= 0 else np.nan
        grouped[r.target_name].append((x, y))

    # 绘图
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    for target_name, pairs in grouped.items():
        pairs.sort(key=lambda t: t[0])
        xs = np.array([p[0] for p in pairs], dtype=float)
        ys = np.array([p[1] for p in pairs], dtype=float)
        ax.plot(xs, ys, marker='o', linestyle='-', label=target_name)

    ax.set_xlabel(x_axis_key, fontweight='bold', fontproperties=font_prop)
    ax.set_ylabel('运行时间 (秒)', fontweight='bold', fontproperties=font_prop)
    ax.set_title('基准测试结果对比', fontweight='bold',
                 fontsize=16, fontproperties=font_prop)
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(prop=font_prop)
    fig.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"\n📈 性能对比图已保存至: {output_path}")


if __name__ == "__main__":  # pragma: no cover
    # 生成一个最小可运行的样例图
    sample_results = [
        BenchmarkResult(target_name="algo_A", input_metadata={
                        "x": 1}, run_time_s=0.0025),
        BenchmarkResult(target_name="algo_A", input_metadata={
                        "x": 2}, run_time_s=0.0030),
        BenchmarkResult(target_name="algo_B", input_metadata={
                        "x": 1}, run_time_s=0.0015),
        BenchmarkResult(target_name="algo_B", input_metadata={
                        "x": 2}, run_time_s=0.0022),
    ]
    output = "benchmark_plot_example.png"
    plot_results(sample_results, x_axis_key="x", output_path=output)
