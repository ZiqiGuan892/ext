#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: report_performance_model.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-08-14
创建时间: 00:00:00
描述: 
    读取 performance_model.json，按照受控变量（sr/channels/duration_s）
    展示各算子不同实现的预测成本对比表，帮助选择更优实现。

使用示例:
    .venv/base/bin/python /Users/sunweiyue/Desktop/lib/modelbest-audio-dataset/modelbest_audio_dataset/utils/audio/internal/benchmark/report_performance_model.py \
        --sr 16000 --channels 1 --durations 1 10 60 | cat

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from modelbest_audio_dataset.utils.audio.internal.benchmark.config_schema import (
    ImplementationPerformance,
    PerformanceModel,
)


@dataclass(frozen=True)
class QueryContext:
    duration_s: float
    sr: int
    channels: int


def _predict_cost(impl: ImplementationPerformance, ctx: QueryContext) -> float | None:
    """使用与运行时一致的最近邻策略进行成本预测。"""
    if not impl.performance_points:
        return None
    best_dist = float("inf")
    best_cost = None
    for pt in impl.performance_points:
        dist = 0.0
        for k, v in {"duration_s": ctx.duration_s, "sr": ctx.sr, "channels": ctx.channels}.items():
            if k in pt.context:
                dist += float(v - float(pt.context[k])) ** 2
        dist **= 0.5
        if dist < best_dist:
            best_dist = dist
            best_cost = float(pt.cost)
    return best_cost


def render_table_for_contexts(model: PerformanceModel, contexts: List[QueryContext]) -> str:
    lines: List[str] = []
    for ctx in contexts:
        lines.append(
            f"\n参数: duration_s={ctx.duration_s}, sr={ctx.sr}, channels={ctx.channels}"
        )
        lines.append("-" * 80)
        for op_name, impl_map in model.operators.items():
            # 收集实现的预测成本
            records: List[Tuple[str, float]] = []
            for impl_name, impl_perf in impl_map.items():
                cost = _predict_cost(impl_perf, ctx)
                if cost is not None:
                    records.append((impl_name, cost))
            if not records:
                continue
            records.sort(key=lambda x: x[1])
            lines.append(f"Operator: {op_name}")
            lines.append("| 实现 | 预测成本(秒/秒音频) |")
            lines.append("| ---- | ----------------- |")
            for impl_name, cost in records:
                lines.append(f"| {impl_name} | {cost:.6e} |")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="性能模型对比报告生成器")
    parser.add_argument(
        "--model",
        type=str,
        default=str(Path(__file__).parent / "performance_model.json"),
        help="performance_model.json 的绝对路径",
    )
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--durations", type=float,
                        nargs="+", default=[1.0, 10.0, 60.0])
    args = parser.parse_args()

    path = Path(args.model)
    if not path.exists():
        raise FileNotFoundError(f"未找到模型文件: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    model = PerformanceModel.model_validate(data)
    contexts = [QueryContext(duration_s=d, sr=args.sr,
                             channels=args.channels) for d in args.durations]
    out = render_table_for_contexts(model, contexts)
    print(out)


if __name__ == "__main__":
    main()
