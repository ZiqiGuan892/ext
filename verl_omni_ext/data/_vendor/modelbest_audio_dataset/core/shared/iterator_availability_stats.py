#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: iterator_availability_stats.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-08-26
创建时间: 00:00:00
描述:
  背景：训练数据的构建依赖各类迭代器（iterator）将“样本行”转换为若干训练单元（TrainUnit）。
  在不同数据质量与规则下，可能存在：某些行无法产出 TrainUnit，或在处理过程中发生异常。

  目标：提供与具体 dataset 解耦的通用统计函数，帮助评估某个“动态列迭代器类”的可用性：
  - 行可用率：至少产生一个 TrainUnit 的行比例；
  - 行错误率：处理发生异常的行比例；
  - 每行 TrainUnit 数量，用于进一步分析分布。

  用法：外部应显式选择具体的迭代器类，并调用 compute_iterator_availability_stats。
  注意：本模块位于 core，不引入任何具体 dataset；若需命令行入口，请在 scripts 层实现并进行静态映射。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Tuple, Type
from pydantic import BaseModel

from modelbest_audio_dataset.core.shared.base_dynamic_column import TBaseDynamicColumnData
from modelbest_audio_dataset.core.shared.base_train_unit_iterator import (
    BaseTrainUnitIteratorFromDynamicColumnData,
    ColumnDataTraceInfo,
    TBaseTrainUnit,
)
from modelbest_audio_dataset.core.shared.mb_dataset_center import MBDatasetCenter
from modelbest_audio_dataset.core.shared.base_dataset_group import BaseMBDatasetGroup
from modelbest_audio_dataset.core.shared.stats_models import (
    PerUnitMark,
    PerSampleAggregate,
)


class PerUnitMark(BaseModel):
    """已迁移至 stats_models.PerUnitMark，保留占位以避免旧引用。"""
    ok: bool


class IteratorAvailabilityStats(BaseModel):
    """跨样本汇总统计。"""
    total_samples: int
    available_rows: int
    error_rows: int

    @property
    def row_availability(self) -> float:
        return 0.0 if self.total_samples == 0 else self.available_rows / self.total_samples

    @property
    def row_error_rate(self) -> float:
        return 0.0 if self.total_samples == 0 else self.error_rows / self.total_samples

    @property
    def unavailable_rows(self) -> int:
        return self.total_samples - self.available_rows


def _per_unit_processor(_: ColumnDataTraceInfo, __: TBaseTrainUnit) -> PerUnitMark:
    """对每个 TrainUnit 进行最简标记。"""
    return PerUnitMark(ok=True)


def _per_sample_aggregator(trace: ColumnDataTraceInfo, unit_marks: List[PerUnitMark]) -> PerSampleAggregate:
    """样本级聚合：统计是否有任意 TrainUnit，并透传样本级错误信息。"""
    has_any = len(unit_marks) > 0
    return PerSampleAggregate(
        sample_idx=trace.sample_idx,
        num_units=len(unit_marks),
        has_any_unit=has_any,
        error_msg=trace.error_msg,
    )


def compute_iterator_availability_stats(
    iterator_cls: Type[
        BaseTrainUnitIteratorFromDynamicColumnData[TBaseDynamicColumnData, TBaseTrainUnit]
    ],
    *,
    dataset_group: str,
    dataset_name: str,
    num_samples: int,
    num_workers: int = 32,
) -> Tuple[IteratorAvailabilityStats, List[PerSampleAggregate]]:
    """
    使用给定迭代器类随机抽样若干行，统计：
    - 行可用率：单行中只要有任意数量 TrainUnit 返回即为可用；
    - 行错误率：单行在处理过程中发生异常的比例；
    - 同时返回每行的 num TrainUnit 数量，便于外部分析分布。
    """

    # 直接复用迭代器提供的随机抽样接口，给出最简处理与聚合函数。
    per_sample_results: List[PerSampleAggregate] = iterator_cls.pick_random_samples_with_custom_process_func_from_iterator(
        dataset_group=dataset_group,
        dataset_name=dataset_name,
        num_samples=num_samples,
        per_unit_processor=_per_unit_processor,
        per_sample_aggregator=_per_sample_aggregator,
        num_workers=num_workers,
    )

    total = len(per_sample_results)
    available = sum(1 for r in per_sample_results if r.has_any_unit)
    errors = sum(1 for r in per_sample_results if r.error_msg is not None)

    summary = IteratorAvailabilityStats(
        total_samples=total,
        available_rows=available,
        error_rows=errors,
    )

    return summary, per_sample_results


def _cli() -> None:
    """
    命令行入口（核心层）：通过 dataset_group + iterator_name 解析到迭代器类，无需导入具体 dataset。

    示例：
    .venv/base/bin/python -m modelbest_audio_dataset.core.shared.iterator_availability_stats \
      --dataset-group <DATASET_GROUP> \
      --iterator-name <ITERATOR_NAME> \
      --dataset-name <DATASET_NAME> \
      --num-samples <NUM_SAMPLES> \
      --num-workers <NUM_WORKERS> \
      [--print-per-sample]
    """

    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="iterator_availability_stats",
        description="抽样统计迭代器可用性（按 dataset_group + iterator_name 解析迭代器类）",
    )
    parser.add_argument("--dataset-group", required=True,
                        help="数据集分组名（MBDatasetCenter 中已注册）")
    parser.add_argument("--iterator-name", required=True,
                        help="动态迭代器的 iterator_name() 名称")
    parser.add_argument("--dataset-name", required=True, help="数据集具体名称")
    parser.add_argument("--num-samples", type=int,
                        required=True, help="随机抽样的样本数量")
    parser.add_argument("--num-workers", type=int,
                        default=32, help="并行 worker 数量")
    parser.add_argument("--print-per-sample",
                        action="store_true", help="是否打印逐样本聚合结果")

    args = parser.parse_args()

    # 通过中心获取组，再通过组的注册表按名称取动态迭代器类
    group: BaseMBDatasetGroup = MBDatasetCenter.get_dataset_group(
        args.dataset_group)
    iterator_cls = group.get_dynamic_iterator(args.iterator_name)

    summary, per_samples = compute_iterator_availability_stats(
        iterator_cls,
        dataset_group=args.dataset_group,
        dataset_name=args.dataset_name,
        num_samples=args.num_samples,
        num_workers=args.num_workers,
    )

    print(summary.model_dump_json(indent=2))

    if args.print_per_sample:
        for r in per_samples:
            print(json.dumps(r.model_dump(), ensure_ascii=False))


if __name__ == "__main__":
    _cli()
