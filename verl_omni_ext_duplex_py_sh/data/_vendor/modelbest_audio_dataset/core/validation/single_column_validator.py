#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: single_column_validator.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-08-24
创建时间: 00:00:00
描述:
通用的“原子校验”工具，针对 单个静态列 × 单个数据集，执行与业务无关的全量一致性与可解析性检查，并落盘强类型结果。

一、校验对象
- 版本号 version（如 v0.1）
- 数据组 group（如 passage_level）
- 数据集 dataset_name
- 静态列 column_name

二、校验内容（全部为全量检查）
1) Partition 基础检查
   - 目录存在性：partition 目录是否存在
   - 目录非空：partition 目录是否包含至少一个 sstable 文件

2) 元数据一致性（metadata vs partition）
   - 调用 Group.validate(...) 比对 metadata 与实际 partition 的广播信息（文件名列表、每文件行数、总行数）
   - 不一致时记为 METADATA_UNMATCH_PARTITION；metadata 缺失记为 METADATA_NOT_EXIST

3) 全量解析可行性
   - 以 parse_all 的策略对全部样本进行反序列化，保证列数据按 schema 可还原
   - 任一样本解析失败，记为 PARSE_ERROR

4) 文件清单一致性（File list match）
   - 比较 ls(partition) 与 metadata.file_name_list 的集合是否完全一致
   - 记录 missing_files（元数据有但目录缺失）与 extra_files（目录存在但元数据未记录）

5) sstable 基础可用性与计数一致性
   - 可打开性：逐个 sstable 尝试以 MbTable 打开，无法打开者记录到 file_cannot_open
   - 计数一致性：逐个 sstable 比较 header 记录数与实际迭代条数，不一致者记录到 count_mismatch

三、结果产物
- 路径：<validation_base_dir>/<version>/<group>/<column>/<dataset>/validation_result.json
- 结构：ValidationResult（含输入 ValidationInput、上下文 ValidationContext、总体状态 overall_status、步骤级 StepResult 列表）

四、运行模式（跳过策略）
- --mode force：无条件重验
- --mode absent：仅当结果不存在时才执行（存在则跳过）
- --mode failed_or_absent（默认）：当结果不存在或非 READY 时才执行（READY 跳过）

五、控制台输出与退出码
- 打印分步骤摘要（包含数量统计与失败明细计数）
- 退出码：READY → 0，其他（含任意失败）→ 1

六、CLI 用法示例
- .venv/base/bin/python modelbest_audio_dataset/core/validation/single_column_validator.py \
    --version v0.1 \
    --group passage_level \
    --dataset-name <DATASET_NAME> \
    --column-name <COLUMN_NAME> \
    --storage-setting modelbest_audio_dataset/datasets/passage_level/configs/thunlp.passage_level.storage_setting.all.yaml \
    --validation-base-dir /user/sunweiyue/dataset/modelbest_audio_dataset_storage/.Validation \
    --num-workers 64 \
    --mode failed_or_absent

七、说明
- 本工具仅进行与存储与解析相关的通用校验，不涉及任何下游业务逻辑（如打分、过滤策略等）。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

import os
import sys
import time
import json
import argparse
from typing import Optional
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict, ValidationError
import logging

from modelbest_audio_dataset.core.shared import MBDatasetCenter
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn
from modelbest_audio_dataset.core.validation.validation_schemas import (
    CheckStatus,
    CheckStep,
    FileConsistencyDetail,
    StepResult,
    ValidationContext,
    ValidationInput,
    ValidationResult,
    ValidationStatus,
)
from modelbest_audio_dataset.core.validation.result_manager import ResultManager
from modelbest_audio_dataset.core.validation.pipeline import (
    PipelineStep,
    ValidationPipeline,
)
from modelbest_audio_dataset.core.validation.steps import (
    SStableChecksStep,
)
from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    MbTablePartitionBroadcastData,
)


class PreValidationReport(BaseModel):
    """
    轻量级前置校验报告。

    - 不读取全量数据，仅校验物理目录与metadata之间的基本一致性。
    - 不抛异常，所有问题以结构化字段记录，供上层转换为校验步骤结果。
    """

    partition_exist: bool = Field(False, description="partition 目录是否存在")
    partition_empty: bool | None = Field(
        None, description="partition 是否为空；仅当 partition_exist=True 时有效")
    metadata_exist: bool = Field(False, description="metadata.json 是否存在")
    metadata_corrupt: bool = Field(
        False, description="metadata.json 是否损坏或不可解析")
    metadata_match_partition: bool | None = Field(
        None, description="metadata 与 partition 广播信息是否一致；当 metadata 可用时计算")
    missing_files: list[str] = Field(
        default_factory=list, description="metadata 有但目录缺失的文件名")
    extra_files: list[str] = Field(
        default_factory=list, description="目录存在但 metadata 未记录的文件名")
    message: str = Field("", description="可选的说明或错误摘要")


def pre_validate_column(column_class: type[BaseStaticColumn], dataset_name: str) -> PreValidationReport:
    """在不构建列实例的情况下，对指定列×数据集进行轻量级前置校验。"""
    report = PreValidationReport()

    # 定位 partition 路径
    partition_path = column_class._dataset_name_to_partition_path.get(
        dataset_name)  # type: ignore[attr-defined]
    if partition_path is None:
        report.partition_exist = False
        report.message = (
            f"未在列 `{column_class.column_name()}` 的 column_dirs 中找到数据集 `{dataset_name}` 的 partition 路径"
        )
        return report

    report.partition_exist = os.path.exists(partition_path)
    if not report.partition_exist:
        report.message = f"partition 路径不存在: {partition_path}"
        return report

    # 目录是否为空
    try:
        report.partition_empty = (len(os.listdir(partition_path)) == 0)
    except Exception as e:  # pragma: no cover - 防御性分支
        report.partition_empty = None
        report.message = f"列举目录失败: {type(e).__name__}: {e}"

    # metadata 路径与存在性
    try:
        metadata_path = column_class.metadata_path(dataset_name)
    except Exception as e:  # pragma: no cover - 防御性分支
        report.metadata_exist = False
        report.metadata_corrupt = True
        report.message = f"metadata_path 获取失败: {type(e).__name__}: {e}"
        return report

    report.metadata_exist = os.path.exists(metadata_path)
    if not report.metadata_exist:
        # 缺少 metadata 时，后续比对不可进行
        return report

    # 读取 metadata 与 partition 广播信息并比对
    try:
        meta_from_column = MbTablePartitionBroadcastData.load(metadata_path)
    except Exception:
        report.metadata_corrupt = True
        return report

    try:
        meta_from_partition = MbTablePartitionBroadcastData.from_partition_path(
            partition_path
        )
    except Exception as e:  # pragma: no cover - 防御性分支
        report.message = f"读取 partition 广播信息失败: {type(e).__name__}: {e}"
        return report

    # 元数据与广播一致性
    try:
        report.metadata_match_partition = meta_from_column.cross_column_equal(
            meta_from_partition
        )
    except Exception as e:  # pragma: no cover - 防御性分支
        report.metadata_match_partition = False
        report.message = f"元数据比对失败: {type(e).__name__}: {e}"

    # 文件清单一致性
    try:
        ls_files = set(os.listdir(partition_path))
        meta_files = set(meta_from_column.file_name_list)
        report.missing_files = sorted(list(meta_files - ls_files))
        report.extra_files = sorted(list(ls_files - meta_files))
    except Exception as e:  # pragma: no cover - 防御性分支
        report.message = f"文件清单比对失败: {type(e).__name__}: {e}"

    return report


# 配置日志
logger = logging.getLogger(__name__)


class RunMode(str, Enum):
    FORCE = "force"
    ABSENT = "absent"
    FAILED_OR_ABSENT = "failed_or_absent"


class SingleColumnValidatorArgs(BaseModel):
    """打包的单列校验器入参。"""
    model_config = ConfigDict(populate_by_name=True)
    validation_input: ValidationInput = Field(
        ..., description="校验对象（版本/组/数据集/列/并发配置）", alias="inp")
    storage_setting_path: str | None = Field(
        default=None, description="storage_setting.yaml 文件路径")
    validation_base_dir: str = Field(
        default=".Validation", description="校验结果根目录")
    mode: RunMode = Field(
        default=RunMode.FAILED_OR_ABSENT, description="运行模式：force/absent/failed_or_absent")
    # 校验脚本为全量审计，不需要 validation_mode 的附加逻辑


# 移除字符串导入机制，改为直接传递类对象


class SingleColumnValidator:
    """执行单个静态列全量校验的核心逻辑封装。"""

    def __init__(self, args: SingleColumnValidatorArgs):
        self.args = args
        self.inp = args.validation_input
        self.steps: list[StepResult] = []
        self.overall_status = ValidationStatus.OTHER_ERROR
        self.error_msg: Optional[str] = None
        self.column_instance: Optional[BaseStaticColumn] = None
        self.result_manager = ResultManager(
            validation_base_dir=self.args.validation_base_dir
        )

        self.ctx = ValidationContext(
            started_at=time.time(),
            storage_setting_path=self.args.storage_setting_path,
        )
        self.save_path = self.result_manager.get_result_path(self.inp)

    def run(self) -> ValidationResult:
        """执行校验全流程。"""
        existing = self.result_manager.load_existing(self.save_path)
        if self.result_manager.should_skip(existing, mode=self.args.mode.value):
            print(
                f"SKIPPED({self.args.mode}): Validation result for {self.inp.group_name}/{self.inp.column_name}/{self.inp.dataset_name}.")
            return existing  # type: ignore[return-value]

        try:
            # 1. 初始化，处理特定致命错误
            # 1. 前置校验（不构建实例）
            self._run_pre_validation()
            if any(s.status == CheckStatus.FAILED and s.step in {
                CheckStep.PARTITION_EXISTENCE,
                CheckStep.PARTITION_NOT_EMPTY,
                CheckStep.METADATA_MATCH,
                CheckStep.FILE_LIST_MATCH,
            } for s in self.steps):
                # 基础前置失败，直接终止
                self._determine_overall_status()
                return self._finalize_and_save_result()

            # 2. 构建列实例（此时应当可以成功）
            self._initialize_column_after_precheck()

            # 2. 执行校验流水线
            self._run_validation_pipeline()

            # 3. 根据步骤结果决定最终状态
            self._determine_overall_status()

        except Exception as e:
            # 捕获流水线或其他地方的任何意外异常
            logger.error(
                f"Unexpected error during validation of {self.inp.dataset_name}: {type(e).__name__}: {e}", exc_info=True)
            self.error_msg = f"{type(e).__name__}: {e}"
            self.overall_status = ValidationStatus.OTHER_ERROR

        return self._finalize_and_save_result()

    def _run_validation_pipeline(self) -> None:
        """
        定义并执行校验步骤流水线。
        对于标记为 fatal 的步骤，一旦失败，将中断后续所有检查。
        """
        assert self.column_instance is not None
        steps = [
            PipelineStep(
                SStableChecksStep(
                    column=self.column_instance,
                    num_workers=self.inp.num_workers,
                    parse_fail_examples_limit=self.inp.parse_fail_examples_limit,
                ),
                False,
            ),
        ]
        pipeline = ValidationPipeline(steps)
        self.steps.extend(pipeline.run())

    def _run_pre_validation(self) -> None:
        """运行轻量级前置校验：不构建实例。"""
        group = MBDatasetCenter.get_dataset_group(self.inp.group_name)
        col_cls = group.get_static_column(self.inp.column_name)

        if self.args.storage_setting_path is not None:
            MBDatasetCenter.load_storage_setting(
                self.args.storage_setting_path)

        report = pre_validate_column(col_cls, self.inp.dataset_name)

        # 映射为步骤结果
        # 1) 分区存在性
        self.steps.append(
            StepResult(
                step=CheckStep.PARTITION_EXISTENCE,
                status=CheckStatus.PASSED if report.partition_exist else CheckStatus.FAILED,
                message="partition existence checked" if report.partition_exist else (
                    report.message or "partition not exist"),
            )
        )

        # 2) 分区非空
        if report.partition_exist:
            if report.partition_empty is None:
                self.steps.append(
                    StepResult(
                        step=CheckStep.PARTITION_NOT_EMPTY,
                        status=CheckStatus.FAILED,
                        message=report.message or "failed to list partition directory",
                    )
                )
            else:
                self.steps.append(
                    StepResult(
                        step=CheckStep.PARTITION_NOT_EMPTY,
                        status=CheckStatus.PASSED if not report.partition_empty else CheckStatus.FAILED,
                        message="partition non-empty checked",
                    )
                )
        else:
            self.steps.append(
                StepResult(
                    step=CheckStep.PARTITION_NOT_EMPTY,
                    status=CheckStatus.FAILED,
                    message="partition not exist",
                )
            )

        # 3) 元数据匹配
        if not report.metadata_exist:
            self.steps.append(
                StepResult(
                    step=CheckStep.METADATA_MATCH,
                    status=CheckStatus.FAILED,
                    message="metadata not exist",
                )
            )
        elif report.metadata_corrupt:
            self.steps.append(
                StepResult(
                    step=CheckStep.METADATA_MATCH,
                    status=CheckStatus.FAILED,
                    message="metadata corrupt",
                )
            )
        else:
            is_match = bool(report.metadata_match_partition)
            self.steps.append(
                StepResult(
                    step=CheckStep.METADATA_MATCH,
                    status=CheckStatus.PASSED if is_match else CheckStatus.FAILED,
                    message=(
                        "metadata equals partition broadcast" if is_match else "metadata mismatch with partition"
                    ),
                )
            )

        # 4) 文件清单一致性
        if not report.metadata_exist:
            self.steps.append(
                StepResult(
                    step=CheckStep.FILE_LIST_MATCH,
                    status=CheckStatus.SKIPPED,
                    message="skipped: metadata not exist",
                )
            )
        elif report.metadata_corrupt:
            self.steps.append(
                StepResult(
                    step=CheckStep.FILE_LIST_MATCH,
                    status=CheckStatus.SKIPPED,
                    message="skipped: metadata corrupt",
                )
            )
        else:
            is_consistent = (len(report.missing_files) ==
                             0 and len(report.extra_files) == 0)
            self.steps.append(
                StepResult(
                    step=CheckStep.FILE_LIST_MATCH,
                    status=CheckStatus.PASSED if is_consistent else CheckStatus.FAILED,
                    message=(
                        "file list matches metadata" if is_consistent else "file list mismatch"),
                    file_consistency=FileConsistencyDetail(
                        missing_files=report.missing_files,
                        extra_files=report.extra_files,
                    ),
                )
            )

    def _initialize_column_after_precheck(self) -> None:
        """前置校验通过后，安全地构建列实例。"""
        group = MBDatasetCenter.get_dataset_group(self.inp.group_name)
        col_cls = group.get_static_column(self.inp.column_name)
        self.column_instance = col_cls.from_registered(self.inp.dataset_name)
        logger.info(
            f"Successfully initialized column instance for {self.inp.dataset_name}")

    # 具体检查已迁移至 steps 模块

    def _determine_overall_status(self) -> None:
        """根据所有步骤的结果计算最终的总体状态。"""
        failed_steps = {
            s.step for s in self.steps if s.status == CheckStatus.FAILED}
        if not failed_steps:
            logger.info(
                f"All validation steps passed for {self.inp.dataset_name}")
            self.overall_status = ValidationStatus.READY
            return

        logger.warning(
            f"Validation failed for {self.inp.dataset_name}. Failed steps: {failed_steps}")

        # 失败优先级顺序（从最基础到更高层）
        priority_order: list[CheckStep] = [
            CheckStep.PARTITION_EXISTENCE,
            CheckStep.PARTITION_NOT_EMPTY,
            CheckStep.METADATA_MATCH,
            CheckStep.FILE_LIST_MATCH,
            CheckStep.SSTABLE_OPENABLE,
            CheckStep.SSTABLE_COUNT_MATCH,
            CheckStep.PARSE_SAMPLES,
        ]

        # 查找第一个匹配的失败步骤并映射到总体状态
        for step_to_check in priority_order:
            if step_to_check in failed_steps:
                self.overall_status = step_to_check.failure_status
                return

        # 如果循环结束都没有找到匹配项（不太可能发生，但作为保障）
        self.overall_status = ValidationStatus.OTHER_ERROR

    def _finalize_and_save_result(self) -> ValidationResult:
        """在校验结束时，构造、保存并返回最终结果。"""
        self.ctx.ended_at = time.time()
        if self.ctx.started_at:
            self.ctx.elapsed_seconds = self.ctx.ended_at - self.ctx.started_at
        result = ValidationResult(
            inp=self.inp, ctx=self.ctx, overall_status=self.overall_status, steps=self.steps, error=self.error_msg
        )
        self.result_manager.save(path=self.save_path, result=result)
        return result


def run_single_column_validation(*, args: SingleColumnValidatorArgs) -> ValidationResult:
    """
    执行一次“原子校验”（单个静态列 × 单个数据集）。

    Args:
        args (SingleColumnValidatorArgs): 包含所有参数的 Pydantic 模型。

    Returns:
        ValidationResult: 本次校验的结果（若跳过，则返回已有的结果）。
    """
    validator = SingleColumnValidator(args)
    return validator.run()


def print_summary(res: ValidationResult) -> None:
    """将 ValidationResult 以人类可读的格式打印到控制台。"""
    took = f"{res.ctx.elapsed_seconds:.2f}s" if res.ctx.elapsed_seconds is not None else "?s"
    print(f"[{res.overall_status.name}] {res.inp.group_name}/{res.inp.column_name}/{res.inp.dataset_name} (took={took})")

    for step in res.steps:
        print(f"  - {step.step.value:<25}: {step.status.value.upper()}", end="")
        if step.message:
            print(f" | {step.message}")
        else:
            print()

        if step.file_consistency and (step.file_consistency.missing_files or step.file_consistency.extra_files):
            print(
                f"    - Missing files: {len(step.file_consistency.missing_files)}")
            print(
                f"    - Extra files:   {len(step.file_consistency.extra_files)}")
        if step.sstable_detail and (step.sstable_detail.file_cannot_open or step.sstable_detail.count_mismatch or step.sstable_detail.parse_fail_total):
            print(
                f"    - Cannot open:   {len(step.sstable_detail.file_cannot_open)}")
            print(
                f"    - Count mismatch: {len(step.sstable_detail.count_mismatch)}")
            print(
                f"    - Parse failed samples: {step.sstable_detail.parse_fail_total}")

    if res.error:
        print(f"  FATAL ERROR: {res.error}")


def main():
    """CLI 入口函数。"""
    parser = argparse.ArgumentParser(
        description="Validator for a single static column of a dataset.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--version", default="v0.1",
                        help="Data version, used in the output path. (default: v0.1)")
    parser.add_argument("--group", required=True,
                        help="Dataset group name (e.g., passage_level).")
    parser.add_argument("--dataset-name", required=True,
                        help="Name of the dataset to validate.")
    parser.add_argument("--column-name", required=True,
                        help="Name of the static column to validate.")
    parser.add_argument("--storage-setting", dest="storage_setting_path",
                        required=True, help="Path to the storage_setting.yaml file.")
    parser.add_argument("--validation-base-dir", default=".Validation",
                        help="Root directory for storing all validation results. (default: .Validation)")
    parser.add_argument("--num-workers", type=int, default=32,
                        help="Number of worker processes for parallel tasks. (default: 32)")
    parser.add_argument("--parse-fail-examples-limit", type=int, default=20,
                        help="Max number of parse fail examples to record per sstable. (default: 20)")

    parser.add_argument("--mode", choices=[m.value for m in RunMode], default=RunMode.FAILED_OR_ABSENT.value,
                        help="Run mode: force | absent | failed_or_absent (default: failed_or_absent)")

    args = parser.parse_args()

    # 执行校验
    args_model = SingleColumnValidatorArgs(
        validation_input=ValidationInput(
            version=args.version,
            group_name=args.group,
            dataset_name=args.dataset_name,
            column_name=args.column_name,
            num_workers=args.num_workers,
            parse_fail_examples_limit=args.parse_fail_examples_limit,
        ),
        storage_setting_path=args.storage_setting_path,
        validation_base_dir=args.validation_base_dir,
        mode=RunMode(args.mode),
    )

    result = run_single_column_validation(args=args_model)

    # 打印结果并设置退出码
    print_summary(result)
    sys.exit(0 if result.overall_status == ValidationStatus.READY else 1)


if __name__ == "__main__":
    main()
