#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: steps.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-09-01
创建时间: 00:00:00
描述: 
校验步骤抽象与具体实现。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

from typing import List, Protocol
from abc import ABC, abstractmethod

from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn
from modelbest_audio_dataset.core.validation.validation_schemas import (
    CheckStatus,
    CheckStep,
    FileConsistencyDetail,
    SStableCheckDetail,
    StepResult,
)
from modelbest_audio_dataset.core.validation.sstable_parallel import SStableParallelValidator


class ValidationStep(Protocol):
    """抽象的校验步骤协议。"""

    def execute(self) -> List[StepResult]:
        ...


class BaseValidationStep(ABC):
    """
    抽象校验步骤基类：
    - 统一持有 `column` 与 `step_enum`
    - 统一封装 execute 的异常保护，子类只需实现 `_check`
    """

    def __init__(self, column: BaseStaticColumn, step_enum: CheckStep) -> None:
        self._column = column
        self._step_enum = step_enum

    @abstractmethod
    def _check(self) -> StepResult:
        """子类实现具体检查逻辑，返回单个步骤结果。"""
        # 按约定此处永不触达
        raise RuntimeError("_check() not implemented")  # pragma: no cover

    def execute(self) -> List[StepResult]:
        try:
            return [self._check()]
        except Exception as e:  # pragma: no cover - 保护性分支
            return [
                StepResult(
                    step=self._step_enum,
                    status=CheckStatus.FAILED,
                    message=f"exception: {e}",
                )
            ]


class PartitionExistenceStep(BaseValidationStep):
    """分区存在性检查。"""

    def __init__(self, column: BaseStaticColumn) -> None:
        super().__init__(column, CheckStep.PARTITION_EXISTENCE)

    def _check(self) -> StepResult:
        exists = self._column.is_partition_exist()
        status = CheckStatus.PASSED if exists else CheckStatus.FAILED
        return StepResult(
            step=self._step_enum,
            status=status,
            message="partition existence checked",
        )


class PartitionNotEmptyStep(BaseValidationStep):
    """分区非空检查。"""

    def __init__(self, column: BaseStaticColumn) -> None:
        super().__init__(column, CheckStep.PARTITION_NOT_EMPTY)

    def _check(self) -> StepResult:
        is_empty = self._column.is_partition_empty()
        status = CheckStatus.PASSED if not is_empty else CheckStatus.FAILED
        return StepResult(
            step=self._step_enum,
            status=status,
            message="partition non-empty checked",
        )


class MetadataMatchStep(BaseValidationStep):
    """元数据与分区广播一致性检查。"""

    def __init__(self, column: BaseStaticColumn) -> None:
        super().__init__(column, CheckStep.METADATA_MATCH)

    def _check(self) -> StepResult:
        meta_from_column = self._column.metadata
        meta_from_partition = self._column.metadata_from_partition
        is_meta_match = meta_from_column.cross_column_equal(
            meta_from_partition)
        status = CheckStatus.PASSED if is_meta_match else CheckStatus.FAILED
        return StepResult(
            step=self._step_enum,
            status=status,
            message=(
                "metadata equals partition broadcast"
                if is_meta_match
                else "metadata mismatch with partition"
            ),
        )


class FileListMatchStep(BaseValidationStep):
    """文件清单一致性检查。"""

    def __init__(self, column: BaseStaticColumn) -> None:
        super().__init__(column, CheckStep.FILE_LIST_MATCH)

    def _check(self) -> StepResult:
        ls_files = set(self._column.ls())
        meta_files = set(self._column.metadata.file_name_list)
        missing = sorted(list(meta_files - ls_files))
        extra = sorted(list(ls_files - meta_files))
        is_consistent = not missing and not extra
        status = CheckStatus.PASSED if is_consistent else CheckStatus.FAILED
        return StepResult(
            step=self._step_enum,
            status=status,
            message=(
                "file list matches metadata" if is_consistent else "file list mismatch"
            ),
            file_consistency=FileConsistencyDetail(
                missing_files=missing, extra_files=extra
            ),
        )


class SStableChecksStep:
    """sstable 粒度检查：可打开性、计数一致、行级解析。"""

    def __init__(
        self, *, column: BaseStaticColumn, num_workers: int, parse_fail_examples_limit: int
    ) -> None:
        self._column = column
        self._num_workers = num_workers
        self._parse_fail_examples_limit = parse_fail_examples_limit

    def execute(self) -> List[StepResult]:
        sstable_detail: SStableCheckDetail = SStableParallelValidator.run(
            column=self._column,
            num_workers=self._num_workers,
            parse_fail_examples_limit=self._parse_fail_examples_limit,
        )

        steps: List[StepResult] = []
        # 1. 可打开性
        steps.append(
            StepResult(
                step=CheckStep.SSTABLE_OPENABLE,
                status=CheckStatus.PASSED
                if not sstable_detail.file_cannot_open
                else CheckStatus.FAILED,
                message=(
                    "all sstables are openable"
                    if not sstable_detail.file_cannot_open
                    else f"cannot open: {len(sstable_detail.file_cannot_open)} files"
                ),
                sstable_detail=sstable_detail,
            )
        )
        # 2. 计数一致性
        steps.append(
            StepResult(
                step=CheckStep.SSTABLE_COUNT_MATCH,
                status=CheckStatus.PASSED
                if not sstable_detail.count_mismatch
                else CheckStatus.FAILED,
                message=(
                    "all sstable counts match headers"
                    if not sstable_detail.count_mismatch
                    else f"count mismatch: {len(sstable_detail.count_mismatch)} files"
                ),
                sstable_detail=sstable_detail,
            )
        )
        # 3. 行级解析
        steps.append(
            StepResult(
                step=CheckStep.PARSE_SAMPLES,
                status=CheckStatus.PASSED
                if sstable_detail.parse_fail_total == 0
                else CheckStatus.FAILED,
                message=(
                    "parse mode: per-file; all passed"
                    if sstable_detail.parse_fail_total == 0
                    else f"parse failed samples: {sstable_detail.parse_fail_total}"
                ),
                sstable_detail=sstable_detail,
            )
        )
        return steps
