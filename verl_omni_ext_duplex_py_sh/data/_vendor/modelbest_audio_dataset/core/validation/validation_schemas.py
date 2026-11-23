#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: schemas.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-08-24
创建时间: 00:00:00
描述: 
通用校验的数据模型定义，覆盖输入、上下文、步骤级结果与总体结果。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Literal
from pydantic import BaseModel, Field

from modelbest_audio_dataset.modelbest_sdk_toolkits import IdxTrace


class SStableFileCheckResult(BaseModel):
    """单个 sstable 校验结果。"""
    file_path: str = Field(..., description="sstable 文件绝对路径")
    can_open: bool = Field(..., description="是否可正常打开")
    header_count: int | None = Field(None, description="文件头记录的条数；打开失败时为 None")
    actual_count: int | None = Field(None, description="实际可迭代条数；打开失败时为 None")
    count_mismatch: bool = Field(False, description="实际条数与 header 不一致")
    parse_fail_total: int = Field(0, description="行级解析失败样本总数")
    parse_fail_examples: List[IdxTrace] = Field(
        default_factory=list, description="解析失败样本示例（位置信息）")


class ValidationStatus(str, Enum):
    """
    单列校验的总体状态枚举

    使用英文字符串作为值，便于结果文件的可读性和跨语言兼容性
    按前置条件的优先级排序，越前面的条件越基础
    """
    READY = "ready"                                    # 所有检查通过，数据集可正常使用
    METADATA_NOT_EXIST = "metadata_not_exist"         # 元数据文件不存在
    METADATA_CORRUPT = "metadata_corrupt"             # 元数据文件损坏或内容不符合schema
    FOLDER_NOT_EXIST = "folder_not_exist"             # 分区目录不存在
    EMPTY_FOLDER = "empty_folder"                     # 分区目录为空
    FILE_UNMATCH = "file_unmatch"                     # 文件清单不匹配
    METADATA_UNMATCH_PARTITION = "metadata_unmatch_partition"  # 元数据与分区数据不一致
    SSTABLE_CANNOT_OPEN = "sstable_cannot_open"      # 无法打开sstable文件（最基础的前置条件）
    SSTABLE_COUNT_MISMATCH = "sstable_count_mismatch"  # sstable行数与header不一致（第二层前置条件）
    PARSE_ERROR = "parse_error"                       # 存在无法解析的样本数据（第三层前置条件）
    OTHER_ERROR = "other_error"                       # 其他未分类错误


class CheckStep(str, Enum):
    PARTITION_EXISTENCE = "partition_existence"
    PARTITION_NOT_EMPTY = "partition_not_empty"
    FILE_LIST_MATCH = "file_list_match"
    SSTABLE_OPENABLE = "sstable_openable"
    SSTABLE_COUNT_MATCH = "sstable_count_match"
    METADATA_MATCH = "metadata_match_partition"
    PARSE_SAMPLES = "parse_samples"

    @property
    def failure_status(self) -> "ValidationStatus":
        """此步骤失败时对应的总体状态。"""
        mapping = {
            CheckStep.PARTITION_EXISTENCE: ValidationStatus.FOLDER_NOT_EXIST,
            CheckStep.PARTITION_NOT_EMPTY: ValidationStatus.EMPTY_FOLDER,
            CheckStep.METADATA_MATCH: ValidationStatus.METADATA_UNMATCH_PARTITION,
            CheckStep.FILE_LIST_MATCH: ValidationStatus.FILE_UNMATCH,
            CheckStep.SSTABLE_OPENABLE: ValidationStatus.SSTABLE_CANNOT_OPEN,
            CheckStep.SSTABLE_COUNT_MATCH: ValidationStatus.SSTABLE_COUNT_MISMATCH,
            CheckStep.PARSE_SAMPLES: ValidationStatus.PARSE_ERROR,
        }
        return mapping[self]


class CheckStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class FileConsistencyDetail(BaseModel):
    missing_files: List[str] = Field(
        default_factory=list,
        description="在 metadata.file_name_list 中存在、但分区目录缺失的 sstable 文件名列表",
    )
    extra_files: List[str] = Field(
        default_factory=list,
        description="在分区目录中存在、但 metadata.file_name_list 中未记录的额外 sstable 文件名列表",
    )


class SStableCheckDetail(BaseModel):
    success_count: int = Field(
        default=0,
        description="检查通过（可正常打开且计数一致）的 sstable 文件数量",
    )
    file_cannot_open: List[str] = Field(
        default_factory=list,
        description="无法正常打开的 sstable 文件的路径列表",
    )
    count_mismatch: List[str] = Field(
        default_factory=list,
        description="header 记录数与实际迭代计数不一致的 sstable 文件路径列表",
    )
    parse_fail_total: int = Field(
        default=0,
        description="所有 sstable 中解析失败的样本总数",
    )
    parse_fail_examples: List[IdxTrace] = Field(
        default_factory=list,
        description="解析失败样本的示例位置信息（IdxTrace），用于问题定位（可做截断）",
    )

    def add_result(self, result: SStableFileCheckResult) -> None:
        """将单个sstable文件的校验结果聚合到总体详情中。"""
        if not result.can_open:
            self.file_cannot_open.append(result.file_path)
        elif result.count_mismatch:
            self.count_mismatch.append(result.file_path)
        else:
            self.success_count += 1

        if result.parse_fail_total > 0:
            self.parse_fail_total += result.parse_fail_total
            self.parse_fail_examples.extend(result.parse_fail_examples)


# 说明：全量解析为既定策略，因此移除可选的解析统计模型


class StepResult(BaseModel):
    step: CheckStep = Field(
        ..., description="校验步骤类型（如分区存在性、文件清单一致、sstable 检查、解析等）"
    )
    status: CheckStatus = Field(
        ..., description="当前步骤的校验状态：通过/失败/跳过"
    )
    message: str = Field(
        "",
        description="对本步骤校验结果的简要说明或异常信息摘要",
    )
    file_consistency: Optional[FileConsistencyDetail] = Field(
        default=None,
        description="文件清单一致性检查的明细（缺失与多余文件）",
    )
    sstable_detail: Optional[SStableCheckDetail] = Field(
        default=None,
        description="sstable 可打开与计数一致性检查的明细",
    )
    # 全量解析固定执行，因此不再记录可选的解析统计信息


class ValidationInput(BaseModel):
    version: str = Field(
        "v0.1",
        description="数据版本号（用于结果目录分层，如 v0.1、v0.2）",
    )
    group_name: str = Field(
        ..., description="数据组名称（例如 passage_level）"
    )
    dataset_name: str = Field(
        ..., description="要校验的数据集名称"
    )
    column_name: str = Field(
        ..., description="要校验的静态列名称"
    )
    num_workers: int = Field(
        32, description="并发 worker 数量（用于遍历/解析等并行任务）"
    )
    parse_fail_examples_limit: int = Field(
        20, description="每个 sstable 文件最多记录的解析失败样本示例数量"
    )


class ValidationContext(BaseModel):
    validator_version: str = Field(
        "1.0.0", description="校验器实现版本号（便于兼容性判断）"
    )
    storage_setting_path: Optional[str] = Field(
        default=None,
        description="参与校验的 storage_setting.yaml 的路径",
    )
    started_at: float = Field(
        ..., description="校验开始的时间戳（秒）"
    )
    ended_at: Optional[float] = Field(
        default=None, description="校验结束的时间戳（秒）"
    )
    elapsed_seconds: Optional[float] = Field(
        default=None, description="校验耗时（秒）"
    )


class ValidationResult(BaseModel):
    inp: ValidationInput = Field(
        ..., description="本次校验的输入信息（版本、组、数据集、列、并发配置等）"
    )
    ctx: ValidationContext = Field(
        ..., description="本次校验的上下文环境与运行元信息"
    )
    overall_status: ValidationStatus = Field(
        ..., description="总体校验结果状态（ready/parse_error/…）"
    )
    steps: List[StepResult] = Field(
        default_factory=list,
        description="按步骤记录的校验结果明细列表",
    )
    error: Optional[str] = Field(
        default=None,
        description="未捕获异常或致命错误的消息文本（若有）",
    )
