#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: validate_datasets.py
描述: 通用数据集校验脚本，支持两种模式：
    1. 全量模式: 只传 storage_yaml，校验所有静态列的所有数据集
    2. 指定模式: 传 storage_yaml + dataset_yaml，只校验 dataset_yaml 中指定的数据集

缓存机制说明:
    - 主列元数据: <metadata_dir>/<dataset_name>/metadata.json
      从 derived_from_column(主列) 的 Partition 生成，作为跨列行对齐的基准
    - SDK 缓存: .sdk_metadata_cache/<partition_path>/metadata.json
      从主列元数据复制，用于 dataloader 快速构建
    
    validation_mode=True 时会：
        1. 删除 SDK 缓存
        2. 从 Partition 实际读取 metadata
        3. 比较「主列元数据」vs「实际 Partition」
        4. 不一致则报错

校验流程（全量模式）:
    阶段 1: metadata 来源校验（关键！）
        - 校验 metadata.json 是否与 derived_from_column 的实际 partition 一致
        - 防止 metadata.json 被错误地从其他列生成（或被覆盖）
        - 错误类型: METADATA_SOURCE_MISMATCH
    
    阶段 2: 静态列校验
        - 校验各静态列的数据集是否与 metadata.json 一致
        - 错误类型: PRIMARY_METADATA_OUTDATED, COLUMN_ROW_MISMATCH 等

错误类型:
    - PRIMARY_METADATA_OUTDATED: 主列元数据与实际Partition不一致
    - METADATA_SOURCE_MISMATCH: metadata.json与derived_from_column的实际Partition不一致
      （关键错误：表示 metadata.json 可能从错误的列生成或被覆盖）
    - COLUMN_ROW_MISMATCH: 该列行数与主列元数据不匹配
    - DATASET_NOT_FOUND: 数据集不存在
    - PARTITION_EMPTY: Partition文件夹为空或无有效sstable文件
    - INVALID_SSTABLE: 存在非sstable格式的文件（目录中放错文件了）
    - METADATA_CACHE_MISSING: SDK缓存metadata.json不存在或路径错误
    - UNKNOWN: 未知错误

使用方式:
    # 全量模式：校验 storage 中所有静态列的所有数据集
    cd /user/sunweiyue/lib/modelbest-audio-dataset
    PYTHONPATH=. .venv/base/bin/python -m modelbest_audio_dataset.core.dataloader.validate_datasets \
        --storage_yaml path/to/storage.yaml \
        --output_csv path/to/output.csv \
        --num_workers 8

    # 指定模式：只校验 dataset_yaml 中指定的数据集
    PYTHONPATH=. .venv/base/bin/python -m modelbest_audio_dataset.core.dataloader.validate_datasets \
        --storage_yaml path/to/storage.yaml \
        --dataset_yaml path/to/dataset.yaml \
        --output_csv path/to/output.csv \
        --num_workers 8
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
from enum import Enum
from typing import Set, Tuple, Type, List, Dict, Optional
from dataclasses import dataclass
import pandas as pd
import tqdm

from modelbest_audio_dataset.core.shared import MBDatasetCenter
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn
from modelbest_audio_dataset.core.shared.metadata import PathMetadataColumn
from modelbest_audio_dataset.core.dataloader.dataset_info_yaml import DatasetInfoYaml
from modelbest_audio_dataset.modelbest_sdk_toolkits import MbTablePartitionBroadcastData
from modelbest_sdk.file_format.mbtable import MbTable


class ErrorType(Enum):
    """错误类型枚举"""
    PASSED = ("PASSED", "校验通过", "")
    PRIMARY_METADATA_OUTDATED = (
        "PRIMARY_METADATA_OUTDATED",
        "主列元数据与实际Partition不一致",
        "重新运行 update_metadata(forced=True)"
    )
    METADATA_SOURCE_MISMATCH = (
        "METADATA_SOURCE_MISMATCH",
        "metadata.json与derived_from_column的实际Partition不一致",
        "从derived_from_column重新生成metadata: 1)删除错误的metadata.json 2)运行update_metadata(forced=True)"
    )
    COLUMN_ROW_MISMATCH = (
        "COLUMN_ROW_MISMATCH",
        "该列行数与主列元数据不匹配",
        "检查该列生产流程,确保与主列一致"
    )
    DATASET_NOT_FOUND = (
        "DATASET_NOT_FOUND",
        "数据集不存在",
        "检查storage yaml配置"
    )
    PARTITION_EMPTY = (
        "PARTITION_EMPTY",
        "Partition文件夹为空或无有效sstable文件",
        "检查数据传输是否完成"
    )
    INVALID_SSTABLE = (
        "INVALID_SSTABLE",
        "存在非sstable格式的文件",
        "检查目录中是否有非sstable文件混入"
    )
    METADATA_CACHE_MISSING = (
        "METADATA_CACHE_MISSING",
        "SDK缓存metadata.json不存在或路径错误",
        "检查partition路径配置是否正确"
    )
    UNKNOWN = (
        "UNKNOWN",
        "未知错误",
        "查看详细错误信息"
    )

    def __init__(self, code: str, desc: str, action: str):
        self.code = code
        self.desc = desc
        self.action = action


def classify_error(error_message: str) -> ErrorType:
    """根据错误信息分类错误类型"""
    msg_lower = error_message.lower()
    
    if "metadata_source_mismatch" in msg_lower or "derived_from_column" in msg_lower:
        return ErrorType.METADATA_SOURCE_MISMATCH
    elif "metadata mismatch" in msg_lower or "metadata不一致" in msg_lower:
        return ErrorType.PRIMARY_METADATA_OUTDATED
    elif "cross_column" in msg_lower or "行数" in msg_lower or "row" in msg_lower:
        return ErrorType.COLUMN_ROW_MISMATCH
    elif "不存在于列" in error_message or "not in" in msg_lower:
        # 数据集名在该列中不存在
        return ErrorType.DATASET_NOT_FOUND
    elif "__len__" in error_message and "should return >= 0" in error_message:
        # C 库读取 sstable 失败，返回负数
        return ErrorType.INVALID_SSTABLE
    elif "非sstable格式" in error_message or "无效文件" in error_message:
        # 诊断发现非 sstable 文件
        return ErrorType.INVALID_SSTABLE
    elif "assertionerror" in msg_lower or "len(self.file_name_list) > 0" in msg_lower:
        # 目录为空或无有效文件
        return ErrorType.PARTITION_EMPTY
    elif "no such file or directory" in msg_lower or "目录不存在" in error_message:
        # 文件或目录不存在
        return ErrorType.METADATA_CACHE_MISSING
    elif "目录为空" in error_message or "无有效sstable文件" in error_message:
        # 诊断发现目录为空或无有效文件
        return ErrorType.PARTITION_EMPTY
    elif "为空" in msg_lower or "empty" in msg_lower:
        return ErrorType.PARTITION_EMPTY
    else:
        return ErrorType.UNKNOWN


# SDK 中的 valid_file_name 正则（排除 .json / .success / metadata 等）
VALID_SSTABLE_PATTERN = re.compile(r'^(?!.*\.(json|success)$)(?!metadata$).*$')


def _diagnose_partition_folder(partition_path: str) -> str:
    """
    诊断 partition 文件夹问题
    
    当 MbTablePartition 初始化失败时，详细检查文件夹内容：
    1. 目录是否存在
    2. 目录是否为空
    3. 是否有有效的 sstable 文件
    4. 逐个检查每个文件是否能被 MbTable 打开
    
    Returns:
        诊断信息字符串
    """
    if not os.path.exists(partition_path):
        return f"目录不存在: {partition_path}"
    
    if not os.path.isdir(partition_path):
        return f"路径不是目录: {partition_path}"
    
    all_files = os.listdir(partition_path)
    if len(all_files) == 0:
        return f"目录为空: {partition_path}"
    
    # 过滤出可能是 sstable 的文件
    candidate_files = [f for f in all_files if VALID_SSTABLE_PATTERN.match(f)]
    if len(candidate_files) == 0:
        return f"无有效sstable文件 (目录中有 {len(all_files)} 个文件: {all_files[:5]}...)"
    
    # 逐个检查每个文件是否是有效的 sstable
    invalid_files: List[Tuple[str, str]] = []
    valid_count = 0
    
    for filename in sorted(candidate_files)[:20]:  # 最多检查 20 个
        filepath = os.path.join(partition_path, filename)
        if not os.path.isfile(filepath):
            continue
        try:
            table = MbTable(filepath)
            # 调用 len() 触发实际读取
            row_count = len(table)
            if row_count >= 0:
                valid_count += 1
        except Exception as e:
            error_str = str(e)
            # 简化错误信息
            if "__len__" in error_str:
                error_str = "非sstable格式"
            invalid_files.append((filename, error_str[:50]))
    
    if invalid_files:
        invalid_info = "; ".join([f"{f}: {e}" for f, e in invalid_files[:5]])
        return f"发现 {len(invalid_files)} 个无效文件: [{invalid_info}]"
    
    return f"所有检查的文件均有效 (checked {valid_count}/{len(candidate_files)})"


@dataclass
class MetadataSourceValidationTask:
    """metadata 来源校验任务（校验 metadata.json vs derived_from_column 的实际 partition）"""
    group_name: str
    dataset_name: str
    derived_from_column: str
    metadata_dir: str


@dataclass
class MetadataSourceValidationResult:
    """metadata 来源校验结果"""
    group_name: str
    dataset_name: str
    derived_from_column: str
    passed: bool
    error_type: ErrorType
    error_detail: str
    metadata_file_count: int = 0
    derived_column_file_count: int = 0


def _validate_metadata_source(task: MetadataSourceValidationTask) -> MetadataSourceValidationResult:
    """
    校验 metadata.json 是否与 derived_from_column 的实际 partition 一致
    
    这是防止 metadata.json 被错误地从其他列生成（或被覆盖）的关键校验。
    """
    try:
        # 1. 获取 derived_from_column 的 partition 路径
        group = MBDatasetCenter.get_dataset_group(task.group_name)
        derived_column_kclass = group.static_columns.get(task.derived_from_column)
        
        if derived_column_kclass is None:
            return MetadataSourceValidationResult(
                group_name=task.group_name,
                dataset_name=task.dataset_name,
                derived_from_column=task.derived_from_column,
                passed=False,
                error_type=ErrorType.METADATA_SOURCE_MISMATCH,
                error_detail=f"derived_from_column `{task.derived_from_column}` 未注册"
            )
        
        partition_path = derived_column_kclass._dataset_name_to_partition_path.get(task.dataset_name)
        if partition_path is None:
            return MetadataSourceValidationResult(
                group_name=task.group_name,
                dataset_name=task.dataset_name,
                derived_from_column=task.derived_from_column,
                passed=False,
                error_type=ErrorType.METADATA_SOURCE_MISMATCH,
                error_detail=f"数据集 `{task.dataset_name}` 不存在于 derived_from_column `{task.derived_from_column}` 中"
            )
        
        # 2. 读取 metadata.json 中的文件列表
        metadata_path = PathMetadataColumn(task.metadata_dir).dataset(task.dataset_name).metadata_file()
        if not os.path.exists(metadata_path):
            return MetadataSourceValidationResult(
                group_name=task.group_name,
                dataset_name=task.dataset_name,
                derived_from_column=task.derived_from_column,
                passed=False,
                error_type=ErrorType.METADATA_CACHE_MISSING,
                error_detail=f"metadata.json 不存在: {metadata_path}"
            )
        
        metadata = MbTablePartitionBroadcastData.load(metadata_path)
        metadata_files = set(metadata.file_name_list)
        
        # 3. 扫描 derived_from_column 的实际 partition 文件列表
        if not os.path.exists(partition_path):
            return MetadataSourceValidationResult(
                group_name=task.group_name,
                dataset_name=task.dataset_name,
                derived_from_column=task.derived_from_column,
                passed=False,
                error_type=ErrorType.METADATA_SOURCE_MISMATCH,
                error_detail=f"derived_from_column partition 路径不存在: {partition_path}"
            )
        
        # 过滤掉非 sstable 文件（如 metadata.json, .success 等）
        actual_files = set(f for f in os.listdir(partition_path) if VALID_SSTABLE_PATTERN.match(f))
        
        # 4. 比较文件列表
        if metadata_files != actual_files:
            only_in_metadata = metadata_files - actual_files
            only_in_partition = actual_files - metadata_files
            
            detail_parts = [
                f"METADATA_SOURCE_MISMATCH: metadata.json 与 derived_from_column `{task.derived_from_column}` 的实际 partition 不一致",
                f"metadata.json 文件数: {len(metadata_files)}",
                f"derived_from_column 实际文件数: {len(actual_files)}"
            ]
            if only_in_metadata:
                detail_parts.append(f"仅在 metadata.json 中存在: {len(only_in_metadata)} 个文件")
            if only_in_partition:
                detail_parts.append(f"仅在 partition 中存在: {len(only_in_partition)} 个文件")
            
            return MetadataSourceValidationResult(
                group_name=task.group_name,
                dataset_name=task.dataset_name,
                derived_from_column=task.derived_from_column,
                passed=False,
                error_type=ErrorType.METADATA_SOURCE_MISMATCH,
                error_detail=" | ".join(detail_parts),
                metadata_file_count=len(metadata_files),
                derived_column_file_count=len(actual_files)
            )
        
        return MetadataSourceValidationResult(
            group_name=task.group_name,
            dataset_name=task.dataset_name,
            derived_from_column=task.derived_from_column,
            passed=True,
            error_type=ErrorType.PASSED,
            error_detail="",
            metadata_file_count=len(metadata_files),
            derived_column_file_count=len(actual_files)
        )
    
    except Exception as e:
        return MetadataSourceValidationResult(
            group_name=task.group_name,
            dataset_name=task.dataset_name,
            derived_from_column=task.derived_from_column,
            passed=False,
            error_type=ErrorType.UNKNOWN,
            error_detail=f"校验异常: {str(e)}"
        )


@dataclass
class SimpleValidationTask:
    """简化的校验任务（用于全量模式，只需 group + column + dataset）"""
    group_name: str
    column_name: str
    dataset_name: str


@dataclass
class ValidationTask:
    """可序列化的校验任务（用于指定模式，从 dataset_yaml 解析）"""
    dataset_group: str
    iterator_type: str
    iterator_name: str
    dataset_name: str
    # 动态列展开后对应的静态列索引（-1 表示静态列本身）
    static_column_index: int


@dataclass
class ValidationResult:
    """单个校验结果"""
    column_name: str
    dataset_name: str
    passed: bool
    error_type: ErrorType
    error_detail: str
    group_name: str = ""  # 可选，用于全量模式
    partition_path: str = ""  # 数据集文件夹路径

    @property
    def error_type_code(self) -> str:
        return self.error_type.code if not self.passed else ""
    
    @property
    def error_type_desc(self) -> str:
        return self.error_type.desc if not self.passed else ""
    
    @property
    def suggested_action(self) -> str:
        return self.error_type.action if not self.passed else ""


# ============================================================
# 全量模式：只传 storage_yaml，校验所有静态列
# ============================================================

def collect_metadata_source_validation_tasks() -> List[MetadataSourceValidationTask]:
    """
    收集 metadata 来源校验任务（每个 group 的每个 dataset 一个任务）
    
    校验 metadata.json 是否与 derived_from_column 的实际 partition 一致。
    这是防止 metadata.json 被错误地从其他列生成（或被覆盖）的关键校验。
    """
    tasks: List[MetadataSourceValidationTask] = []
    seen: Set[Tuple[str, str]] = set()  # (group_name, dataset_name)
    
    for group_setting in MBDatasetCenter.storage_setting.dataset_groups:
        group_name = group_setting.group_name
        derived_from_column = group_setting.metadata.derived_from_column
        metadata_dir = group_setting.metadata.metadata_dir
        group = MBDatasetCenter.get_dataset_group(group_name)
        
        # 从 derived_from_column 获取所有数据集名称
        derived_column_kclass = group.static_columns.get(derived_from_column)
        if derived_column_kclass is None:
            continue
        
        dataset_names = derived_column_kclass.available_dataset_names(compare_metadata=False)
        
        for dataset_name in dataset_names:
            key = (group_name, dataset_name)
            if key not in seen:
                seen.add(key)
                tasks.append(MetadataSourceValidationTask(
                    group_name=group_name,
                    dataset_name=dataset_name,
                    derived_from_column=derived_from_column,
                    metadata_dir=metadata_dir
                ))
    
    return tasks


def collect_all_validation_tasks_from_storage() -> List[SimpleValidationTask]:
    """
    从 storage 配置收集所有需要校验的任务
    遍历所有 group 的所有静态列的所有数据集
    """
    tasks: List[SimpleValidationTask] = []
    seen: Set[Tuple[str, str, str]] = set()
    
    for group_setting in MBDatasetCenter.storage_setting.dataset_groups:
        group_name = group_setting.group_name
        group = MBDatasetCenter.get_dataset_group(group_name)
        
        for column_name, column_kclass in group.static_columns.items():
            # 获取该列磁盘上存在的所有数据集（不检查 metadata）
            dataset_names = column_kclass.available_dataset_names(compare_metadata=False)
            
            for dataset_name in dataset_names:
                key = (group_name, column_name, dataset_name)
                if key not in seen:
                    seen.add(key)
                    tasks.append(SimpleValidationTask(
                        group_name=group_name,
                        column_name=column_name,
                        dataset_name=dataset_name
                    ))
    
    return tasks


def _validate_simple_task(task: SimpleValidationTask) -> ValidationResult:
    """
    校验单个简化任务
    """
    partition_path = ""
    try:
        group = MBDatasetCenter.get_dataset_group(task.group_name)
        column_kclass = group.static_columns[task.column_name]
        partition_path = column_kclass._dataset_name_to_partition_path.get(task.dataset_name, "")
        column_kclass.from_registered(task.dataset_name, validation_mode=True)
        return ValidationResult(
            column_name=task.column_name,
            dataset_name=task.dataset_name,
            passed=True,
            error_type=ErrorType.PASSED,
            error_detail="",
            group_name=task.group_name,
            partition_path=partition_path
        )
    except Exception as e:
        error_message = str(e)
        error_type = classify_error(error_message)
        
        # 对于可诊断的错误，进一步分析 partition 文件夹
        if error_type in (ErrorType.INVALID_SSTABLE, ErrorType.PARTITION_EMPTY, ErrorType.UNKNOWN):
            try:
                if not partition_path:
                    group = MBDatasetCenter.get_dataset_group(task.group_name)
                    column_kclass = group.static_columns[task.column_name]
                    partition_path = column_kclass._dataset_name_to_partition_path.get(task.dataset_name, "")
                if partition_path:
                    diagnosis = _diagnose_partition_folder(partition_path)
                    error_message = f"{error_message} | 诊断: {diagnosis}"
                    # 根据诊断结果重新分类（如果当前是 UNKNOWN）
                    if error_type == ErrorType.UNKNOWN:
                        reclassified = classify_error(diagnosis)
                        if reclassified != ErrorType.UNKNOWN:
                            error_type = reclassified
            except Exception:
                pass  # 诊断失败不影响主流程
        
        return ValidationResult(
            column_name=task.column_name,
            dataset_name=task.dataset_name,
            passed=False,
            error_type=error_type,
            error_detail=error_message,
            group_name=task.group_name,
            partition_path=partition_path
        )


def validate_all_from_storage(
    storage_yaml: str,
    output_csv: str,
    num_workers: int = 1
) -> List[ValidationResult]:
    """
    全量模式：只传 storage_yaml，校验所有静态列的所有数据集
    
    校验流程：
    1. 先校验 metadata.json 是否与 derived_from_column 的实际 partition 一致
       （防止 metadata.json 被错误地从其他列生成或被覆盖）
    2. 再校验各静态列的数据集
    
    Args:
        storage_yaml: storage 配置文件路径
        output_csv: 输出 CSV 路径
        num_workers: 多进程数，默认 1（单进程）
    
    Returns:
        校验结果列表
    """
    # 1. 加载配置
    print(f"加载 storage 配置: {storage_yaml}")
    MBDatasetCenter.load_storage_setting(storage_yaml)
    
    # 2. 先执行 metadata source 校验（关键步骤！）
    print("\n" + "=" * 70)
    print("阶段 1: 校验 metadata.json 来源一致性")
    print("=" * 70)
    metadata_source_tasks = collect_metadata_source_validation_tasks()
    metadata_source_tasks.sort(key=lambda t: (t.group_name, t.dataset_name))
    print(f"共收集到 {len(metadata_source_tasks)} 个 metadata 来源校验任务")
    
    metadata_source_results: List[MetadataSourceValidationResult] = []
    for task in tqdm.tqdm(metadata_source_tasks, desc="校验 metadata 来源"):
        result = _validate_metadata_source(task)
        metadata_source_results.append(result)
    
    # 统计 metadata source 校验结果
    metadata_source_passed = sum(1 for r in metadata_source_results if r.passed)
    metadata_source_failed = len(metadata_source_results) - metadata_source_passed
    print(f"\nmetadata 来源校验: ✅ 通过 {metadata_source_passed} / ❌ 失败 {metadata_source_failed}")
    
    if metadata_source_failed > 0:
        print("\n⚠️ 警告: 以下数据集的 metadata.json 与 derived_from_column 不一致:")
        for r in metadata_source_results:
            if not r.passed:
                print(f"  [{r.group_name}] {r.dataset_name}: {r.error_detail[:100]}...")
    
    # 3. 收集所有静态列校验任务
    print("\n" + "=" * 70)
    print("阶段 2: 校验各静态列数据集")
    print("=" * 70)
    tasks = collect_all_validation_tasks_from_storage()
    tasks.sort(key=lambda t: (t.group_name, t.column_name, t.dataset_name))
    print(f"共收集到 {len(tasks)} 个静态列校验任务")
    
    # 4. 执行静态列校验
    results: List[ValidationResult] = []
    
    if num_workers <= 1:
        for task in tqdm.tqdm(tasks, desc="校验静态列"):
            result = _validate_simple_task(task)
            results.append(result)
    else:
        print(f"使用 {num_workers} 个进程并行校验...")
        with mp.Pool(
            processes=num_workers,
            initializer=_init_worker,
            initargs=(storage_yaml,)
        ) as pool:
            results = list(tqdm.tqdm(
                pool.imap(_validate_simple_task, tasks),
                total=len(tasks),
                desc="校验静态列"
            ))
    
    # 5. 将 metadata source 校验结果转换为 ValidationResult 并合并
    for msr in metadata_source_results:
        if not msr.passed:
            results.append(ValidationResult(
                column_name=f"[metadata_source:{msr.derived_from_column}]",
                dataset_name=msr.dataset_name,
                passed=False,
                error_type=msr.error_type,
                error_detail=msr.error_detail,
                group_name=msr.group_name,
                partition_path=""
            ))
    
    # 6. 输出 CSV（全量模式增加 group_name 列）
    df = pd.DataFrame([
        {
            "group_name": r.group_name,
            "column_name": r.column_name,
            "dataset_name": r.dataset_name,
            "partition_path": r.partition_path,
            "passed": r.passed,
            "error_type": r.error_type_code,
            "error_type_desc": r.error_type_desc,
            "error_detail": _clean_for_csv(r.error_detail),
            "suggested_action": r.suggested_action
        }
        for r in results
    ])
    df.to_csv(output_csv, index=False)
    
    # 7. 打印摘要
    _print_summary(results)
    print(f"\n结果已保存到: {output_csv}")
    
    return results


# ============================================================
# 指定模式：传 storage_yaml + dataset_yaml
# ============================================================

def collect_validation_tasks(
    dataset_info_yaml: DatasetInfoYaml
) -> List[ValidationTask]:
    """
    收集需要校验的任务，自动去重
    
    对于动态列，会展开为其绑定的所有静态列
    返回可序列化的 ValidationTask 列表（用于多进程）
    """
    # 使用 set 去重：(dataset_group, iterator_type, iterator_name, dataset_name, static_column_index)
    seen: Set[Tuple[str, str, str, str, int]] = set()
    tasks: List[ValidationTask] = []
    
    for info in dataset_info_yaml.registered_dataset_info_list.dataset_info_list:
        if info.iterator_type == "static":
            key = (info.dataset_group, info.iterator_type, info.iterator_name, info.dataset_name, -1)
            if key not in seen:
                seen.add(key)
                tasks.append(ValidationTask(
                    dataset_group=info.dataset_group,
                    iterator_type=info.iterator_type,
                    iterator_name=info.iterator_name,
                    dataset_name=info.dataset_name,
                    static_column_index=-1
                ))
        elif info.iterator_type == "dynamic":
            # 动态列需要校验其绑定的所有静态列
            group = MBDatasetCenter.get_dataset_group(info.dataset_group)
            dynamic_iterator = group.get_dynamic_iterator(info.iterator_name)
            dyn_kclass = dynamic_iterator.column_kclass()
            static_column_types = dyn_kclass.static_column_types()
            
            for idx in range(len(static_column_types)):
                key = (info.dataset_group, info.iterator_type, info.iterator_name, info.dataset_name, idx)
                if key not in seen:
                    seen.add(key)
                    tasks.append(ValidationTask(
                        dataset_group=info.dataset_group,
                        iterator_type=info.iterator_type,
                        iterator_name=info.iterator_name,
                        dataset_name=info.dataset_name,
                        static_column_index=idx
                    ))
        else:
            raise ValueError(f"Unknown iterator_type: {info.iterator_type}")
    
    return tasks


def _get_static_column_kclass(task: ValidationTask) -> Type[BaseStaticColumn]:
    """根据任务获取静态列类"""
    group = MBDatasetCenter.get_dataset_group(task.dataset_group)
    
    if task.iterator_type == "static":
        static_iterator = group.get_static_iterator(task.iterator_name)
        return static_iterator.column_kclass()
    elif task.iterator_type == "dynamic":
        dynamic_iterator = group.get_dynamic_iterator(task.iterator_name)
        dyn_kclass = dynamic_iterator.column_kclass()
        static_column_types = dyn_kclass.static_column_types()
        return static_column_types[task.static_column_index]
    else:
        raise ValueError(f"Unknown iterator_type: {task.iterator_type}")


# 全局变量，用于子进程初始化
_global_storage_yaml: str = ""


def _init_worker(storage_yaml: str) -> None:
    """子进程初始化：加载 storage_setting"""
    global _global_storage_yaml
    _global_storage_yaml = storage_yaml
    MBDatasetCenter.load_storage_setting(storage_yaml)


def _validate_single_task(task: ValidationTask) -> ValidationResult:
    """
    子进程中执行：对单个任务进行 validation_mode=True 校验
    """
    partition_path = ""
    try:
        kclass = _get_static_column_kclass(task)
        column_name = kclass.column_name()
        partition_path = kclass._dataset_name_to_partition_path.get(task.dataset_name, "")
        kclass.from_registered(task.dataset_name, validation_mode=True)
        return ValidationResult(
            column_name=column_name,
            dataset_name=task.dataset_name,
            passed=True,
            error_type=ErrorType.PASSED,
            error_detail="",
            partition_path=partition_path
        )
    except Exception as e:
        # 获取 column_name 可能也会失败
        try:
            kclass = _get_static_column_kclass(task)
            column_name = kclass.column_name()
            if not partition_path:
                partition_path = kclass._dataset_name_to_partition_path.get(task.dataset_name, "")
        except Exception:
            column_name = f"{task.dataset_group}/{task.iterator_name}[{task.static_column_index}]"
        
        error_message = str(e)
        error_type = classify_error(error_message)
        
        # 对于可诊断的错误，进一步分析 partition 文件夹
        if error_type in (ErrorType.INVALID_SSTABLE, ErrorType.PARTITION_EMPTY, ErrorType.UNKNOWN):
            try:
                if partition_path:
                    diagnosis = _diagnose_partition_folder(partition_path)
                    error_message = f"{error_message} | 诊断: {diagnosis}"
                    # 根据诊断结果重新分类（如果当前是 UNKNOWN）
                    if error_type == ErrorType.UNKNOWN:
                        reclassified = classify_error(diagnosis)
                        if reclassified != ErrorType.UNKNOWN:
                            error_type = reclassified
            except Exception:
                pass  # 诊断失败不影响主流程
        
        return ValidationResult(
            column_name=column_name,
            dataset_name=task.dataset_name,
            passed=False,
            error_type=error_type,
            error_detail=error_message,
            partition_path=partition_path
        )


def _clean_for_csv(text: str) -> str:
    """清理文本用于 CSV 输出：去换行"""
    return text.replace("\n", " ").replace("\r", " ")


def _print_summary(results: List[ValidationResult]) -> None:
    """打印校验摘要"""
    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    
    print(f"\n{'='*70}")
    print(f"校验完成: 共 {len(results)} 项")
    print(f"  ✅ 通过: {passed_count}")
    print(f"  ❌ 失败: {failed_count}")
    
    if failed_count == 0:
        return
    
    # 按错误类型统计
    error_stats: Dict[ErrorType, List[ValidationResult]] = {}
    for r in results:
        if not r.passed:
            if r.error_type not in error_stats:
                error_stats[r.error_type] = []
            error_stats[r.error_type].append(r)
    
    print(f"\n按错误类型统计:")
    for error_type, items in error_stats.items():
        print(f"  {error_type.code}: {len(items)} 项")
        print(f"    → {error_type.desc}")
        print(f"    → 建议: {error_type.action}")
    
    print(f"\n失败详情:")
    for r in results:
        if not r.passed:
            prefix = f"[{r.group_name}] " if r.group_name else ""
            print(f"  [{r.error_type.code}] {prefix}{r.column_name} / {r.dataset_name}")
            # 截取错误详情，最多显示 150 字符
            detail_preview = r.error_detail[:150]
            if len(r.error_detail) > 150:
                detail_preview += "..."
            print(f"    → {detail_preview}")


def _collect_metadata_source_tasks_for_datasets(
    dataset_info_yaml: DatasetInfoYaml
) -> List[MetadataSourceValidationTask]:
    """
    从 dataset yaml 中收集需要进行 metadata source 校验的任务
    
    只收集涉及到的 (group, dataset) 组合，避免重复校验。
    """
    tasks: List[MetadataSourceValidationTask] = []
    seen: Set[Tuple[str, str]] = set()  # (group_name, dataset_name)
    
    for info in dataset_info_yaml.registered_dataset_info_list.dataset_info_list:
        key = (info.dataset_group, info.dataset_name)
        if key in seen:
            continue
        seen.add(key)
        
        # 获取 group 的 metadata 配置
        group_setting = None
        for gs in MBDatasetCenter.storage_setting.dataset_groups:
            if gs.group_name == info.dataset_group:
                group_setting = gs
                break
        
        if group_setting is None:
            continue
        
        tasks.append(MetadataSourceValidationTask(
            group_name=info.dataset_group,
            dataset_name=info.dataset_name,
            derived_from_column=group_setting.metadata.derived_from_column,
            metadata_dir=group_setting.metadata.metadata_dir
        ))
    
    return tasks


def validate_datasets(
    storage_yaml: str, 
    dataset_yaml: str,
    output_csv: str | None = None,
    num_workers: int = 1
) -> List[ValidationResult]:
    """
    指定模式：对 dataset yaml 中指定的数据集进行校验
    
    校验流程：
    1. 先校验 metadata.json 是否与 derived_from_column 的实际 partition 一致
       （防止 metadata.json 被错误地从其他列生成或被覆盖）
    2. 再校验各静态列的数据集
    
    Args:
        storage_yaml: storage 配置文件路径
        dataset_yaml: dataset 配置文件路径
        output_csv: 输出 CSV 路径，None 则在 dataset_yaml 同目录生成
        num_workers: 多进程数，默认 1（单进程）
    
    Returns:
        校验结果列表
    """
    # 1. 主进程加载配置（用于收集任务）
    print(f"加载 storage 配置: {storage_yaml}")
    MBDatasetCenter.load_storage_setting(storage_yaml)
    
    print(f"加载 dataset 配置: {dataset_yaml}")
    dataset_info_yaml = DatasetInfoYaml.load_dataset_info_yaml(dataset_yaml)
    
    # 2. 先执行 metadata source 校验（关键步骤！）
    print("\n" + "=" * 70)
    print("阶段 1: 校验 metadata.json 来源一致性")
    print("=" * 70)
    metadata_source_tasks = _collect_metadata_source_tasks_for_datasets(dataset_info_yaml)
    metadata_source_tasks.sort(key=lambda t: (t.group_name, t.dataset_name))
    print(f"共收集到 {len(metadata_source_tasks)} 个 metadata 来源校验任务")
    
    metadata_source_results: List[MetadataSourceValidationResult] = []
    for task in tqdm.tqdm(metadata_source_tasks, desc="校验 metadata 来源"):
        result = _validate_metadata_source(task)
        metadata_source_results.append(result)
    
    # 统计 metadata source 校验结果
    metadata_source_passed = sum(1 for r in metadata_source_results if r.passed)
    metadata_source_failed = len(metadata_source_results) - metadata_source_passed
    print(f"\nmetadata 来源校验: ✅ 通过 {metadata_source_passed} / ❌ 失败 {metadata_source_failed}")
    
    if metadata_source_failed > 0:
        print("\n⚠️ 警告: 以下数据集的 metadata.json 与 derived_from_column 不一致:")
        for r in metadata_source_results:
            if not r.passed:
                print(f"  [{r.group_name}] {r.dataset_name}: {r.error_detail[:100]}...")
    
    # 3. 收集静态列校验任务
    print("\n" + "=" * 70)
    print("阶段 2: 校验各静态列数据集")
    print("=" * 70)
    tasks = collect_validation_tasks(dataset_info_yaml)
    # 按 (column_name 近似, dataset_name) 排序
    tasks.sort(key=lambda t: (t.dataset_group, t.iterator_name, t.static_column_index, t.dataset_name))
    print(f"共收集到 {len(tasks)} 个静态列校验任务（指定模式）")
    
    # 4. 执行静态列校验
    results: List[ValidationResult] = []
    
    if num_workers <= 1:
        # 单进程
        for task in tqdm.tqdm(tasks, desc="校验静态列"):
            result = _validate_single_task(task)
            results.append(result)
    else:
        # 多进程
        print(f"使用 {num_workers} 个进程并行校验...")
        with mp.Pool(
            processes=num_workers, 
            initializer=_init_worker, 
            initargs=(storage_yaml,)
        ) as pool:
            results = list(tqdm.tqdm(
                pool.imap(_validate_single_task, tasks),
                total=len(tasks),
                desc="校验静态列"
            ))
    
    # 5. 将 metadata source 校验结果转换为 ValidationResult 并合并
    for msr in metadata_source_results:
        if not msr.passed:
            results.append(ValidationResult(
                column_name=f"[metadata_source:{msr.derived_from_column}]",
                dataset_name=msr.dataset_name,
                passed=False,
                error_type=msr.error_type,
                error_detail=msr.error_detail,
                group_name=msr.group_name,
                partition_path=""
            ))
    
    # 6. 输出 CSV 报告
    if output_csv is None:
        base_path = dataset_yaml.rsplit(".yaml", 1)[0]
        output_csv = f"{base_path}.validate_result.csv"
    
    df = pd.DataFrame([
        {
            "group_name": r.group_name,
            "column_name": r.column_name,
            "dataset_name": r.dataset_name,
            "partition_path": r.partition_path,
            "passed": r.passed,
            "error_type": r.error_type_code,
            "error_type_desc": r.error_type_desc,
            "error_detail": _clean_for_csv(r.error_detail),
            "suggested_action": r.suggested_action
        }
        for r in results
    ])
    df.to_csv(output_csv, index=False)
    
    # 7. 打印摘要
    _print_summary(results)
    print(f"\n结果已保存到: {output_csv}")
    
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="数据集校验工具，支持全量模式和指定模式"
    )
    parser.add_argument(
        "--storage_yaml", 
        type=str, 
        required=True,
        help="storage 配置文件路径（必传）"
    )
    parser.add_argument(
        "--dataset_yaml", 
        type=str, 
        default=None,
        help="dataset 配置文件路径（可选，不传则使用全量模式）"
    )
    parser.add_argument(
        "--output_csv", 
        type=str, 
        default=None,
        help="输出 CSV 路径（全量模式必传，指定模式可选）"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=32,
        help="多进程数，默认 32"
    )
    
    args = parser.parse_args()
    
    if args.dataset_yaml is None:
        # 全量模式
        if args.output_csv is None:
            # 默认输出到 storage_yaml 同目录
            base_path = args.storage_yaml.rsplit(".yaml", 1)[0]
            args.output_csv = f"{base_path}.validate_all_result.csv"
        
        validate_all_from_storage(
            storage_yaml=args.storage_yaml,
            output_csv=args.output_csv,
            num_workers=args.num_workers
        )
    else:
        # 指定模式
        validate_datasets(
            storage_yaml=args.storage_yaml,
            dataset_yaml=args.dataset_yaml,
            output_csv=args.output_csv,
            num_workers=args.num_workers
        )


if __name__ == "__main__":
    main()
