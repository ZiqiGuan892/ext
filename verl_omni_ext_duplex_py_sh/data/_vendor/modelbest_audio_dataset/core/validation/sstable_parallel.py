#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: sstable_parallel.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-09-01
创建时间: 00:00:00
描述: 
sstable 并行校验器，将单文件校验与多进程编排封装为可复用组件。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed, Future
from pathlib import Path
from typing import Callable, List, Sequence, Type, TypeVar
import logging

from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn, BaseStaticColumnData
from modelbest_audio_dataset.core.validation.validation_schemas import (
    SStableCheckDetail,
    SStableFileCheckResult,
)
from modelbest_audio_dataset.modelbest_sdk_toolkits import MbTable, MbTableIterator, Messages, IdxTrace
from pydantic import BaseModel, Field, ConfigDict


logger = logging.getLogger(__name__)


T = TypeVar("T")


class SStableWorkerArgs(BaseModel):
    """子进程任务入参的强类型定义。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    file_path: str = Field(..., description="sstable 文件绝对路径")
    file_name: str = Field(..., description="sstable 文件名")
    start_idx_in_folder: int = Field(..., description="该文件在整个数据集中的起始全局索引")
    data_kclass: Type[BaseStaticColumnData] = Field(
        ..., description="列数据的kclass类型")
    parse_fail_examples_limit: int = Field(20, description="解析失败示例数量上限")

    # 不再需要 to_kwargs；直接以强类型参数传递


TArgs = TypeVar("TArgs")


def parallel_process_files(
    *,
    worker_func: Callable[[TArgs], T],
    args_list: Sequence[TArgs],
    num_workers: int,
    on_exception: Callable[[Exception, TArgs], T] | None = None,
) -> List[T]:
    """
    通用并行处理器：以进程池并行运行相同的 `worker_func`，为每个任务提供独立的 kwargs。

    - 通过 on_exception 可收集异常并返回回退值，而非直接抛出。
    - 结果顺序与完成顺序一致，如需保持提交顺序，可在调用侧自定义排序或映射。
    """
    results: List[T] = []
    max_workers = max(1, min(num_workers, len(args_list)))
    if max_workers == 0:
        return results

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_arg: dict[Future[T], TArgs] = {}
        for arg in args_list:
            fut: Future[T] = executor.submit(worker_func, arg)
            future_to_arg[fut] = arg
        for fut in as_completed(future_to_arg.keys()):
            arg = future_to_arg[fut]
            try:
                results.append(fut.result())
            except Exception as e:  # pragma: no cover - 保护性分支
                if on_exception is not None:
                    results.append(on_exception(e, arg))
                else:
                    raise
    return results


def _validate_one_sstable_worker(args: SStableWorkerArgs) -> SStableFileCheckResult:
    """子进程任务：验证单个 sstable 文件。"""
    result = SStableFileCheckResult(
        file_path=args.file_path,
        can_open=True,
        header_count=None,
        actual_count=None,
        count_mismatch=False,
        parse_fail_total=0,
        parse_fail_examples=[],
    )

    try:
        table = MbTable(args.file_path)
        header_count = table.get_entry_count()
        actual_count = 0

        with MbTableIterator(args.file_path) as it:
            for i, bin_rec in enumerate(it):
                global_idx = args.start_idx_in_folder + i
                try:
                    msgs = Messages.deserialize(bin_rec)
                    args.data_kclass.from_messages(msgs)
                except Exception:
                    result.parse_fail_total += 1
                    if len(result.parse_fail_examples) < args.parse_fail_examples_limit:
                        result.parse_fail_examples.append(
                            IdxTrace(
                                sstable_file_path=args.file_name,
                                idx_in_file=i,
                                idx_in_folder=global_idx,
                            )
                        )
                actual_count += 1

        if actual_count != header_count:
            result.count_mismatch = True
        result.header_count = header_count
        result.actual_count = actual_count
        return result
    except Exception:
        result.can_open = False
        return result


class SStableParallelValidator:
    """并行地以 sstable 粒度执行可打开性、计数一致性与行级解析校验。"""

    @staticmethod
    def run(
        *,
        column: BaseStaticColumn,
        num_workers: int,
        parse_fail_examples_limit: int = 20,
    ) -> SStableCheckDetail:
        sstable_detail = SStableCheckDetail()
        file_name_list = list(column.metadata.file_name_list)
        partition_path = Path(column.partition_path)

        cumulative = list(column.metadata.cumulative_row_counts)
        start_idx_map: dict[str, int] = {}
        for idx, fname in enumerate(file_name_list):
            start_idx_map[fname] = 0 if idx == 0 else cumulative[idx - 1]

        data_kclass = column.data_kclass()

        # 组装任务参数（强类型）
        args_list: List[SStableWorkerArgs] = []
        for fname in file_name_list:
            fpath = partition_path / fname
            args = SStableWorkerArgs(
                file_path=str(fpath),
                file_name=fname,
                start_idx_in_folder=start_idx_map[fname],
                data_kclass=data_kclass,
                parse_fail_examples_limit=parse_fail_examples_limit,
            )
            args_list.append(args)

        def _on_exception(e: Exception, arg: SStableWorkerArgs) -> SStableFileCheckResult:
            fpath = arg.file_path
            logger.warning(
                f"Worker process failed for {fpath}: {type(e).__name__}: {e}"
            )
            return SStableFileCheckResult(
                file_path=str(fpath),
                can_open=False,
                header_count=None,
                actual_count=None,
                count_mismatch=False,
                parse_fail_total=0,
                parse_fail_examples=[],
            )

        results = parallel_process_files(
            worker_func=_validate_one_sstable_worker,
            args_list=args_list,
            num_workers=num_workers,
            on_exception=_on_exception,
        )

        for info in results:
            sstable_detail.add_result(info)
        return sstable_detail
