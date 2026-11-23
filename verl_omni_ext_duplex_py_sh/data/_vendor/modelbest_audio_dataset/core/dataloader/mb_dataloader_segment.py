#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_segment.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-08
创建时间: 17:17:38
描述: 这里的segment 指的是将一个数据切分为多个片段数据，返回多个DetailedDoc对象

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations


from typing_extensions import Self
from typing import Generator, Union, Type, Optional
import copy
import traceback
import time
import os

from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    DetailedDoc,
    SegmentRegistry,
    MESSAGES,
    ZIP,
    BASE_DOC,
    Messages,
    RangedDatasetInfo,
)


from modelbest_audio_dataset.core.dataloader.wrapped_extra_info import RegisteredWrappedExtraInfo, OtherWrappedExtraInfo
from modelbest_audio_dataset.core.shared import (
    BaseStaticColumn, BaseStaticColumnData, TBaseStaticColumnData,
    BaseDynamicColumn, BaseDynamicColumnData, TBaseDynamicColumnData,
    BaseTrainUnitIteratorFromStaticColumnData, BaseTrainUnitIteratorFromDynamicColumnData,
    TBaseTrainUnit, BaseTrainUnit, ColumnDataTraceInfo,
    MBDatasetCenter
)
from pydantic import BaseModel
from modelbest_audio_dataset.core.shared.base_train_unit_iterator import FatalTrainUnitError

# 只有设置了 MB_DATALOADER_DEBUG 环境变量时才打印调试信息
DEBUG_ENABLED = os.environ.get('MB_DATALOADER_DEBUG') is not None

# 设置 MB_DATALOADER_STATS 环境变量启用统计和实时监控功能
# 统计数据会自动汇报到 master 节点的监控服务
# 环境变量:
#   MB_DATALOADER_STATS: 启用统计功能（设置为任意值即可）
#   MB_STATS_SERVER_PORT: 监控服务端口，默认 8765
#   MB_DATALOADER_STATS_EVERY: 本地打印间隔，默认 100
STATS_ENABLED = os.environ.get('MB_DATALOADER_STATS') is not None
STATS_PRINT_EVERY = int(os.environ.get('MB_DATALOADER_STATS_EVERY', '100'))

# 导入新的统计客户端（带实时汇报功能）
from modelbest_audio_dataset.core.dataloader.stats_client import SegmentStats, get_stats

# 全局统计实例（使用新的 SegmentStats 类，支持实时汇报）
_segment_stats: SegmentStats = None

def _get_segment_stats() -> SegmentStats:
    """获取或创建全局统计实例
    
    注意：动态检查环境变量 MB_DATALOADER_STATS，
    而不是依赖模块加载时的 STATS_ENABLED 常量。
    这样即使在模块导入后才设置环境变量，也能正常工作。
    """
    global _segment_stats
    # 动态检查环境变量，而不是使用模块加载时的 STATS_ENABLED
    stats_enabled = os.environ.get('MB_DATALOADER_STATS') is not None
    if _segment_stats is None and stats_enabled:
        print(f"[Stats] 创建全局统计实例")
        _segment_stats = get_stats()
    return _segment_stats


def _resolve_segment_stats_key(
    dataset_info: Optional[RangedDatasetInfo],
    wrapped_extra_info: object,
) -> Optional[str]:
    """优先按 ckpt_name 统计，回退到 dataset_info.name / dataset_name。"""
    if dataset_info is not None:
        ckpt_name = getattr(dataset_info, "ckpt_name", None)
        if ckpt_name:
            return ckpt_name

        dataset_key = getattr(dataset_info, "name", None)
        if dataset_key:
            return dataset_key

    if isinstance(wrapped_extra_info, RegisteredWrappedExtraInfo):
        return wrapped_extra_info.dataset_name
    return None


class UDDWrap(BaseModel):
    train_unit: BaseTrainUnit
    trace_info: ColumnDataTraceInfo


class MBDataloaderSegment:
    def __init__(self, max_len: int, drop_last=False, **kwargs):
        self.max_len = max_len
        self.drop_last = drop_last
        self.kwargs = kwargs

    def __call__(self, doc: DetailedDoc) -> Generator[DetailedDoc, None, None]:
        """
        1. 未注册的extra_info, 直接返回doc
        2. 注册的extra_info, 根据iterator_type和iterator_name获取对应的iterator, 
        然后根据iterator的类型和iterator_name获取对应的column_kclass, 
        然后根据column_kclass获取对应的column_data_kclass, 然
        后根据column_data_kclass获取对应的column_data, 
        然后根据column_data获取对应的train_unit, 然后返回train_unit
        """
        if DEBUG_ENABLED:
            t_sample_start = time.time()
        
        # 在最开始记录 input（优先按 ckpt_name 聚合 segment 统计）
        stats = _get_segment_stats()
        dataset_info = getattr(doc, 'dataset_info', None)
        wrapped_extra_info = getattr(dataset_info, 'extra_info', None) if dataset_info is not None else None
        if stats:
            segment_stats_key = _resolve_segment_stats_key(dataset_info, wrapped_extra_info)
            if segment_stats_key:
                stats.record_input(segment_stats_key)
        
        if not isinstance(doc.dataset_info, RangedDatasetInfo):
            raise RuntimeError(
                f"doc.dataset_info is designed to be a RangedDatasetInfo object, but got: {doc.dataset_info}, please contact the developer.")
        if not isinstance(doc.dataset_info.extra_info, (RegisteredWrappedExtraInfo, OtherWrappedExtraInfo)):
            raise RuntimeError(
                f"doc.dataset_info.extra_info is designed to be a RegisteredWrappedExtraInfo or OtherWrappedExtraInfo object, but got: {doc.dataset_info.extra_info}, please contact the developer.")

        wrapped_extra_info = doc.dataset_info.extra_info
        if isinstance(wrapped_extra_info, OtherWrappedExtraInfo):
            yield doc
            return

        dataset_name = wrapped_extra_info.dataset_name
        group_name = wrapped_extra_info.dataset_group
        iterator_type = wrapped_extra_info.iterator_type
        iterator_name = wrapped_extra_info.iterator_name
        sample_idx = doc.position.index
        proto_type = doc.proto_type
        usage = doc.usage
        
        if DEBUG_ENABLED:
            print(f"\n[性能-DataLoader] 处理样本: {dataset_name}_{sample_idx}")
            print(f"  - 数据组: {group_name}, 迭代器: {iterator_type}/{iterator_name}")
            t_prep_start = time.time()
        
        doc.dataset_info = copy.copy(doc.dataset_info)
        doc.dataset_info.extra_info = wrapped_extra_info.user_extra_info

        if not isinstance(sample_idx, int):
            raise RuntimeError(
                f"sample_idx is designed to be an int object, but got: {sample_idx}, please contact the developer.")

        group = MBDatasetCenter.get_dataset_group(group_name)
        if DEBUG_ENABLED:
            print(f"[性能-DataLoader] 准备工作耗时: {time.time() - t_prep_start:.3f}秒")
        if iterator_type == "static":
            if proto_type != MESSAGES:
                raise RuntimeError(
                    f"proto_type is designed to be MESSAGES, but got: {proto_type}, please contact the developer.")
            static_iterator = group.get_static_iterator(iterator_name)

            if not issubclass(static_iterator, BaseTrainUnitIteratorFromStaticColumnData):
                raise RuntimeError(
                    f"static_iterator is designed to be a subclass of BaseTrainUnitIteratorFromStaticColumnData, but got: {static_iterator}, please contact the developer.")
            static_column_kclass: Type[BaseStaticColumn] = static_iterator.column_kclass(
            )
            static_column_data_kclass: Type[BaseStaticColumnData] = static_column_kclass.data_kclass(
            )
            if not issubclass(static_column_data_kclass, BaseStaticColumnData):
                raise RuntimeError(
                    f"static_column_data_kclass is designed to be a subclass of BaseStaticColumnData, but got: {static_column_data_kclass}, please contact the developer.")
            static_column_data = static_column_data_kclass.from_messages(
                doc.messages)
            trace_info = ColumnDataTraceInfo(
                dataset_group=group_name,
                iterator_type=iterator_type,
                iterator_name=iterator_name,
                column_kclass=static_column_kclass,
                dataset_name=dataset_name,
                usage=usage,
                sample_idx=sample_idx,
                audio_root=wrapped_extra_info.audio_root,
            )
            try:
                unit_count = 0
                for train_unit in static_iterator(trace_info, static_column_data, **self.kwargs):
                    if not isinstance(train_unit, BaseTrainUnit):
                        raise RuntimeError(
                            f"train_unit is designed to be a subclass of BaseTrainUnit, but got: {train_unit}, please contact the developer.")
                    unit_count += 1
                    doc_yield = copy.copy(doc)
                    trace_info_unit = copy.copy(trace_info)
                    trace_info_unit.unit_idx = train_unit.unit_idx
                    doc_yield.udd = UDDWrap(
                        train_unit=train_unit,
                        trace_info=trace_info_unit,
                    )
                    # 记录 output（使用带实时汇报功能的统计客户端）
                    if stats:
                        stats.record_output()
                    yield doc_yield
            except FatalTrainUnitError as error:
                raise FatalTrainUnitError(
                    f"{error}; dataset={dataset_name}, sample_idx={sample_idx}"
                ) from error
            except Exception:
                print(
                    f"\n--- Error processing static iterator ---\nTrace Info: {trace_info}")
                traceback.print_exc()
                print("--- End of Error ---")
        elif iterator_type == "dynamic":
            if proto_type != ZIP:
                raise RuntimeError(
                    f"proto_type is designed to be MESSAGES, but got: {proto_type}, please contact the developer.")
            
            if DEBUG_ENABLED:
                t_get_iter_start = time.time()
            dynamic_iterator = group.get_dynamic_iterator(iterator_name)
            if not issubclass(dynamic_iterator, BaseTrainUnitIteratorFromDynamicColumnData):
                raise RuntimeError(
                    f"dynamic_iterator is designed to be a subclass of BaseTrainUnitIteratorFromDynamicColumnData, but got: {dynamic_iterator}, please contact the developer.")
            dynamic_column_kclass: Type[BaseDynamicColumn] = dynamic_iterator.column_kclass(
            )
            dynamic_column_data_kclass: Type[BaseDynamicColumnData] = dynamic_column_kclass.data_kclass(
            )
            if not issubclass(dynamic_column_data_kclass, BaseDynamicColumnData):
                raise RuntimeError(
                    f"dynamic_column_data_kclass is designed to be a subclass of BaseDynamicColumnData, but got: {dynamic_column_data_kclass}, please contact the developer.")
            if DEBUG_ENABLED:
                print(f"[性能-DataLoader] 获取迭代器类耗时: {time.time() - t_get_iter_start:.3f}秒")
            
            trace_info = ColumnDataTraceInfo(
                dataset_group=group_name,
                iterator_type=iterator_type,
                iterator_name=iterator_name,
                column_kclass=dynamic_column_kclass,
                dataset_name=dataset_name,
                usage=usage,
                sample_idx=sample_idx,
                audio_root=wrapped_extra_info.audio_root,
            )
            
            try:
                if DEBUG_ENABLED:
                    t_construct_start = time.time()
                dynamic_column_data = dynamic_column_data_kclass.constuct_from_zip_bins(
                    doc.raw)
                if DEBUG_ENABLED:
                    print(f"[性能-DataLoader] constuct_from_zip_bins耗时: {time.time() - t_construct_start:.3f}秒")
            except Exception as e:
                print(
                    f"\n--- Error during constuct_from_zip_bins ---\nTrace Info: {trace_info}\nError: {e}")
                traceback.print_exc()
                print("--- End of Error ---")
                return

            try:
                if DEBUG_ENABLED:
                    t_iter_create_start = time.time()
                iterator_instance = dynamic_iterator(trace_info, dynamic_column_data, **self.kwargs)
                if DEBUG_ENABLED:
                    t_iter_create_end = time.time()
                    print(f"[性能-DataLoader] 创建迭代器实例耗时: {t_iter_create_end - t_iter_create_start:.3f}秒")
                
                unit_count = 0
                if DEBUG_ENABLED:
                    t_first_unit = None
                for train_unit in iterator_instance:
                    if unit_count == 0 and DEBUG_ENABLED:
                        t_first_unit = time.time()
                        print(f"[性能-DataLoader] 生成第一个train_unit耗时: {t_first_unit - t_iter_create_end:.3f}秒")
                    
                    unit_count += 1
                    if not isinstance(train_unit, BaseTrainUnit):
                        raise RuntimeError(
                            f"train_unit is designed to be a subclass of BaseTrainUnit, but got: {train_unit}, please contact the developer.")
                    doc_yield = copy.copy(doc)
                    trace_info_unit = copy.copy(trace_info)
                    trace_info_unit.unit_idx = train_unit.unit_idx
                    doc_yield.udd = UDDWrap(
                        train_unit=train_unit,
                        trace_info=trace_info_unit,
                    )
                    # 记录 output（使用带实时汇报功能的统计客户端）
                    if stats:
                        stats.record_output()
                    yield doc_yield
                
                if DEBUG_ENABLED:
                    print(f"[性能-DataLoader] 样本完成，生成了{unit_count}个train_unit，总耗时: {time.time() - t_sample_start:.3f}秒")
            except Exception as e:
                print(
                    f"\n--- Error processing dynamic iterator ---\nTrace Info: {trace_info}\nError: {e}")
                traceback.print_exc()
                print("--- End of Error ---")
        else:
            raise RuntimeError(
                f"iterator_type is designed to be static or dynamic, but got: {iterator_type}, please contact the developer.")


MB_DATALOADER_SEGMENT_TYPE = "mb_dataloader_segment"
SegmentRegistry.register_segment(
    MB_DATALOADER_SEGMENT_TYPE, MBDataloaderSegment)
