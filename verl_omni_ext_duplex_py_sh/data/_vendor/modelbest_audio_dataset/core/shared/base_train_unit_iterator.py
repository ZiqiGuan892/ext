#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: base_train_unit_iterator.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-04-17
创建时间: 10:44:20
描述: 从一个静态列或者动态列的ColumnaData对象构建Iterator 迭代出训练单元

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import functools
from typing import TypeVar, Generic, List, Optional, Tuple, Any, Iterator, Type, Callable, Dict
from pydantic import BaseModel, Field
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumnData, TBaseStaticColumnData, BaseStaticColumn
from modelbest_audio_dataset.core.shared.base_dynamic_column import BaseDynamicColumnData, TBaseDynamicColumnData, BaseDynamicColumn
from modelbest_audio_dataset.modelbest_sdk_toolkits import IdxTrace


class FatalTrainUnitError(RuntimeError):
    """Invalid training data that must stop loading rather than skip a row."""


class ColumnDataTraceInfo(BaseModel):
    """列数据对应的trace信息"""
    dataset_group: str
    iterator_type: str
    iterator_name: str
    column_kclass: Type[BaseStaticColumn
                        | BaseDynamicColumn]
    dataset_name: str
    usage: str | None
    sample_idx: int
    unit_idx: int | None = None
    error_msg: str | None = None
    audio_root: str | None = None

    def __str__(self) -> str:
        return f"{self.dataset_group}_{self.iterator_name}_{self.dataset_name}_{self.sample_idx}_{self.unit_idx}"

    def __repr__(self) -> str:
        return self.__str__()


class BaseTrainUnit(BaseModel):
    """训练单元基类"""
    unit_idx: int = Field(..., description="训练单元在单个样本中的索引")


TBaseTrainUnit = TypeVar("TBaseTrainUnit", bound=BaseTrainUnit)


class BaseTrainUnitIteratorFromStaticColumnData(ABC, Generic[TBaseStaticColumnData, TBaseTrainUnit]):
    """从静态列数据迭代出训练单元的迭代器基类"""

    def __init__(self, column_data_trace_info: ColumnDataTraceInfo, column_data: TBaseStaticColumnData, *args, **kwargs):
        self.column_data_trace_info = column_data_trace_info
        self.column_data = column_data

        if not column_data_trace_info.column_kclass == self.column_kclass():
            raise RuntimeError(
                f"column_data_trace_info.column_kclass `{column_data_trace_info.column_kclass}` 与 self.column_kclass() `{self.column_kclass()}` 不匹配")

    @classmethod
    @abstractmethod
    def column_kclass(cls) -> Type[BaseStaticColumn[TBaseStaticColumnData]]:
        """返回对应的静态列类型"""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def unit_kclass(cls) -> Type[TBaseTrainUnit]:
        """返回输出的训练单元类型"""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def iterator_name(cls) -> str:
        """返回迭代器名称"""
        raise NotImplementedError

    @abstractmethod
    def __iter__(self) -> Iterator[TBaseTrainUnit]:
        """返回迭代器自身"""
        raise NotImplementedError

    @abstractmethod
    def __next__(self) -> TBaseTrainUnit:
        """返回下一个训练单元"""
        raise NotImplementedError


class BaseTrainUnitIteratorFromDynamicColumnData(ABC, Generic[TBaseDynamicColumnData, TBaseTrainUnit]):
    """从动态列数据迭代出训练单元的迭代器基类"""

    def __init__(self, column_data_trace_info: ColumnDataTraceInfo, column_data: TBaseDynamicColumnData, *args, **kwargs):
        self.column_data_trace_info = column_data_trace_info
        self.column_data = column_data

        if not column_data_trace_info.column_kclass == self.column_kclass():
            raise RuntimeError(
                f"column_data_trace_info.column_kclass `{column_data_trace_info.column_kclass}` 与 self.column_kclass() `{self.column_kclass()}` 不匹配")

    @classmethod
    @abstractmethod
    def column_kclass(cls) -> Type[BaseDynamicColumn[TBaseDynamicColumnData]]:
        """返回对应的动态列类型"""
        raise NotImplementedError

    @classmethod
    def get_static_column_kclasses(cls) -> List[Type[BaseStaticColumn]]:
        """返回对应的静态列类型列表"""
        dynamic_column_kclass = cls.column_kclass()
        return dynamic_column_kclass.static_column_types()

    @classmethod
    @abstractmethod
    def unit_kclass(cls) -> Type[TBaseTrainUnit]:
        """返回输出的训练单元类型"""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def iterator_name(cls) -> str:
        """返回迭代器名称"""
        raise NotImplementedError

    @abstractmethod
    def __iter__(self) -> Iterator[TBaseTrainUnit]:
        """返回迭代器自身"""
        raise NotImplementedError

    @abstractmethod
    def __next__(self) -> TBaseTrainUnit:
        """返回下一个训练单元"""
        raise NotImplementedError

    # -------------------------- 通用并行处理接口 --------------------------
    @staticmethod
    def _process_one_sample(
        idx_trace: IdxTrace,
        column_data: TBaseDynamicColumnData,
        *,
        dataset_group: str,
        dataset_name: str,
        iterator_cls: Type["BaseTrainUnitIteratorFromDynamicColumnData"],
        per_unit_processor: Callable[[ColumnDataTraceInfo, TBaseTrainUnit], "TPerUnitResult"],
        per_sample_aggregator: Callable[[ColumnDataTraceInfo, List["TPerUnitResult"]], "TPerSampleResult"],
        iterator_args: Tuple[object, ...],
        iterator_kwargs: Dict[str, object],
    ) -> "TPerSampleResult":
        """
        处理单个样本：遍历该样本的所有 TrainUnit，应用 per_unit_processor，并做样本级聚合。

        注意：该函数为静态方法，便于在进程池内被安全序列化，通过 partial 绑定必要上下文后，
        作为 (idx_trace, column_data) -> TPerSampleResult 的可调用对象传入列读取器。
        """

        # 构建基础 trace 信息（unit_idx 在遍历过程中逐个补充）
        trace_info_base = ColumnDataTraceInfo(
            dataset_group=dataset_group,
            iterator_type="dynamic",
            iterator_name=iterator_cls.iterator_name(),
            column_kclass=iterator_cls.column_kclass(),
            dataset_name=dataset_name,
            usage=None,
            sample_idx=idx_trace.sample_idx,
        )

        # 逐个 TrainUnit 执行用户自定义处理
        unit_results: List["TPerUnitResult"] = []
        try:
            iterator_instance = iterator_cls(
                trace_info_base, column_data, *iterator_args, **iterator_kwargs)
            for train_unit in iterator_instance:  # type: ignore[assignment]
                trace_info_unit = trace_info_base.model_copy(
                    update={"unit_idx": train_unit.unit_idx})
                unit_result = per_unit_processor(trace_info_unit, train_unit)
                unit_results.append(unit_result)
            # 成功路径：error_msg 维持为 None
            return per_sample_aggregator(trace_info_base, unit_results)
        except Exception as exc:  # 捕获样本级异常以便统计错误率
            # 将错误信息写入 trace，聚合时据此标记错误样本
            trace_info_base.error_msg = str(exc)
            return per_sample_aggregator(trace_info_base, [])

    @classmethod
    def pick_all_samples_with_custom_process_func_from_iterator(
        cls: Type["BaseTrainUnitIteratorFromDynamicColumnData"],
        dataset_group: str,
        dataset_name: str,
        per_unit_processor: Callable[[ColumnDataTraceInfo, TBaseTrainUnit], "TPerUnitResult"],
        per_sample_aggregator: Callable[[ColumnDataTraceInfo, List["TPerUnitResult"]], "TPerSampleResult"],
        *iterator_args: object,
        num_workers: int = 32,
        **iterator_kwargs: object,
    ) -> List["TPerSampleResult"]:
        """
        基于当前迭代器类，通用地对指定数据集进行“全量并行读取 + 样本内遍历 TrainUnit + 自定义处理 + 样本级聚合”的处理。

        使用方式：用户仅需提供两个函数：
        - per_unit_processor: 处理单个 TrainUnit 的函数；
        - per_sample_aggregator: 将一个样本内所有 TrainUnit 处理结果聚合为单个返回对象的函数。

        迭代器构造参数通过 *iterator_args 与 **iterator_kwargs 透传到迭代器 __init__。
        内部并行读取依赖 BaseDynamicColumn.pick_all_samples_with_custom_process_func。
        """
        # type: ignore[type-arg]
        dynamic_column_kclass: Type[BaseDynamicColumn[TBaseDynamicColumnData]] = cls.column_kclass(
        )
        dynamic_column = dynamic_column_kclass(dataset_name)

        process_func = functools.partial(
            cls._process_one_sample,
            dataset_group=dataset_group,
            dataset_name=dataset_name,
            iterator_cls=cls,
            per_unit_processor=per_unit_processor,
            per_sample_aggregator=per_sample_aggregator,
            iterator_args=tuple(iterator_args),
            iterator_kwargs=dict(iterator_kwargs),
        )

        return dynamic_column.pick_all_samples_with_custom_process_func(process_func, num_workers=num_workers)

    @classmethod
    def pick_random_samples_with_custom_process_func_from_iterator(
        cls: Type["BaseTrainUnitIteratorFromDynamicColumnData"],
        dataset_group: str,
        dataset_name: str,
        num_samples: int,
        per_unit_processor: Callable[[ColumnDataTraceInfo, TBaseTrainUnit], "TPerUnitResult"],
        per_sample_aggregator: Callable[[ColumnDataTraceInfo, List["TPerUnitResult"]], "TPerSampleResult"],
        *iterator_args: object,
        num_workers: int = 32,
        **iterator_kwargs: object,
    ) -> List["TPerSampleResult"]:
        """
        随机抽取若干样本，并行读取并对每个样本执行自定义处理与聚合。
        内部依赖 BaseDynamicColumn.pick_random_samples_with_custom_process_func_from_column_data。
        """

        # type: ignore[type-arg]
        dynamic_column_kclass: Type[BaseDynamicColumn[TBaseDynamicColumnData]] = cls.column_kclass(
        )
        dynamic_column = dynamic_column_kclass(dataset_name)

        process_func = functools.partial(
            cls._process_one_sample,
            dataset_group=dataset_group,
            dataset_name=dataset_name,
            iterator_cls=cls,
            per_unit_processor=per_unit_processor,
            per_sample_aggregator=per_sample_aggregator,
            iterator_args=tuple(iterator_args),
            iterator_kwargs=dict(iterator_kwargs),
        )

        return dynamic_column.pick_random_samples_with_custom_process_func_from_column_data(
            num_samples=num_samples,
            process_func=process_func,
            num_workers=num_workers,
        )

    @classmethod
    def pick_multi_samples_with_custom_process_func_from_iterator(
        cls: Type["BaseTrainUnitIteratorFromDynamicColumnData"],
        dataset_group: str,
        dataset_name: str,
        sample_idxs: List[int],
        per_unit_processor: Callable[[ColumnDataTraceInfo, TBaseTrainUnit], "TPerUnitResult"],
        per_sample_aggregator: Callable[[ColumnDataTraceInfo, List["TPerUnitResult"]], "TPerSampleResult"],
        *iterator_args: object,
        num_workers: int = 32,
        **iterator_kwargs: object,
    ) -> List["TPerSampleResult"]:
        """
        指定样本索引列表，进行并行读取与自定义处理。
        内部依赖 BaseDynamicColumn.pick_multi_samples_with_custom_process_func_from_column_data。
        """

        dynamic_column_kclass: Type[BaseDynamicColumn[TBaseDynamicColumnData]] = cls.column_kclass(
        )
        dynamic_column = dynamic_column_kclass(dataset_name)

        process_func = functools.partial(
            cls._process_one_sample,
            dataset_group=dataset_group,
            dataset_name=dataset_name,
            iterator_cls=cls,
            per_unit_processor=per_unit_processor,
            per_sample_aggregator=per_sample_aggregator,
            iterator_args=tuple(iterator_args),
            iterator_kwargs=dict(iterator_kwargs),
        )

        return dynamic_column.pick_multi_samples_with_custom_process_func_from_column_data(
            sample_idxs=sample_idxs,
            process_func=process_func,
            num_workers=num_workers,
        )


# 泛型返回类型定义（方法级别使用）
TPerUnitResult = TypeVar("TPerUnitResult")
TPerSampleResult = TypeVar("TPerSampleResult")
