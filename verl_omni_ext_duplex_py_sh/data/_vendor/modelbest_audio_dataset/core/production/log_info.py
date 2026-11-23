#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: log_info.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-14
创建时间: 21:18:58
描述: 定义处理器日志信息类

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, TypeVar, Generic, Dict, Any
from typing_extensions import Self
from abc import ABC, abstractmethod
import time
import copy
TOutput = TypeVar('TOutput')


class BaseLogMetric(ABC):
    """日志度量基类"""

    def __init__(self, name: str, value: float):
        self.name = name
        self.value = value
        self.start_time = time.time()

    @abstractmethod
    def update(self, value: float) -> None:
        """更新度量值"""
        pass

    @abstractmethod
    def merge(self, other: 'BaseLogMetric') -> None:
        """合并另一个度量对象"""
        pass

    @abstractmethod
    def get_display_value(self) -> float:
        """获取用于显示的值"""
        pass

    @abstractmethod
    def get_display_name(self) -> str:
        """获取用于显示的名称"""
        pass


class MetricAve(BaseLogMetric):
    """平均值度量"""

    def __init__(self, name: str, value: float):
        super().__init__(name, value)
        self.count = 1
        self.total = value

    def update(self, value: float) -> None:
        self.count += 1
        self.total += value

    def merge(self, other: BaseLogMetric) -> None:
        if not isinstance(other, MetricAve):
            raise TypeError(f"Cannot merge {type(other)} with MetricAve")
        self.count += other.count  # type: ignore
        self.total += other.total  # type: ignore

    def get_display_value(self) -> float:
        return self.total / self.count if self.count > 0 else 0.0

    def get_display_name(self) -> str:
        return f"{self.name}_ave"


class MetricRate(BaseLogMetric):
    """速率度量"""

    def __init__(self, name: str, value: float):
        super().__init__(name, value)
        self.total = value

    def update(self, value: float) -> None:
        self.total += value

    def merge(self, other: BaseLogMetric) -> None:
        if not isinstance(other, MetricRate):
            raise TypeError(f"Cannot merge {type(other)} with MetricRate")
        self.total += other.total  # type: ignore
        self.start_time = min(
            self.start_time, other.start_time)  # type: ignore

    def get_display_value(self) -> float:
        elapsed_time = time.time() - self.start_time
        return self.total / elapsed_time if elapsed_time > 0 else 0.0

    def get_display_name(self) -> str:
        return f"{self.name}_rate"


class MetricSum(BaseLogMetric):
    """求和度量"""

    def __init__(self, name: str, value: float):
        super().__init__(name, value)
        self.total = value

    def update(self, value: float) -> None:
        self.total += value

    def merge(self, other: BaseLogMetric) -> None:
        if not isinstance(other, MetricSum):
            raise TypeError(f"Cannot merge {type(other)} with MetricSum")
        self.total += other.total  # type: ignore

    def get_display_value(self) -> float:
        return self.total

    def get_display_name(self) -> str:
        return f"{self.name}_sum"


@dataclass
class ErrorForLog:
    key: str
    msg: str


class MostFreqErrorsCollector:
    """最频繁错误度量"""

    @dataclass
    class _ErrorStat:
        key: str
        count: int
        recent_msg: str

    def __init__(self, top_k: int = 3) -> None:
        self.errors_cache: Dict[str, MostFreqErrorsCollector._ErrorStat] = {}
        self.top_k = top_k

    def has_error_to_display(self) -> bool:
        """是否有错误需要显示"""
        return len(self.errors_cache) > 0

    def merge(self, other: Self) -> Self:
        """合并另一个错误收集器, recent_msg 取最新的"""
        for key, stat in other.errors_cache.items():
            if key in self.errors_cache:
                self.errors_cache[key].count += stat.count
                self.errors_cache[key].recent_msg = stat.recent_msg
            else:
                self.errors_cache[key] = stat
        return self

    def add_error(self, error: ErrorForLog) -> None:
        if error.key not in self.errors_cache:
            self.errors_cache[error.key] = MostFreqErrorsCollector._ErrorStat(
                key=error.key,
                count=0,
                recent_msg=error.msg
            )
        self.errors_cache[error.key].count += 1
        self.errors_cache[error.key].recent_msg = error.msg

    def show_top_k_errors(self, top_k: int = 3) -> str:
        sorted_errors = sorted(
            self.errors_cache.values(), key=lambda x: x.count, reverse=True)
        return "\n".join(
            f"{error.key}: {error.count} times, recent msg: {error.recent_msg}"
            for error in sorted_errors[:top_k]
        )


@dataclass
class LogInfo:
    """处理器日志信息类，用于记录处理过程中的统计信息"""
    metrics: Dict[str, BaseLogMetric] = field(default_factory=dict)
    errors_collector: MostFreqErrorsCollector = field(
        default_factory=MostFreqErrorsCollector)

    def deepcopy(self) -> "LogInfo":
        """深拷贝"""
        return copy.deepcopy(self)

    @classmethod
    def empty(cls) -> "LogInfo":
        """创建一个空的日志信息对象"""
        return cls()

    def add_metrics_many_times(self, metric: BaseLogMetric, times: int) -> None:
        """添加一个度量多次"""
        for _ in range(times):
            self.add_metric(metric)

    def add_metric(self, metric: BaseLogMetric) -> None:
        """添加一个度量"""
        key = metric.get_display_name()
        if key in self.metrics:
            self.metrics[key].merge(metric)
        else:
            self.metrics[key] = metric

    def add_error(self, error_key: str, error_msg: str) -> None:
        """添加一个错误"""
        error_msg = error_msg[:1000]
        self.errors_collector.add_error(ErrorForLog(error_key, error_msg))

    def merge(self, other: Self) -> Self:
        """支持LogInfo对象相加，用于累计统计"""
        if not isinstance(other, LogInfo):
            raise TypeError(
                f"unsupported operand type(s) for +: '{type(self)}' and '{type(other)}'")

        result = self.__class__()
        # 合并所有度量
        all_keys = set(self.metrics.keys()) | set(other.metrics.keys())

        for key in all_keys:
            if key in self.metrics and key in other.metrics:
                # 两边都有，需要合并
                metric = self.metrics[key]
                metric.merge(other.metrics[key])
                result.metrics[key] = metric
            elif key in self.metrics:
                # 只在self中有
                result.metrics[key] = self.metrics[key]
            else:
                # 只在other中有
                result.metrics[key] = other.metrics[key]
        result.errors_collector = self.errors_collector.merge(
            other.errors_collector)
        return result

    def get_display_items(self) -> Dict[str, float]:
        """获取所有用于显示的度量值"""
        return {metric.get_display_name(): metric.get_display_value()
                for metric in self.metrics.values()}

    def get_display_errors(self) -> str:
        """获取所有用于显示的错误"""
        return self.errors_collector.show_top_k_errors()

    def has_error_to_display(self) -> bool:
        """是否有错误需要显示"""
        return self.errors_collector.has_error_to_display()


@dataclass
class OutputWithLog(Generic[TOutput]):
    """包装输出和日志信息的类"""
    output: TOutput
    log_info: LogInfo
