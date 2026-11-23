#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_engine.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-21
描述:
    [重构后]
    提供 OperatorBenchmarkLoader 类，其唯一职责是在系统启动时，
    从 `conversion_paths.json` 文件中加载由 benchmark 系统生成的
    算子性能数据，并将其注入到各个算子类中。

    这使得每个算子都具备了自我优化的能力，能够在执行时选择
    性能最佳的内部实现。
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import (Any, Callable, Dict, List, Set, Tuple, Type, TypeVar, cast)
from enum import Enum
import inspect

from modelbest_audio_dataset.utils.singleton import SingletonMeta
from modelbest_audio_dataset.utils.audio.internal.benchmark.config_schema import PerformanceModel
from modelbest_audio_dataset.utils.audio.internal.operators.base import ProcessOperator


class OperatorBenchmarkLoader(metaclass=SingletonMeta):
    """
    一个单例加载器，负责在启动时加载算子的基准测试数据。
    """

    def __init__(self) -> None:
        self._load_performance_model()

    def _load_performance_model(self) -> None:
        """从 JSON 文件加载性能模型。"""
        config_path = Path(__file__).parent / "performance_model.json"
        if not config_path.exists():
            print(
                f"⚠️ [Warning] Performance model file not found at {config_path}. "
                "The system will work, but all operators will use their default backend. "
                "Please run 'build_performance_model.py' to generate it for optimal performance."
            )
            return

        print(f"--- Loading operator performance model from {config_path} ---")
        with open(config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        try:
            performance_model = PerformanceModel.model_validate(data)
            self.load_operator_benchmark_data(performance_model.operators)
        except Exception as e:
            print(f"Error loading or validating performance model: {e}")

    def load_operator_benchmark_data(self, benchmark_data: Dict[str, Dict[str, Any]]):
        """加载算子的 benchmark 数据，并分发给各个算子类。"""

        all_operators: Dict[str, Type[ProcessOperator]] = {}

        def find_subclasses(cls: Type[ProcessOperator]):
            for subclass in cls.__subclasses__():
                if not inspect.isabstract(subclass):
                    all_operators[subclass.__name__] = subclass
                find_subclasses(subclass)

        find_subclasses(ProcessOperator)

        for op_name, impl_data in benchmark_data.items():
            op_class = all_operators.get(op_name)
            if op_class:
                # The data from model_validate is already a dict of ImplementationPerformance objects
                op_class.load_benchmark_data(impl_data)
                print(f"  - Loaded benchmark data for operator: {op_name}")
            else:
                print(
                    f"  - [Warning] Operator '{op_name}' from performance model not found in the current codebase.")


# 全局实例，系统其他部分可以通过导入此实例来确保 benchmark 数据被加载。
operator_benchmark_loader = OperatorBenchmarkLoader()
