#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: benchmark_and_build_paths.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-22
描述: 用于运行音频转换基准测试并构建最优转换路径配置的离线脚本。
"""
from __future__ import annotations
import itertools
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple, Type, Generator
import inspect
import importlib
import pkgutil

import numpy as np
import torch
from pydub import AudioSegment

import modelbest_audio_dataset.utils.audio.internal.operators as operators_package
from modelbest_audio_dataset.utils.audio.internal.operators.base import ProcessOperator
from modelbest_audio_dataset.utils.audio.internal.datatypes.carriers import (
    NpArrayCarrier, PydubSegmentCarrier,
    TensorCarrier, WavBytesCarrier,
    AnyAudioBytesCarrier,
)
from modelbest_audio_dataset.utils.audio.internal.datatypes.base import BaseCarrier
from modelbest_audio_dataset.utils.audio.internal.operators.noise_generator import create_mp3_bytes, create_wav_bytes
from modelbest_audio_dataset.utils.audio.internal.benchmark.config_schema import (
    PerformanceModel,
    ImplementationPerformance,
    PerformancePoint,
)
from modelbest_audio_dataset.utils.audio.schema import AudioNpArray, AudioTensor


def discover_operators_and_implementations() -> Dict[Type[ProcessOperator], List[str]]:
    """
    通过扫描 operators 包来动态发现所有算子及其实现。
    """
    print("--- Discovering operators and implementations ---")

    package = operators_package
    for _, module_name, _ in pkgutil.walk_packages(package.__path__, package.__name__ + '.'):
        try:
            importlib.import_module(module_name)
        except Exception as e:
            print(f"  - [Warning] Could not import module {module_name}: {e}")

    all_operators: List[Type[ProcessOperator]] = []

    def find_subclasses(cls: Type[ProcessOperator]):
        for subclass in cls.__subclasses__():
            if not inspect.isabstract(subclass):
                all_operators.append(subclass)
            find_subclasses(subclass)
    find_subclasses(ProcessOperator)

    discovered = {
        op_class: [impl.__name__ for impl in op_class._implementations]
        for op_class in all_operators
        if op_class._implementations
    }

    for op, impl_names in discovered.items():
        print(
            f"  - Discovered Operator '{op.__name__}' with implementations: {impl_names}")

    return discovered


class BenchmarkRunner:
    """封装了基准测试的逻辑。"""

    def __init__(self, operators: Dict[Type[ProcessOperator], List[str]]):
        self._operators = operators

    def _generate_test_data(self, context: Dict[str, Any]) -> Dict[Type[BaseCarrier], BaseCarrier]:
        """为基准测试生成各种格式的音频数据。"""
        duration = context.get('duration_s', 1)
        sr = context.get('sr', 16000)
        channels = context.get('channels', 1)

        print(
            f"[Data Gen] Creating data for context: {context}...")
        num_samples = sr * duration
        shape = (num_samples, channels) if channels > 1 else (num_samples,)
        samples_int16 = (np.random.randn(*shape) * 10000).astype(np.int16)

        wav_bytes = create_wav_bytes(
            samples_int16, sr, channels=channels, bit_depth=16)

        mp3_bytes = create_mp3_bytes(
            samples_int16[:, 0] if channels > 1 else samples_int16, sr, channels=1)

        tensor_data = samples_int16.astype(np.float32) / 32768.0
        if tensor_data.ndim == 1:
            tensor_data = tensor_data.reshape(1, -1)
        else:
            tensor_data = tensor_data.T
        tensor = torch.from_numpy(tensor_data)

        pydub_segment = AudioSegment(
            wav_bytes, sample_width=2, frame_rate=sr, channels=channels)

        return {
            WavBytesCarrier: WavBytesCarrier(data=wav_bytes),
            AnyAudioBytesCarrier: AnyAudioBytesCarrier(data=mp3_bytes),
            TensorCarrier: TensorCarrier(data=AudioTensor(data=tensor, sr=sr)),
            NpArrayCarrier: NpArrayCarrier(data=AudioNpArray(data=tensor.numpy(), sr=sr)),
            PydubSegmentCarrier: PydubSegmentCarrier(data=pydub_segment),
        }

    def run_all_benchmarks(
        self,
        contexts: List[Dict[str, Any]],
        num_runs: int = 5
    ) -> PerformanceModel:
        """
        对所有发现的算子及其实现进行基准测试，并返回性能模型。
        """
        print("\n--- Starting Unified Operator Benchmark ---")
        model = PerformanceModel()

        for op_class, impl_names in self._operators.items():
            op_name = op_class.__name__
            model.operators[op_name] = {}

            for context in contexts:
                test_data_cache = self._generate_test_data(context)

                # Infer source carrier type
                first_impl_method = getattr(op_class, impl_names[0])
                sig = inspect.signature(first_impl_method)
                source_carrier_type = list(sig.parameters.values())[
                    1].annotation

                if source_carrier_type not in test_data_cache:
                    print(
                        f"Skipping {op_name} for context {context}: no test data for source type {source_carrier_type.__name__}")
                    continue

                source_carrier = test_data_cache[source_carrier_type]

                for impl_name in impl_names:
                    print(
                        f"  Benchmarking: {op_name} ({impl_name}) with context {context}")

                    instance = op_class()
                    impl_method = getattr(instance, impl_name)

                    # operator-specific kwargs
                    kwargs = dict(context.get('kwargs', {}))
                    try:
                        if op_name in ("ResampleTensorOperator", "ResampleNpArrayOperator"):
                            cur_sr = int(context.get('sr', 16000))
                            target_sr = 48000 if cur_sr == 16000 else 16000
                            kwargs["target_sr"] = target_sr
                    except Exception:
                        kwargs = dict(context.get('kwargs', {}))

                    run_times = []
                    for i in range(num_runs + 1):  # +1 for warm-up
                        start_time = time.perf_counter()
                        _ = impl_method(source_carrier, **kwargs)
                        end_time = time.perf_counter()
                        if i > 0:
                            run_times.append(end_time - start_time)

                    mean_time = np.mean(run_times)
                    cost = mean_time / context.get('duration_s', 1)

                    point = PerformancePoint(context=context, cost=cost)

                    if impl_name not in model.operators[op_name]:
                        model.operators[op_name][impl_name] = ImplementationPerformance(
                        )

                    model.operators[op_name][impl_name].performance_points.append(
                        point)

        return model


def build_and_save_performance_model(output_path: str | Path):
    """
    主函数：发现算子，运行基准测试，并将性能模型保存到文件。
    """
    operators = discover_operators_and_implementations()

    # Define the Grid Search space for benchmarking contexts
    param_grid = {
        'duration_s': [1, 10, 60],
        'channels': [1, 2],
        'sr': [16000, 48000]
    }

    # Generate all combinations of contexts
    keys, values = zip(*param_grid.items())
    benchmark_contexts = [dict(zip(keys, v))
                          for v in itertools.product(*values)]

    runner = BenchmarkRunner(operators)
    performance_model = runner.run_all_benchmarks(contexts=benchmark_contexts)

    print(f"\n--- Saving Performance Model to {output_path} ---")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(performance_model.model_dump_json(indent=2))
    print("✅ Performance model saved successfully.")


if __name__ == "__main__":
    config_file_path = Path(__file__).parent / "performance_model.json"
    build_and_save_performance_model(config_file_path)
