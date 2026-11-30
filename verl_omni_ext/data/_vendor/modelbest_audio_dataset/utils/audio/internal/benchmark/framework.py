#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_benchmark_framework.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-08-07
描述: 一个以实验为核心、通用的音频处理基准测试框架。
"""
from __future__ import annotations

import tempfile
import time
from abc import ABC, abstractmethod
from enum import Enum, auto
from pathlib import Path
from statistics import mean, stdev
from typing import (Any, Callable, Dict, Generic, List, Optional, Protocol,
                    Type, TypeVar, cast)

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from modelbest_audio_dataset.utils.audio.internal.operators.noise_generator import (
    create_random_audio_bytes, create_random_wav_bytes)
from modelbest_audio_dataset.utils.audio.schema import AudioFormat, AudioInfo
from modelbest_audio_dataset.utils.fix_matplotlib_chinese_font import \
    get_chinese_font_properties

# ------------------------- 0. 泛型与协议定义 -------------------------

TDataPoint = TypeVar("TDataPoint")
TRunResult = TypeVar("TRunResult")
TInput = TypeVar("TInput")
TTargetFunc = TypeVar("TTargetFunc", bound=Callable[..., Any])


class Benchmarkable(Protocol):
    """一个协议，用于描述被 `@benchmark` 装饰过的函数。"""
    _benchmark_target: "BenchmarkTarget"
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


# ------------------------- 1. @benchmark 装饰器与内部实现 -------------------------

class BenchmarkTarget(Generic[TDataPoint, TRunResult], ABC):
    """测试目标的抽象基类 (内部使用)。"""
    @abstractmethod
    def name(self) -> str: ...
    def setup(self, data_point: TDataPoint) -> None: ...
    @abstractmethod
    def run(self) -> TRunResult: ...
    def teardown(self) -> None: ...


class _FunctionBenchmarkTarget(BenchmarkTarget[Any, TRunResult]):
    """将一个普通函数包装成 BenchmarkTarget 的内部类。"""

    def __init__(self, func: Callable[[Any], TRunResult], name: str, input_type: Type[Any]):
        self._func = func
        self._name = name
        self._input_type = input_type
        self._prepared_input: Any = None

    def name(self) -> str:
        return self._name

    def setup(self, data_point: Any) -> None:
        if self._input_type == Path and isinstance(data_point, Path):
            self._prepared_input = data_point
        elif self._input_type == bytes and isinstance(data_point, Path):
            self._prepared_input = data_point.read_bytes()
        elif self._input_type == bytes and isinstance(data_point, bytes):
            self._prepared_input = data_point
        else:
            raise TypeError(
                f"不支持从 {type(data_point)} 到 {self._input_type} 的数据转换 (测试目标: '{self.name()}')")

    def run(self) -> TRunResult:
        if self._prepared_input is None:
            raise RuntimeError("输入数据未准备好。必须先调用 setup()。")
        return self._func(self._prepared_input)

    def teardown(self) -> None:
        self._prepared_input = None


def benchmark(name: str, input_type: Type[TInput]) -> Callable[[TTargetFunc], Benchmarkable]:
    """装饰器：将一个函数标记为基准测试目标。"""
    def wrapper(func: TTargetFunc) -> Benchmarkable:
        target_instance = _FunctionBenchmarkTarget(
            func=func, name=name, input_type=input_type)
        setattr(func, "_benchmark_target", target_instance)
        return cast(Benchmarkable, func)
    return wrapper


# ------------------------- 2. 核心配置数据结构 -------------------------

class ExperimentParam(BaseModel):
    """定义一个独立的实验参数集。"""
    model_config = ConfigDict(frozen=True)
    duration_s: float = Field(1.0, description="音频时长（秒）。")
    sample_rate: int = Field(16000, description="采样率 (Hz)。")
    channels: int = Field(1, description="声道数。")
    format: AudioFormat = Field(AudioFormat.WAV, description="生成的音频格式。")
    bitrate: Optional[str] = Field(None, description="比特率，主要用于MP3等压缩格式。")
    description: Optional[str] = Field(None, description="此参数集的简短描述。")

    @model_validator(mode="after")
    def set_description_if_empty(self) -> "ExperimentParam":
        if not getattr(self, 'description', None):
            base_desc = f"{self.duration_s}s_{self.format.value}"
            if self.bitrate:
                base_desc += f"_{self.bitrate}"
            object.__setattr__(self, "description", base_desc)
        return self

    def to_dict_for_audio_create(self) -> Dict[str, Any]:
        params = {
            "duration": self.duration_s,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "format": self.format,
        }
        if self.bitrate:
            params["bitrate"] = self.bitrate
        return params

    def get_ground_truth(self) -> AudioInfo:
        return AudioInfo(sample_rate=self.sample_rate, channels=self.channels,
                         duration_s=self.duration_s, format=self.format)


class BenchmarkRunnerConfig(BaseModel):
    """配置测试执行器的行为。"""
    samples_per_param: int = Field(10, description="每个参数集下的样本数。")
    warmup_runs: int = Field(1, description="预热轮次。")
    generate_plot: bool = Field(False, description="是否生成图表。")
    plot_output_path: Optional[str] = Field(None, description="图表输出路径。")
    validate_correctness: bool = Field(True, description="是否进行正确性校验。")

# ------------------------- 3. 内部执行逻辑 -------------------------


class ExperimentResult(BaseModel):
    """存储单个测试目标在一个实验参数集下的所有计时结果和校验失败信息。"""
    param_description: str
    param_duration_s: float
    target_name: str
    timings: List[float] = Field(default_factory=list)
    validation_failures: List[Dict[str, str]] = Field(default_factory=list)


class ExperimentRunner:
    """执行整个基准测试实验的内部核心类。"""

    def __init__(self, targets: List[BenchmarkTarget], params: List[ExperimentParam],
                 config: BenchmarkRunnerConfig, data_source_type: DataSourceType):
        self.targets = targets
        self.params = params
        self.config = config
        self.data_source_type = data_source_type
        self.results: Dict[str, Dict[str, ExperimentResult]] = {}

    def run(self) -> List[ExperimentResult]:
        print("\n--- 开始基准测试实验 ---")
        print(f"测试目标: {[t.name() for t in self.targets]}")
        print(f"实验参数点: {len(self.params)} 个")
        print(f"每个参数点样本数: {self.config.samples_per_param}")
        print(f"预热轮次: {self.config.warmup_runs}")
        print(f"正确性校验: {'开启' if self.config.validate_correctness else '关闭'}")
        print("-" * 20)

        if self.config.warmup_runs > 0:
            self._warmup_process()

        for param in self.params:
            print(f"\n[实验参数: {param.description}]")
            with tempfile.TemporaryDirectory() as temp_dir:
                data_points = self._prepare_data(param, Path(temp_dir))
                for target in self.targets:
                    self._run_target_on_samples(target, data_points, param)
        return self._flatten_results()

    def _warmup_process(self):
        print("\n[预热阶段...]")
        formats_to_warmup = sorted(
            list(set(p.format for p in self.params)), key=lambda f: f.value)
        if not formats_to_warmup:
            print("  没有可用的实验参数，跳过预热。")
            return

        with tempfile.TemporaryDirectory() as temp_dir:
            warmup_data_points = []
            for audio_format in formats_to_warmup:
                param_kwargs = {
                    "duration_s": 0.01,
                    "sample_rate": 16000,
                    "channels": 1,
                    "format": audio_format,
                }
                if audio_format == AudioFormat.MP3:
                    param_kwargs["bitrate"] = "192k"
                    param_kwargs["sample_rate"] = 44100
                    param_kwargs["channels"] = 2

                warmup_param = ExperimentParam(**param_kwargs)
                path = Path(temp_dir) / f"warmup.{audio_format.value}"
                try:
                    path.write_bytes(create_random_audio_bytes(
                        **warmup_param.to_dict_for_audio_create()))
                    warmup_data_points.append(path)
                except Exception:
                    # Skip unsupported formats during warmup generation
                    continue

            for i in range(self.config.warmup_runs):
                print(f"  预热轮次 {i + 1}/{self.config.warmup_runs}...")
                for target in self.targets:
                    # For each target, try running it with each type of warmup data.
                    # We expect it to fail for incompatible formats. We suppress exceptions.
                    # The goal is simply to ensure the target's code path is executed at least once
                    # with some valid data.
                    for data_point in warmup_data_points:
                        try:
                            target.setup(data_point)
                            target.run()
                        except Exception:
                            # It's expected to fail if the format is incompatible.
                            # We don't need to report this during warmup.
                            pass
                        finally:
                            target.teardown()
        print("[预热完成]")

    def _prepare_data(self, param: ExperimentParam, temp_dir: Path) -> List[Any]:
        args = param.to_dict_for_audio_create()
        paths = []
        for i in range(self.config.samples_per_param):
            # 使用 param.format.value 作为文件扩展名
            path = temp_dir / f"sample_{i}.{param.format.value}"
            path.write_bytes(create_random_audio_bytes(**args))
            paths.append(path)
        return paths

    def _run_target_on_samples(self, target: BenchmarkTarget, data_points: List[Any], param: ExperimentParam):
        assert param.description is not None
        if param.description not in self.results:
            self.results[param.description] = {}
        if target.name() not in self.results[param.description]:
            self.results[param.description][target.name()] = ExperimentResult(
                param_description=param.description, param_duration_s=param.duration_s, target_name=target.name())

        gt = param.get_ground_truth()
        for data_point in data_points:
            try:
                target.setup(data_point)
                start_time = time.perf_counter()
                result = target.run()
                end_time = time.perf_counter()
                self.results[param.description][target.name()].timings.append(
                    end_time - start_time)
                if self.config.validate_correctness:
                    if isinstance(result, AudioInfo):
                        mismatches = result.compare(gt)
                        if mismatches:
                            self.results[param.description][target.name(
                            )].validation_failures.append(mismatches)
                    else:
                        self.results[param.description][target.name()].validation_failures.append(
                            {"framework_error": f"Expected AudioInfo, got {type(result)}"})
            except Exception as e:
                print(f"  - {target.name():<30}: 在样本上测试失败 - {e}")
                self.results[param.description][target.name()].validation_failures.append({
                    "execution_error": str(e)})
            finally:
                target.teardown()

    def _flatten_results(self) -> List[ExperimentResult]:
        return [res for param_res in self.results.values() for res in param_res.values()]

# ------------------------- 4. 报告器 -------------------------


class ValidationReporter:
    """报告正确性校验的详细失败信息。"""

    def report(self, results: List[ExperimentResult]):
        """如果存在校验失败，则打印详细报告。"""
        has_any_failures = any(r.validation_failures for r in results)
        if not has_any_failures:
            return

        print("\n\n--- 正确性校验失败详情 ---")
        for result in results:
            if result.validation_failures:
                print(
                    f"\n❌ 测试 '{result.target_name}' 在参数 '{result.param_description}' 下失败:")
                # 为了简洁，只显示前5个失败样本的详情
                for i, failure in enumerate(result.validation_failures[:5]):
                    print(f"  - 样本 {i+1} 差异: {failure}")
                if len(result.validation_failures) > 5:
                    print(
                        f"  ... (及其他 {len(result.validation_failures) - 5} 个失败)")


class PlotReporter:
    """将实验结果以折线图形式进行可视化。"""

    def __init__(self):
        self.font_prop = get_chinese_font_properties()

    def report(self, results: List[ExperimentResult], output_path: str):
        if not results:
            return
        target_names = sorted(list(set(r.target_name for r in results)))
        results.sort(key=lambda r: r.param_duration_s)
        durations = sorted(list(set(r.param_duration_s for r in results)))
        report_data: Dict[str, Dict[float, ExperimentResult]] = {}
        for r in results:
            report_data.setdefault(r.target_name, {})[r.param_duration_s] = r

        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))
        for target_name in target_names:
            means_list, stds_list = [], []
            for dur in durations:
                res = report_data.get(target_name, {}).get(dur)
                if res and res.timings:
                    means_list.append(mean(res.timings) * 1000)
                    stds_list.append(stdev(res.timings) *
                                     1000 if len(res.timings) > 1 else 0)
                else:
                    means_list.append(np.nan)
                    stds_list.append(np.nan)

            means = np.array(means_list)
            stds = np.array(stds_list)
            line, = ax.plot(durations, means, marker='o',
                            linestyle='-', label=target_name)
            ax.fill_between(durations, means - stds, means +
                            stds, color=line.get_color(), alpha=0.15)

            last_valid_idx = np.where(~np.isnan(means))[
                0][-1] if not np.all(np.isnan(means)) else -1
            if last_valid_idx != -1:
                ax.text(durations[last_valid_idx] * 1.1, means[last_valid_idx], target_name,
                        color=line.get_color(), verticalalignment='center', fontweight='bold', fontproperties=self.font_prop)

        ax.set_xlabel('音频时长 (秒)', fontweight='bold',
                      fontproperties=self.font_prop)
        ax.set_ylabel('平均耗时 (毫秒)', fontweight='bold',
                      fontproperties=self.font_prop)
        ax.set_title('实验性能对比图', fontweight='bold', fontsize=16,
                     fontproperties=self.font_prop)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, which="both", ls="--")
        fig.tight_layout()
        plt.savefig(output_path, dpi=300)
        print(
            f"\n📈 性能对比图已保存至: {output_path}")


class ConsoleReporter:
    """将实验结果以格式化的表格形式打印到控制台。"""

    def report(self, results: List[ExperimentResult], config: Optional[BenchmarkRunnerConfig] = None):
        if not results:
            return
        target_names = sorted(list(set(r.target_name for r in results)))
        param_keys = {r.param_description: r.param_duration_s for r in results}
        param_descs = sorted(list(param_keys.keys()),
                             key=lambda d: param_keys[d])
        report_data: Dict[str, Dict[str, ExperimentResult]] = {}
        for r in results:
            report_data.setdefault(r.param_description, {})[r.target_name] = r

        header = f"| {'实验参数':<20} |" + \
            "".join(f" {name:<25} |" for name in target_names)
        sep = "-" * len(header)
        print("\n\n--- 实验性能总结 (平均耗时 ± 标准差 - 毫秒) ---")
        print(sep), print(header), print(sep)
        for desc in param_descs:
            row = f"| {desc:<20} |"
            for name in target_names:
                res = report_data.get(desc, {}).get(name)
                if res and res.timings:
                    fail_indicator = "❌" if res.validation_failures else ""
                    mean_ms = mean(res.timings) * 1000
                    stdev_ms = stdev(res.timings) * \
                        1000 if len(res.timings) > 1 else 0
                    cell = f"{mean_ms:9.3f} ± {stdev_ms:8.3f}{fail_indicator}"
                    row += f" {cell:<25} |"
                else:
                    row += f" {'N/A':<25} |"
            print(row)
        print(sep)

        if config and config.validate_correctness:
            has_failures = any(r.validation_failures for r in results)
            if has_failures:
                print("提示: ❌ 表示在该测试参数下存在正确性校验失败。详情请见下方报告。")
            else:
                print("✅ 所有测试均通过正确性校验。")


# ------------------------- 5. 高级封装函数 -------------------------


class DataSourceType(Enum):
    """定义了基准测试所用数据源的类型。"""
    TEMP_FILE = auto()
    IN_MEMORY = auto()


def run_benchmark_experiment(*, targets: List[Benchmarkable], params: List[ExperimentParam],
                             config: BenchmarkRunnerConfig, data_source_type: DataSourceType = DataSourceType.TEMP_FILE,
                             reporter: ConsoleReporter = ConsoleReporter()):
    """高级函数：执行一个完整的基准测试实验。"""
    internal_targets = [getattr(t, "_benchmark_target") for t in targets]
    runner = ExperimentRunner(targets=internal_targets, params=params,
                              config=config, data_source_type=data_source_type)
    results = runner.run()
    reporter.report(results, config=config)

    if config.validate_correctness:
        ValidationReporter().report(results)

    if config.generate_plot:
        plot_reporter = PlotReporter()
        output_path = config.plot_output_path or f"benchmark_plot_{int(time.time())}.png"
        plot_reporter.report(results, output_path)
