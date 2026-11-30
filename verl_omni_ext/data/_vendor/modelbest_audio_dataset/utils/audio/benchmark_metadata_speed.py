#!/usr/bin/env python
"""
脚本名称: benchmark_metadata_speed.py
日期: 2025-08-07
作者: Weiyue Sun

功能描述:
    对比不同方法提取各种音频格式（如 WAV, MP3）元数据的速度和正确性。

使用示例:
    # 测试所有支持格式的速度和正确性
    python scripts/benchmark_metadata_speed.py

    # 仅测试 WAV 格式
    python scripts/benchmark_metadata_speed.py --formats wav

    # 测试 MP3 格式，并指定比特率
    python scripts/benchmark_metadata_speed.py --formats mp3 --mp3-bitrate 320k
"""
from __future__ import annotations
import argparse
import io
import time
from pathlib import Path
from typing import List

from modelbest_audio_dataset.utils.audio.internal.benchmark.framework import (
    BenchmarkRunnerConfig, ExperimentParam, benchmark,
    run_benchmark_experiment,
)
from modelbest_audio_dataset.utils.audio.schema import AudioFormat, AudioInfo
from modelbest_audio_dataset.utils.audio.legacy import (
    _get_info_with_pydub,
    get_audio_info_custom,
    get_audio_info_custom_from_file,
    get_audio_info_torchaudio,
)
from modelbest_audio_dataset.utils.audio.internal.operators.mp3_info_parser import (
    get_mp3_info_fast_from_bytes, get_mp3_info_fast_from_file,
)


# ------------------------- 1. 定义测试目标 (Benchmark Targets) -------------------------

# 通用实现
@benchmark(name="custom_impl_from_bytes", input_type=bytes)
def benchmark_custom_from_bytes(audio_bytes: bytes) -> AudioInfo:
    """测试我们自定义的、统一的元数据提取函数（字节流）。"""
    return get_audio_info_custom(audio_bytes)


@benchmark(name="custom_impl_from_file", input_type=Path)
def benchmark_custom_from_file(file_path: Path) -> AudioInfo:
    """测试我们自定义的、统一的元数据提取函数（文件）。"""
    return get_audio_info_custom_from_file(file_path)


# Torchaudio 实现
@benchmark(name="torchaudio_impl_from_file", input_type=Path)
def benchmark_torchaudio_from_file(file_path: Path) -> AudioInfo:
    """测试 torchaudio 的元数据提取函数（文件）。"""
    return get_audio_info_torchaudio(file_path)


@benchmark(name="torchaudio_impl_from_bytes", input_type=bytes)
def benchmark_torchaudio_from_bytes(audio_bytes: bytes) -> AudioInfo:
    """测试 torchaudio 的元数据提取函数（字节流）。"""
    return get_audio_info_torchaudio(audio_bytes)


# MP3 特定实现
@benchmark(name="fast_mp3_parser_from_bytes", input_type=bytes)
def benchmark_fast_mp3_from_bytes(audio_bytes: bytes) -> AudioInfo:
    """测试我们的快速MP3解析器（字节流）。"""
    return get_mp3_info_fast_from_bytes(audio_bytes)


@benchmark(name="fast_mp3_parser_from_file", input_type=Path)
def benchmark_fast_mp3_from_file(file_path: Path) -> AudioInfo:
    """测试我们的快速MP3解析器（文件）。"""
    return get_mp3_info_fast_from_file(file_path)


@benchmark(name="pydub_mp3_parser_from_bytes", input_type=bytes)
def benchmark_pydub_from_bytes(audio_bytes: bytes) -> AudioInfo:
    """测试 pydub 解析MP3（字节流）。"""
    return _get_info_with_pydub(audio_bytes, AudioFormat.MP3)


# ------------------------- 2. CLI 与主逻辑 -------------------------

def _parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对比不同方法提取音频元数据的速度，并可选择进行正确性校验。"
    )
    parser.add_argument(
        "--samples-per-param", type=int, default=10, help="每个实验参数集下要生成的样本数。"
    )
    parser.add_argument(
        "--durations",
        nargs="+",
        type=float,
        default=[1, 3, 10, 30, 120, 600],
        help="要进行测试的一系列音频时长（秒）。",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        type=str,
        default=[AudioFormat.WAV.value, AudioFormat.MP3.value],
        choices=[f.value for f in AudioFormat if f != AudioFormat.UNKNOWN],
        help="要进行测试的一系列音频格式。",
    )
    parser.add_argument(
        "--mp3-bitrate",
        type=str,
        default="192k",
        help="用于 MP3 测试的比特率。",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=5,
        help="在正式测试开始前的预热运行次数。",
    )
    parser.add_argument(
        "--validate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="开启正确性校验。使用 --no-validate 关闭。",
    )
    parser.add_argument(
        "--generate-plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="生成并保存性能对比图表。使用 --no-generate-plot 关闭。",
    )
    parser.add_argument(
        "--plot-output-path",
        type=str,
        default=None,
        help="图表的输出路径。默认保存在脚本所在目录的 'results' 子目录下。",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = _parse_args(argv)

    # 定义所有可能的测试目标
    all_targets = {
        "common": [benchmark_custom_from_bytes, benchmark_custom_from_file,
                   benchmark_torchaudio_from_bytes, benchmark_torchaudio_from_file],
        "mp3": [benchmark_fast_mp3_from_bytes, benchmark_fast_mp3_from_file,
                benchmark_pydub_from_bytes],
    }

    # 为每个请求的格式单独运行一次完整的基准测试
    for f_str in args.formats:
        audio_format = AudioFormat(f_str)
        print(
            f"\n\n{'='*20} Running Benchmark for: {audio_format.value.upper()} {'='*20}")

        # 1. 根据格式确定测试目标
        targets = []
        if audio_format in [AudioFormat.WAV, AudioFormat.FLAC]:
            targets.extend(all_targets["common"])
        elif audio_format == AudioFormat.MP3:
            targets.extend(all_targets["common"])
            targets.extend(all_targets["mp3"])

        # 去重并排序
        targets = sorted(list(set(targets)),
                         key=lambda t: t._benchmark_target.name())

        if not targets:
            print(f"No targets defined for format {f_str}, skipping.")
            continue

        # 2. 为该格式创建实验参数
        params = []
        for duration in args.durations:
            param_kwargs = {
                "duration_s": duration,
                "sample_rate": 16000,
                "channels": 1,
                "format": audio_format,
            }
            if audio_format == AudioFormat.MP3:
                param_kwargs["bitrate"] = args.mp3_bitrate
                param_kwargs["sample_rate"] = 44100
                param_kwargs["channels"] = 2

            params.append(ExperimentParam(**param_kwargs))

        if not params:
            print(
                f"No valid parameter combinations for format {f_str}, skipping.")
            continue

        # 3. 配置并运行实验
        plot_path = args.plot_output_path
        if args.generate_plot and plot_path is None:
            results_dir = Path(__file__).parent / "results"
            results_dir.mkdir(exist_ok=True)
            plot_path = str(
                results_dir / f"benchmark_{f_str}_plot_{int(time.time())}.png")

        runner_config = BenchmarkRunnerConfig(
            samples_per_param=args.samples_per_param,
            warmup_runs=args.warmup_runs,
            validate_correctness=args.validate,
            generate_plot=args.generate_plot,
            plot_output_path=plot_path,
        )

        print(f"--- 音频元数据提取性能基准测试 ({f_str}) ---")
        print(f"测试目标: {[t._benchmark_target.name() for t in targets]}")

        run_benchmark_experiment(
            targets=targets,
            params=params,
            config=runner_config,
        )


if __name__ == "__main__":
    main()
