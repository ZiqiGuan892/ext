#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: demo_gpu.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-25
创建时间: 23:21:59
描述: GPU 并行压力测试 Demo

展示 Blueprint Driven Production 框架的 GPU 并行能力：
- GPU 显存压力测试（5GB/worker）
- 多 worker 并行执行
- 完整的日志和进度显示
- 资源分配和调度验证

运行方式：
    # 使用所有可用 GPU
    PYTHONPATH=. .venv/base/bin/python \
        modelbest_audio_dataset/core/production/blueprint_driven_production/example/demo_gpu.py
    
    # 指定使用特定 GPU（如 8 张）
    PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 .venv/base/bin/python \
        modelbest_audio_dataset/core/production/blueprint_driven_production/example/demo_gpu.py
    
    # 快速测试（少量样本）
    PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1 .venv/base/bin/python \
        modelbest_audio_dataset/core/production/blueprint_driven_production/example/demo_gpu.py --samples 20

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from pydantic import BaseModel

from modelbest_audio_dataset.core.production.blueprint_driven_production import (
    DatasetBlueprint,
    Feature,
    as_blueprint_processor,
)

if TYPE_CHECKING:
    pass


# ===== 数据模型 =====


class DummyData(BaseModel):
    """简单的测试数据

    用于 GPU 压力测试，不包含实际有意义的数据
    """

    sample_id: int


# ===== GPU 压力测试算子 =====


class GPUStressProcessor:
    """GPU 显存压力测试算子

    模拟重模型的加载和推理：
    - init: 申请 5GB 显存，延迟 10s（模拟模型加载）
    - __call__: 进行 k 次矩阵计算，保持 10s GPU 占用

    Args:
        k_iterations: 无意义计算的迭代次数（默认 600，可根据 GPU 性能调整）

    使用示例：
        processor = GPUStressProcessor(k_iterations=600)
        output = processor(DummyData(sample_id=1))
    """

    def __init__(self, k_iterations: int = 600) -> None:
        """初始化算子

        申请 5GB 显存并延迟 10s 模拟模型加载

        Args:
            k_iterations: 无意义计算的迭代次数
        """
        print(f"[INIT] Allocating 5GB GPU memory...",
              file=sys.stderr, flush=True)
        start_time = time.time()

        # 计算 5GB 需要的 float32 元素数量
        # 5GB = 5 * 1024^3 bytes = 5,368,709,120 bytes
        # float32 = 4 bytes
        # 元素数量 = 5,368,709,120 / 4 = 1,342,177,280
        tensor_size = 1342177280

        # 申请 5GB 显存（持久化为实例属性）
        self.dummy_tensor = torch.randn(
            tensor_size, dtype=torch.float32, device="cuda")

        # 延迟 10s 模拟模型加载
        time.sleep(10)

        elapsed = time.time() - start_time
        print(
            f"[INFO] Init complete (took {elapsed:.2f}s)",
            file=sys.stderr,
            flush=True,
        )

        self.k_iterations = k_iterations

    def __call__(self, data: DummyData) -> DummyData:
        """处理单个样本

        进行 k 次无意义矩阵计算，保持 GPU 占用和利用率

        Args:
            data: 输入数据

        Returns:
            处理后的数据（原样返回）
        """
        start_time = time.time()

        # 进行 k 次无意义矩阵计算，保持 GPU 占用和利用率
        tensor_size = 1342177280  # 5GB / sizeof(float32)

        for _ in range(self.k_iterations):
            # 创建临时 tensor 并计算（占用 5GB）
            temp = torch.randn(tensor_size, dtype=torch.float32, device="cuda")
            result = temp + self.dummy_tensor
            del temp
            del result
            torch.cuda.synchronize()

        elapsed = time.time() - start_time
        print(
            f"[DEBUG] Processed sample {data.sample_id} (took {elapsed:.2f}s)",
            file=sys.stderr,
            flush=True,
        )

        return data


# 包装为蓝图版本
GPUStressProcessor_BP = as_blueprint_processor(
    GPUStressProcessor,
    gpu_per_worker=0.5,  # 每个 worker 使用 0.5 张 GPU
)


# ===== 数据集定义 =====


class GPUStressTestDataset(DatasetBlueprint):
    """GPU 压力测试数据集

    定义一个简单的数据处理流水线：
    - 源数据：DummyData
    - 处理：GPUStressProcessor（GPU 压力测试，k=600 次迭代）
    """

    # 源数据
    input_data = Feature(DummyData, suffix="json", tag="input")

    # GPU 压力测试（使用默认 k=600）
    output_data = Feature(DummyData, suffix="json", tag="output")
    output_data = GPUStressProcessor_BP()(input_data)


# ===== 辅助函数 =====


def generate_samples(dataset_folder: str, num_samples: int) -> None:
    """生成测试样本

    Args:
        dataset_folder: 数据集文件夹路径
        num_samples: 样本数量
    """
    input_dir = Path(dataset_folder) / "input_data"
    input_dir.mkdir(parents=True, exist_ok=True)

    for i in range(num_samples):
        sample_id = f"sample_{i:03d}"
        sample_data = DummyData(sample_id=i)

        file_path = input_dir / f"{sample_id}.input.json"
        file_path.write_text(sample_data.model_dump_json())

    print(f"✅ 生成 {num_samples} 个测试样本到 {input_dir}")


# ===== 主函数 =====


def main() -> None:
    """运行 GPU 压力测试 Demo

    流程：
    1. 参数解析
    2. 检测 GPU 数量
    3. 生成测试样本
    4. 运行数据集
    5. 统计性能
    """
    # 参数解析
    parser = argparse.ArgumentParser(
        description="GPU 并行压力测试 Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 使用所有可用 GPU
  PYTHONPATH=. .venv/base/bin/python demo_gpu.py
  
  # 指定使用特定 GPU
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1,2,3 .venv/base/bin/python demo_gpu.py
  
  # 快速测试
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1 .venv/base/bin/python demo_gpu.py --samples 20
        """,
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=80,
        help="测试样本数量（默认 80）",
    )
    args = parser.parse_args()

    # 检测 GPU 数量
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("\n❌ 未检测到可用 GPU，请使用 CUDA_VISIBLE_DEVICES 指定 GPU")
        print("示例：CUDA_VISIBLE_DEVICES=0,1,2,3 python demo_gpu.py")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"{'GPU Stress Test Demo':^60}")
    print(f"{'='*60}\n")

    print(f"检测到 {num_gpus} 张可用 GPU")

    # 配置计算
    num_samples = args.samples
    num_workers = num_gpus * 2  # 每张 GPU 2 个 workers
    samples_per_worker = num_samples // num_workers

    print(f"生成 {num_samples} 个测试样本...")
    print(
        f"配置：{num_workers} workers ({num_gpus} GPUs × 2 workers/GPU)，"
        f"每个 worker 使用 0.5 张 GPU"
    )
    print(f"预期：每个 worker 处理 {samples_per_worker} 个样本\n")

    # 生成样本数据（放在 resources 目录下，被 gitignore 忽略）
    dataset_folder = "modelbest_audio_dataset/core/production/blueprint_driven_production/example/resources/demo_gpu_stress_test"
    generate_samples(dataset_folder, num_samples)

    # 创建数据集
    dataset = GPUStressTestDataset(dataset_folder=dataset_folder)

    # 运行数据集
    print(f"\n{'='*60}")
    print("[INFO] Starting dataset execution...")
    print(f"{'='*60}\n")

    start_time = time.time()

    dataset.run(gpu_workers=num_workers)

    elapsed = time.time() - start_time

    # 统计性能
    expected_time = 10 + samples_per_worker * 10  # init + processing

    print(f"\n{'='*60}")
    print(f"{'执行完成':^60}")
    print(f"{'='*60}\n")

    print(f"总耗时：{elapsed:.1f}s")
    print(
        f"预期耗时：{expected_time}s (10s init + 10s × {samples_per_worker} rounds)"
    )

    if abs(elapsed - expected_time) < 10:
        print("性能：符合预期 ✅")
    else:
        print(f"性能：偏差 {abs(elapsed - expected_time):.1f}s ⚠️")

    print(f"\n{'='*60}")
    print(f"{'GPU 显存使用情况':^60}")
    print(f"{'='*60}\n")

    print(
        f"预期每张 GPU: ~20GB (2 workers × 5GB init + 2 workers × 5GB processing)"
    )
    print(f"\n💡 建议：运行过程中使用 nvidia-smi 或 nvitop 监控 GPU 状态")
    print(f"   命令：watch -n 1 nvidia-smi")
    print(f"   或：nvitop\n")


if __name__ == "__main__":
    main()
