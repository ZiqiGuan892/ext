#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: run_demo.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-23
创建时间: 19:06:00
描述: 运行 Demo Dataset Viewer

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from modelbest_audio_dataset.utils.dataset_viewer.demo.demo_dataset import DemoDataset
from modelbest_audio_dataset.utils.dataset_viewer import DatasetViewer
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parents[4]
sys.path.insert(0, str(project_root))


def main():
    """主函数

    支持单数据集和多数据集模式：
    - python run_demo.py dataset1                  # 单数据集
    - python run_demo.py dataset1 dataset2         # 多数据集
    - python run_demo.py                           # 默认加载所有数据集
    """
    # 选择数据集（支持多个）
    if len(sys.argv) > 1:
        dataset_names = sys.argv[1:]  # 所有命令行参数
    else:
        # 默认加载所有可用数据集
        dataset_names = ["demo_dataset1", "demo_dataset2"]

    print("=" * 60)
    print(f"  Dataset Viewer Demo")
    print("=" * 60)
    print()

    # 创建多个数据集
    datasets = {}
    for dataset_name in dataset_names:
        try:
            dataset = DemoDataset(dataset_name)
            datasets[dataset_name] = dataset
            print(f"✅ 已加载数据集: {dataset_name}")
        except ValueError as e:
            print(f"❌ 跳过数据集 {dataset_name}: {e}")

    if not datasets:
        print()
        print("❌ 错误: 没有可用的数据集")
        print()
        print("使用方法:")
        print("  python run_demo.py [dataset_name1] [dataset_name2] ...")
        print()
        print("可用数据集:")
        print("  - demo_dataset1: 2个样本，每个有 audio + vad")
        print("  - demo_dataset2: 1个样本，有 audio + vad + asr + manual")
        sys.exit(1)

    print()

    # 显示所有数据集信息
    for name, dataset in datasets.items():
        print(f"📊 数据集: {name}")
        print(f"   - 样本数量: {dataset.get_sample_count()}")
        print(f"   - 样本列表: {', '.join(dataset.list_samples())}")
        print()

        print("   📝 Feature 列表:")
        for feature_name, feature_info in dataset.get_feature_types().items():
            category = feature_info['category']
            suffix = feature_info['suffix']
            editable = "✅ 可编辑" if feature_info.get(
                'editable', False) else "🔒 只读"
            print(
                f"      - {feature_name} ({category}, {suffix}) - {editable}")
        print()

    # 启动 Viewer
    print("=" * 60)
    print("  启动 Dataset Viewer")
    print("=" * 60)
    print()
    print("🌐 访问地址: http://127.0.0.1:8000")
    if len(datasets) > 1:
        print(f"📦 已加载 {len(datasets)} 个数据集")
        print(f"   数据集列表: {', '.join(datasets.keys())}")
    print("⏹️  停止服务: 按 Ctrl+C")
    print()

    viewer = DatasetViewer(datasets)
    viewer.serve(port=8000, open_browser=False)


if __name__ == "__main__":
    main()
