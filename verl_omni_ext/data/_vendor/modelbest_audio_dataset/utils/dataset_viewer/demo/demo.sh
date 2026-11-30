#!/bin/bash
# Dataset Viewer Demo 启动脚本
# 使用方式：在项目根目录运行此脚本

set -e

echo "======================================"
echo "  Dataset Viewer Demo"
echo "======================================"
echo ""

# 选择数据集
if [ -z "$1" ]; then
    DATASET="demo_dataset1"
else
    DATASET="$1"
fi

echo "📊 数据集: $DATASET"
echo ""

# 运行
PYTHONPATH=. .venv/base/bin/python -m modelbest_audio_dataset.utils.dataset_viewer.demo.run_demo "$DATASET"

