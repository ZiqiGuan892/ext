#!/bin/bash
# Dataset Viewer Demo 启动脚本

set -e

echo "======================================"
echo "  Dataset Viewer Demo"
echo "======================================"
echo ""

# 检查虚拟环境
if [ ! -d ".venv/base" ]; then
    echo "❌ 错误：未找到虚拟环境 .venv/base"
    exit 1
fi

# 检查依赖
echo "📦 检查依赖..."
if ! .venv/base/bin/python -c "import fastapi, uvicorn" 2>/dev/null; then
    echo "❌ 错误：缺少依赖，请运行："
    echo "   .venv/base/bin/pip install fastapi uvicorn"
    exit 1
fi
echo "✅ 依赖检查通过"
echo ""

# 显示假数据信息
echo "📊 假数据信息："
echo "   - 样本数量：20 个 (sample_001 ~ sample_020)"
echo "   - Feature 类型："
echo "     • audio (media, mp3) - 不存在（仅演示）"
echo "     • video (media, mp4) - 不存在（仅演示）"
echo "     • vad_result (anno, json) - ✅ 存在"
echo "     • asr_result (anno, json) - ✅ 存在"
echo "     • manual_label (anno, json, editable) - ✅ 存在"
echo "   - 数据目录：/tmp/dataset_viewer_demo/"
echo ""

# 显示访问信息
echo "======================================"
echo "  启动 Web 服务"
echo "======================================"
echo ""
echo "🌐 访问地址：http://127.0.0.1:8000"
echo ""
echo "💡 使用提示："
echo "   1. 打开浏览器访问上述地址"
echo "   2. 在样本列表中选择任意样本"
echo "   3. 查看 vad_result, asr_result, manual_label 标注"
echo "   4. manual_label 支持编辑（但当前 UI 暂未集成编辑功能）"
echo ""
echo "⏹️  停止服务：按 Ctrl+C"
echo ""
echo "======================================"
echo ""

# 启动服务
PYTHONPATH=. .venv/base/bin/python -m modelbest_audio_dataset.utils.dataset_viewer.example

