"""
Blueprint Driven Production - 核心功能演示

展示框架的所有核心特性：
0. JSON vs msgpack 对比（包含 bytes 的 BaseModel）
1. BaseModel 和 bytes 数据类型
2. 带参数的处理器（算子初始化参数）
3. 多种输入输出组合（1→1, 2→1, 1→2）
4. Path 模式（零拷贝优化）
5. 多环境处理器（自动创建测试环境并安装依赖）

运行方式：
    PYTHONPATH=. .venv/base/bin/python \\
        modelbest_audio_dataset/core/production/blueprint_driven_production/example/demo.py

注：处理器定义在 demo_processors.py 中，以支持子进程导入（多环境特性需要）
"""
from __future__ import annotations

import subprocess
import random
import string
from pathlib import Path

from modelbest_audio_dataset.core.production.blueprint_driven_production import (
    DatasetBlueprint,
    Feature,
    as_blueprint_processor,
)
from modelbest_audio_dataset.core.production.blueprint_driven_production.example.demo_processors import (
    TextData,
    RichData,
    ProcessorWithParams,
    MergeProcessor,
    SplitProcessor,
    PathProcessor,
    EnrichProcessor,
    MultiEnvProcessor,
)


# ============================================================================
# 辅助函数
# ============================================================================

def setup_test_env() -> str:
    """创建测试虚拟环境并安装 emoji 包"""
    import sys
    project_root = Path(__file__).resolve().parents[5]
    venv_dir = project_root / ".venv" / "demo_test_env"
    python_path = venv_dir / "bin" / "python"

    if python_path.exists():
        print(f"✓ 测试环境已存在\n")
        return str(python_path)

    print("="*60)
    print("创建测试虚拟环境...")
    print("="*60)

    # 使用当前Python版本创建venv（确保版本一致）
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)],
                   check=True, capture_output=True)
    print(f"✓ 创建虚拟环境: {venv_dir}")

    subprocess.run([str(python_path), "-m", "pip",
                   "install", "-q", "emoji"], check=True)
    print(f"✓ 安装 emoji 包\n")

    return str(python_path)


def generate_samples(dataset_path: Path, num: int = 2):
    """生成源数据样本

    - source1: JSON 格式（便于手动创建和查看）
    - source2: msgpack 格式（展示二进制序列化）
    - binary_src: bytes 数据（任意后缀）
    """
    import msgpack

    print("="*60)
    print(f"生成 {num} 个源数据样本...")
    print("="*60)

    dirs = {
        'source1': dataset_path / "source1",
        'source2': dataset_path / "source2",
        'binary_src': dataset_path / "binary_src"
    }

    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    words = ["hello world", "python demo", "blueprint framework"]

    for i in range(1, num + 1):
        file_id = f"{i:03d}"

        # source1: JSON 格式
        (dirs['source1'] / f"{file_id}.src1.json").write_text(
            TextData(content=random.choice(words)).model_dump_json(indent=2)
        )

        # source2: msgpack 格式
        data_dict = TextData(content=random.choice(words)).model_dump()
        (dirs['source2'] / f"{file_id}.src2.msgpack").write_bytes(
            msgpack.packb(data_dict, use_bin_type=True)
        )

        # binary_src: bytes 数据
        (dirs['binary_src'] /
         f"{file_id}.bin.txt").write_bytes(f"sample {i}".encode())

        print(f"✓ 样本 {file_id}")

    print(f"✅ 生成完成\n")


# ============================================================================
# 数据集蓝图定义
# ============================================================================

# 设置测试环境
test_python = setup_test_env()

# 包装处理器
ProcessorWithParams_BP = as_blueprint_processor(ProcessorWithParams)
MergeProcessor_BP = as_blueprint_processor(MergeProcessor)
SplitProcessor_BP = as_blueprint_processor(SplitProcessor)
PathProcessor_BP = as_blueprint_processor(PathProcessor)
EnrichProcessor_BP = as_blueprint_processor(EnrichProcessor)
MultiEnvProcessor_BP = as_blueprint_processor(
    MultiEnvProcessor,
    python_executable_path=test_python  # 使用测试环境的 Python 解释器
)


class DemoDataset(DatasetBlueprint):
    """演示数据集 - 11个目录，展示所有核心特性

    序列化格式说明：
    - BaseModel 默认使用 JSON（人类可读，调试友好）
    - 可显式指定 suffix="msgpack"（性能优化）
    - bytes 使用任意 suffix
    - 本 demo 展示两种格式对比：
      * source1 用 JSON（默认），source2 用 msgpack（显式）
      * rich_json 用 JSON，rich_msgpack 用 msgpack（对比包含 bytes 的数据）
    """

    # 源数据（3个目录）
    source1 = Feature(TextData, tag="src1")  # JSON（默认，便于手动创建）
    source2 = Feature(TextData, suffix="msgpack",
                      tag="src2")  # msgpack（性能优化示例）
    binary_src = Feature(bytes, suffix="txt", tag="bin")  # bytes（任意后缀）

    # 特性0：JSON vs msgpack 对比（包含 bytes 的 BaseModel）
    # JSON：bytes 会 base64 编码（体积大）
    rich_json = Feature(RichData, tag="rich_json")
    rich_json = EnrichProcessor_BP()(source1)

    rich_msgpack = Feature(RichData, suffix="msgpack",
                           tag="rich_msgpack")  # msgpack：bytes 直接存储（体积小）
    rich_msgpack = EnrichProcessor_BP()(source1)

    # 特性1：带参数处理器（1→1，使用默认 JSON）
    processed = Feature(TextData, tag="proc")
    processed = ProcessorWithParams_BP(prefix="[DEMO]")(source1)

    # 特性2：多输入（2→1，使用默认 JSON）
    merged = Feature(TextData, tag="merge")
    merged = MergeProcessor_BP()(processed, source2)

    # 特性3：多输出（1→2，使用默认 JSON）
    split1 = Feature(TextData, tag="sp1")
    split2 = Feature(TextData, tag="sp2")
    split1, split2 = SplitProcessor_BP()(merged)

    # 特性4：Path 模式（零拷贝）
    path_output = Feature(bytes, suffix="txt", tag="upper")
    PathProcessor_BP()(binary_src.as_path_input(), path_output.as_path_output())

    # 特性5：多环境处理器（使用测试环境）
    env_output = Feature(TextData, tag="emoji")
    env_output = MultiEnvProcessor_BP()(split1)


# ============================================================================
# 主程序
# ============================================================================

def main():
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    dataset_name = f"demo_{''.join(random.choices(string.ascii_lowercase, k=6))}"

    print("\n" + "="*60)
    print("Blueprint Driven Production - 核心功能演示")
    print("="*60)
    print(f"数据集: {dataset_name}")
    print("="*60 + "\n")

    # 生成源数据
    dataset_path = results_dir / dataset_name
    generate_samples(dataset_path, num=2)

    # 创建数据集实例
    print("="*60)
    print("创建数据集实例...")
    print("="*60 + "\n")

    dataset = DemoDataset(dataset_name=dataset_name, base_dir=str(results_dir))

    # API 1: 获取数据集定义
    print("="*60)
    print("API 1: get_definition() - 获取数据集定义")
    print("="*60 + "\n")

    definition = dataset.get_definition()
    print(f"✓ Features: {len(definition.features)} 个")
    print(f"✓ Processors: {len(definition.processor_calls)} 个")
    print(f"✓ Feature 列表:")
    for feat in definition.features[:3]:  # 只显示前3个
        print(
            f"  - {feat.variable_name}: {feat.dtype.__name__} (suffix={feat.suffix})")
    print(f"  ... (共 {len(definition.features)} 个)")

    # API 2: Dry Run 预览
    print("\n" + "="*60)
    print("API 2: dry_run() - 预览执行计划")
    print("="*60 + "\n")

    dataset.dry_run()

    # API 3: 执行数据生产
    print("\n" + "="*60)
    print("API 3: run() - 执行数据生产")
    print("="*60 + "\n")

    dataset.run(num_workers=1)

    # 完成
    print("\n" + "="*60)
    print(f"✅ 完成！数据集已生成")
    print("="*60)
    print(f"\n📁 数据集位置: {dataset_path}")
    print(f"📊 生成目录: 11 个（展示所有核心特性）")

    # 对比 JSON vs msgpack 文件大小
    print("\n" + "="*60)
    print("📊 JSON vs msgpack 文件大小对比（包含 bytes 的 RichData）")
    print("="*60)

    json_dir = dataset_path / "rich_json"
    msgpack_dir = dataset_path / "rich_msgpack"

    if json_dir.exists() and msgpack_dir.exists():
        json_files = list(json_dir.glob("*.json"))
        msgpack_files = list(msgpack_dir.glob("*.msgpack"))

        if json_files and msgpack_files:
            json_size = sum(f.stat().st_size for f in json_files)
            msgpack_size = sum(f.stat().st_size for f in msgpack_files)
            ratio = json_size / msgpack_size if msgpack_size > 0 else 0

            print(f"JSON 总大小:    {json_size:,} bytes")
            print(f"msgpack 总大小: {msgpack_size:,} bytes")
            print(f"体积比: {ratio:.2f}x (JSON 是 msgpack 的 {ratio:.2f} 倍)")
            print(f"\n💡 提示：JSON 将 bytes 用 base64 编码（文本表示，体积膨胀）")
            print(f"         msgpack 直接存储 bytes（二进制格式，体积更小）\n")
    else:
        print(f"⚠️  对比目录不存在，跳过对比\n")


if __name__ == "__main__":
    main()
