#!/usr/bin/env bash
# 主节点预览 share B800 数据。可传入训练 JSONL 路径，读取首批后退出。
set -euo pipefail
if (( $# > 1 )); then
    echo 'Usage: bash duplex_head.sh [train.jsonl]' >&2
    exit 2
fi

manifest=${1:-${B800_TRAIN_FILE:-/opt/huawei/dataset/workspace_lyj_guiyang/0328/analysis/duplex_b1_all_then_b800_20261113/inputs/b800.jsonl}}
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 服务端脚本可放在工程根目录，导出的本地副本中脚本与 data/ 同级。
ext_dir="$script_dir"
if [[ ! -f "$ext_dir/data/duplex_b800_dataset.py" ]]; then
    ext_dir="${PROJECT_ROOT:-$script_dir}/verl_omni_ext"
fi
if [[ ! -f "$ext_dir/data/duplex_b800_dataset.py" ]]; then
    echo "Missing B800 dataset module: $ext_dir/data/duplex_b800_dataset.py" >&2
    exit 1
fi

exec "${PYTHON:-${PYTHON_BIN:-/usr/local/python3.12.13/bin/python}}" - "$ext_dir" "$manifest" <<'PY'
import json
import sys

# 直接加载该 checkout 的数据包，预览无需执行扩展顶层的训练插件注册。
sys.path.insert(0, sys.argv[1])
from data.duplex_b800_dataset import B800DatasetLoader
from torch.utils.data import DataLoader

loader = B800DatasetLoader(sys.argv[2])
dataset = loader.load()
print(f"DatasetLoader={type(loader).__name__} manifest={loader.paths[0]}", flush=True)
print(f"Dataset={type(dataset).__name__} rows={len(dataset)}", flush=True)

data_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=list)
sample, = next(iter(data_loader))
case = sample["event"]["scheme01_input"]["case"]
audio = sample["raw_prompt"][-1]["content"][0]["audio"]
print(f"DataLoader={type(data_loader).__module__}.{type(data_loader).__name__} batch_size={data_loader.batch_size}")
print(json.dumps({
    "sample_id": sample["extra_info"]["sample_id"],
    "data_source": sample["data_source"],
    "sample_fields": sorted(sample),
    "kind": case["kind"],
    "wav": case["audio"],
    "audio_shape": list(audio.shape),
    "audio_dtype": str(audio.dtype),
    "audio_seconds": sample["duplex_meta"]["audio_fingerprint"]["seconds"],
    "ground_truth_fields": sorted(sample["reward_model"]["ground_truth"]),
}, ensure_ascii=False, indent=2))
PY
