#!/usr/bin/env bash
# B800 history prefill on the lhy engine, real b02 scoring and TQ replay.
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${PROJECT_ROOT:-}" ]]; then
    PROJECT_ROOT="$here"
    [[ "${here##*/}" != verl_omni_ext ]] || PROJECT_ROOT="${here%/*}"
fi
export PROJECT_ROOT
export HUANYU_RUN_DIR="${HUANYU_RUN_DIR:-$PROJECT_ROOT/runs/huanyu_$(date +%Y%m%d_%H%M%S)_$$}"
# An explicit empty value disables just the readable per-trajectory dump.
export DUPLEX_ASSEMBLY_DUMP_DIR="${DUPLEX_ASSEMBLY_DUMP_DIR-$HUANYU_RUN_DIR/assembly_dump}"
lhy=${LHY_VLLM_OMNI_ROOT:-/opt/huawei/dataset/ccb_data/lhy/vllm-omni-xy}
export HUANYU_VLLM_OMNI_ROOT="$lhy" HUANYU_VLLM_SOURCE="$lhy"
export PYTHONPATH="$lhy:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHON="${PYTHON:-python3}"
export B800_SHARE_ROOT="${B800_SHARE_ROOT:-/opt/huawei/dataset/workspace_lyj_guiyang/0328/huanyu_rl_share_20261117}"
export SCHEME01_TRAIN_FILE="${SCHEME01_TRAIN_FILE:-$B800_SHARE_ROOT/train_prefill.jsonl}"
export SCHEME01_VAL_FILE="${SCHEME01_VAL_FILE:-$B800_SHARE_ROOT/valid_prefill.jsonl}"
export SCHEME01_SCORE_HTTP_CONFIG="${SCHEME01_SCORE_HTTP_CONFIG:-/opt/huawei/dataset/workspace_lyj_guiyang/0328/VeRL_omni_actor_sft_model_20261109/artifacts/mtp128-b02-20261115/http/client-cloud.json}"
export MODEL_PATH="${MODEL_PATH:-/opt/huawei/dataset/ccb_data/lhy/2000}"
export Q36_CKPT_DIR="$MODEL_PATH"
export B800_SHARE_ALIGNED=0 B800_VAL_ONLY=0 B800_INPUT_TRANSPORT=tq DUPLEX_MOCK_REWARD=0
export DUPLEX_REPLY_META_BUILDER=duplex_audio_prefill DUPLEX_STREAMING_OBSERVATION_SOURCE=engine
export DUPLEX_STREAMING_ASSEMBLY=1 DUPLEX_STREAMING_AUDIO_GROUP_UNITS=1 DUPLEX_STREAMING_MAX_UNITS=0
export DUPLEX_STREAMING_DROP_LISTEN_OUT=0 DUPLEX_STREAMING_EXACT_STREAM=0 HUANYU_RAW_ROLLOUT_LOGPROBS=1
export HUANYU_GRAPH_MODE=0 HUANYU_PRECISION_PROFILE=full ROLLOUT_PREFIX_CACHING=false
export NNODES="${NNODES:-1}" NPUS_PER_NODE="${NPUS_PER_NODE:-16}" ROLLOUT_TP="${ROLLOUT_TP:-4}"
export NUM_NPUS="${NUM_NPUS:-$NPUS_PER_NODE}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}" ROLLOUT_N="${ROLLOUT_N:-8}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-1}" TRAINER_LOGGER="${TRAINER_LOGGER:-[console]}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}" TEST_FREQ="${TEST_FREQ:-5}"
unset HUANYU_ENGINE_EMBED_CACHE_DIR

dry_run=0
for arg in "$@"; do
    if [[ "$arg" == --dry-run ]]; then dry_run=1; fi
done
if (( !dry_run )); then
    "$PYTHON" - "$lhy" <<'PY'
from importlib.util import find_spec
from pathlib import Path
import os, sys
root = Path(sys.argv[1]).resolve()
spec = find_spec("vllm_omni")
if not spec or not spec.origin or not Path(spec.origin).resolve().is_relative_to(root):
    raise SystemExit(f"Expected vllm_omni under {root}, resolved {spec and spec.origin}")
for key in ("SCHEME01_TRAIN_FILE", "SCHEME01_VAL_FILE", "SCHEME01_SCORE_HTTP_CONFIG"):
    if not Path(os.environ[key]).is_file():
        raise SystemExit(f"{key} missing: {os.environ[key]}")
print("B800 context prefill engine:", spec.origin, flush=True)
PY
fi
entry="$here/run_duplex_audio_train.sh"
[[ -f "$entry" ]] || entry="$PROJECT_ROOT/run_duplex_audio_train.sh"
exec bash "$entry" "--ray-address=${RAY_ADDRESS:-auto}" \
    data.custom_cls.path=pkg://verl_omni_ext.plugins.scheme01.b800_context_dataset \
    data.custom_cls.name=Scheme01B800ContextDataset data.shuffle=false \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_k=100 actor_rollout_ref.rollout.val_kwargs.top_p=0.8 \
    algorithm.rollout_correction.bypass_mode=false \
    "++ray_kwargs.ray_init.runtime_env.env_vars.DUPLEX_ASSEMBLY_DUMP_DIR=\"${DUPLEX_ASSEMBLY_DUMP_DIR}\"" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.B800_PREFILL_TRACE_DIR=\"${B800_PREFILL_TRACE_DIR:-}\"" "$@"
