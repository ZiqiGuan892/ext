#!/usr/bin/env bash
# Submit from the head of an existing Ray cluster.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PROJECT_ROOT="${PROJECT_ROOT:-${here%/verl_omni_ext}}"
cd "$PROJECT_ROOT"
entry="$PROJECT_ROOT/verl_omni_ext/run_b800_context_prefill.sh"
[[ -f "$entry" ]] || entry="$PROJECT_ROOT/run_b800_context_prefill.sh"
[[ -f "$entry" ]] || { echo "Missing integrated prefill launcher: $entry" >&2; exit 2; }

export PYTHON="${PYTHON:-/usr/local/python3.12.13/bin/python}"
export LHY_VLLM_OMNI_ROOT="${LHY_VLLM_OMNI_ROOT:-/opt/huawei/dataset/ccb_data/lhy/vllm-omni-xy}"
export MODEL_PATH="${MODEL_PATH:-/opt/huawei/dataset/ccb_data/lhy/2000}"
base=/opt/huawei/dataset/workspace_lyj_guiyang/0328
export B800_SHARE_ROOT="${B800_SHARE_ROOT:-$base/huanyu_rl_share_20261117}"
export SCHEME01_TRAIN_FILE="${SCHEME01_TRAIN_FILE:-$B800_SHARE_ROOT/train_prefill.jsonl}"
export SCHEME01_VAL_FILE="${SCHEME01_VAL_FILE:-$B800_SHARE_ROOT/valid_prefill.jsonl}"
export SCHEME01_SCORE_HTTP_CONFIG="${SCHEME01_SCORE_HTTP_CONFIG:-$base/VeRL_omni_actor_sft_model_20261109/artifacts/mtp128-b02-20261115/http/client-cloud.json}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"

export NNODES=4 NPUS_PER_NODE=16 NUM_NPUS=16 ROLLOUT_TP=4
export TRAIN_BATCH_SIZE=32 PPO_MINI_BATCH_SIZE=32 ROLLOUT_N=8
export ROLLOUT_MAX_NUM_SEQS=1024 DUPLEX_MAX_SESSIONS=1024
export ROLLOUT_TEMPERATURE=0.7 ROLLOUT_TOP_K=100 ROLLOUT_TOP_P=0.8
export TRAIN_MAX_SAMPLES=-1 VAL_MAX_SAMPLES=-1 TOTAL_EPOCHS=3 TOTAL_TRAINING_STEPS=75
export VAL_BEFORE_TRAIN=true TEST_FREQ=5 SAVE_FREQ=10 RESUME_MODE=disable
export ACTOR_PARAM_OFFLOAD=false ACTOR_OPTIMIZER_OFFLOAD=true
export CHECKPOINT_SAVE_CONTENTS='[model,optimizer,extra]' MAX_ACTOR_CKPT_TO_KEEP=3
export B800_INPUT_TRANSPORT=tq B800_ALIGNMENT_ENCODER_AUDIT=0
export TRAINER_LOGGER='[console]' HOST_MEM_MONITOR=0
unset ROLLOUT_CORR_DUMP_DIR B800_PREFILL_TRACE_DIR HUANYU_DUPLEX_LOGIT_DUMP_DIR HUANYU_ENGINE_EMBED_CACHE_DIR

export EXPERIMENT_NAME="b800_prefill_b02_tq_4x16_gbs32_n8_75_$(date +%Y%m%d_%H%M%S)_$$"
export HUANYU_RUN_DIR="$PROJECT_ROOT/runs/$EXPERIMENT_NAME"
export DEFAULT_LOCAL_DIR="$HUANYU_RUN_DIR/checkpoints"
printf 'Train: %s\nValidation: %s\nLog: %s/console.log\nCheckpoints: %s\n' \
    "$SCHEME01_TRAIN_FILE" "$SCHEME01_VAL_FILE" "$HUANYU_RUN_DIR" "$DEFAULT_LOCAL_DIR"

exec bash "$entry" \
    data.shuffle=false trainer.resume_from_path=null actor_rollout_ref.actor.ppo_epochs=1 \
    algorithm.rollout_correction.bypass_mode=false \
    algorithm.rollout_correction.rollout_rs=seq_max_k2 \
    'algorithm.rollout_correction.rollout_rs_threshold="2.5"' "$@"
