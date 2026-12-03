#!/usr/bin/env bash
# Run once on the head of the existing 4 x 16 NPU cluster.
set -eo pipefail

if [[ -n "${Q36_ENV_FILE:-}" ]]; then
    set -a
    source "$Q36_ENV_FILE"
    set +a
    unset Q36_ENV_FILE
fi
export PROJECT_ROOT="${PROJECT_ROOT:-/opt/huawei/dataset/ccb_data/code/xy_rl_omni-feature-duplex-rl-dataloader}"
cd "$PROJECT_ROOT"
export PYTHON=/usr/local/python3.12.13/bin/python
export PYTHONPATH="/vllm-workspace/vllm-omni/vllm_omni:/vllm-workspace/vllm-omni:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

base=/opt/huawei/dataset/workspace_lyj_guiyang/0328
export B800_SHARE_ROOT="$base/huanyu_rl_share_20261117"
export SCHEME01_TRAIN_FILE="$B800_SHARE_ROOT/train.jsonl"
export SCHEME01_VAL_FILE="$B800_SHARE_ROOT/valid.jsonl"
export SCHEME01_SCORE_HTTP_CONFIG="$base/VeRL_omni_actor_sft_model_20261109/artifacts/mtp128-b02-20261115/http/client-cloud.json"
export MODEL_PATH=/opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/omni/sft_1021_stage1/2000
export Q36_CKPT_DIR="$MODEL_PATH"

unset ROLLOUT_CORR_DUMP_DIR
export B800_SHARE_ALIGNED=1 B800_VAL_ONLY=0 B800_INPUT_TRANSPORT=tq
export DUPLEX_REPLY_META_BUILDER=duplex_audio DUPLEX_STREAMING_OBSERVATION_SOURCE=engine
export DUPLEX_STREAMING_ASSEMBLY=1 DUPLEX_STREAMING_AUDIO_GROUP_UNITS=1
export DUPLEX_STREAMING_EXACT_STREAM=0 DUPLEX_STREAMING_DROP_LISTEN_OUT=0 DUPLEX_STREAMING_MAX_UNITS=0
export B800_ALIGNMENT_ENCODER_AUDIT=0 HUANYU_RAW_ROLLOUT_LOGPROBS=1
export HUANYU_PRECISION_PROFILE=full HUANYU_GRAPH_MODE=0
export HUANYU_NATIVE_SDPA_REFERENCE=1 HUANYU_ACTOR_STREAM_SDPA_REFERENCE=1
export MINICPMO_GDN_L2NORM_REFERENCE=1 MINICPMO_GDN_CONV_REFERENCE=1 MINICPMO_STABLE_LINEAR=1
export ACTOR_PARAM_OFFLOAD=false ACTOR_OPTIMIZER_OFFLOAD=true

export NNODES=4 NPUS_PER_NODE=16 NUM_NPUS=16 ROLLOUT_TP=4 ROLLOUT_MAX_NUM_SEQS=8
export TRAIN_BATCH_SIZE=32 PPO_MINI_BATCH_SIZE=32 ROLLOUT_N=8
export ROLLOUT_TEMPERATURE=0.7 ROLLOUT_TOP_K=100 ROLLOUT_TOP_P=0.8
export TRAIN_MAX_SAMPLES=-1 VAL_MAX_SAMPLES=-1 TOTAL_TRAINING_STEPS=75 TOTAL_EPOCHS=3
export VAL_BEFORE_TRAIN=true TEST_FREQ=5 SAVE_FREQ=10 RESUME_MODE=disable
export MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-3}"
export CHECKPOINT_SAVE_CONTENTS='[model,optimizer,extra]' TRAINER_LOGGER='[console]' HOST_MEM_MONITOR=0

mkdir -p "$PROJECT_ROOT/runs"
HUANYU_RUN_DIR=$(mktemp -d "$PROJECT_ROOT/runs/b800_share_aligned_4x16_XXXXXX")
export HUANYU_RUN_DIR
export EXPERIMENT_NAME="${HUANYU_RUN_DIR##*/}" DEFAULT_LOCAL_DIR="$HUANYU_RUN_DIR/checkpoints"
printf 'Log: %s/console.log\nCheckpoints: %s\n' "$HUANYU_RUN_DIR" "$DEFAULT_LOCAL_DIR"

exec bash "$PROJECT_ROOT/run_duplex_audio_train.sh" --ray-address="${RAY_ADDRESS:-auto}" \
    data.shuffle=false trainer.resume_from_path=null actor_rollout_ref.actor.ppo_epochs=1 \
    algorithm.rollout_correction.bypass_mode=false \
    algorithm.rollout_correction.rollout_rs=seq_max_k2 \
    'algorithm.rollout_correction.rollout_rs_threshold="2.5"' "$@"
