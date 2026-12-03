#!/usr/bin/env bash
# Full NPU end-to-end verification with the 2000-step Huanyu checkpoint.
# Based on hfy_guiyang/.../run_pearson_verify.sh, but:
#   - MODEL_PATH points at the local 2000 copy
#   - train sample uses the provided gptlive spk0 audio
#   - reward is a deterministic local mock (no judge service)
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export MODEL_PATH=/opt/huawei/dataset/ccb_data/lhy/2000
export PROJECT_ROOT=/opt/huawei/dataset/ccb_data/lhy/xy_rl_omni-1201/xy_rl_omni
export PYTHONPATH=/opt/huawei/dataset/ccb_data/lhy/vllm-omni-xy:$PROJECT_ROOT:${PYTHONPATH:-}

export "HUANYU_VLLM_OMNI_ROOT=${HUANYU_VLLM_OMNI_ROOT:-/opt/huawei/dataset/ccb_data/lhy/vllm-omni-xy}" # 校验已安装原生 Huanyu 实现的来源。
export "HUANYU_VLLM_SOURCE=${HUANYU_VLLM_OMNI_ROOT:-/opt/huawei/dataset/ccb_data/lhy/vllm-omni-xy}" # 推理 worker 使用相同的原生源码校验路径。

export HUANYU_ENGINE_EMBED_CACHE_CONTRACT="${HUANYU_ENGINE_EMBED_CACHE_CONTRACT:-/opt/huawei/dataset/ccb_data/lhy/2000|huanyu_duplex_stream_v1|engine-d20261129-lookahead-v1|prior15360-ctxpref}"
export DUPLEX_STREAMING_MAX_UNITS=0
export DUPLEX_STREAMING_EXACT_STREAM=${DUPLEX_STREAMING_EXACT_STREAM:-0}
export DUPLEX_STREAMING_OBSERVATION_SOURCE=engine
export DUPLEX_STREAMING_DROP_LISTEN_OUT=0
export DUPLEX_STREAMING_ALLOW_TRUNCATION=0
export HUANYU_ACTOR_STREAM_SDPA_REFERENCE=1
export HUANYU_GDN_STREAM_REFERENCE=1
export HUANYU_GDN_SHORT_PREFILL=1
export VAL_BEFORE_TRAIN=false
export TEST_FREQ=5
export VERL_OMNI_EXT_PATCH_STRICT=1
TRAIN_FILE="/opt/huawei/dataset/ccb_data/lhy/xy_rl_omni-1201/xy_rl_omni/runs/prior_episode_minimal_x16.jsonl"
export SCHEME01_TRAIN_FILE="$TRAIN_FILE"
export SCHEME01_VAL_FILE="$TRAIN_FILE"
RUN_TAG=${RUN_TAG:-base}
export DUPLEX_MOCK_REWARD=1
export DUPLEX_VAL_DIR="$TRAIN_FILE"
export HUANYU_ENGINE_EMBED_CACHE_DIR="${HUANYU_ENGINE_EMBED_CACHE_DIR:-}"
export DUPLEX_REPLY_META_BUILDER=duplex_audio  #### 重点关注
export ROLLOUT_MAX_NUM_SEQS=8
export ROLLOUT_CORR_DUMP_DIR="$PWD/runs/duplex_dump_2000_${RUN_TAG}"
export HUANYU_DUPLEX_LOGIT_DUMP_DIR="$PWD/runs/duplex_logit_dump_2000_${RUN_TAG}"

export NNODES=1
export NUM_NPUS=16
export TOTAL_TRAINING_STEPS=1
export TRAIN_BATCH_SIZE=16
export PPO_MINI_BATCH_SIZE=16
export ROLLOUT_N=1
export SAVE_FREQ=100

CAPTURE_ARGS=()

exec bash run_duplex_audio_train.sh \
  "data.custom_cls.path=pkg://verl_omni_ext.plugins.scheme01.b800_context_dataset" \
  "data.custom_cls.name=Scheme01B800ContextDataset" \
  "data.train_files=['$TRAIN_FILE']" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.DUPLEX_MAX_LIVE_SECONDS=\"${DUPLEX_MAX_LIVE_SECONDS:-0}\"" \
  "actor_rollout_ref.rollout.calculate_log_probs=${CALCULATE_LOG_PROBS:-true}" \
  "trainer.v1.trainer_mode=omni_sync"  \
  "reward.reward_manager.source=register"  \
  "reward.reward_manager.name=mock" \
  "reward.custom_reward_function.path=pkg://verl_omni_ext.reward.mock" \
  "reward.custom_reward_function.name=compute_score" \
  "reward.reward_model.enable=false" \
  "reward.reward_model.enable_resource_pool=false" \
  "${CAPTURE_ARGS[@]}"