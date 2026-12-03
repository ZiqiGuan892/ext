#!/usr/bin/env bash
# Repeat one context-prefill episode across a 16-NPU batch and compare actor/rollout logprobs.
set -euo pipefail

mode=${1:-run}
case "$mode" in
    run|--check-data|--dry-run) ;;
    *) echo "Usage: bash $0 [--check-data|--dry-run]" >&2; exit 2 ;;
esac
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$here/plugins/scheme01/b800_context_dataset.py" ]]; then
    ext=$here
else
    ext="$here/verl_omni_ext"
fi
export PROJECT_ROOT="${PROJECT_ROOT:-$(dirname -- "$ext")}"
entry="$ext/run_duplex_audio_train.sh"
[[ -f "$entry" ]] || entry="$PROJECT_ROOT/run_duplex_audio_train.sh"
export PYTHON="${PYTHON:-python3}"
export HUANYU_VLLM_OMNI_ROOT="${HUANYU_VLLM_OMNI_ROOT:-/opt/huawei/dataset/ccb_data/lhy/vllm-omni-xy}"
export HUANYU_VLLM_SOURCE="$HUANYU_VLLM_OMNI_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$HUANYU_VLLM_OMNI_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# The dataset resolves the relative WAV path against the manifest directory.
fixture=prior_episode_minimal_x16.jsonl
if [[ -z ${PRIOR_MANIFEST:-} ]]; then
    PRIOR_MANIFEST="$ext/$fixture"
    for dir in "$ext" "$PROJECT_ROOT/runs" /opt/huawei/dataset/ccb_data/lhy/xy_rl_omni-1201/xy_rl_omni/runs; do
        if [[ -f "$dir/$fixture" && -f "$dir/prior_episode_full_16k.wav" ]]; then
            PRIOR_MANIFEST="$dir/$fixture"
            break
        fi
    done
fi
[[ -r "$PRIOR_MANIFEST" ]] || { echo "Cannot read PRIOR_MANIFEST=$PRIOR_MANIFEST" >&2; exit 2; }
export SCHEME01_TRAIN_FILE="$(cd -- "$(dirname -- "$PRIOR_MANIFEST")" && pwd)/$(basename -- "$PRIOR_MANIFEST")"
export SCHEME01_VAL_FILE="$SCHEME01_TRAIN_FILE"
if [[ "$mode" != --dry-run ]]; then
    "$PYTHON" - "$SCHEME01_TRAIN_FILE" "$ext" <<'PY'
import json
import sys
from pathlib import Path
from verl_omni_ext.plugins.scheme01 import b800_context_dataset as context

manifest, ext = map(Path, sys.argv[1:])
if not Path(context.__file__).resolve().is_relative_to(ext.resolve()):
    raise SystemExit(f"Active dataset comes from a different checkout: {context.__file__}")
rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
if len(rows) != 16 or any(row != rows[0] for row in rows):
    raise SystemExit("Expected 16 copies of the same episode in the x16 fixture")
dataset = context.Scheme01B800ContextDataset(str(manifest))
sample = dataset[0]  # Loads the real WAV and checks its PCM SHA-256.
turns = sample["duplex_meta"].get("prior_turns")
if sample["data_source"] != "duplex_b800_context" or not turns:
    raise SystemExit("Dataset produced no context-prefill history")
live = sample["raw_prompt"][-1]["content"][0]["audio"]
print(f"[prefill-smoke] episode={rows[0]['id']} rows={len(dataset)} "
      f"prior_turns={len(turns)} live_samples={live.size} manifest={manifest}", flush=True)
PY
    [[ "$mode" != --check-data ]] || exit 0
    profile="$ext/models/qwen3_6_huanyu/deploy/qwen3_6_huanyu_duplex_thinker.yaml"
    [[ -r "$profile" ]] || { echo "Missing server deploy profile: $profile" >&2; exit 2; }
    [[ -f "$HUANYU_VLLM_OMNI_ROOT/vllm_omni/model_executor/models/minicpmo_5_0/duplex_stage0.py" ]] ||
        { echo "Cannot find lhy Stage 0 in $HUANYU_VLLM_OMNI_ROOT" >&2; exit 2; }
fi

export MODEL_PATH="${MODEL_PATH:-/opt/huawei/dataset/ccb_data/lhy/2000}"
export Q36_CKPT_DIR="$MODEL_PATH"
export HUANYU_ENGINE_EMBED_CACHE_CONTRACT="$MODEL_PATH|huanyu_duplex_stream_v1|engine-d20261129-lookahead-v1|prior15360-ctxpref"
export NNODES=1 NUM_NPUS=16 NPUS_PER_NODE=16 ROLLOUT_TP=4 ROLLOUT_MAX_NUM_SEQS=1024
# Stage 0 otherwise caps max_num_seqs at the value in its deploy profile.
export DUPLEX_MAX_SESSIONS="$ROLLOUT_MAX_NUM_SEQS"
export TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 ROLLOUT_N=1 TRAIN_MAX_SAMPLES=16
export ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.7}"
export TOTAL_TRAINING_STEPS=1 TOTAL_EPOCHS=1 VAL_BEFORE_TRAIN=false TEST_FREQ=-1 SAVE_FREQ=-1 RESUME_MODE=disable
export B800_SHARE_ALIGNED=0 B800_VAL_ONLY=0 B800_INPUT_TRANSPORT=file
export DUPLEX_REPLY_META_BUILDER=duplex_audio DUPLEX_STREAMING_OBSERVATION_SOURCE=engine
export DUPLEX_STREAMING_MAX_UNITS=0 DUPLEX_STREAMING_EXACT_STREAM=0 DUPLEX_STREAMING_DROP_LISTEN_OUT=0
export DUPLEX_STREAMING_ALLOW_TRUNCATION=0 HUANYU_RAW_ROLLOUT_LOGPROBS=1 ROLLOUT_CORRECTION_BYPASS=false
export HUANYU_ACTOR_STREAM_SDPA_REFERENCE=1 HUANYU_GDN_STREAM_REFERENCE=1 HUANYU_GDN_SHORT_PREFILL=1
export VERL_OMNI_EXT_PATCH_STRICT=1 DUPLEX_MOCK_REWARD=1 TRAINER_LOGGER='[console]'
export HUANYU_RUN_DIR="${HUANYU_RUN_DIR:-$PROJECT_ROOT/runs/prefill_single_$(date +%Y%m%d_%H%M%S)_$$}"
export HUANYU_ENGINE_EMBED_CACHE_DIR="$HUANYU_RUN_DIR/engine_audio_cache"
export ROLLOUT_CORR_DUMP_DIR="$HUANYU_RUN_DIR/rollout_corr_dump"
export HUANYU_DUPLEX_LOGIT_DUMP_DIR="$HUANYU_RUN_DIR/duplex_logit_dump"

# The duplex reward worker receives a metadata-only DataProto.
manager=mock
scorer=verl_omni_ext.reward.mock
manager_args=(reward.reward_manager.source=register)
if [[ ! -f "$ext/reward/mock.py" && ! -f "$ext/reward/mock/__init__.py" ]]; then
    manager=PrefillSmokeRewardManager
    scorer=verl_omni_ext.plugins.scheme01.prefill_smoke_reward
    manager_args=(reward.reward_manager.source=importlib "reward.reward_manager.module.path=pkg://$scorer")
fi
args=("--ray-address=${RAY_ADDRESS:-auto}")
[[ "$mode" != --dry-run ]] || args+=(--dry-run)
printf '[prefill-smoke] GBS=16 n=1 steps=1 mock_manager=%s manifest=%s\n' "$manager" "$SCHEME01_TRAIN_FILE"
printf '[prefill-smoke] log=%s/console.log\n' "$HUANYU_RUN_DIR"
exec bash "$entry" "${args[@]}" \
    data.shuffle=false \
    data.custom_cls.path=pkg://verl_omni_ext.plugins.scheme01.b800_context_dataset \
    data.custom_cls.name=Scheme01B800ContextDataset \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    "actor_rollout_ref.rollout.temperature=$ROLLOUT_TEMPERATURE" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.DUPLEX_PREFILL_REPORT_TEMPERATURE=\"$ROLLOUT_TEMPERATURE\"" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.DUPLEX_MAX_LIVE_SECONDS=\"0\"" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.HUANYU_DUPLEX_LOGIT_DUMP_DIR=\"$HUANYU_DUPLEX_LOGIT_DUMP_DIR\"" \
    trainer.v1.trainer_mode=omni_sync \
    "${manager_args[@]}" "reward.reward_manager.name=$manager" \
    "reward.custom_reward_function.path=pkg://$scorer" reward.custom_reward_function.name=compute_score \
    reward.reward_model.enable=false reward.reward_model.enable_resource_pool=false
