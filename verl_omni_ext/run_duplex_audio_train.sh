#!/usr/bin/env bash
# B800、context prefill 和 duplex AQA 从 Ray 主节点提交。
set -eo pipefail

_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${Q36_ENV_FILE:-}" ]]; then
    set -a
    source "$Q36_ENV_FILE"
    set +a
    unset Q36_ENV_FILE
fi

if [[ ${1:-} == --preview-b800 ]]; then
    shift
    if (( $# > 1 )); then
        echo 'Usage: bash run_duplex_audio_train.sh --preview-b800 [train.jsonl]' >&2
        exit 2
    fi

    manifest=${1:-${B800_TRAIN_FILE:-/opt/huawei/dataset/workspace_lyj_guiyang/0328/analysis/duplex_b1_all_then_b800_20261113/inputs/b800.jsonl}}
    # 服务端脚本可放在工程根目录，导出的本地副本中脚本与 data/ 同级。
    ext_dir="$_SCRIPT_DIR"
    if [[ ! -f "$ext_dir/data/duplex_b800_dataset.py" ]]; then
        ext_dir="${PROJECT_ROOT:-$_SCRIPT_DIR}/verl_omni_ext"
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
fi

mode=b800
b800_builder="${DUPLEX_REPLY_META_BUILDER:-duplex_audio}"
_dry_run=0
_train_args=()
for _arg in "$@"; do
    case "$_arg" in
        --mode=b800|--mode=prefill) mode="${_arg#*=}"; b800_builder=duplex_audio ;;
        --mode=stream_forward) mode=stream_forward ;;
        --mode|--mode=*) echo 'Usage: --mode=b800|prefill|stream_forward' >&2; exit 2 ;;
        -h|--help)
            echo 'Usage: bash run_duplex_audio_train.sh [--mode=b800|prefill|stream_forward] [--ray-address=auto|HOST:PORT] [--dry-run] [Hydra key=value ...]'
            echo 'B800 and prefill presets use the same Dataset. Each row with case.prior_turn_spans uses context prefill.'
            echo 'Default: b800. Preview a B800 manifest with --preview-b800 [train.jsonl].'
            exit 0 ;;
        --dry-run) _dry_run=1 ;;
        --ray-address=*)
            RAY_ADDRESS="${_arg#*=}"
            if [[ -z "$RAY_ADDRESS" ]]; then
                echo 'FATAL: --ray-address must specify a Ray head address or auto' >&2
                exit 2
            fi
            ;;
        --ray-address)
            echo 'FATAL: use --ray-address=<head-ip>:<port> or set RAY_ADDRESS' >&2
            exit 2
            ;;
        --cfg=*|--package=*|--config-path=*|--config-name=*|--config-dir=*|--experimental-rerun=*|--info=*)
            _train_args+=("$_arg") ;;
        --*=*) echo "[duplex-train] Ignoring scheduler argument: ${_arg%%=*}" >&2 ;;
        *) _train_args+=("$_arg") ;;
    esac
done
set -- "${_train_args[@]}"

PROJECT_ROOT="${PROJECT_ROOT:-${_SCRIPT_DIR%/verl_omni_ext}}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
PYTHON_BIN="${PYTHON:-${PYTHON_BIN:-/usr/local/python3.12.13/bin/python}}"
shuffle=true
val_temperature=1.0
val_top_p=1.0
val_top_k=-1

if [[ "$mode" == stream_forward ]]; then
    DUPLEX_DATA_DIR="${DUPLEX_DATA_DIR:-/opt/huawei/dataset/ccb_data/data/omni/duplex_aqa}"
    DUPLEX_VAL_DIR="${DUPLEX_VAL_DIR:-$DUPLEX_DATA_DIR}"
    MODEL_PATH="${MODEL_PATH:-/opt/huawei/dataset/infra_data/downloaded_models/2748}"
    RM_MODEL_PATH="${RM_MODEL_PATH:-/opt/huawei/dataset/downloaded_models/Qwen3.8-27B}" # streamreward 评分模型权重路径，最后不要加/
    # ===== 2. 资源、batch 与长度 =====
    # verifier 共用训练资源；llm 使用 RM_NNODES 指定的独立奖励池。
    export STREAMING_REWARD_SCORER="${STREAMING_REWARD_SCORER:-verifier}"
    case "$STREAMING_REWARD_SCORER" in
        verifier) export HUANYU_REWARD_MODE=rule_based RM_NNODES=0 ;;
        llm) export HUANYU_REWARD_MODE=RM RM_NNODES="${RM_NNODES:-1}" ;;
        *) echo 'FATAL: STREAMING_REWARD_SCORER 必须为 llm 或 verifier' >&2; exit 2 ;;
    esac

    export NPUS_PER_NODE="${NPUS_PER_NODE:-${MA_NUM_GPUS:-16}}"
    export NUM_NPUS="${NUM_NPUS:-$NPUS_PER_NODE}" # Actor 资源池每节点卡数，包含其共置 rollout。
    export NNODES="${NNODES:-$(( ${MA_NUM_HOSTS:-2} - RM_NNODES ))}"
    export RM_N_GPUS_PER_NODE="${RM_N_GPUS_PER_NODE:-$NPUS_PER_NODE}"
    export RM_TP="${RM_TP:-4}"

    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
    PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-4}"
    LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-4}"
    # DUPLEX_MAX_SESSIONS 可提高每副本的会话上限，ROLLOUT_MAX_NUM_SEQS 可进一步限制。
    ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-${DUPLEX_MAX_SESSIONS:-16}}"
    MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
    MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8192}" # 包含逐 unit 观测及生成 token。
    ROLLOUT_PROMPT_LENGTH="${ROLLOUT_PROMPT_LENGTH:-$((MAX_PROMPT_LENGTH + 32))}" # 引擎 prompt 预算，保留模板余量。
    ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 128))}" # 引擎总上下文上限。
    ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-$ROLLOUT_MAX_MODEL_LEN}" # 每次引擎调度的 token 总预算。
    MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-$ROLLOUT_MAX_MODEL_LEN}" # 动态 batch 下每卡训练及 log_prob 的 token 预算。
    RM_RESPONSE_LENGTH="${RM_RESPONSE_LENGTH:-2048}" # GenRM 最多生成的评分 token 数。
    RM_MAX_MODEL_LEN="${RM_MAX_MODEL_LEN:-32768}" # GenRM 总上下文上限。
    RM_PROMPT_LENGTH="${RM_PROMPT_LENGTH:-$((RM_MAX_MODEL_LEN - RM_RESPONSE_LENGTH))}" # GenRM 输入 prompt 上限。

    PROJECT_NAME="${PROJECT_NAME:-omni_mix_qwen36}" # 日志平台的项目名。
    EXPERIMENT_NAME="${EXPERIMENT_NAME:-huanyu_duplex_aqa}"
    TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-2}" # 正整数限制训练 step，null 或 -1 按 epoch 结束。
    train_files=$DUPLEX_DATA_DIR
    val_files=$DUPLEX_VAL_DIR
    dataset_module=verl_omni_ext.data.duplex_nqna_dataset
    dataset_class=DuplexNQNADataset
    reply_builder=default
    trainer_mode=omni_sync
    DUPLEX_MAX_UNITS="${DUPLEX_MAX_UNITS:-128}"
    DUPLEX_MAX_SESSIONS="${DUPLEX_MAX_SESSIONS:-16}"
    HUANYU_USE_PRECOMPUTE="${HUANYU_USE_PRECOMPUTE:-0}"
    RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"
    ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-true}"
    ACTOR_LR="${ACTOR_LR:-1e-6}"
    ACTOR_WEIGHT_DECAY="${ACTOR_WEIGHT_DECAY:-0.1}"
    ROLLOUT_INIT_TIMEOUT="${ROLLOUT_INIT_TIMEOUT:-3600}"
    ROLLOUT_STAGE_INIT_TIMEOUT="${ROLLOUT_STAGE_INIT_TIMEOUT:-3600}"
    ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
    ROLLOUT_TOP_K="${ROLLOUT_TOP_K:-20}"
    ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
    ROLLOUT_REPETITION_PENALTY="${ROLLOUT_REPETITION_PENALTY:-1.05}"
    SAVE_FREQ="${SAVE_FREQ:--1}"
    TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
    CHECKPOINT_SAVE_CONTENTS="${CHECKPOINT_SAVE_CONTENTS:-['model','extra']}"
else
    MODEL_PATH="${MODEL_PATH:-/opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/omni/sft_1021_stage1/2000}" # 参考 b02 actor checkpoint（复现参考权重）。
    NPUS_PER_NODE="${NPUS_PER_NODE:-16}"
    NUM_NPUS="${NUM_NPUS:-$NPUS_PER_NODE}" # Actor 资源池每节点卡数，包含其共置 rollout。
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}" # GBS，每步 prompt 数。
    PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
    LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}"
    ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-${DUPLEX_MAX_SESSIONS:-8}}"
    MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
    MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8192}" # 包含逐 unit 观测及生成 token；参考 b02 上下文预算 8192。
    ROLLOUT_PROMPT_LENGTH="${ROLLOUT_PROMPT_LENGTH:-8192}" # 引擎 prompt 预算，参考 b02 配置。
    ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-8192}" # 引擎总上下文上限，参考 b02 配置。
    ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}" # 每次引擎调度的 token 总预算，参考 b02 配置。
    MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-8192}" # 动态 batch 下每卡训练及 log_prob 的 token 预算，参考 b02 配置。
    DUPLEX_MAX_UNITS="${DUPLEX_MAX_UNITS:-1200}" # 单个样本最多喂多少个 unit，超过即标记 truncated。
    ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-false}" # 默认将 Actor 参数保留在 NPU。
    PROJECT_NAME="${PROJECT_NAME:-huanyu-duplex-gspo}" # 日志平台的项目名。
    EXPERIMENT_NAME="${EXPERIMENT_NAME:-b02-G8-gbs32-lr2e-6-ep3-wu3-scheme01}" # 参考 b02 recipe 命名。
    SAVE_FREQ="${SAVE_FREQ:-25}" # checkpoint 保存间隔，参考 b02 recipe。
    TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-1}" # 正整数限制训练 step，null 或 -1 按 epoch 结束；参考 b02 recipe 75 步。
    if [[ "$mode" == prefill ]]; then
        data_dir=/opt/huawei/dataset/workspace_lyj_guiyang/0328/huanyu_rl_share_20261117
        train_file="${SCHEME01_TRAIN_FILE:-$data_dir/train_prefill.jsonl}"
        val_file="${SCHEME01_VAL_FILE:-$data_dir/valid_prefill.jsonl}"
        SCHEME01_SCORE_HTTP_CONFIG="${SCHEME01_SCORE_HTTP_CONFIG:-/opt/huawei/dataset/workspace_lyj_guiyang/0328/VeRL_omni_actor_sft_model_20261109/artifacts/mtp128-b02-20261115/http/client-cloud.json}"
        Q36_CKPT_DIR=$MODEL_PATH
        PYTHON_BIN="${PYTHON:-python3}"
        NNODES="${NNODES:-1}"
        TEST_FREQ="${TEST_FREQ:-5}"
        HUANYU_RAW_ROLLOUT_LOGPROBS=1
        HUANYU_GRAPH_MODE=0
        HUANYU_PRECISION_PROFILE=full
        ROLLOUT_PREFIX_CACHING=false
        ROLLOUT_CORRECTION_BYPASS=false
        shuffle=false
        val_temperature=0.7
        val_top_p=0.8
        val_top_k=100
    else
        train_file="${SCHEME01_TRAIN_FILE:-/opt/huawei/dataset/ccb_data/data/omni/smoke_train.jsonl}"
        val_file="${SCHEME01_VAL_FILE:-$train_file}"
        SCHEME01_SCORE_HTTP_CONFIG="${SCHEME01_SCORE_HTTP_CONFIG:-/opt/huawei/dataset/hfy_guiyang/code/config/client-cloud.json}"
        NNODES="${NNODES:-2}"
    fi
    dataset_module=verl_omni_ext.plugins.scheme01.b800_dataset
    dataset_class=Scheme01B800Dataset
    reply_builder=$b800_builder
    train_files="['$train_file']"
    val_files="['$val_file']"
    trainer_mode=duplex_audio_sync
    HUANYU_USE_PRECOMPUTE="${HUANYU_USE_PRECOMPUTE:-1}"
fi

Q36_CKPT_DIR="${Q36_CKPT_DIR:-/opt/huawei/dataset/downloaded_models/Qwen3.6-35B-A3B-whisper-0814-rl}"
ROLLOUT_TP="${ROLLOUT_TP:-4}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}"
ROLLOUT_N="${ROLLOUT_N:-8}" # 每个 prompt 的轨迹数。
# ===== 双工 NQNA 适配器参数 =====
NQNA_FPS="${NQNA_FPS:-1.0}" # 视频帧率。
NQNA_CHUNK_SEC="${NQNA_CHUNK_SEC:-1.0}" # chunk 粒度（秒），对齐 vllm-omni 的 unit（1秒=16000samples）。
NQNA_CONTEXT_RATIO="${NQNA_CONTEXT_RATIO:-0.005}" # context 段占总时长的比例。

# ===== 双工 rollout 节奏与 reply_meta =====
DUPLEX_MAX_EMPTY_POLLS="${DUPLEX_MAX_EMPTY_POLLS:-60}" # 每次决策前最多空轮询次数；调大容忍更长的尾部静默（收尾竞态窗口）。
ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-true}"
ACTOR_OFFLOAD_POLICY="${ACTOR_OFFLOAD_POLICY:-true}"
HUANYU_RUN_DIR="${HUANYU_RUN_DIR:-$PROJECT_ROOT/runs/huanyu_$(date +%Y%m%d_%H%M%S)_$$}" # 本次日志、checkpoint 和生成结果目录。
if [[ "$TOTAL_TRAINING_STEPS" == -1 ]]; then TOTAL_TRAINING_STEPS=null; fi

# 与 Huanyu Ray 入口一致，兼容平台每卡调用一次脚本的场景。
if (( !_dry_run )); then
    if [[ -v LOCAL_RANK ]]; then
        if [[ ! "$LOCAL_RANK" =~ ^(0|[1-9][0-9]*)$ ]]; then
            echo 'FATAL: invalid LOCAL_RANK' >&2
            exit 2
        fi
        if [[ "$LOCAL_RANK" != 0 ]]; then
            echo "[duplex-train] local_rank=$LOCAL_RANK skipping duplicate node launcher"
            exit 0
        fi
    fi
    unset LOCAL_RANK RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK GROUP_WORLD_SIZE ROLE_RANK ROLE_WORLD_SIZE
    for _key in ${!TORCHELASTIC_@}; do unset "$_key"; done
fi

# Submit once from the head of the existing Ray cluster.
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-1}"
if (( !_dry_run )) && [[ -n "${VC_TASK_INDEX:-}" && "$VC_TASK_INDEX" != 0 ]]; then
    if [[ ! "$VC_TASK_INDEX" =~ ^[1-9][0-9]*$ ]]; then
        echo 'FATAL: invalid VC_TASK_INDEX' >&2
        exit 2
    fi
    echo "[duplex-train] rank=$VC_TASK_INDEX using an existing Ray cluster; launch training on rank 0"
    exit 0
fi
# 同步末尾 CLI 覆盖后的真实 rollout TP，供精度与权重对齐补丁使用。
_effective_tp="$ROLLOUT_TP"
for _arg in "$@"; do
    _key="${_arg%%=*}"
    while [[ "$_key" == +* ]]; do _key="${_key#+}"; done
    if [[ "$_key" == actor_rollout_ref.rollout.tensor_model_parallel_size ]]; then
        _effective_tp="${_arg#*=}"
    fi
done


duplex_prepare_ascend() {
    # 1) 加载 Ascend CANN 与 ATB 运行时环境（需临时放宽 -eu 避免官方脚本读取未定义变量退出）
    export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
    for _env_file in "$ASCEND_HOME_PATH/set_env.sh" "$ASCEND_HOME_PATH/../nnal/atb/set_env.sh"; do
        if [[ -f "$_env_file" ]]; then
            set +eu
            source "$_env_file"
            _source_status=$?
            set -eo pipefail
            if (( _source_status != 0 )); then
                echo "FATAL: could not source $_env_file (exit $_source_status)" >&2
                exit "$_source_status"
            fi
        fi
    done

    # 2) 强制注入 jemalloc 规避当前镜像 glibc ptmalloc 在多模态/MoE 扩展析构时的堆损坏 ("corrupted size vs. prev_size")
    if [[ "${LD_PRELOAD:-}" != *jemalloc* ]]; then
        _JEMALLOC=${Q36_JEMALLOC_LIBRARY:-}
        if [[ -z "$_JEMALLOC" ]]; then
            for _candidate in /usr/lib/"$(uname -m)"-linux-gnu/libjemalloc.so.2 /usr/lib64/libjemalloc.so.2 /usr/lib/libjemalloc.so.2; do
                if [[ -r "$_candidate" ]]; then
                    _JEMALLOC=$_candidate
                    break
                fi
            done
        fi
        if [[ -z "$_JEMALLOC" || ! -r "$_JEMALLOC" ]]; then
            echo "FATAL: jemalloc is required on this image to prevent heap corruption; set Q36_JEMALLOC_LIBRARY to its path" >&2
            exit 1
        fi
        export LD_PRELOAD="$_JEMALLOC${LD_PRELOAD:+:$LD_PRELOAD}"
    fi
}

if [[ "$mode" == stream_forward ]] && (( !_dry_run )); then duplex_prepare_ascend; fi

# ===== 4. 进程环境：同时显式传给 Ray worker，避免沿用旧 raylet 的变量 =====
RUNTIME_ENV=(
    "PYTHONPATH=$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" # 让各节点的 worker 导入当前 ext 仓库。
    "Q36_CKPT_DIR=$Q36_CKPT_DIR" # 同时导出给 driver 和 Ray worker，避免继承旧 raylet 的视觉权重路径。
    "VERL_OMNI_EXT_DUPLEX_WORKER_PATCHES=1" # 双工 worker 补丁走 vllm_omni.general_plugins 入口；AR/NPU worker 不消费 worker_extension_cls。
    "VERL_OMNI_EXT_PATCH_STRICT=1" # 必要的兼容补丁失效时立即报错。
    "CANN_KNOWLEDGE_BANK_PROCESS_NUM=0" # 关闭 CANN 算子调优知识库：它用 multiprocessing.Manager()（fork）起服务进程，会继承训练 actor 的整堆，每 rank 白占 ~10GB。
    "DUPLEX_MAX_SESSIONS=${DUPLEX_MAX_SESSIONS:-}" # Huanyu duplex 自带部署配置的单副本并发，空值沿用 profile。

    "VLLM_OMNI_REAL_STREAM=${VLLM_OMNI_REAL_STREAM:-1}" # 1=发布逐请求真实流整数快照，不缓存媒体特征。
    "HUANYU_NATIVE_SDPA_REFERENCE=${HUANYU_NATIVE_SDPA_REFERENCE:-1}" # 1=原生文本注意力读取现有 KV cache 用 SDPA 计算；需 actor text=sdpa、eager、无 CP，不缓存媒体特征。
    "HUANYU_ACTOR_STREAM_SDPA_REFERENCE=${HUANYU_ACTOR_STREAM_SDPA_REFERENCE:-1}" # 1=actor 按真实 prefill/decode 边界和 rollout TP 头分区计算 SDPA；需上述 native SDPA、GDN stream 和 text=sdpa。
    "HUANYU_SDPA_BATCH_TP=${HUANYU_SDPA_BATCH_TP:-1}" # 在 SDPA 的 batch 维并行计算 rollout TP 分片。

    "HUANYU_RAW_ROLLOUT_LOGPROBS=${HUANYU_RAW_ROLLOUT_LOGPROBS:-1}" # 1=引擎报告原始模型 logprob（不做重复惩罚/温度），仅影响诊断字段，便于与 actor old_log_probs 对齐比较。
    "HUANYU_BULK_EXPERT_LOAD=${HUANYU_BULK_EXPERT_LOAD:-0}" # 1=未量化 Huanyu MoE 整块加载；保留原生 TP 切分，减少逐专家小拷贝。

    "VLLM_WORKER_MULTIPROC_METHOD=spawn" # 推理子进程使用 spawn 启动方式。
    "VLLM_USE_V1=0" # 沿用当前 OmniMix 后端的版本兼容开关。
    "USE_OPTIMIZED_MODEL=0" # 关闭镜像中的替代模型实现。
    "ASCEND_SECURITY_CHECK_DISABLED=1" # 沿用 Ascend 镜像的安全检查兼容设置。
    "VERL_DATAPROTO_SERIALIZATION_METHOD=numpy" # DataProto 跨进程序列化方式。
    "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1" # 由训练框架管理 NPU 可见设备。
    "RAY_DEDUP_LOGS=${RAY_DEDUP_LOGS:-1}" # 合并重复 worker 日志，设 0 可逐 worker 排查。
    "VERL_LOGGING_LEVEL=${VERL_LOGGING_LEVEL:-INFO}" # DEBUG 可还原逐 unit 诊断。
    "HYDRA_FULL_ERROR=1" # Hydra 异常打印完整调用栈。
    "PYTHONUNBUFFERED=1" # Python 日志实时输出。
    "WANDB_MODE=${WANDB_MODE:-offline}" # 使用 wandb logger 时默认离线记录。
    "TENSORBOARD_DIR=${TENSORBOARD_DIR:-$HUANYU_RUN_DIR/tensorboard}" # 使用 TensorBoard logger 时的输出目录。
)

# ===== 5. 媒体输入：默认冻结 encoder/projector/ViT，在线编码，不使用缓存 =====
RUNTIME_ENV+=(
    "HUANYU_FREEZE_AUDIO=true" # Huanyu 音频编码器和投影层冻结状态。
    "HUANYU_TRAIN_AUDIO_ENCODER=false" # 不更新音频编码器权重。
    "HUANYU_TRAIN_AUDIO_PROJECTOR=false" # 不更新音频投影层权重。
    "HUANYU_AQA_AUDIO_TRAIN=0" # 使用通用多模态路径，不启用纯音频 AQA 限制。
    "HUANYU_STEM_TEXT_TRAIN=0" # 不强制纯文本 STEM 路径。
    "HUANYU_LOGPROBS_CHUNK_SIZE=${HUANYU_LOGPROBS_CHUNK_SIZE:-256}" # 按 token 分块计算 log-prob，0 使用上游路径。
    "HUANYU_USE_PRECOMPUTE=$HUANYU_USE_PRECOMPUTE" # B800/prefill 使用 TQ 音频 embedding，AQA 在线编码。
    "HUANYU_EMBED_CACHE_DIR=${HUANYU_EMBED_CACHE_DIR:-}" # 启用缓存时填写与模型、数据匹配的缓存目录。

    "MINICPMO_USE_PRECOMPUTE=0" # 禁用不兼容的 Whisper 旧缓存路径。
    "MINICPMO_TUNE_AUDIO=0" # 关闭旧路径的音频解冻开关。
    "MINICPMO_TUNE_VISION=0" # 冻结视觉编码器。
    "MINICPMO_USE_CUSTOM_DATASET=1" # 启用自定义多模态数据集兼容逻辑。
    "MINICPMO_ENABLE_MM_FORWARD=1" # 启用多模态训练前向。
    "MINICPMO_ALLOW_PACKED_MM_FORWARD=1" # 允许已有多模态前向兼容逻辑。
    "MINICPMO_DISABLE_MM_DEDUP=1" # 避免跨样本媒体去重影响训练对齐。
    "MINICPMO_VIDEO_FPS=${MINICPMO_VIDEO_FPS:-1.0}" # 数据行未指定时的视频抽帧频率。
    "MINICPMO_VIDEO_MAX_FRAMES=${MINICPMO_VIDEO_MAX_FRAMES:-8}" # 数据行未指定时的帧数上限，沿用 OmniMix 默认值。
    "MINICPMO_MM_PROMPT_BUDGET=${MINICPMO_MM_PROMPT_BUDGET:-$ROLLOUT_PROMPT_LENGTH}" # 多模态展开的 prompt token 预算。
)

# ===== 6. Huanyu 精度与 graph：full 使用参考实现并关闭 graph =====
# 切换单个参考算子进行实验时，同时把 HUANYU_PRECISION_PROFILE 改为 custom。
RUNTIME_ENV+=(
    "HUANYU_PRECISION_PROFILE=${HUANYU_PRECISION_PROFILE:-full}" # full 校验完整精度策略，custom 允许独立实验。
    "HUANYU_GRAPH_MODE=${HUANYU_GRAPH_MODE:-0}" # 0 使用 eager，1 开启推理 graph，full 仅允许 0。
    "MINICPMO_HUANYU_GDN_FP32_TRAINING=${MINICPMO_HUANYU_GDN_FP32_TRAINING:-1}" # 训练 GDN 使用 FP32 参考计算。
    "HUANYU_GDN_STREAM_REFERENCE=${HUANYU_GDN_STREAM_REFERENCE:-1}" # 1=训练 GDN 按实际 unit prefill / 单 token decode 分段；只传整数边界，不缓存特征。
    "HUANYU_GDN_SHORT_PREFILL=${HUANYU_GDN_SHORT_PREFILL:-1}" # 按实际长度计算短 GDN prefill，减少 padding 行的参考循环。
    "HUANYU_GDN_TRIANGULAR_PREFILL=${HUANYU_GDN_TRIANGULAR_PREFILL:-1}" # 1=单块 GDN prefill 使用 FP32 三角求解。
    "HUANYU_GDN_BATCH_TP=${HUANYU_GDN_BATCH_TP:-1}" # 合并同一轨迹的 GDN TP 分片调度，状态仍按分片独立。
    "HUANYU_GDN_BATCH_TRAIN_ONLY=${HUANYU_GDN_BATCH_TRAIN_ONLY:-1}" # 批量 GDN 仅作用于 actor update。
    "MINICPMO_GDN_FP32_REFERENCE=${MINICPMO_GDN_FP32_REFERENCE:-1}" # rollout GDN 使用 FP32 参考计算。
    "MINICPMO_HUANYU_LAYERWISE_RELOAD=${MINICPMO_HUANYU_LAYERWISE_RELOAD:-1}" # 权重同步采用 Huanyu 逐层加载。
    "MINICPMO_HYBRID_BLOCK_ZERO_REFERENCE=${MINICPMO_HYBRID_BLOCK_ZERO_REFERENCE:-1}" # 启用混合块零初始化参考行为。
    "MINICPMO_ISOLATE_MEDIA_ENCODERS=${MINICPMO_ISOLATE_MEDIA_ENCODERS:-1}" # 媒体编码器使用独立精度处理。
    "MINICPMO_GDN_CACHE_BARRIER=${MINICPMO_GDN_CACHE_BARRIER:-1}" # GDN 状态缓存读写增加同步保护。
    "MINICPMO_GDN_PREFILL_REFERENCE=${MINICPMO_GDN_PREFILL_REFERENCE:-1}" # GDN prefill 使用参考实现。
    "MINICPMO_GDN_L2NORM_REFERENCE=${MINICPMO_GDN_L2NORM_REFERENCE:-1}" # GDN L2 归一化使用参考实现。
    "MINICPMO_GDN_CONV_REFERENCE=${MINICPMO_GDN_CONV_REFERENCE:-1}" # GDN 卷积使用参考实现。
    "MINICPMO_GDN_GATING_REFERENCE=${MINICPMO_GDN_GATING_REFERENCE:-1}" # GDN 门控使用参考实现。
    "MINICPMO_PRIVATE_HYBRID_CACHE=${MINICPMO_PRIVATE_HYBRID_CACHE:-1}" # 使用独立混合模型状态缓存。
    "MINICPMO_STABLE_LINEAR=${MINICPMO_STABLE_LINEAR:-1}" # 启用稳定线性层计算路径。
    "MINICPMO_ROW_FP32_REDUCTION=${MINICPMO_ROW_FP32_REDUCTION:-0}" # 1=注意力输出投影保留 FP32 分片结果，TP 求和后再转 BF16；增加该次通信量。
    "HUANYU_ACTOR_ROW_FP32=${HUANYU_ACTOR_ROW_FP32:-0}" # 1=训练输出投影也采用相同 TP2 分片顺序及 FP32 求和；需推理 TP2 且启用上一项。
    "HUANYU_ACTOR_TEXT_ATTN_IMPLEMENTATION=${HUANYU_ACTOR_TEXT_ATTN_IMPLEMENTATION:-sdpa}" # 文本 attention 实现，配置与 streamed SDPA 开关联动。
    "HUANYU_TEXT_ROPE_FP32=${HUANYU_TEXT_ROPE_FP32:-0}" # 1=训练/推理统一 FP32 RoPE 频率；前向时恢复被 FSDP 转成 BF16 的常量。
    "HUANYU_ROUTER_FP32=${HUANYU_ROUTER_FP32:-0}" # 1=MoE 路由 logits/权重保持 FP32；需同时设置 MINICPMO_HF_ROUTER_REFERENCE=0。
    "HUANYU_ROUTER_FP32_COMBINE=${HUANYU_ROUTER_FP32_COMBINE:-0}" # 1=推理 expert 合并也保留 FP32 路由权重，合并后恢复 BF16 输出；配合上一项。
    "HUANYU_ROUTER_FP32_TOPK=${HUANYU_ROUTER_FP32_TOPK:-0}" # 1=推理 topk 权重使用训练侧 softmax/topk/归一化顺序；需 HUANYU_ROUTER_FP32=1。
    "HUANYU_ROUTER_STABLE_LINEAR=${HUANYU_ROUTER_STABLE_LINEAR:-0}" # 1=gate 使用固定归约、FP32 输出的 BF16 点积，保持整批/单 token 一致；需 HUANYU_ROUTER_FP32=1。
    "MINICPMO_HF_NORM_REFERENCE=${MINICPMO_HF_NORM_REFERENCE:-0}" # 是否替换为 HF 归一化参考路径。
    "MINICPMO_HF_ROUTER_REFERENCE=${MINICPMO_HF_ROUTER_REFERENCE:-0}" # 是否替换为 HF MoE 路由参考路径。
    "MINICPMO_HF_TEXT_ROPE_REFERENCE=${MINICPMO_HF_TEXT_ROPE_REFERENCE:-0}" # 是否启用文本 RoPE 参考路径。
    "MINICPMO_MOE_MATCH_ROLLOUT=${MINICPMO_MOE_MATCH_ROLLOUT:-0}" # 是否启用 MoE rollout 对齐实验。
    "MINICPMO_ISOLATE_FULL_ATTENTION=${MINICPMO_ISOLATE_FULL_ATTENTION:-0}" # 是否隔离 full-attention 计算。
    "MINICPMO_VISION_POSITION_REFERENCE=${MINICPMO_VISION_POSITION_REFERENCE:-0}" # 是否启用视觉位置参考路径。
    "HUANYU_DUPLEX_ACTOR_IMAGE_PROCESSOR=${HUANYU_DUPLEX_ACTOR_IMAGE_PROCESSOR:-0}" # 1=双工相机帧使用与 actor 相同的像素处理。
    "MINICPMO_NATIVE_VISION_REFERENCE=${MINICPMO_NATIVE_VISION_REFERENCE:-0}" # 是否启用原生视觉参考路径。
    "MINICPMO_MOE_TP_REFERENCE=${MINICPMO_MOE_TP_REFERENCE:-0}" # 0=关闭；2/4=训练侧匹配相同 rollout TP 的 MoE 分片和 BF16 求和，保留梯度。
    "MINICPMO_ROW_TP_REFERENCE=${MINICPMO_ROW_TP_REFERENCE:-0}" # 行并行 TP4 参考模式，0 关闭、4 开启。
    "MINICPMO_FSDP2_PIN_MEMORY=0" # 关闭 FSDP2 CPU offload 锁页内存。
    "Q36_BACKWARD_PREFETCH=${Q36_BACKWARD_PREFETCH:-off}" # 默认关闭反向预取，沿用已验证行为。
    "MINICPMO_GDN_STATE_BF16=${MINICPMO_GDN_STATE_BF16:-1}" # 关闭 FP32 参考时的旧 GDN 状态精度开关。
    "HUANYU_JOB_DETERMINISM=0" # 默认不启用整作业强制确定性模式。
)

# ===== 7. Ascend 执行与通信 =====
RUNTIME_ENV+=(
    "VLLM_ASCEND_ENABLE_NZ=0" # 禁止推理权重转换为 NZ 格式。
    "VLLM_ASCEND_WEIGHT_NZ_MODE=0" # 关闭 vLLM Ascend 权重 NZ 模式。
    "ASCEND_WEIGHT_NZ_MODE=0" # 关闭 Ascend 侧权重 NZ 模式。
    "ASCEND_ENABLE_TRANS_DATA_CACHE=0" # 关闭权重布局转换缓存。
    "MULTI_STREAM_MEMORY_REUSE=2" # 沿用多流内存复用策略。
    "TASK_QUEUE_ENABLE=0" # 沿用已验证的任务队列设置。
    "ASCEND_LAUNCH_BLOCKING=${ASCEND_LAUNCH_BLOCKING:-0}" # 设为 1 可同步定位算子异常，但会降低吞吐。
    "ACLNN_CACHE_LIMIT=${ACLNN_CACHE_LIMIT:-100000}" # ACLNN 算子缓存容量。
    "TE_PARALLEL_COMPILER=${TE_PARALLEL_COMPILER:-1}" # TBE 并行编译进程数；默认 1，压低 host 侧峰值内存（编译变慢但不易被 OOM killer 杀）。
    "CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}" # Ascend CPU 亲和性配置。
    "ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-3}" # Ascend 运行时日志级别。
    "HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-7200}" # HCCL 集合通信执行超时秒数。
    "HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-7200}" # HCCL 建链超时秒数。
    "HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-64000}" # HCCL 通信端口起点。
    "ACL_DEVICE_SYNC_TIMEOUT=${ACL_DEVICE_SYNC_TIMEOUT:-7200}" # NPU 同步超时秒数。
    "TORCH_DIST_TIMEOUT=${TORCH_DIST_TIMEOUT:-3600}" # PyTorch 分布式超时秒数。
    "HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}" # HCCL 算子展开模式。
    "HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-${SOCKET_IFNAME:-eth0}}" # HCCL 使用的网卡。
    "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-${SOCKET_IFNAME:-eth0}}" # Gloo 使用的网卡。
    "TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-${SOCKET_IFNAME:-eth0}}" # 推理 TP 通信使用的网卡。
)

# ===== 8. 诊断与 GenRM 日志 =====
RUNTIME_ENV+=(
    "HUANYU_GEN_TIMING=${HUANYU_GEN_TIMING:-0}" # 开启 gen 各阶段的 host_wall 计时日志。
    "HUANYU_GEN_TIMING_ENGINE_EVERY=${HUANYU_GEN_TIMING_ENGINE_EVERY:-100}" # 引擎每隔多少轮采集一次计时。
    "HUANYU_FORWARD_PROFILE_DIR=${HUANYU_FORWARD_PROFILE_DIR:-}" # 非空时启用已安装的 forward profiler 钩子。
    "HUANYU_FORWARD_PROFILE_START=${HUANYU_FORWARD_PROFILE_START:-101}" # forward profiler 开始采集的迭代号。
    "HUANYU_FORWARD_PROFILE_ACTIVE=${HUANYU_FORWARD_PROFILE_ACTIVE:-30}" # forward profiler 采集的迭代数。
    "HUANYU_FORWARD_PROFILE_LEVEL=${HUANYU_FORWARD_PROFILE_LEVEL:-1}" # Ascend profiler 详细程度，支持 1 或 2。
    "HUANYU_FORWARD_PROFILE_MODEL=${HUANYU_FORWARD_PROFILE_MODEL:-2748}" # profiler 只匹配该模型目录名。
    "MINICPMO_HUANYU_ALIGNMENT_CAPTURE_DIR=${MINICPMO_HUANYU_ALIGNMENT_CAPTURE_DIR:-}"
    "MINICPMO_HANG_PROBE=${MINICPMO_HANG_PROBE:-0}" # 开启训练挂起诊断。
)

# ===== 9. 数据读取与 chat template =====
ARGS=(
    "trainer.device=npu" # 使用 Ascend NPU 训练。
    "++ray_kwargs.ray_init.address=\"$RAY_ADDRESS\"" # 强制连接已经启动的 Ray 集群。
    "data.train_files=$train_files"
    "data.val_files=$val_files"
    "data.train_batch_size=$TRAIN_BATCH_SIZE" # 每个采样批次的 prompt 数。
    "data.train_max_samples=${TRAIN_MAX_SAMPLES:--1}" # -1 使用全部训练样本。
    "data.val_max_samples=${VAL_MAX_SAMPLES:--1}" # -1 使用全部验证样本。
    "data.max_prompt_length=$MAX_PROMPT_LENGTH" # 展开后的 prompt 长度上限。
    "data.max_response_length=$MAX_RESPONSE_LENGTH" # 训练侧 response 长度上限。
    "data.shuffle=$shuffle"
    "data.seed=${DATA_SEED:-42}" # 数据随机种子。
    "data.filter_overlong_prompts=${FILTER_OVERLONG:-false}" # 是否预先过滤超长 prompt，沿用 OmniMix 默认关闭。
    "data.filter_overlong_prompts_workers=${FILTER_WORKERS:-64}" # 超长样本预过滤并行进程数。
    "data.truncation=error" # 遇到仍超限的样本时报告错误，避免静默截断媒体。
    "data.custom_cls.path=pkg://$dataset_module"
    "data.custom_cls.name=$dataset_class"
    "++data.nqna_fps=$NQNA_FPS" # NQNA 视频帧率。
    "++data.nqna_chunk_sec=$NQNA_CHUNK_SEC" # NQNA chunk 粒度（秒）。
    "++data.nqna_context_ratio=$NQNA_CONTEXT_RATIO" # NQNA context 段比例。
    # rollout._target_ 换成 ext 的 OmniRolloutConfig（上游 RolloutConfig 没有 duplex
    # 字段，engine_workers 按 yaml _target_ 实例化时不换会 TypeError）；duplex 子键
    # 同理要带 _target_，否则 hydra 把它当普通 dict 实例化。
    "++actor_rollout_ref.rollout._target_=verl_omni_ext.features.fullduplex.rollout.config.OmniRolloutConfig"
    "++actor_rollout_ref.rollout.duplex._target_=verl_omni_ext.features.fullduplex.rollout.config.DuplexRolloutConfig"
    "++actor_rollout_ref.rollout.duplex.max_empty_polls=$DUPLEX_MAX_EMPTY_POLLS" # 每次决策前最多空轮询次数。
    "++actor_rollout_ref.rollout.duplex.max_units=$DUPLEX_MAX_UNITS" # 单样本 unit 上限，超过标记 truncated。
    "++actor_rollout_ref.rollout.duplex.unit_ms=${DUPLEX_UNIT_MS:-960}" # 参考 b02 的 unit 时长 960ms。
    "++actor_rollout_ref.rollout.duplex.reply_meta_builder=$reply_builder" # reply_meta 轮切分构建器注册名。
)

# ===== 10. 模型适配、冻结范围与训练精度 =====
ARGS+=(
    "actor_rollout_ref.model.path=\"$MODEL_PATH\"" # Actor/Ref 的初始 checkpoint。
    "actor_rollout_ref.model.external_lib=verl_omni_ext.models.qwen3_6_huanyu" # 显式导入 Huanyu 训练适配器。
    "actor_rollout_ref.model.architecture=Qwen36HuanyuForTraining" # 防止按 HF 原始架构误选 Whisper 适配器。
    "actor_rollout_ref.model.model_stage=thinker" # 只训练 thinker 阶段。
    "actor_rollout_ref.model.trust_remote_code=true" # 允许 checkpoint 的自定义模型代码。
    "++actor_rollout_ref.model.override_config.attn_implementation=${ATTN_IMPLEMENTATION:-eager}" # 训练 attention 实现。
    "++actor_rollout_ref.model.override_config.stream_input=false" # 使用非流式输入。
    "++actor_rollout_ref.model.override_config.huanyu_freeze_audio=true" # 冻结音频 encoder 和 projector。
    "++actor_rollout_ref.model.override_config.huanyu_train_audio_encoder=false" # 音频编码器不参与优化。
    "++actor_rollout_ref.model.override_config.huanyu_train_audio_projector=false" # 音频投影层不参与优化。
    "++actor_rollout_ref.model.override_config.huanyu_sync_each_microbatch=true" # 每个 microbatch 同步分片梯度，避免累计未分片梯度。
    "actor_rollout_ref.model.lora_rank=0" # 不启用 LoRA，训练未冻结的完整参数。
    "actor_rollout_ref.model.use_remove_padding=false" # Huanyu 多模态前向保留 padding。
    "actor_rollout_ref.model.enable_gradient_checkpointing=true" # 用重计算降低激活显存占用。
    "actor_rollout_ref.model.enable_activation_offload=${ACTIVATION_OFFLOAD:-false}" # 是否将激活卸载到 CPU。
    'actor_rollout_ref.model.exclude_modules=".*model\.visual.*|.*model\.audio_encoder.*|.*model\.audio_projection.*|.*tts.*|.*talker.*|.*code2wav.*|.*code_predictor.*"' # 排除冻结媒体模块及音频生成模块。
    "actor_rollout_ref.actor.freeze_vision_tower=true" # 冻结视觉编码器。
    "actor_rollout_ref.actor.fsdp_config.model_dtype=${ACTOR_MODEL_DTYPE:-bfloat16}" # Actor 参数加载精度，沿用 OmniMix 的 FP32 默认值。
    "actor_rollout_ref.ref.fsdp_config.model_dtype=${REF_MODEL_DTYPE:-bfloat16}" # Ref 参数加载精度。
    "actor_rollout_ref.rollout.dtype=${ROLLOUT_DTYPE:-bfloat16}" # vLLM rollout 模型计算精度。
)

# ===== 11. Actor 优化器、GSPO 损失与 batch =====
ARGS+=(
    "actor_rollout_ref.actor.trainer_type=policy_gradient" # 使用策略梯度训练器。
    "actor_rollout_ref.actor.optim.lr=${ACTOR_LR:-2e-6}" # 优化器学习率，参考 b02 recipe。
    "actor_rollout_ref.actor.optim.weight_decay=${ACTOR_WEIGHT_DECAY:-0.0}" # 参考 b02 无权重衰减。
    "actor_rollout_ref.actor.optim.clip_grad=${ACTOR_CLIP_GRAD:-1.0}" # 梯度范数裁剪阈值。
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE" # 每次优化的 prompt 数。
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU" # 静态 batch 时的每卡序列数。
    "actor_rollout_ref.actor.use_dynamic_bsz=${ACTOR_DYNAMIC_BSZ:-false}" # 根据 token 数拆分训练 microbatch。
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU" # 每卡动态训练 token 上限。
    "actor_rollout_ref.actor.use_torch_compile=false" # 训练端关闭 torch.compile。
    "actor_rollout_ref.actor.use_kl_loss=false" # 不加入对 Ref 的 KL loss。
    "actor_rollout_ref.actor.entropy_coeff=0" # 不在 loss 中加入熵奖励。
    "actor_rollout_ref.actor.entropy_from_logits_with_chunking=true" # 分块计算词表熵，降低显存峰值。
    "actor_rollout_ref.actor.entropy_from_logits_chunk_size=512" # 每次熵计算处理的 token 数。
    "actor_rollout_ref.actor.entropy_checkpointing=${ACTOR_ENTROPY_CHECKPOINTING:-true}" # 开启后重算熵，降低显存峰值、增加计算。
    "actor_rollout_ref.actor.policy_loss.loss_mode=gspo" # 使用 GSPO 策略损失。
    "actor_rollout_ref.actor.clip_ratio_low=3e-4" # GSPO 概率比下侧裁剪范围。
    "actor_rollout_ref.actor.clip_ratio_high=4e-4" # GSPO 概率比上侧裁剪范围。
    "actor_rollout_ref.actor.clip_ratio_c=10.0" # 双重裁剪的额外边界。
    "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean" # 先按序列内 token 再按序列平均 loss。
)

# ===== 12. FSDP 分片、offload 与 Ref log_prob =====
ARGS+=(
    "actor_rollout_ref.actor.strategy=fsdp2" # Actor 使用 FSDP2 分片。
    "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1" # Actor 不启用 Ulysses 序列并行。
    "actor_rollout_ref.actor.fsdp_config.fsdp_size=-1" # 使用整个 Actor world 作为分片范围。
    "actor_rollout_ref.actor.fsdp_config.param_offload=$ACTOR_PARAM_OFFLOAD" # Actor 参数可卸载到 CPU。
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD:-false}" # 是否卸载优化器状态。
    "actor_rollout_ref.actor.fsdp_config.forward_prefetch=${ACTOR_FORWARD_PREFETCH:-false}" # 是否预取下一层参数。
    "actor_rollout_ref.actor.fsdp_config.use_orig_params=true" # 保留原始参数视图。
    "actor_rollout_ref.actor.fsdp_config.use_torch_compile=false" # FSDP 层关闭编译。
    "actor_rollout_ref.actor.fsdp_config.offload_policy=${ACTOR_OFFLOAD_POLICY:-false}" # 是否启用 FSDP CPUOffloadPolicy。
    "actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true" # 前向后重新分片以释放完整参数。
    "actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=true" # 引擎层同步启用分块熵计算。
    "actor_rollout_ref.actor.fsdp_config.entropy_from_logits_chunk_size=512" # 引擎层熵计算 token 分块大小。
    "actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=${ACTOR_ENTROPY_CHECKPOINTING:-true}" # 与 actor 层保持一致。
    "actor_rollout_ref.ref.strategy=fsdp2" # Ref 使用 FSDP2。
    "actor_rollout_ref.ref.ulysses_sequence_parallel_size=1" # Ref 不启用序列并行。
    "actor_rollout_ref.ref.fsdp_config.fsdp_size=-1" # Ref 使用全局分片组。
    "actor_rollout_ref.ref.fsdp_config.param_offload=${REF_PARAM_OFFLOAD:-true}" # Ref 参数卸载到 CPU。
    "actor_rollout_ref.ref.fsdp_config.forward_prefetch=${REF_FORWARD_PREFETCH:-true}" # Ref 是否预取参数。
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" # Ref 静态 log_prob 每卡序列数。
    "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${REF_LOG_PROB_DYNAMIC_BSZ:-false}" # Ref log_prob 使用动态 batch。
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU" # Ref log_prob 每卡 token 预算。
    "actor_rollout_ref.ref.entropy_checkpointing=false" # Ref 关闭熵重算。
    "actor_rollout_ref.ref.entropy_from_logits_with_chunking=false" # Ref 不另开熵分块路径。
)

# ===== 13. rollout 引擎、采样与权重同步 =====
ARGS+=(
    "actor_rollout_ref.rollout.name=vllm_omni" # 使用 vLLM-Omni 生成引擎。
    "actor_rollout_ref.rollout.mode=async" # 使用异步请求接口，训练循环仍由 omni_sync 调度。
    "+actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl_omni_ext.features.fullduplex.agent_loop_tq.AgentLoopManagerTQDuplex"
    "++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode=duplex" # 双工输出：逐 unit 的 listen/speak 决策流。
    "++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name=qwen3_6_huanyu" # 显式选择 Huanyu rollout pipeline。
    "++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_mode=duplex_thinker" # 单 stage 0 + 原生双工控制面（Huanyu 无 Talker/Code2Wav）。
    "++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.worker_extension_cls=verl_omni_ext.models.qwen3_6_huanyu.worker_extension.HuanyuColocateWorkerExtension" # 安装共置权重同步与诊断扩展。
    "++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.additional_config.weight_nz_mode=0" # 引擎内禁用权重 NZ 转换。
    "++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.additional_config.rl_config.enabled=true" # 开启引擎 RL 配置。
    # Model loading and post-load initialization share this startup deadline.
    "++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.init_timeout=${ROLLOUT_INIT_TIMEOUT:-1800}"
    "++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.stage_init_timeout=${ROLLOUT_STAGE_INIT_TIMEOUT:-1800}"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N" # 每个 prompt 的采样次数。
    "actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE:-0.7}" # 参考 b02 采样温度。
    "actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P:-0.8}" # 参考 b02 核采样阈值。
    "actor_rollout_ref.rollout.top_k=${ROLLOUT_TOP_K:-100}" # 参考 b02 候选 token 数。
    "++actor_rollout_ref.rollout.repetition_penalty=${ROLLOUT_REPETITION_PENALTY:-1.0}" # 参考 b02 无重复惩罚（默认 1.05 伤音频 token）。
    "++actor_rollout_ref.rollout.engine_kwargs.q36_sampling.frequency_penalty=${ROLLOUT_FREQUENCY_PENALTY:-0.0}" # 按出现次数惩罚 token。
    "++actor_rollout_ref.rollout.engine_kwargs.q36_sampling.presence_penalty=${ROLLOUT_PRESENCE_PENALTY:-0.0}" # 对已出现 token 施加惩罚。
    "actor_rollout_ref.rollout.ignore_eos=${ROLLOUT_IGNORE_EOS:-false}" # false 时生成 EOS 后可提前停止。
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP" # 每个副本的 TP 卡数。
    "actor_rollout_ref.rollout.data_parallel_size=1" # 每个引擎内部的 DP 大小，副本数由资源池另算。
    "actor_rollout_ref.rollout.pipeline_model_parallel_size=1" # 不启用流水线并行。
    "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL:-0.8}" # rollout 的 NPU 内存预算比例。
    "actor_rollout_ref.rollout.max_num_seqs=$ROLLOUT_MAX_NUM_SEQS" # 每个引擎同时调度的序列上限。
    "actor_rollout_ref.rollout.max_model_len=$ROLLOUT_MAX_MODEL_LEN" # 推理总上下文上限。
    "actor_rollout_ref.rollout.max_num_batched_tokens=$ROLLOUT_MAX_NUM_BATCHED_TOKENS" # 单轮推理调度 token 预算。
    "actor_rollout_ref.rollout.prompt_length=$ROLLOUT_PROMPT_LENGTH" # 推理 prompt 长度预算。
    "actor_rollout_ref.rollout.response_length=$MAX_RESPONSE_LENGTH" # 推理输出长度预算。
    "actor_rollout_ref.rollout.load_format=safetensors" # 使用 safetensors 权重格式。
    "actor_rollout_ref.rollout.free_cache_engine=${ROLLOUT_FREE_CACHE_ENGINE:-true}" # 训练阶段释放推理缓存占用。
    "actor_rollout_ref.rollout.enable_prefix_caching=${ROLLOUT_PREFIX_CACHING:-false}" # 是否复用 prompt 前缀 KV cache。
    "actor_rollout_ref.rollout.enable_chunked_prefill=${ROLLOUT_CHUNKED_PREFILL:-false}" # 是否将长 prompt 分块 prefill。
    "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${ROLLOUT_LOG_PROB_DYNAMIC_BSZ:-false}" # old_log_prob 使用动态 batch。
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU" # old_log_prob 每卡 token 预算。
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" # old_log_prob 静态每卡序列数。
    "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${UPDATE_WEIGHTS_BUCKET_MB:-1024}" # 权重同步分桶大小，单位 MiB。
    "actor_rollout_ref.rollout.agent.default_agent_loop=omni_single_turn_agent" # 双工请求必须走能携带 pipeline/多模态音频的 agent loop；默认 single_turn_agent 不带。
    "actor_rollout_ref.rollout.val_kwargs.n=1" # 每个验证 prompt 只生成一条结果。
    "actor_rollout_ref.rollout.val_kwargs.temperature=$val_temperature"
    "actor_rollout_ref.rollout.val_kwargs.top_p=$val_top_p"
    "actor_rollout_ref.rollout.val_kwargs.top_k=$val_top_k"
)
# 如果 TP 是 Hydra 插值，交给配置解析，shell 只对已知的整数计算默认并发。
_agent_workers="${ROLLOUT_NUM_WORKERS:-}"
if [[ -z "$_agent_workers" && "$_effective_tp" =~ ^[1-9][0-9]*$ ]]; then
    _agent_workers=$((NUM_NPUS * NNODES / _effective_tp))
fi
if [[ -n "$_agent_workers" ]]; then
    ARGS+=("actor_rollout_ref.rollout.agent.num_workers=$_agent_workers")
fi

if [[ "$mode" == stream_forward ]]; then
    RUNTIME_ENV+=(
        "LD_PRELOAD=${LD_PRELOAD:-}" # 显式透传 jemalloc 给所有 Ray worker，防止 Ray 剥离 preload 导致堆损坏。
        "CPATH=/usr/include${CPATH:+:$CPATH}"
        "TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/cache/.torch_extension}"
        "RAY_USAGE_STATS_ENABLED=0"
        "HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
        "HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
        "SOCKET_IFNAME=${SOCKET_IFNAME:-eth0}"
        "STREAMING_REWARD_SCORER=$STREAMING_REWARD_SCORER" # Ray reward worker 与 driver 使用同一 scorer。
        "GENRM_FALLBACK_ON_ERROR=${GENRM_FALLBACK_ON_ERROR:-similarity}" # GenRM 调用失败时的评分回退方式。
        "GENRM_DUMP_DIR=${GENRM_DUMP_DIR:-}" # 非空才落盘 GenRM 逐样本请求和评分。
    )
    # ===== 14. 奖励：默认 verifier 规则奖励，可通过 STREAMING_REWARD_SCORER=llm 切换独立 reward 池 =====
    export STREAMING_REWARD_AGGREGATOR=${STREAMING_REWARD_AGGREGATOR:-pauc}
    export FORCE_QWENVL_VIDEO_READER=${FORCE_QWENVL_VIDEO_READER:-decord}
    export STREAMING_SILENT_SENTINEL=${STREAMING_SILENT_SENTINEL:-$'\n\n<|vision_start|>'}
    export STREAMING_ROLLOUT_MODE=${STREAMING_ROLLOUT_MODE:-boundary_gate}

    export STREAMING_REWARD_OUTSPAN_WEIGHT_END=1.0
    export STREAMING_REWARD_OUTSPAN_WEIGHT_START=0.0
    export STREAMING_REWARD_OUTSPAN_WARMUP_STEPS=10
    export STREAMING_REWARD_OUTSPAN_ANNEAL_STEPS=20
    export STREAMING_REWARD_SPAN_PROXIMITY_SEC=0
    export STREAMING_REWARD_OUTSPAN_PER_TURN=${STREAMING_REWARD_OUTSPAN_PER_TURN:-0.05}
    export STREAMING_REWARD_OUTSPAN_SILENCE_BONUS=${STREAMING_REWARD_OUTSPAN_SILENCE_BONUS:-0.1}
    export STREAMING_REWARD_OUTSPAN_SILENCE_BONUS_START=0.0
    export STREAMING_REWARD_OUTSPAN_SILENCE_BONUS_WARMUP_STEPS=10
    export STREAMING_REWARD_OUTSPAN_SILENCE_BONUS_ANNEAL_STEPS=20

    export STREAMING_REWARD_MISS_WEIGHT_END=${STREAMING_REWARD_MISS_WEIGHT_END:-0.5}
    export STREAMING_REWARD_MISS_WEIGHT_START=${STREAMING_REWARD_MISS_WEIGHT_START:-0.0}
    export STREAMING_REWARD_MISS_WARMUP_STEPS=${STREAMING_REWARD_MISS_WARMUP_STEPS:-10}
    export STREAMING_REWARD_MISS_ANNEAL_STEPS=${STREAMING_REWARD_MISS_ANNEAL_STEPS:-30}

    export STREAMING_REWARD_REPETITION_WEIGHT=${STREAMING_REWARD_REPETITION_WEIGHT:-2}
    export STREAMING_REWARD_COMMON_PREFIX_WEIGHT=${STREAMING_REWARD_COMMON_PREFIX_WEIGHT:-2}

    ARGS+=(
        "reward.reward_manager.source=register"
        "reward.reward_manager.name=stream_reward"  # 使用双工 stream reward 评分的 StreamingRewardManager
        "reward.custom_reward_function.path=pkg://verl_omni_ext.reward.video_r1" # 使用 stream 评分函数
        "reward.custom_reward_function.name=compute_score" # stream 评分函数入口。
    )
    # 通过 STREAMING_REWARD_SCORER 环境变量控制走 reward 打分方式
    case "$STREAMING_REWARD_SCORER" in
        llm)
            RUNTIME_ENV+=(
                "VERL_USE_EXTERNAL_MODULES=verl_omni,verl_omni_ext,verl_omni_ext.models.qwen3_6_huanyu,verl_omni_ext.models.qwen3_5_moe" # 显式加载 Actor 和 GenRM 的训练侧适配器，不只依赖安装元数据发现。
                "VLLM_OMNI_EXTERNAL_MODULES=verl_omni_ext.models.qwen3_6_huanyu.engine_hooks,verl_omni_ext.models.qwen3_5_moe.vllm_omni" # 每个推理进程同时注册 Huanyu 与 GenRM 的 AR pipeline。
            )

            ARGS+=(
                "reward.reward_model.enable=true" # 启用奖励模型
                "reward.reward_model.enable_resource_pool=true" # 奖励模型使用独立卡池。
                "reward.reward_model.model_path=$RM_MODEL_PATH" # 奖励模型 checkpoint。
                "reward.reward_model.n_gpus_per_node=$RM_N_GPUS_PER_NODE" # 奖励池每节点卡数。
                "reward.reward_model.nnodes=$RM_NNODES" # 奖励池节点数。
                "reward.reward_model.rollout.name=vllm" # stream 使用 vLLM 部署 Qwen3.8-27B
                "reward.reward_model.rollout.tensor_model_parallel_size=$RM_TP" # stream 每副本 TP 卡数。
                "reward.reward_model.rollout.gpu_memory_utilization=${RM_GPU_MEM_UTIL:-0.7}"  # 独立奖励池内存比例。
                "reward.reward_model.rollout.free_cache_engine=false" # 独立奖励池保留引擎缓存。
                "reward.reward_model.rollout.prompt_length=$RM_PROMPT_LENGTH" # stream prompt 上限。
                "reward.reward_model.rollout.response_length=$RM_RESPONSE_LENGTH" # stream 输出上限。
                "reward.reward_model.rollout.max_model_len=$RM_MAX_MODEL_LEN" # stream 总上下文上限。
                "reward.reward_model.rollout.max_num_batched_tokens=${RM_MAX_NUM_BATCHED_TOKENS:-$RM_MAX_MODEL_LEN}" # stream 单轮调度 token 预算。
                "reward.reward_model.rollout.max_num_seqs=${RM_MAX_NUM_SEQS:-64}" # stream 每副本并发序列上限。
                "reward.reward_model.rollout.dtype=${RM_DTYPE:-bfloat16}" # 奖励模型推理精度。
                "reward.reward_model.rollout.enable_prefix_caching=false" # stream 关闭前缀缓存。
                "reward.reward_model.rollout.enable_chunked_prefill=false" # stream 不使用分块 prefill。
                "reward.reward_model.rollout.skip_tokenizer_init=false" # stream 初始化 tokenizer。
                "++reward.reward_model.rollout.full_determinism=false" # stream 不启用全确定性模式。
                "++reward.reward_model.rollout.seed=42" # stream 随机种子。
                "reward.reward_model.rollout.enforce_eager=false" # 默认图模式。
            )
            # Qwen3.8 reward 服务启动时默认使用快思考，所有评分请求沿用同一模板参数。
            if [[ "${RM_MODEL_PATH,,}" == *qwen3.8* ]]; then
                ARGS+=(
                    '++reward.reward_model.rollout.engine_kwargs.vllm.default_chat_template_kwargs={enable_thinking:true,reasoning_effort:low}'
                )
            fi
            ;;
        verifier)
            RUNTIME_ENV+=(
                "VERL_USE_EXTERNAL_MODULES=verl_omni,verl_omni_ext,verl_omni_ext.models.qwen3_6_huanyu" # 规则模式显式加载 Huanyu 训练适配器。
                "VLLM_OMNI_EXTERNAL_MODULES=verl_omni_ext.models.qwen3_6_huanyu.engine_hooks" # 规则模式只需要 Huanyu 推理扩展。
            )
            ARGS+=(
                "reward.reward_model.enable=false" # 规则模式不加载奖励模型。
                "reward.reward_model.enable_resource_pool=false" # 规则模式不申请额外奖励卡池。
            )
            ;;
        *) echo 'FATAL: STREAMING_REWARD_SCORER 必须为 llm 或 verifier' >&2; exit 2 ;;
    esac
else
    # ===== 14. 奖励：外部API =====
    RUNTIME_ENV+=(
        "VERL_USE_EXTERNAL_MODULES=verl_omni,verl_omni_ext,verl_omni_ext.models.qwen3_6_huanyu,verl_omni_ext.models.qwen3_5_moe" # 显式加载 Actor 和 GenRM 的训练侧适配器，不只依赖安装元数据发现。
        "VLLM_OMNI_EXTERNAL_MODULES=verl_omni_ext.models.qwen3_6_huanyu.engine_hooks,verl_omni_ext.models.qwen3_5_moe.vllm_omni" # 每个推理进程同时注册 Huanyu 与 GenRM 的 AR pipeline。
        "MISSING_REWARD_MASK=True" # 缺失奖励掩蔽开关
        "MAX_MISSING_REWARDS_PER_GROUP=2"
        "MAX_MISSING_REWARD_FRACTION=0.05"
        "SCHEME01_SCORE_HTTP_CONFIG=$SCHEME01_SCORE_HTTP_CONFIG"
        "DEBUG_MISSING_REWARD_SAMPLE=False"
        "DEBUG_SELECTED_DATA=False"
    )

    ARGS+=(
        "reward.reward_manager.source=register"
        "reward.reward_manager.name=duplex_audio_reward"
        "reward.custom_reward_function.path=pkg://verl_omni_ext.reward.duplex_audio.scheme01_b02"
        "reward.custom_reward_function.name=score"
        "reward.reward_model.enable=false"
    )
    ARGS+=(
        "++actor_rollout_ref.actor.optim.lr_warmup_steps=${ACTOR_LR_WARMUP_STEPS:-3}" # 参考 b02 预热 3 步。
        "++actor_rollout_ref.actor.optim.lr_scheduler_type=${ACTOR_LR_SCHEDULER_TYPE:-cosine}" # 参考 b02 余弦衰减。
        "++actor_rollout_ref.actor.optim.min_lr_ratio=${ACTOR_MIN_LR_RATIO:-0.1}" # 最低 LR 比例 0.1（衰减至 2e-7）。
    )
fi
if [[ "$mode" != stream_forward ]]; then
    # Any B800 validation batch can contain scheduled prefill rows and needs sampled actions.
    ARGS+=("actor_rollout_ref.rollout.calculate_log_probs=true" "actor_rollout_ref.rollout.val_kwargs.do_sample=true")
fi

# ===== 15. 算法、训练调度、验证与 checkpoint =====
ARGS+=(
    "algorithm.adv_estimator=grpo" # 根据同一 prompt 的多条奖励计算组内优势。
    "algorithm.trainer_type=policy_gradient" # 使用策略梯度算法路径。
    "algorithm.sample_source=online" # 每个 step 在线采样轨迹。
    "algorithm.use_kl_in_reward=false" # 不在奖励中附加 KL 惩罚。
    "algorithm.norm_adv_by_std_in_grpo=true" # 按组内标准差归一化优势。
    "algorithm.rollout_correction.bypass_mode=${ROLLOUT_CORRECTION_BYPASS:-false}" # true=用引擎 rollout 的原始 logprob 作 old_log_probs（behavior policy），显式修正训推不一致；需 HUANYU_RAW_ROLLOUT_LOGPROBS=1。
    "trainer.v1.trainer_mode=$trainer_mode"
    "trainer.n_gpus_per_node=$NUM_NPUS" # Actor 池每节点设备数，NPU 仍沿用此配置键名。
    "trainer.nnodes=$NNODES" # Actor 池节点数。
    "trainer.resume_mode=${RESUME_MODE:-disable}" # 默认不自动恢复旧 checkpoint。
    "trainer.val_before_train=${VAL_BEFORE_TRAIN:-false}" # 是否在首步训练前执行验证。
    "trainer.balance_batch=true" # 按序列长度均衡各训练 rank 的工作量。
    "trainer.critic_warmup=0" # GRPO 不设置 critic 预热步骤。
    "trainer.project_name=$PROJECT_NAME" # 日志项目名称。
    "trainer.experiment_name=$EXPERIMENT_NAME" # 日志实验名称。
    "trainer.default_local_dir=\"${DEFAULT_LOCAL_DIR:-$PROJECT_ROOT/checkpoints/$EXPERIMENT_NAME}\"" # checkpoint 输出目录。
    "trainer.rollout_data_dir=\"$HUANYU_RUN_DIR/rollout_dump\"" # 保存训练生成结果。
    "trainer.validation_data_dir=\"$HUANYU_RUN_DIR/validation_dump\"" # 保存验证生成结果。
    "actor_rollout_ref.actor.checkpoint.save_contents=${CHECKPOINT_SAVE_CONTENTS:-['model','optim','extra']}" # 参考 b02 保留优化器状态，供续训/对齐分析。
    "trainer.save_freq=${SAVE_FREQ:-25}" # checkpoint 保存间隔，参考 b02 recipe。
    "trainer.test_freq=${TEST_FREQ:--1}" # 每多少训练 step 验证一次。
    "trainer.total_epochs=${TOTAL_EPOCHS:-3}" # 参考 b02 recipe 3 轮。
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS" # 限制总更新步数，null 由 epoch 决定。
    "trainer.logger=${TRAINER_LOGGER:-[console]}" # 日志输出后端列表。
)

ARGS+=("trainer.max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP:-2}")

# ===== 执行部分：将同一配置同时应用于 driver 与 Ray worker =====
for _entry in "${RUNTIME_ENV[@]}"; do export "$_entry"; done
case "$HUANYU_GRAPH_MODE" in
    0|false) _eager=true; _compile=0; _disable=1 ;;
    1|true) _eager=false; _compile=1; _disable=0 ;;
    *) echo 'FATAL: HUANYU_GRAPH_MODE 必须为 0/1 或 false/true' >&2; exit 2 ;;
esac
if [[ "$HUANYU_PRECISION_PROFILE" == full && "$_eager" != true ]]; then
    echo 'FATAL: full 精度模式不能开启 graph；graph 实验需显式选择 custom' >&2
    exit 2
fi
RUNTIME_ENV+=(
    "VLLM_TORCH_COMPILE=$_compile" # 与 HUANYU_GRAPH_MODE 联动的推理编译开关。
    "TORCH_COMPILE_DISABLE=$_disable" # 与 graph 模式联动的编译禁用开关。
    "NPU_GRAPH_CAPTURE_DISABLE=$_disable" # 与 graph 模式联动的 NPU 捕图禁用开关。
)
ARGS+=(
    "actor_rollout_ref.rollout.enforce_eager=$_eager" # Actor rollout 的执行模式由 HUANYU_GRAPH_MODE 决定。
)

# 旧精度开关仍读环境变量。只传可直接确定的 TP，GDN/SDPA 从 worker 配置读取。
if [[ "$_effective_tp" =~ ^[1-9][0-9]*$ ]]; then
    RUNTIME_ENV+=("MINICPMO_HUANYU_ROLLOUT_TP=$_effective_tp")
else
    unset MINICPMO_HUANYU_ROLLOUT_TP
fi
_ENV_ARGS=()
for _entry in "${RUNTIME_ENV[@]}"; do
    export "$_entry"
    _key="${_entry%%=*}"
    _value="${_entry#*=}"
    _value="${_value//\\/\\\\}"
    _value="${_value//\"/\\\"}"
    _ENV_ARGS+=("++ray_kwargs.ray_init.runtime_env.env_vars.$_key=\"$_value\"")
done
if (( _dry_run )); then
    printf '%q ' "$PYTHON_BIN" -m verl_omni.trainer.main_omni "${ARGS[@]}" "${_ENV_ARGS[@]}" "$@"
    printf '\n'
    exit 0
fi

duplex_check_existing_cluster() {
    "$PYTHON_BIN" - "$RAY_ADDRESS" "$NNODES" "$NUM_NPUS" "$RM_NNODES" "$RM_N_GPUS_PER_NODE" <<'PY'
import sys

import ray

address = sys.argv[1]
actor_nodes, actor_npus, rm_nodes, rm_npus = map(int, sys.argv[2:])
if actor_nodes < 1 or actor_npus < 1 or rm_nodes < 0 or (rm_nodes and rm_npus < 1):
    sys.exit("Invalid actor or reward pool size")
required = sorted([actor_npus] * actor_nodes + [rm_npus] * rm_nodes, reverse=True)
ray.init(address=address, log_to_driver=False)
try:
    registered = sorted(
        (n["Resources"].get("NPU", 0) for n in ray.nodes() if n["Alive"]),
        reverse=True,
    )
    print(f"[duplex] Ray {address}: NPU/node={registered}, required={required} "
          f"(Actor/rollout: {actor_nodes} x {actor_npus} NPU, RM: {rm_nodes} x {rm_npus} NPU)", flush=True)
    if len(registered) < len(required) or any(have < need for have, need in zip(registered, required)):
        sys.exit("The requested pools do not fit the registered Ray nodes. NNODES counts Actor/rollout "
                 "nodes. LLM scoring also reserves RM_NNODES separate nodes. "
                 "For rule-based scoring set STREAMING_REWARD_SCORER=verifier.")
finally:
    ray.shutdown()  # Disconnect this probe from the existing cluster.
PY
}

[[ -d "$PROJECT_ROOT" ]] || { echo "FATAL: 仓库不存在：$PROJECT_ROOT" >&2; exit 2; }
# 数据、权重和缓存由框架按最终 Hydra 配置检查，避免误检查被 CLI 覆盖的默认路径。
cd -- "$PROJECT_ROOT"
mkdir -p -- "$HUANYU_RUN_DIR"
exec > >(tee -a "$HUANYU_RUN_DIR/console.log") 2>&1
printf '[duplex-train] mode=%s dataset=%s model=%s train=%s val=%s\n' \
    "$mode" "$dataset_class" "$MODEL_PATH" "$train_files" "$val_files"
if [[ "$mode" == stream_forward ]]; then
    printf '[duplex-train] reward=stream_reward scorer=%s\n' "$STREAMING_REWARD_SCORER"
    duplex_check_existing_cluster
else
    printf '[duplex-train] reward=duplex_audio_reward transport=tq\n'
fi
if [[ "$mode" == prefill ]]; then
    # CLI 可以覆盖 JSONL 清单，此时由 Dataset 按最终的 Hydra 配置读入。
    for arg in "$@"; do
        case "$arg" in
            data.train_files=*|++data.train_files=*) train_file='' ;;
            data.val_files=*|++data.val_files=*) val_file='' ;;
        esac
    done
    for file in "$train_file" "$val_file" "$SCHEME01_SCORE_HTTP_CONFIG"; do
        if [[ -n "$file" && ! -f "$file" ]]; then
            echo "Missing prefill input: $file" >&2
            exit 1
        fi
    done
fi
# ===== 前置自检：双工链路的三块硬契约，启动即验，不等到 worker 起引擎 =====
echo "=== 前置自检（duplex） ==="
"$PYTHON_BIN" - <<'PY'
from verl_omni_ext.models.qwen3_6_huanyu.rollout_adapter import Qwen36HuanyuRolloutAdapter
from verl_omni_ext.models.qwen3_6_huanyu.runtime_imports import load_huanyu_native

load_huanyu_native()

assert Qwen36HuanyuRolloutAdapter.__module__.startswith("verl_omni_ext."), (
    f"qwen3_6_huanyu 适配器来自 {Qwen36HuanyuRolloutAdapter.__module__}，不是 ext 实现"
)
stages = Qwen36HuanyuRolloutAdapter.build_stage_configs("duplex_thinker")
assert [stage.stage_id for stage in stages] == [0], f"duplex_thinker 只应有 stage 0，实际 {stages}"
assert Qwen36HuanyuRolloutAdapter.get_pipeline_id("duplex_thinker") == "qwen3_6_huanyu_duplex_thinker"

from verl_omni.workers.rollout.vllm_rollout.vllm_omni_ar_strategy import ARStrategy

assert getattr(ARStrategy, "_verl_omni_ext_duplex_server_patch", False), (
    "duplex server patch 未安装；检查 verl_omni_ext.features.fullduplex.rollout._server_patch"
)
print("✓ duplex_thinker 拓扑 + server patch")
PY
echo "=== 自检通过 ==="

printf '[duplex-train] Q36_CKPT_DIR=%s (exported; forwarded to Ray runtime_env)\n' "$Q36_CKPT_DIR"
printf '[duplex-train] actor=%sx%s ray=%s run=%s\n' "$NNODES" "$NUM_NPUS" "$RAY_ADDRESS" "$HUANYU_RUN_DIR"
printf '[duplex-train] host-memory offload: actor_param=%s actor_optim=%s ref_param=%s offload_policy=%s bucket_mb=%s TE_PARALLEL_COMPILER=%s\n' \
    "$ACTOR_PARAM_OFFLOAD" "$ACTOR_OPTIMIZER_OFFLOAD" "${REF_PARAM_OFFLOAD:-true}" \
    "$ACTOR_OFFLOAD_POLICY" "${UPDATE_WEIGHTS_BUCKET_MB:-1024}" "${TE_PARALLEL_COMPILER:-1}"
printf '[duplex-train] host memory (MiB): %s\n' "$(awk '/MemTotal|MemAvailable/ {printf "%s=%d ", $1, $2/1024} END {print ""}' /proc/meminfo)"
# ModelArts 容器有独立 cgroup 限额；host 的 2TB 不代表本作业能用 2TB。OOM 判断必须先看这个。
_cg_limit="unavailable"
_cg_current="unavailable"
_cg_events=""
if [[ -r /sys/fs/cgroup/memory.max ]]; then
    _cg_limit="$(cat /sys/fs/cgroup/memory.max)"
    _cg_current="$(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo unavailable)"
    _cg_events="$(grep -E '^(oom|oom_kill|oom_group_kill)' /sys/fs/cgroup/memory.events 2>/dev/null | tr '\n' ' ')"
elif [[ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]]; then
    _cg_limit="$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)"
    _cg_current="$(cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null || echo unavailable)"
    _cg_events="$(grep -E '^(oom_kill)' /sys/fs/cgroup/memory/memory.oom_control 2>/dev/null | tr '\n' ' ')"
fi
printf '[duplex-train] cgroup memory: limit=%s current=%s events=%s\n' "$_cg_limit" "$_cg_current" "$_cg_events"
printf '[duplex-train] cgroup memory note: host MemTotal above can exceed the job cgroup limit; the actor SIGKILL at update_weights is judged by the cgroup limit shown here.\n'
# 每 10s 采样 host/cgroup 与 RSS 前 5 进程，供下一次 update_weights 崩溃时还原内存曲线。
# 监控进程以脚本 PID 为父进程，exec 后 PID 不变，python 退出时监控自行结束。
if [[ "$mode" != stream_forward && "${HOST_MEM_MONITOR:-1}" == "1" ]]; then
    (
        set +e
        while kill -0 "$$" 2>/dev/null; do
            _ts="$(date '+%F %T')"
            _avail="$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)"
            _cg_used="$(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null || echo 0)"
            _cg_used="${_cg_used//[!0-9]/}"
            [[ -n "$_cg_used" ]] || _cg_used=0
            _top="$(ps -eo rss=,pid=,comm= --sort=-rss 2>/dev/null | head -5 | awk '{printf "%s:%s=%dMB ", $3, $2, int($1/1024)}')"
            _rss_sum="$(ps -eo rss= 2>/dev/null | awk '{s+=$1} END {print int(s/1024)}')"
            printf '%s host_avail_mb=%s cgroup_used_mb=%s rss_sum_mb=%s top5="%s"\n' \
                "$_ts" "$_avail" "$((_cg_used / 1048576))" "${_rss_sum:-0}" "$_top"
            sleep 10
        done
    ) >> "$HUANYU_RUN_DIR/host_mem.log" 2>&1 &
fi
exec "$PYTHON_BIN" -m verl_omni.trainer.main_omni "${ARGS[@]}" "${_ENV_ARGS[@]}" "$@"
