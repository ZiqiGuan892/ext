"""训练范式注册目录 + main_omni env 注入 patch。

L2 patch：扩展 verl 的 ``get_ppo_ray_runtime_env`` 白名单，让
``MINICPMO_*`` / ``GENRM_*`` / ``HCCL_*`` 等环境变量透传到 Ray worker。

原因：verl 的 ``get_ppo_ray_runtime_env()`` 白名单（``PPO_RAY_RUNTIME_ENV``）
不含 verl-omni 专用变量（``MINICPMO_EMBED_CACHE_DIR`` 等），launch script
``export`` 的变量不进 Ray worker。

方案：patch ``verl.trainer.constants_ppo.get_ppo_ray_runtime_env``，在原函数
返回的 runtime_env 里追加 verl-omni 专用变量。这个函数在 verl 包内，不被
``runpy -m`` 覆盖（不像 ``verl_omni.trainer.main_omni.run_omni``）。

代码1 在 ``main_omni.py`` 的 ``run_omni`` 里直接写 ``config.ray_kwargs``，
代码2 作为 out-of-tree 插件仓不能改上游源码，改用扩展白名单函数。

See memory: feedback_ray_env_vars_propagation.md
"""
import os
from verl_omni_ext._patchkit import idempotent_patch

# ============================================================================
# L2 patch：扩展 get_ppo_ray_runtime_env 白名单
# ============================================================================
@idempotent_patch(
    name="inject_omni_env_vars",
    target_module="verl.trainer.constants_ppo",
    target_attr="get_ppo_ray_runtime_env",
    fingerprint="verl>=0.2.0",
    expected_signature=None,
    probe_signature=True,
)
def _patch_get_ppo_ray_runtime_env(original_fn, __patch_signature__=None):
    """扩展 get_ppo_ray_runtime_env 白名单，透传 verl-omni 专用 env vars。"""

    import os

    _ENV_PREFIXES = (
        "MINICPMO_",
        "GENRM_",
        "HCCL_",
        "Q36_",
        "DUPLEX_",
        "STREAMING_",
        "HUANYU_",
        "ROLLOUT_CORR_",
        "OMNI_",
        "VERL_OMNI_EXT_",
        "ACL_DEVICE_SYNC_TIMEOUT",
        "TORCH_DIST_TIMEOUT",
    )
    _ENV_KEYS = {
        # Shell exports alone cannot update an existing raylet's workers.
        # Keep plugin discovery and child-process imports on the driver's tree.
        "PYTHONPATH",
        "VERL_USE_EXTERNAL_MODULES",
        "VLLM_OMNI_EXTERNAL_MODULES",
        # Ray strips its own jemalloc preload. Explicitly restore the launcher's
        # allocator for model-inspection subprocesses, which otherwise SIGABRT
        # on the Qwen3.5-MoE import in this image. Preserve other requested libs.
        "LD_PRELOAD",
    }
    # Platform topology belongs to each worker node. Copying the driver's ID
    # makes separate superpods look like one HCCS domain and hangs broadcasts.
    _NODE_LOCAL_ENV_KEYS = {"HCCL_LOGIC_SUPERPOD_ID"}

    def _patched_get_ppo_ray_runtime_env(config=None):
        runtime_env = original_fn(config)
        for key in _NODE_LOCAL_ENV_KEYS:
            runtime_env["env_vars"].pop(key, None)

        injected = []
        for key, val in os.environ.items():
            # 保留 reward 所需变量，但节点本地 HCCL 配置不能跨节点复制。
            if key in _NODE_LOCAL_ENV_KEYS:
                continue
            runtime_env["env_vars"][key] = val
            injected.append(f"{key}={val}")

        if injected:
            print(
                f"[verl-omni-ext] env injection: {len(injected)} vars added to "
                f"runtime_env.env_vars",
                flush=True,
            )

        return runtime_env

    return _patched_get_ppo_ray_runtime_env


# 模块 import 时显式调用，执行 patch
_patch_get_ppo_ray_runtime_env()

def _wrap_alignment_worker_init(original):
    from functools import wraps

    @wraps(original)
    def init_model(self, *args, **kwargs):
        if (os.environ.get("HUANYU_GDN_STREAM_REFERENCE") != "1"
                and os.environ.get("HUANYU_ACTOR_STREAM_SDPA_REFERENCE") != "1"):
            return original(self, *args, **kwargs)
        from verl_omni_ext.models.qwen3_6_huanyu.qwen_precision.rollout_tp import rollout_tp_scope

        # 算法在创建 worker 前可以覆盖 rollout 配置。模型初始化以最终配置为准。
        with rollout_tp_scope(self.config.rollout.tensor_model_parallel_size):
            return original(self, *args, **kwargs)

    return init_model


@idempotent_patch(
    name="huanyu_alignment_verl_worker_rollout_tp",
    target_module="verl.workers.engine_workers",
    target_attr="ActorRolloutRefWorker",
    expected_signature="init_model",
    fingerprint="verl hybrid actor/rollout",
    probe_signature=True,
)
def _patch_alignment_verl_rollout_tp(original, __patch_signature__=None):
    return _wrap_alignment_worker_init(original)


@idempotent_patch(
    name="huanyu_alignment_worker_rollout_tp",
    target_module="verl_omni.workers.engine_workers",
    target_attr="ActorRolloutRefWorker",
    expected_signature="init_model",
    fingerprint="verl-omni hybrid actor/rollout",
    probe_signature=True,
)
def _patch_alignment_rollout_tp(original, __patch_signature__=None):
    return _wrap_alignment_worker_init(original)


if os.environ.get("HUANYU_GDN_STREAM_REFERENCE") == "1" or os.environ.get("HUANYU_ACTOR_STREAM_SDPA_REFERENCE") == "1":
    _patch_alignment_verl_rollout_tp()
    _patch_alignment_rollout_tp()

# Install before RewardModelManager forks its HTTP router process.
from verl_omni_ext.reward.router import patch_reward_router

patch_reward_router()

from verl_omni_ext.features.fullduplex.trainer import _install_compute_score_metrics_patch
_install_compute_score_metrics_patch()

if os.environ.get("MINICPMO_HUANYU_ALIGNMENT_CAPTURE_DIR", "").strip():
    from verl_omni_ext.models.qwen3_6_huanyu.alignment_capture import install_alignment_capture

    install_alignment_capture()


# Generation defaults are resolved per server in reward/genrm_verifier.py.
# Do not add a second global repetition-penalty override here: actor and judge
# may use different checkpoints and sampling parameters.
