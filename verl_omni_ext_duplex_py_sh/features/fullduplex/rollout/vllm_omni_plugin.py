"""``vllm_omni.general_plugins`` 入口：把双工补丁投递到每个 vLLM-Omni 进程。

为什么需要这条投递路径：``worker_extension_cls`` 在 ``vllm-omni-xy`` 里只被
diffusion worker 消费（``vllm_omni/config/omni_config.py`` 把该字段列在
``_DIFFUSION_RUNTIME_CONFIG_FIELDS``），AR/NPU worker 从不 import 它，所以
挂在 ``HuanyuColocateWorkerExtension`` 上的补丁在真实 worker 进程里根本不会
执行。``vllm_omni.general_plugins`` 组由 ``load_omni_general_plugins()`` 在
引擎进程（``prepare_engine_environment``）和每个 worker（
``OmniWorkerMixin.__init__``）里加载，是 xy 自己保证的入口，不需要 gate。

默认不生效：只有当 ``VERL_OMNI_EXT_DUPLEX_WORKER_PATCHES`` 为真时才安装。
双工 rollout 的启动脚本/smoke 会设置该变量。这样常规单工 recipe（同一个
Huanyu 模型、同一个 fork）不会被非双工路径的补丁影响。

开启后 fail-closed：目标模块缺失或签名漂移直接 raise，进程启动即失败。
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

WORKER_PATCH_ENV = "VERL_OMNI_EXT_DUPLEX_WORKER_PATCHES"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _worker_patches_enabled() -> bool:
    return os.environ.get(WORKER_PATCH_ENV, "").strip().lower() in _TRUTHY


def install_in_vllm_omni_process() -> None:
    """entry point 函数：引擎/worker 进程内安装双工补丁（幂等）。"""
    if not _worker_patches_enabled():
        return

    # AR/NPU workers are guaranteed to load this entry point; an external
    # model-registration module may only have been imported in the server.
    from verl_omni_ext.models.qwen3_6_huanyu.bulk_expert_load import install_bulk_expert_load

    install_bulk_expert_load()
    print(f"[huanyu-bulk-worker-entry] pid={os.getpid()} "
          f"enabled={os.environ.get('HUANYU_BULK_EXPERT_LOAD', '0')}", flush=True)

    # 模型 worker 侧：RL logprob、duplex token offset、text-stage payload、
    # 5.0 Stage0 特殊 token 断言。目标缺失必须炸，不能静默降级。
    from verl_omni_ext.features.fullduplex.rollout.vllm_omni_worker_patch import (
        install_vllm_omni_worker_patches,
    )

    install_vllm_omni_worker_patches()
    print(f"verl_omni_ext duplex worker patches installed in pid={os.getpid()}", flush=True)

    # 服务进程侧（Orchestrator / data plane / chunk metadata）。正常路径已经由
    # ``_server_patch`` 在引擎进程装好，这里补 worker 进程和漏网进程；worker
    # 进程若没有服务端依赖（例如精简镜像），跳过而不是让 worker 起不来。
    try:
        from verl_omni_ext.features.fullduplex.rollout.vllm_omni_compat import (
            install_vllm_omni_compat,
        )

        install_vllm_omni_compat()
    except ImportError as exc:  # 服务端专属依赖缺失
        logger.warning("duplex server compat skipped in this process: %s", exc)


__all__ = ["WORKER_PATCH_ENV", "install_in_vllm_omni_process"]
