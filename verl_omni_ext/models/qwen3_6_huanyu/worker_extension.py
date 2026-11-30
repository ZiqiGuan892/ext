"""Mandatory Huanyu IPC binding, resolved by the native worker factory.

Unlike registry-side best-effort imports, a worker_extension_cls import cannot
be skipped while continuing to start that worker. Keep the base __new__, LoRA,
sleep and wake APIs; only the full Huanyu weight-update method is replaced.
"""

import inspect
import os
import socket

from verl_omni.workers.rollout.vllm_rollout.utils import vLLMOmniColocateWorkerExtension

from verl_omni_ext.features.fullduplex.rollout.vllm_omni_worker_patch import install_vllm_omni_worker_patches

from .cache_precision import install_huanyu_cache_precision
from .processor_compat import install_huanyu_processor_compat
from .prompt_expansion import install_huanyu_prompt_expansion
from .rollout_precision import install_huanyu_rollout_precision
from .weight_reload import bind_huanyu_weight_reload
from .precision_policy import report_policy
from .runtime_imports import report_native_source
from .video_rollout import install_huanyu_video_rollout


class HuanyuColocateWorkerExtension(vLLMOmniColocateWorkerExtension):
    pass


report_policy("rollout-worker")
bind_huanyu_weight_reload(HuanyuColocateWorkerExtension)
if os.environ.get("HUANYU_JOB_DETERMINISM") == "1":
    from .job_determinism import install_job_determinism_check
    install_job_determinism_check()
if os.environ.get("HUANYU_TEXT_AB_DETERMINISM") == "1":
    from .ab_determinism import install_ab_determinism_check
    install_ab_determinism_check()
if os.environ.get("HUANYU_SERVE_REPEAT_DETERMINISM") == "1":
    from .repeat_determinism import install_repeat_determinism_check
    install_repeat_determinism_check()
# Some native checkouts do not execute the external-module registry gate in
# the spawned worker. The explicit worker factory must install these too,
# before it constructs the model. Installation errors propagate to startup.
install_huanyu_processor_compat()
install_huanyu_prompt_expansion()
install_huanyu_video_rollout()
install_huanyu_rollout_precision()
install_huanyu_cache_precision()
from .gen_timing_engine import install_engine as _install_gen_timing_engine

_install_gen_timing_engine()
if os.environ.get("HUANYU_GRAPH_MODE") == "1":
    from .graph_runtime import install_graph_replay_reporter
    install_graph_replay_reporter()
if os.environ.get("HUANYU_EMBEDDING_AB_DIR", "").strip():
    from .prompt_embedding_probe import install_runtime_probe
    install_runtime_probe()
report_native_source("inference-worker")
# 原 fork 源码里的 RL logprob / duplex token-offset diff，按 L2 运行时注入到
# 模型 runner 与 sampler（worker 进程内）。
install_vllm_omni_worker_patches()
print(
    f"[huanyu-worker] explicit precision extension selected; host={socket.gethostname()} "
    f"pid={os.getpid()} source={__file__} "
    f"ipc_signature={inspect.signature(vLLMOmniColocateWorkerExtension.update_weights_from_ipc)}",
    flush=True,
)

# huanyu-forward-profile:begin
import os as _huanyu_profile_os
if _huanyu_profile_os.environ.get("HUANYU_FORWARD_PROFILE_DIR"):
    from .forward_profile import install as _install_huanyu_forward_profile
    _install_huanyu_forward_profile()
# huanyu-forward-profile:end
