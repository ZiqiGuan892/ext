"""MiniCPM-o 5.0 插件包（槽位① thinker | 槽位② rollout | L2 补丁 | 槽位④ 数据集）。

模块级补丁必须在任何 remote code 被 import 之前执行——``from_pretrained`` 在
``configure_model`` 之前（fsdp/omni_impl.py），所以让 transformers 能 import 得动
remote code 的补丁放在这里，不是放在 ``configure_model`` 里。

顺序有讲究：
  1. ``apply_minicpmo_auto_register_guard`` 必须先落地——checkpoint 的
     processing_minicpmo.py 用 str 调 register，新版 transformers 拒收，连带
     modeling 的 import 都进不来。
  2. ``apply_minicpmo_automodel_fallback`` 在 config.json auto_map 缺
     "AutoModelForMultimodalLM" 时兜底；只在主调用失败后触发。
  3. ``apply_fsdp2_cpu_offload_pin_memory_patch`` 与 transformers 无关：verl
     硬编码 ``CPUOffloadPolicy(pin_memory=True)``（transformer_impl.py:443），
     Ascend 上 pin 掉整节点 ~200 GiB 主机内存、并把 sharded-grad 的 D2H 拷贝
     变非阻塞，正是第一个 loss.backward() 以 EH0002 "Argument [dst] must not be
     null" 崩掉的根源。见 fsdp_cpu_offload_pin.py 的模块 docstring。
"""
import logging

from verl_omni_ext.models.minicpmo_5_0.fsdp_cpu_offload_pin import apply_fsdp2_cpu_offload_pin_memory_patch
from verl_omni_ext.models.minicpmo_5_0.patches import (
    apply_minicpmo_auto_register_guard,
    apply_minicpmo_automodel_fallback,
)

logger = logging.getLogger(__name__)

from . import dataset  # noqa: F401
from . import thinker_adapter  # noqa: F401

apply_minicpmo_auto_register_guard()
apply_minicpmo_automodel_fallback()
apply_fsdp2_cpu_offload_pin_memory_patch()

# [2026-10-21 新增] GDN 精度补丁（从 whisper 包同步）：
# MiniCPM-o 5.0 的 LM 主干是 Qwen3.5-MoE，与 whisper 完全相同——
# 40 层中 30 层是 linear_attention（GDN），mamba_ssm_dtype='float32'。
# CANN 9.1.0 的内置算子只支持 bf16，必须降精度或走 FP32 参考实现。
# 与 whisper 包的 ensure_ascend_gdn_bf16_patched() 逻辑一致：
#   MINICPMO_GDN_FP32_REFERENCE=1（默认）→ install_fp32_gdn()（本地 FP32 recurrence）
#   MINICPMO_GDN_STATE_BF16=1（默认）→ bf16 降精度（CANN 兜底）
#   MINICPMO_GDN_STATE_BF16=0 → 原 dtype 直传（需要厂商 libcust_opapi.so）
import os
import torch

_GDN_BF16_ENV = "MINICPMO_GDN_STATE_BF16"

def ensure_ascend_gdn_bf16_patched():
    """Install FP32 GDN when configured; otherwise retain the legacy BF16 hook.

    与 whisper 包的同名函数逻辑一致（从 whisper __init__.py 复制简化版）。
    MiniCPM-o 5.0 与 Qwen3.6-whisper 共用同一 Qwen3.5-MoE LM 骨架，
    GDN 精度问题完全相同。
    """
    if os.environ.get("MINICPMO_GDN_FP32_REFERENCE", "0") == "1":
        from .gdn_precision import install_fp32_gdn
        install_fp32_gdn()
        return
    if os.environ.get(_GDN_BF16_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        print(
            f"[verl-omni] {_GDN_BF16_ENV}=0：不再把 GDN 的 fp32 ssm_state 降成 bf16，"
            "原 dtype 直传 npu_recurrent_gated_delta_rule（= 上游行为）。",
            flush=True,
        )
        return

    try:
        import vllm_ascend.ops.gdn as gdn_mod

        if not hasattr(torch.ops, "_C_ascend"):
            print(
                f"[verl-omni] {_GDN_BF16_ENV} 默认开，但 torch.ops._C_ascend 不存在 —— "
                "GDN bf16 转换**没有**生效（当前进程）。",
                flush=True,
            )
            return

        c_ascend = torch.ops._C_ascend
        if not hasattr(c_ascend, "npu_recurrent_gated_delta_rule"):
            print(
                f"[verl-omni] {_GDN_BF16_ENV} 默认开，但 _C_ascend 没有 "
                "npu_recurrent_gated_delta_rule —— GDN bf16 转换**没有**生效（当前进程），"
                "fp32 state 直传上游算子。",
                flush=True,
            )
            return

        target_op = c_ascend.npu_recurrent_gated_delta_rule
        if getattr(target_op, "_is_bf16_patched", False):
            return

        orig_call = target_op.default if hasattr(target_op, "default") else target_op

        class SafeGDNOpWrapper:
            def __init__(self, raw_op):
                self._raw_op = raw_op
                self._is_bf16_patched = True

            def __call__(self, *args, **kwargs):
                cast_back_list = []
                new_args = list(args)
                new_kwargs = {}
                for k, v in kwargs.items():
                    if isinstance(v, torch.Tensor):
                        if k == "g":
                            if v.dtype != torch.float32:
                                new_kwargs[k] = v.to(torch.float32)
                            else:
                                new_kwargs[k] = v
                        elif k in ("state", "beta", "query", "key", "value"):
                            if v.dtype != torch.bfloat16:
                                v_bf16 = v.to(torch.bfloat16)
                                if k == "state":
                                    cast_back_list.append((v_bf16, v))
                                new_kwargs[k] = v_bf16
                            else:
                                new_kwargs[k] = v
                        else:
                            new_kwargs[k] = v
                    else:
                        new_kwargs[k] = v

                out = self._raw_op(*new_args, **new_kwargs)

                for bf16_t, orig_fp32_t in cast_back_list:
                    orig_fp32_t.copy_(bf16_t)

                return out

            def __getattr__(self, name):
                return getattr(self._raw_op, name)

        wrapped_op = SafeGDNOpWrapper(orig_call)

        try:
            c_ascend.npu_recurrent_gated_delta_rule = wrapped_op
        except Exception:
            pass

        if hasattr(target_op, "default"):
            try:
                target_op.default = wrapped_op
            except Exception:
                pass

        print(
            f"[verl-omni][PID {os.getpid()}] Hooked "
            f"torch.ops._C_ascend.npu_recurrent_gated_delta_rule "
            f"({_GDN_BF16_ENV}=1：fp32 state 每步降 bf16)。",
            flush=True,
        )

    except Exception as e:
        print(f"[verl-omni][PID {os.getpid()}] Failed to hook torch.ops._C_ascend: {e}", flush=True)

ensure_ascend_gdn_bf16_patched()

# [2026-10-20 新增] rollout_sampling 补丁（从 whisper 包复制）：
# 把 repetition_penalty 从 hydra config 注入到 agent loop 的 sampling_params
# （上游 agent_loop.py:594 / agent_loop_tq.py:68 写死 1.0 → 无重复惩罚 → 2-gram 环复读）
# minicpmo_5_0 与 whisper 共用同一套 agent loop 代码，补丁逻辑通用。
from verl_omni_ext.models.minicpmo_5_0.rollout_sampling import (
    _patch_agent_loop_repetition_penalty,
)
_patch_agent_loop_repetition_penalty()

__all__ = ["MiniCPMO50ThinkerAdapter"]

try:
    from verl_omni_ext.models.minicpmo_5_0.rollout_adapter import MiniCPMO50RolloutAdapter
    from verl_omni_ext.models.minicpmo_5_0 import vllm_omni  # noqa: F401
    __all__.append("MiniCPMO50RolloutAdapter")
except ImportError as e:
    logger.warning(
        "MiniCPM-o 5.0 rollout adapter unavailable: %s. Training-side loading still works; "
        "rollout does not.",
        e,
    )