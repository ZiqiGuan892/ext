"""Qwen3.6-35B-A3B-whisper 插件包（槽位① thinker | 槽位② rollout | L2 补丁 | 槽位④ 数据集）。

新模型 Qwen3.6-35B-A3B-whisper-0814-rl 与 MiniCPM-o 5.0 共享同一 Qwen3.5-MoE
LM 骨架与同一份 ``processing_minicpmo.py`` processor；差异在视觉塔（Qwen3-VL
deepstack + video 模态，模块路径 ``model.visual.*``）、音频编码器模块路径
（``model.audio_encoder.*`` 而非 ``apm.*``），且无 TTS。

模块级补丁必须在任何 remote code 被 import 之前执行——``from_pretrained`` 在
``configure_model`` 之前（fsdp/omni_impl.py），所以让 transformers 能 import 得动
remote code 的补丁放在这里，不是放在 ``configure_model`` 里。

顺序有讲究：
  1. ``apply_minicpmo_auto_register_guard`` 必须先落地——checkpoint 的
     processing_minicpmo.py 用 str 调 register，新版 transformers 拒收，连带
     modeling 的 import 都进不来。Processor 文件与 MiniCPM-o 5.0 byte-identical，
     风险相同，直接复用同一份 patch。
  2. ``apply_minicpmo_automodel_fallback`` 在 config.json auto_map 缺
     "AutoModelForMultimodalLM" 时兜底——新模型 auto_map 仅映射 AutoProcessor，
     模型类由环境内置 ``Qwen3_5MoeForConditionalGeneration`` 提供；fallback 路径
     不会触发，但保留以防环境变动。
  3. ``apply_fsdp2_cpu_offload_pin_memory_patch`` 与 transformers 无关：verl
     硬编码 ``CPUOffloadPolicy(pin_memory=True)``，Ascend 上会导致 EH0002 崩溃。
     LM 骨架与 MiniCPM-o 相同，问题相同，复用同一补丁。
"""
import logging
import os
import torch

from verl_omni_ext.models.qwen3_6_whisper.align_guard import report_align_fallback
from verl_omni_ext.models.qwen3_6_whisper.coll_probe import install as install_coll_trace_probe
from verl_omni_ext.models.qwen3_6_whisper.fsdp_backward_prefetch import apply_disable_default_backward_prefetch_patch
from verl_omni_ext.models.qwen3_6_whisper.fsdp_cpu_offload_pin import apply_fsdp2_cpu_offload_pin_memory_patch
from verl_omni_ext.models.qwen3_6_whisper.patches import (
    apply_minicpmo_auto_register_guard,
    apply_minicpmo_automodel_fallback,
)
from verl_omni_ext.models.qwen3_6_whisper.rollout_sampling import (
    _patch_agent_loop_repetition_penalty,
)
from verl_omni_ext.models.qwen3_6_whisper.worker_env import reconcile_worker_env

logger = logging.getLogger(__name__)

def apply_batch_invariant_sum_patch():
    try:
        import vllm_ascend.batch_invariant as bi_mod

        if hasattr(bi_mod, "reduce_sum") and not getattr(bi_mod, "_bool_sum_patched", False):
            orig_reduce_sum = bi_mod.reduce_sum

            def safe_reduce_sum(x, *args, **kwargs):
                if isinstance(x, torch.Tensor) and x.dtype == torch.bool:
                    out = orig_reduce_sum(x.to(torch.float32), *args, **kwargs)
                    return out.to(torch.long)
                return orig_reduce_sum(x, *args, **kwargs)

            bi_mod.reduce_sum = safe_reduce_sum
            bi_mod._bool_sum_patched = True
            logger.info(f"[PID {os.getpid()}] Successfully patched vllm_ascend.batch_invariant.reduce_sum for DT_BOOL!")
    except Exception as e:
        logger.warning(f"Failed to patch batch_invariant reduce_sum: {e}")

# GDN 循环状态的精度开关（A/B 用，见 ensure_ascend_gdn_bf16_patched 的 docstring）。
# 默认 1 = 保持历史行为（把 fp32 state 降成 bf16 再过算子），设 0 才交给算子原 dtype。
_GDN_BF16_ENV = "MINICPMO_GDN_STATE_BF16"

def ensure_ascend_gdn_bf16_patched():
    """Install FP32 GDN when configured; otherwise retain the legacy BF16 hook.

    The launcher now enables MINICPMO_GDN_FP32_REFERENCE. It uses a local
    recurrence and retains the working prefill pipeline; the historical notes
    below describe the legacy path selected when that switch is disabled.

    ``text_config.mamba_ssm_dtype='float32'``（ckpt config.json）→ vLLM
    ``Qwen3_5ForConditionalGenerationConfig.verify_and_update_config`` 把
    ``mamba_ssm_cache_dtype`` 置为 float32（vllm 侧 config.py:794）→
    ``MambaStateDtypeCalculator._mamba_state_dtype`` 推出 GDN 的 ``ssm_state``
    = torch.float32。上游 vllm-ascend 也正是**不加转换**直接把
    ``state=ssm_state`` 传进去（vllm_ascend/ops/gdn.py:469 / 494 / 578），
    并在 466-468 行注明「这个自定义算子的存在就是为了扩展 dtype 支持，例如
    float32 state」。

    **但本机跑不通 fp32**（2026-10-14 19:38 实测，设 ``=0`` 全 16 卡崩）：
    CANN 9.1.0 自己装了同名内置算子，而 vllm-ascend 扩展的 NEEDED 里写的是 CANN 的
    ``/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libopapi.so``，
    厂商那份支持 fp32 的 ``vendors/custom_transformer/op_api/lib/libcust_opapi.so``
    全仓没有任何 ``.so`` 把它列进 NEEDED（只有自引用），于是永远不会被加载。报错：
    ``call aclnnRecurrentGatedDeltaRule failed: AclNN_Parameter_Error(EZ1001):
    Tensor params.state not implemented for DT_FLOAT, should be in dtype support list
    [DT_BFLOAT16,]``。厂商 csrc 源码里 ``STATE_TYPE_SUPPORT_LIST`` 确实是
    ``{DT_BF16, DT_FLOAT}``，但那只是源码 —— 编进 ``libopapi.so`` 的是 CANN 自己
    那份 bf16-only 的实现。**所以在修好这条加载链之前，下面的降精度转换是硬约束，
    不是可以随便关掉的防御性代码。** 要试 fp32 只能让厂商库赢过 CANN 的，
    唯一不动 /vllm-workspace 的办法是 ``LD_PRELOAD`` 那份 ``libcust_opapi.so``
    （见 run 脚本里那行的注释）。

    本函数却在每次调用前把 fp32 state ``.to(torch.bfloat16)``、调用后把 bf16 结果
    ``copy_`` 回 fp32 buffer。Qwen3.6-whisper 的 LM 有 **30/40 层是
    linear_attention（GDN）**，于是**每一步 decode 都在给整条前缀的循环状态做 bf16
    舍入**：前缀还短时看不出来，越往后累积误差越大 —— 与实测形态一致（先几百字正常
    → 忽然跑偏 → 字级复读 → 自己停在换行），也与「复读与模态无关」（10-13 那轮纯文本
    GSM8K 37/44 复读）一致；训练侧参考实现保持 fp32，还额外造成 train/rollout 状态
    精度不一致。

    对照组：``models/minicpmo_5_0/`` **没有**这个补丁，同栈上跑得动。

    开关（本包 L2 ``inject_omni_env_vars`` 会把 ``MINICPMO_*`` 透传到 Ray worker，
    所以写在 run 脚本里就生效）::

        MINICPMO_GDN_STATE_BF16=1  默认，历史行为（= 本机唯一能跑的那条）
        MINICPMO_GDN_STATE_BF16=0  原 dtype 直传（上游行为）—— 用来 A/B 复读是否消失。
                                   本机需要配合 LD_PRELOAD 厂商 libcust_opapi.so，
                                   否则 CANN 内置实现直接报 DT_FLOAT 不支持。

    A/B 判据：跑 ``DEBUG_SAMPLES=4 DEBUG_MODE=1`` 各一次，比
    ``genrm_dump_qwen36/`` 里 ``repeat_hint`` 非空的比例。设 0 报
    ``should be in dtype support list [DT_BFLOAT16,]`` 就是上面那条加载链没解决。
    **不要指望 Triton 兜底**：``vllm_ascend/ops/gdn.py`` 的分支里只有两条路 ——
    decode/spec 走 ``torch.ops._C_ascend.npu_recurrent_gated_delta_rule``（469/494/578），
    prefill 走 ``chunk_gated_delta_rule``（551，只覆盖 prefill 段），没有第三条。
    仓内确实存在 Triton 版实现但都够不着这条路：``ops/triton/fla/`` 只有 ``chunk_*``
    系列、``ops/triton/kda/fused_recurrent_kda.py`` 是 KDA 不是 GDN、``_310p/`` 那份
    910_93 用不上；vLLM 自带的 ``third_party/flash_linear_attention/ops/fused_recurrent``
    反而被 vllm-ascend 用 pytorch 实现替换掉了 ``_packed_decode``
    （``patch/worker/patch_triton.py:226``）—— 即上游认为 Triton 的 recurrent 在 NPU 上不可用。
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
        # LD_PRELOAD 到底有没有跟着 runtime_env 进到这个 worker —— 只看这一行：
        # True 才说明厂商 libcust_opapi.so 真的进了本进程的全局符号作用域；False
        # 时下面再报 DT_FLOAT 不支持就**不能**解读成「fp32 没用」，而是 preload 没生效。
        _VENDOR_LIB = (
            "/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/"
            "vendors/custom_transformer/op_api/lib/libcust_opapi.so"
        )
        try:
            with open("/proc/self/maps", encoding="utf-8") as _f:
                _maps = _f.read()
            print(
                f"[verl-omni] GDN fp32 前置检查(pid={os.getpid()})："
                f"LD_PRELOAD={os.environ.get('LD_PRELOAD', '<unset>')}；"
                f"厂商 libcust_opapi.so 已在本进程 = {_VENDOR_LIB in _maps}",
                flush=True,
            )
        except OSError as _e:  # pragma: no cover - 仅诊断
            print(f"[verl-omni] GDN fp32 前置检查读 /proc/self/maps 失败：{_e}", flush=True)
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

        # 必须 print 不能 logger.info：本仓启动脚本把 VLLM_LOGGING_LEVEL 设成 WARN，
        # INFO 会被吞掉，于是「补丁到底钉上没有」在日志里查不到（静默补丁）。
        print(
            f"[verl-omni][PID {os.getpid()}] Hooked "
            f"torch.ops._C_ascend.npu_recurrent_gated_delta_rule "
            f"({_GDN_BF16_ENV}=1：fp32 state 每步降 bf16)。",
            flush=True,
        )

    except Exception as e:
        print(f"[verl-omni][PID {os.getpid()}] Failed to hook torch.ops._C_ascend: {e}", flush=True)

ensure_ascend_gdn_bf16_patched()
apply_batch_invariant_sum_patch()

def apply_model_stage_mapping_patch():
    try:
        import sys
        from vllm_omni.model_executor.models.minicpmo_5_0 import minicpmo_5_0_omni
        target_cls = minicpmo_5_0_omni.MiniCPMO50OmniForConditionalGeneration
        if getattr(target_cls, "_stage_mapped", False):
            return

        orig_init = target_cls.__init__

        def safe_init(self, *args, **kwargs):
            ensure_ascend_gdn_bf16_patched()
            apply_batch_invariant_sum_patch()
            vllm_cfg = kwargs.get("vllm_config", None)
            new_args = list(args)

            if vllm_cfg is None and new_args:
                for idx, arg in enumerate(new_args):
                    if hasattr(arg, "model_config"):
                        vllm_cfg = new_args.pop(idx)
                        break

            if vllm_cfg is None:
                cfg_candidate = kwargs.get("config", None)
                if hasattr(cfg_candidate, "model_config"):
                    vllm_cfg = cfg_candidate

            if vllm_cfg is None:
                frame = sys._getframe(1)
                while frame:
                    if "vllm_config" in frame.f_locals:
                        vllm_cfg = frame.f_locals["vllm_config"]
                        break
                    frame = frame.f_back

            if vllm_cfg is not None:
                kwargs["vllm_config"] = vllm_cfg
                if hasattr(vllm_cfg, "model_config"):
                    stage = getattr(vllm_cfg.model_config, "model_stage", None)
                    if stage in ("thinker", "text"):
                        vllm_cfg.model_config.model_stage = "llm"

            from .cache_precision import install as install_private_cache
            install_private_cache()
            from .vision_precision import prepare_rollout, install_rollout as install_hf_vision
            prepare_rollout(vllm_cfg)
            orig_init(self, *new_args, **kwargs)
            install_hf_vision(self)
            from .media_precision import install_rollout
            install_rollout()
            from .linear_precision import install_rollout as install_stable_linear
            install_stable_linear()
            from .norm_precision import install_rollout as install_hf_norm
            install_hf_norm(self)
            from .text_rope_precision import install_rollout as install_actor_text_rope
            install_actor_text_rope(self)
            from .router_precision import install_rollout as install_actor_router
            install_actor_router(self)
            from .gdn_precision import install_mixed_cache_barrier
            install_mixed_cache_barrier(self)
            if os.environ.get("MINICPMO_GDN_FP32_REFERENCE", "0") == "1":
                from .gdn_precision import install_fp32_gdn

                if not install_fp32_gdn():
                    raise RuntimeError("Qwen3.6 FP32 GDN requested but Ascend recurrent op was not loaded")

        target_cls.__init__ = safe_init
        target_cls._stage_mapped = True
        logger.info("[verl-omni-ext] Successfully injected vllm_config keyword-only resolver & stage mapping.")
    except Exception as e:
        logger.warning(f"Failed to patch stage mapping: {e}")

# `safe_apply` 里 `ORIGINAL FAILED` 的打印闸（每个 server 进程各自计数）：
# 前 _APPLY_FALLBACK_LOUD 次逐条打，之后每 _APPLY_FALLBACK_EVERY 次打一条。
# 上游对本模型必然失败、且失败后由我们自己扫 pad 区间恢复，属于设计路径
# （详见函数内注释），全量跑到后期每步几千条会把日志彻底刷满、也拖慢 rollout。
_APPLY_FALLBACK_LOUD = 1
_APPLY_FALLBACK_EVERY = 5000


def apply_qwen36_vllm_prompt_updates_patch():
    try:
        import vllm.multimodal.processing.processor as vllm_proc_mod
        NativePlaceholderRange = getattr(vllm_proc_mod, "PlaceholderRange", None)

        class SafePlaceholderItem:
            __slots__ = ("offset", "length")
            def __init__(self, offset: int, length: int):
                self.offset = offset
                self.length = length

            def to_range(self):
                if NativePlaceholderRange is not None:
                    try:
                        return NativePlaceholderRange(offset=self.offset, length=self.length)
                    except TypeError:
                        return NativePlaceholderRange(self.offset, self.length)
                return self

            def __repr__(self):
                return f"SafePlaceholderItem(offset={self.offset}, length={self.length})"

        # 哨兵 id 与 geometry.py 一致：248053 才是 <|vision_start|>，
        # 248078 是 <image>（修复前这里写成 248078，所以 image 恢复路径也扫不到）。
        VISION_START = 248053  # <|vision_start|>
        VISION_END = 248054    # <|vision_end|>
        VISION_PAD = 248056    # <|image_pad|>

        AUDIO_START = 248070   # <|audio_start|>
        AUDIO_END = 248071     # <|audio_end|>
        AUDIO_PAD = 248077     # audio 填充 token

        def _build_placeholders_from_ids(prompt_ids, modality, expected_count=None):
            placeholders = []
            n = len(prompt_ids)
            i = 0

            if modality == "image":
                # 图像：offset/length 只覆盖**填充区** [vision_start + 1, vision_end)，
                # 与 audio 分支同一约定 —— vLLM 的 PlaceholderRange 里 length 必须等于
                # 该处要注入的 embedding 数（= image_grid_thw 展开出的 pad 数），
                # 把两端哨兵算进去就会多 2，注入位置整体错位。
                while i < n:
                    if prompt_ids[i] == VISION_START:
                        pad_start = i + 1
                        j = pad_start
                        while j < n and prompt_ids[j] != VISION_END:
                            j += 1
                        if j > pad_start:
                            placeholders.append(
                                SafePlaceholderItem(offset=pad_start, length=j - pad_start)
                            )
                        i = j + 1 if j < n else n
                    else:
                        i += 1

            elif modality == "audio":
                # 音频：只扫描 <|audio_start|> 与 <|audio_end|> 之间的纯 PAD 区间！
                # 这样刚好等于实际抽取的特征长度（如 30），不会出现 32 错位
                while i < n:
                    if prompt_ids[i] == AUDIO_START:
                        pad_start = i + 1
                        j = pad_start
                        while j < n and prompt_ids[j] != AUDIO_END:
                            j += 1
                        pad_end = j
                        if pad_end > pad_start:
                            placeholders.append(SafePlaceholderItem(offset=pad_start, length=pad_end - pad_start))
                        i = j + 1 if j < n else n
                    else:
                        i += 1

            elif modality == "video":
                # 单独的 video pad 扫描（如有）
                while i < n:
                    if prompt_ids[i] == 248057:
                        start = i
                        while i < n and prompt_ids[i] == 248057:
                            i += 1
                        placeholders.append(SafePlaceholderItem(offset=start, length=i - start))
                    else:
                        i += 1

            if not placeholders:
                return []

            if expected_count is not None and expected_count > 0:
                if len(placeholders) > expected_count:
                    # 优先取最长的有效片段，再按起始位置恢复顺序
                    top = sorted(placeholders, key=lambda x: x.length, reverse=True)[:expected_count]
                    top.sort(key=lambda x: x.offset)
                    return top
            return placeholders

        target_cls = getattr(vllm_proc_mod, "BaseMultiModalProcessor", None)
        if target_cls and not getattr(target_cls, "_patched_qwen36_final_align_v3", False):
            orig_apply = target_cls._apply_prompt_updates
            orig_validate = getattr(target_cls, "_validate_mm_placeholders", None)

            _mm_trace = os.environ.get("MINICPMO_MM_TRACE", "0") == "1"

            # Pre-expanded images are compacted with native per-item metadata
            # before the original updates run. Recovery below is retained for
            # legacy inputs; ORIGINAL FAILED is no longer the normal image path.
            _APPLY_FALLBACK_COUNT = [0]

            def _fallback_loud(n):
                return n <= _APPLY_FALLBACK_LOUD or (n % _APPLY_FALLBACK_EVERY == 0)

            def safe_apply(self, prompt_ids, *args, **kwargs):
                if "minicpmo_5_0" in type(self).__module__.lower():
                    return orig_apply(self, prompt_ids, *args, **kwargs)
                try:
                    from .prompt_alignment import compact_image_spans, find_preexpanded_placeholders

                    updates = args[0] if args else kwargs.get("mm_prompt_updates", {})
                    preexpanded = find_preexpanded_placeholders(self, prompt_ids, updates)
                    if preexpanded is not None:
                        if _mm_trace:
                            print(f"[rollout-patch] native preexpanded prompt_len={len(prompt_ids)} "
                                  f"spans={ {mod: [(p.start_idx, p.length) for p in items] for mod, items in preexpanded.items()} }",
                                  flush=True)
                        return prompt_ids, preexpanded
                    native_ids = compact_image_spans(self, prompt_ids, updates)
                    result = orig_apply(self, native_ids, *args, **kwargs)
                    if _mm_trace:
                        # 诊断用：引擎把占位符展开后的真实 prompt 长度。训练侧
                        # apply_train_prompt_expand_patch 打印的 prompt_len 必须
                        # 与这里相等（逐 token 对齐）；差 2 说明引擎在替换时吃掉了
                        # <|vision_start|>/<|vision_end|>，把
                        # MINICPMO_IMAGE_SPAN_DROP_SENTINELS=1 打开即可对齐。
                        try:
                            expanded = result[0] if isinstance(result, (tuple, list)) else None
                            print(
                                f"[rollout-patch] expanded prompt_len={len(prompt_ids)} -> "
                                f"{len(expanded) if expanded is not None else 'n/a'}",
                                flush=True,
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    return result
                except Exception as e:  # noqa: BLE001 — AssertionError/TypeError 都是它子类
                    # 失败是**预期**的（prompt 已预展开），见本函数上方长注释。
                    # 计数 + 闸门：前 N 次逐条，之后每 M 次一条。
                    _APPLY_FALLBACK_COUNT[0] += 1
                    _n_call = _APPLY_FALLBACK_COUNT[0]
                    _loud = _fallback_loud(_n_call)
                    if _loud:
                        print(
                            f"[rollout-patch] ORIGINAL FAILED(第{_n_call}次，预期): "
                            f"{type(e).__name__}: {e}",
                            flush=True,
                        )
                    mm_items = None
                    if args:
                        mm_items = args[0]
                    elif "mm_items" in kwargs:
                        mm_items = kwargs["mm_items"]

                    recovered = {}
                    for mod in ("image", "audio", "video"):
                        items_list = []
                        if mm_items is not None:
                            if hasattr(mm_items, "get"):
                                items_list = mm_items.get(mod) or []
                            elif hasattr(mm_items, mod):
                                items_list = getattr(mm_items, mod) or []

                        # 只有真正传入该媒体对象时才处理，并传递其实际对象数量进行对齐
                        if items_list:
                            expected_count = len(items_list) if isinstance(items_list, (list, tuple)) else 1
                            spans = _build_placeholders_from_ids(prompt_ids, mod, expected_count=expected_count)
                            if spans:
                                recovered[mod] = spans
                    if len(recovered) > 0:
                        if _loud:
                            print(
                                f"[rollout-patch] prompt_len={len(prompt_ids)} "
                                f"recovered={ {k: [(p.offset, p.length) for p in v] for k, v in recovered.items()} }",
                                flush=True,
                            )
                    else:
                        # 无条件：恢复不出来说明 spans 真的没了，后面的 mm_inputs
                        # 对齐会跟着错位 —— 这是必须立刻看见的形态，不设闸。
                        print(
                            f"[rollout-patch] caught exception but produced EMPTY recovered "
                            f"(第{_n_call}次). prompt_ids[:80]={prompt_ids[:80]}",
                            flush=True,
                        )
                    if 248078 in prompt_ids:
                        # 无条件：字面量 <image> 出现说明模板没被 processor 展开，
                        # pad 区间扫描会算错，属于必须立刻看见的形态。
                        i = prompt_ids.index(248078)
                        print(f"[rollout-patch] around <image>: {prompt_ids[max(0, i - 5):i + 6]}", flush=True)
                    return prompt_ids, recovered

            def safe_validate(self, mm_placeholders, mm_item_counts):
                if orig_validate:
                    if "minicpmo_5_0" in type(self).__module__.lower():
                        return orig_validate(self, mm_placeholders, mm_item_counts)
                    try:
                        return orig_validate(self, mm_placeholders, mm_item_counts)
                    except RuntimeError as e:
                        if "Expected there to be" in str(e):
                            return
                        raise e

            target_cls._apply_prompt_updates = safe_apply
            if orig_validate:
                target_cls._validate_mm_placeholders = safe_validate
            target_cls._patched_qwen36_final_align_v3 = True
            print(f"[verl-omni][PID {os.getpid()}] Patch updated: Modality strictly conditioned & slice spans merged to match count.", flush=True)

    except Exception as e:
        print(f"[verl-omni] Patch failed: {e}", flush=True)


def apply_mrope_text_len_fix_patch():
    """兜住 ``text_len`` 为负导致的 mrope 崩溃 —— 但**不再静默**。

    The crash: ``np.broadcast_to(np.arange(text_len), (3, text_len))`` when
    ``text_len = offset - st`` is negative (because safe_apply recovered
    placeholders have offsets that don't perfectly align with what
    _q36_iter_mm_grid_hw expects).

    旧实现在这里**不声不响**地返回整段 flat 1D 位置编码：mrope 的 (t, h, w)
    三分量被抹平，整条序列的位置信息都错了，而日志里一个字都没有。位置编码整段
    错位正是「复读」的典型成因，所以这条兜底现在走 ``report_align_fallback``：
    默认 raise（MINICPMO_MM_ALIGN_STRICT=1），置 0 才保留旧的 flat 回退。
    """
    try:
        import numpy as np
        import torch
        from vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni_llm import (
            MiniCPMO50OmniLLMForConditionalGeneration,
        )
        if getattr(MiniCPMO50OmniLLMForConditionalGeneration, "_mrope_text_len_fixed", False):
            return
        orig_get_mrope = MiniCPMO50OmniLLMForConditionalGeneration.get_mrope_input_positions

        def safe_get_mrope(self, input_tokens, mm_features, **kwargs):
            try:
                return orig_get_mrope(self, input_tokens, mm_features, **kwargs)
            except ValueError as e:
                if "broadcast shape must be non-negative" in str(e):
                    # text_len 为负：恢复出来的 offset 与 _q36_iter_mm_grid_hw 的
                    # 期望对不齐。响亮播报（默认直接 raise），别再把整段位置编码
                    # 悄悄换成 flat 1D。
                    report_align_fallback(
                        "mrope-negative-textlen",
                        f"get_mrope_input_positions 的 text_len 为负，"
                        f"len(input_tokens)={len(input_tokens)}, "
                        f"mm_features={len(mm_features) if mm_features is not None else None}; "
                        f"原始异常: {e}",
                    )
                    # 只有 MINICPMO_MM_ALIGN_STRICT=0 才会走到这里：沿用旧的
                    # flat 1D 回退，好让取证轮能跑完。
                    text_len = len(input_tokens)
                    positions = np.broadcast_to(
                        np.arange(text_len), (3, text_len)
                    )
                    delta = int(positions.max()) + 1 - text_len
                    return torch.tensor(positions, dtype=torch.long), delta
                raise

        MiniCPMO50OmniLLMForConditionalGeneration.get_mrope_input_positions = safe_get_mrope
        MiniCPMO50OmniLLMForConditionalGeneration._mrope_text_len_fixed = True
        print("[verl-omni] Patched get_mrope_input_positions: fallback to flat 1D on negative text_len", flush=True)
    except Exception as e:
        print(f"[verl-omni] Failed to patch get_mrope_input_positions: {e}", flush=True)

import torch
def patch_qwen_model_pixel_values_forward():
    """在不修改 verl 和 transformers 源码的前提下，自动将 micro_batch 中被 verl 打包为 list 的 pixel_values

    在模型前向时安全转换为 torch.Tensor。
    """
    try:
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qm_mod

        # 获取可能涉及视觉特征提取的模型类
        target_classes = []
        for name in ("Qwen3_5_MoeModel", "Qwen3_5_MoeForCausalLM"):
            cls = getattr(qm_mod, name, None)
            if cls is not None:
                target_classes.append(cls)

        for target_cls in target_classes:
            if getattr(target_cls, "_patched_pixel_values_list_safe", False):
                continue

            orig_get_image_features = getattr(
                target_cls, "get_image_features", None
            )
            if orig_get_image_features is not None:

                def safe_get_image_features(
                    self, pixel_values, *args, **kwargs
                ):
                    if isinstance(pixel_values, (list, tuple)):
                        flattened = []

                        def _collect(x):
                            if isinstance(x, torch.Tensor):
                                flattened.append(x)
                            elif isinstance(x, (list, tuple)):
                                for sub in x:
                                    _collect(sub)

                        _collect(pixel_values)

                        if flattened:
                            try:
                                if flattened[0].dim() == 4:
                                    pixel_values = torch.cat(flattened, dim=0)
                                else:
                                    pixel_values = torch.stack(flattened, dim=0)
                            except Exception:
                                pixel_values = torch.cat(
                                    [
                                        f.view(-1, *f.shape[-3:])
                                        for f in flattened
                                    ],
                                    dim=0,
                                )

                    return orig_get_image_features(
                        self, pixel_values, *args, **kwargs
                    )

                target_cls.get_image_features = safe_get_image_features
                target_cls._patched_pixel_values_list_safe = True
                print(
                    f"[verl-omni] Successfully patched {target_cls.__name__}.get_image_features (handles list input).",
                    flush=True,
                )

    except Exception as e:
        print(f"[verl-omni] Failed to patch get_image_features: {e}", flush=True)

# 「图像根本没送进这次前向」是幻觉的头号嫌疑，而它在 vLLM 里是一条**静默早返回**：
# multimodal_embeddings 为空就把 inputs_embeds 原样交回去。原样返回之后，模型
# 看到的是 N 个 unk 的 embedding，与「模型不看图」完全不可区分 —— 只会在生成结果
# 上表现为开始编内容。所以这里必须计数并打印，且**不能只在错配时打印**：
# 全日志 0 条错配 ≠ 图进来了，它只等于「没走错配分支」。
_MM_MERGE_NO_FEATURES = 0
_MM_MERGE_TRACE_LIMIT = 8
_MM_MERGE_TRACED = 0


def _note_no_features(reason):
    """记录一次「这次前向没有任何多模态特征」。"""
    global _MM_MERGE_NO_FEATURES
    _MM_MERGE_NO_FEATURES += 1
    if _MM_MERGE_NO_FEATURES <= _MM_MERGE_TRACE_LIMIT:
        print(
            f"[mm-merge] NO-MM-FEATURES #{_MM_MERGE_NO_FEATURES} ({reason}): 本次前向没有任何"
            "多模态特征，视觉/音频 embedding 一个都不会被写入。模型看到的是占位符位置的"
            " unk embedding，行为上等于「看不见图」——生成结果里的幻觉/复读首先怀疑这里。",
            flush=True,
        )
    elif _MM_MERGE_NO_FEATURES == _MM_MERGE_TRACE_LIMIT + 1:
        print(
            f"[mm-merge] NO-MM-FEATURES 超过 {_MM_MERGE_TRACE_LIMIT} 次，后续只计数不再打印。",
            flush=True,
        )


def patch_vllm_merge_multimodal_embeddings():
    """把「特征数与占位符掩码数量不匹配 (如 747 vs 1268)」从静默兜底改成会响的。

    上游在这里直接 ``RuntimeError: shape mismatch``；本补丁过去用「取最后 N 个
    占位符位置」把错配抹平，代价是视觉特征整体平移、前几个槽位残留 unk 的
    embedding —— 表面无异常，实际图文对不上。现在该分支走
    ``report_align_fallback``：默认 raise（MINICPMO_MM_ALIGN_STRICT=1），
    置 0 才保留旧的 last-N 兜底。
    """
    try:
        from vllm.model_executor.models import utils as model_utils
        if getattr(model_utils, "_patched_merge_mm_embeds_safe", False):
            return

        orig_merge = model_utils._merge_multimodal_embeddings

        def safe_merge_multimodal_embeddings(
            inputs_embeds: torch.Tensor,
            multimodal_embeddings: list[torch.Tensor],
            placeholder_token_id: int | list[int] | None = None,
            *,
            is_multimodal: torch.Tensor | None = None,
            **kwargs
        ):
            if not multimodal_embeddings:
                _note_no_features("multimodal_embeddings 是空序列")
                return inputs_embeds

            # 展平待插入的多模态特征
            valid_mm_embeds = [e for e in multimodal_embeddings if e is not None and e.numel() > 0]
            if not valid_mm_embeds:
                _note_no_features(f"特征全为空张量 (n={len(multimodal_embeddings)})")
                return inputs_embeds

            mm_embeds_flat = torch.cat(valid_mm_embeds, dim=0)
            target_count = mm_embeds_flat.shape[0]

            # 获取当前的布尔掩码
            if is_multimodal is not None:
                mask = is_multimodal
            else:
                input_ids = kwargs.get("input_ids")
                if input_ids is not None and placeholder_token_id is not None:
                    if isinstance(placeholder_token_id, int):
                        mask = (input_ids == placeholder_token_id)
                    else:
                        mask = torch.isin(input_ids, torch.tensor(placeholder_token_id, device=input_ids.device))
                else:
                    merge_kwargs = dict(kwargs)
                    if placeholder_token_id is not None:
                        merge_kwargs["placeholder_token_id"] = placeholder_token_id
                    if is_multimodal is not None:
                        merge_kwargs["is_multimodal"] = is_multimodal
                    return orig_merge(inputs_embeds, multimodal_embeddings, **merge_kwargs)

            num_placeholders = mask.sum().item()

            # 关键防御：如果出现特征数与掩码数不匹配（例如 747 特征 对应 1268 掩码）
            #
            # 旧的「取最后 N 个位置」会把视觉特征整体平移，前几个槽位残留 unk 的
            # embedding —— 表面无异常，实际图文对不上。这是静默失败，必须响亮化：
            # 默认 raise（MINICPMO_MM_ALIGN_STRICT=1），置 0 才保留旧的 last-N。
            if num_placeholders != target_count:
                print(
                    f"[mm-merge] MISMATCH features={target_count} placeholders={num_placeholders} "
                    f"diff={num_placeholders - target_count} "
                    f"placeholder_token_id={placeholder_token_id} "
                    f"-> 视觉特征与占位符槽位对不上，图会被整体平移/截断（见 align_guard）。",
                    flush=True,
                )
                report_align_fallback(
                    "merge-features-vs-placeholders",
                    f"features={target_count} vs placeholders={num_placeholders} "
                    f"(diff={num_placeholders - target_count}), "
                    f"placeholder_token_id={placeholder_token_id}",
                )

                # 构造一个尺寸完全匹配 target_count 的精确掩码
                true_indices = torch.where(mask)[0]
                new_mask = torch.zeros_like(mask, dtype=torch.bool)

                if num_placeholders > target_count:
                    # 掩码包含了其他模态的占位符（如 1268 - 747 = 521）
                    # 取最后 target_count 个位置（通常音频后置）或最长匹配区间
                    matched_indices = true_indices[-target_count:]
                    new_mask[matched_indices] = True
                else:
                    # 特征比槽位多，截断特征
                    mm_embeds_flat = mm_embeds_flat[:num_placeholders]
                    new_mask = mask

                # 采用对齐后的精确掩码与特征执行插入
                inputs_embeds[new_mask] = mm_embeds_flat.to(dtype=inputs_embeds.dtype)
                return inputs_embeds

            # 长度一致 = 这一次真的把特征写进去了。**正证据**只能在这里打：
            # 现有日志里没有任何一条能证明「图进来了」，全日志 0 条错配只等于
            # 「没走错配分支」。没有这条，幻觉就只能靠猜。跟着 MINICPMO_MM_TRACE
            # 走，且限量，免得每层每次前向都刷一行。
            global _MM_MERGE_TRACED
            if os.environ.get("MINICPMO_MM_TRACE", "0") == "1" and _MM_MERGE_TRACED < _MM_MERGE_TRACE_LIMIT:
                _MM_MERGE_TRACED += 1
                try:
                    _nz = torch.where(mask)[0]
                    _span = f"{int(_nz[0])}..{int(_nz[-1])}" if _nz.numel() else "n/a"
                except Exception:  # noqa: BLE001
                    _span = "n/a"
                print(
                    f"[mm-merge] ok features={target_count} placeholders={num_placeholders} "
                    f"span={_span} placeholder_token_id={placeholder_token_id}",
                    flush=True,
                )

            # 长度一致时走原生逻辑
            # 注意：全部用 keyword arg 传递，避免 positional arg 与 **kwargs
            # 里的同名 key 冲突（"got multiple values for argument"）
            merge_kwargs = dict(kwargs)
            if placeholder_token_id is not None:
                merge_kwargs["placeholder_token_id"] = placeholder_token_id
            if is_multimodal is not None:
                merge_kwargs["is_multimodal"] = is_multimodal
            return orig_merge(
                inputs_embeds,
                multimodal_embeddings,
                **merge_kwargs
            )

        model_utils._merge_multimodal_embeddings = safe_merge_multimodal_embeddings
        model_utils._patched_merge_mm_embeds_safe = True
        print("[verl-omni] Successfully patched vLLM _merge_multimodal_embeddings for robust shape alignment.", flush=True)

    except Exception as e:
        print(f"[verl-omni] Failed to patch _merge_multimodal_embeddings: {e}", flush=True)

patch_vllm_merge_multimodal_embeddings()

# 环境契约先于补丁：worker 的 env 来自 raylet（集群启动脚本），不是 driver。
# MINICPMO_DISABLE_IMAGE_EXPAND 若被 raylet 带进来，会静默关掉整条图像对齐主路径
# （每个图像样本在 _assert_bounds_agree 抛 bound mismatch，rollout 整条丢失）。
# 放在所有 apply_* 之前，让后面每个读该开关的函数（processor / geometry /
# mm_inputs 都按调用时读）看到的是收敛后的值。见 worker_env.py 的实测证据。
reconcile_worker_env()

patch_qwen_model_pixel_values_forward()
apply_mrope_text_len_fix_patch()
apply_qwen36_vllm_prompt_updates_patch()
apply_model_stage_mapping_patch()
apply_minicpmo_auto_register_guard()
apply_minicpmo_automodel_fallback()
apply_fsdp2_cpu_offload_pin_memory_patch()

# FSDP2 的**默认反向预取**按「静态前向顺序」猜下一个要 unshard 的单元（torch 自己的
# 注释写着 "may have mistargeted prefetches if not all modules used in forward are
# used in this backward"）。本模型图像/音频 rollout 落在不同 DP rank，两组实际执行的
# 子图不同 ⇒ 猜偏 ⇒ 其中一组多发一条 all-gather ⇒ 集合通信序列错位 ⇒ 死锁（run#78
# 实测：逐条相同到 i=1643，图像组在 1644 多发一块视觉块的 all-gather）。
# 默认**不接管**（本包被 import 时所有模型都走这里，不该替别的模型改 FSDP 行为）；
# qwen3.6-whisper 启动脚本里设 Q36_BACKWARD_PREFETCH=off 打开。
apply_disable_default_backward_prefetch_patch()

# 让 actor rollout 的 repetition_penalty 生效（上游 agent loop 写死 1.0）。
# 返回值被忽略是有意的：没打上只会退回上游行为（采样分布不变），不会更糟；
# 真打上了会记进 _PATCH_REGISTRY，由启动脚本的 self_check / strict 模式兜住。
_patch_agent_loop_repetition_penalty()

# 集合通信探针（诊断用，**默认关闭**）。打开方式见 coll_probe 模块 docstring：
#   Q36_COLL_TRACE=1 [Q36_COLL_TRACE_MIN_SEQ=2800] [Q36_COLL_TRACE_MAX=200]
# 关闭时 install() 直接返回 False，不碰任何对象、不写 _PATCH_REGISTRY，
# 因此对 VERL_OMNI_EXT_PATCH_STRICT=1 的启动自检零副作用。
# 为什么需要它：训练第 1 步 compute_log_prob 的死锁已钉到「第 2874 个集合通信
# 类型分叉」（该 seq_num 在 23 轮里逐字相同），只差「是谁发的」这一测。
install_coll_trace_probe()

from . import dataset  # noqa: F401
from . import thinker_adapter  # noqa: F401
from .thinker_adapter import Qwen36WhisperThinkerAdapter

__all__ = ["Qwen36WhisperThinkerAdapter"]

try:
    from verl_omni_ext.models.qwen3_6_whisper.rollout_adapter import Qwen36WhisperRolloutAdapter
    from verl_omni_ext.models.qwen3_6_whisper import vllm_omni  # noqa: F401
    __all__.append("Qwen36WhisperRolloutAdapter")
except Exception as e:
    logger.warning(
        "Qwen3.6-whisper rollout adapter unavailable: %s. Training-side loading still works; "
        "rollout does not.",
        e,
    )
