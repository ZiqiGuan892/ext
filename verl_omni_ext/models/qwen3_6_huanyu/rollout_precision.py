"""Install the common Qwen precision fixes on Huanyu inference instances.

Importing this module is safe in a training process. The engine entry point
calls the installer only after loading the native vLLM-Omni registrations.
Huanyu audio keeps its native encoder/fold implementation.
"""

from collections.abc import Mapping
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
import os
from types import MethodType

import torch


_active = ContextVar("huanyu_precision_forward", default=False)
_SHARED = "verl_omni_ext.models.qwen3_6_huanyu.qwen_precision."
_NATIVE = "vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni"


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def is_huanyu_config(vllm_config):
    model_config = _get(vllm_config, "model_config", vllm_config)
    hf = _get(model_config, "hf_config", model_config)
    return _get(_get(hf, "audio_config"), "model_type") == "huanyu_conformer_0_6b"


def _shared(name):
    return import_module(_SHARED + name)


#: vLLM ``MambaDType`` 取值 → torch dtype（gdn cache 的 state 精度）。
_GDN_CACHE_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def gdn_cache_dtype(vllm_config):
    """本次引擎真正分配给 recurrent cache 的 torch dtype；未知时返回 None。

    ``CacheConfig.mamba_ssm_cache_dtype`` 在 ``VllmConfig.__post_init__`` 里
    已被 ``Qwen3_5ForConditionalGenerationConfig.verify_and_update_config``
    把 ``auto`` 解析成 HF config 的 ``mamba_ssm_dtype``；这里仍保留同样的
    兜底，让校验在解析顺序变化时也成立。拿不到配置不猜——返回 None 让调用方
    跳过校验，由 decode 期的 dtype 分支兜底。
    """
    cache = _get(vllm_config, "cache_config", None)
    if cache is None:
        return None
    name = _get(cache, "mamba_ssm_cache_dtype", None)
    if not isinstance(name, str):
        return None
    model = _get(vllm_config, "model_config", None)
    if name == "auto":
        declared = _get(_get(model, "hf_text_config", model), "mamba_ssm_dtype", None)
        if isinstance(declared, str) and declared in _GDN_CACHE_TORCH_DTYPE:
            name = declared
        else:
            dtype = _get(model, "dtype", None)
            return dtype if isinstance(dtype, torch.dtype) else None
    return _GDN_CACHE_TORCH_DTYPE.get(name)


def _install_audio(native):
    from .audio_rollout import install_audio_isolation
    from .audio_schema import install_huanyu_audio_schema

    install_huanyu_audio_schema(getattr(native, "thinker", native))
    return install_audio_isolation(native)


def install_recurrent_fp32():
    """Strict state math for FP32 caches; a non-FP32 cache keeps the native op.

    The dtype fork is the whole contract: an FP32 recurrent cache runs the
    torch reference above, anything else is handed back to the operator it was
    called on (the CANN op, or the native fallback the inherited initializer
    installed). The precision profile pins which one the run is allowed to use.
    """
    if os.environ.get("MINICPMO_GDN_FP32_REFERENCE", "1") != "1":
        print("[huanyu-precision] component=gdn_decode phase=disabled", flush=True)
        return False
    ops = torch.ops._C_ascend
    if not hasattr(ops, "npu_recurrent_gated_delta_rule"):
        return False  # Native model initialization retries once the ops exist.
    original = ops.npu_recurrent_gated_delta_rule
    if getattr(original, "_huanyu_fp32_state", False):
        return True
    reference = _shared("gdn_precision").recurrent_gdn_fp32
    reported = {}
    # full profile 承诺训推同精度；deploy yaml 手滑写成 bfloat16 时不能静默
    # 退回原生 bf16 算子。custom 才是「我知道这是对照实验」的口径。
    strict = os.environ.get("HUANYU_PRECISION_PROFILE", "custom") == "full"

    @wraps(original)
    def recurrent(*args, **kwargs):
        if not _active.get():
            return original(*args, **kwargs)
        state = kwargs.get("state", args[3] if len(args) > 3 else None)
        if state is None or state.dtype != torch.float32:
            if strict:
                raise RuntimeError(
                    "Huanyu full precision profile requires a float32 recurrent cache; "
                    f"got state.dtype={getattr(state, 'dtype', None)}. Check "
                    "text_config.mamba_ssm_dtype / deploy stage mamba_ssm_cache_dtype, "
                    "or run with HUANYU_PRECISION_PROFILE=custom for a BF16 comparison.")
            # Not an error: this is the serving / A/B cache dtype. Delegate to
            # the op we shadowed so the native implementation owns the math.
            # Never call the raw Ascend op directly — that would bypass the
            # inherited splitter and its idempotency marker.
            if "delegated" not in reported:
                reported["delegated"] = True
                print(f"[huanyu-precision] component=gdn_decode phase=delegated "
                      f"cache_dtype={getattr(state, 'dtype', None)} native_op=True", flush=True)
            return original(*args, **kwargs)
        with torch.autocast(device_type=state.device.type, enabled=False):
            result = reference(*args, **kwargs)
        if "executed" not in reported:
            reported["executed"] = True
            print("[huanyu-precision] component=gdn_decode phase=executed "
                  "GDN decode executing FP32; only scheduled cache slots updated", flush=True)
        return result

    recurrent._huanyu_fp32_state = True
    # The inherited Whisper initializer retries its legacy BF16 wrapper. Mark
    # this scoped wrapper as handled so a later init cannot wrap it again.
    recurrent._is_bf16_patched = True
    recurrent.default = recurrent  # Some Ascend versions call the overload explicitly.
    ops.npu_recurrent_gated_delta_rule = recurrent
    # SafeGDN also replaced the saved OpOverloadPacket.default. Its raw callable
    # is an OpOverload (not that packet), so replacing this alias cannot recurse
    # when the non-Huanyu path delegates to SafeGDN.
    raw = vars(original).get("_raw_op") if hasattr(original, "__dict__") else None
    packet = getattr(raw, "_overloadpacket", None) if raw is not None else None
    if packet is not None and packet is not raw:
        packet.default = recurrent
    print("[huanyu-precision] component=gdn_decode phase=installed scope=huanyu cache_dtype=float32", flush=True)
    return True


def _scope_forward(native):
    if getattr(native, "_huanyu_precision_scope", False):
        return
    original = native.forward

    @wraps(original)
    def forward(self, *args, **kwargs):
        token = _active.set(True)
        try:
            return original(*args, **kwargs)
        finally:
            _active.reset(token)

    native.forward = MethodType(forward, native)
    native._huanyu_precision_scope = True


def _isolate_vision(native):
    if os.environ.get("MINICPMO_ISOLATE_MEDIA_ENCODERS", "1") != "1":
        return False
    thinker = getattr(native, "thinker", native)
    original = getattr(thinker, "_q36_encode_vision", None)
    if original is None or getattr(original, "_huanyu_isolated_vision", False):
        return False
    split = _shared("media_precision").split_vision_inputs
    reported = False

    @wraps(original)
    def vision(self, pixels, grids):
        nonlocal reported
        if getattr(self, "visual", None) is None:
            return original(pixels, grids)
        result = tuple(item for one_pixels, one_grid in split(pixels, grids)
                       for item in original(one_pixels, one_grid))
        if result and not reported:
            reported = True
            print(f"[huanyu-precision] component=vision_rollout phase=executed "
                  f"pid={os.getpid()} items={len(result)} per_item_shape=True", flush=True)
        return result

    vision._huanyu_isolated_vision = True
    thinker._q36_encode_vision = MethodType(vision, thinker)
    return True


def _require_full_profile_cache(vllm_config):
    """fail-fast：full profile 下引擎必须真的分到 fp32 recurrent cache。

    ``MINICPMO_GDN_FP32_REFERENCE=1`` 只说明参考实现装了；引擎最终用哪个
    dtype 由 deploy stage 的 ``mamba_ssm_cache_dtype`` 决定。两者脱钩时若不
    在这里拦住，bf16 会一路跑完只是数字偏，属于静默失败。
    拿不到配置时跳过（由 decode 期的 dtype 分支兜底），不猜。
    """
    if os.environ.get("HUANYU_PRECISION_PROFILE", "custom") != "full":
        return None
    dtype = gdn_cache_dtype(vllm_config)
    if dtype is not None and dtype != torch.float32:
        raise RuntimeError(
            f"Huanyu full precision profile requires a float32 GDN recurrent cache, got {dtype}; "
            "set the stage's mamba_ssm_cache_dtype to float32, or select "
            "HUANYU_PRECISION_PROFILE=custom for a BF16 comparison.")


def configure_huanyu_rollout(native, vllm_config):
    if not is_huanyu_config(vllm_config):
        return False
    if getattr(native, "_huanyu_precision_configured", False):
        return True
    _require_full_profile_cache(vllm_config)
    if os.environ.get("MINICPMO_NATIVE_VISION_REFERENCE", "0") == "1":
        raise ValueError(
            "MINICPMO_NATIVE_VISION_REFERENCE uses Whisper's HF SDPA/FSDP vision "
            "reference, which is not compatible with Huanyu's eager-Q128 embedding "
            "cache. Keep it 0; changing vision math requires a matching cache producer."
        )
    _scope_forward(native)
    fp32 = install_recurrent_fp32()
    if os.environ.get("MINICPMO_GDN_FP32_REFERENCE", "1") == "1" and not fp32:
        raise RuntimeError("Huanyu GDN precision hook unavailable after native init: Ascend recurrent op was not loaded")
    gdn = _shared("gdn_precision")
    gdn.install_reference_prefill(native)
    gdn.install_mixed_cache_barrier(native)
    # These installers already restrict edits to the selected language model;
    # they are deliberately opt-in, just as in the Whisper implementation.
    _shared("norm_precision").install_rollout(native)
    _shared("text_rope_precision").install_rollout(native)
    _shared("router_precision").install_rollout(native)
    if os.environ.get("HUANYU_ROUTER_FP32", "0") == "1":
        _shared("router_fp32_precision").install_rollout(native)
    _shared("linear_precision").install_rollout(native)
    if os.environ.get("MINICPMO_ROW_FP32_REDUCTION", "0") != "0":
        _shared("row_fp32_precision").install_rollout(native)
    if os.environ.get("HUANYU_NATIVE_SDPA_REFERENCE", "0") == "1":
        _shared("native_sdpa_precision").install_rollout(native)
    if os.environ.get("HUANYU_DUPLEX_ACTOR_IMAGE_PROCESSOR", "0") == "1":
        from .duplex_vision_pixels import install
        install(native, vllm_config.model_config.model)
    vision = _isolate_vision(native)
    audio = _install_audio(native)
    # Capture the real rollout audio boundary, after the active isolation
    # wrapper. The neutral probe also runs in standalone serve without
    # importing this precision policy. No tensor reads when it is disabled.
    if os.environ.get("HUANYU_AUDIO_PROBE_DIR"):
        from .examples.huanyu_audio_probe import attach_audio_probe

        native._huanyu_audio_probe_config = vllm_config
        attach_audio_probe(native)
    if os.environ.get("HUANYU_EMBEDDING_AB_DIR", "").strip():
        from .prompt_embedding_probe import attach_model_probe

        attach_model_probe(native, vllm_config)
    # duplex wire 通道：声明客户端消费的非 tensor payload，runner 据此放行
    # pooler payload（单 stage 请求默认被 omni_final_stage_id=0 丢弃）。
    if getattr(native, "model_stage", None) == "llm":
        native.omni_client_multimodal_output_keys = (
            "duplex_prompt_token_ids",
            "duplex_token_offset",
            "duplex_real_stream_token_ids",
            "scheme01_unit_index",
            "scheme01_previous_token_id",
            "scheme01_unit_input_ids",
            "scheme01_embedding_shape",
        )
    native._huanyu_precision_configured = True
    print(f"[huanyu-precision] rollout installed: gdn_fp32={fp32} isolated_vision={vision} "
          f"isolated_audio={audio}; native Huanyu audio retained", flush=True)
    return True


def install_huanyu_rollout_precision():
    """Retry precision setup AFTER the inherited native initializer runs."""
    native_cls = import_module(_NATIVE).MiniCPMO50OmniForConditionalGeneration
    original = native_cls.__init__
    if getattr(original, "_huanyu_precision_init", False):
        return True

    @wraps(original)
    def init(self, *args, **kwargs):
        config = kwargs.get("vllm_config", kwargs.get("config", args[0] if args else None))
        original(self, *args, **kwargs)
        if not is_huanyu_config(config):
            config = getattr(self, "vllm_config", getattr(self, "config", config))
        configure_huanyu_rollout(self, config)

    init._huanyu_precision_init = True
    native_cls.__init__ = init
    print("[huanyu-precision] native model-init hook installed (Huanyu checkpoint only)", flush=True)
    return True
