"""Independent Huanyu training adapter; keeps the checkpoint HF architecture."""

import os
from collections.abc import Mapping

from verl_omni.pipelines.model_base import OmniModelBase

from .training_logging import get_training_logger


logger = get_training_logger(__name__)
TRAINING_ARCHITECTURE = "Qwen36HuanyuForTraining"


def _value(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def validate_huanyu_config(config):
    audio = _value(config, "audio_config")
    if _value(audio, "model_type") != "huanyu_conformer_0_6b":
        raise ValueError("Huanyu training adapter requires audio_config.model_type=huanyu_conformer_0_6b")
    if _value(config, "model_type") != "qwen3_5_moe":
        raise ValueError("This Huanyu training adapter requires the Qwen3.5-MoE HF backbone")
    return audio


def _flatten_text_config(config):
    text = _value(config, "text_config")
    for name in (
        "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "intermediate_size", "vocab_size", "num_experts", "num_experts_per_tok",
        "router_aux_loss_coef", "shared_expert_intermediate_size", "moe_intermediate_size",
        "head_dim", "max_position_embeddings", "rms_norm_eps", "rope_theta",
        "partial_rotary_factor", "mrope_interleaved", "mrope_section", "layer_types",
        "linear_conv_kernel_dim", "linear_key_head_dim", "linear_num_key_heads",
        "linear_num_value_heads", "linear_value_head_dim", "mamba_ssm_dtype",
    ):
        value = _value(text, name)
        if value is not None and not hasattr(config, name):
            setattr(config, name, value)


def _audio_token_ids(tokenizer, config):
    if tokenizer is None:
        raise ValueError("Huanyu training requires the checkpoint tokenizer to resolve audio placeholder IDs")
    result = {}
    for token, field, config_field in (
        ("<|audio_start|>", "start_token_id", "audio_start_token_id"),
        ("<|audio_end|>", "end_token_id", "audio_end_token_id"),
        ("<unk>", "placeholder_token_id", None),
    ):
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.convert_tokens_to_ids(token) != ids[0]:
            raise ValueError(f"Huanyu marker {token!r} must be a single checkpoint token")
        expected = _value(config, config_field) if config_field else None
        if expected is not None and int(expected) != ids[0]:
            raise ValueError(f"Huanyu {token} ID {ids[0]} disagrees with config {expected}")
        result[field] = int(ids[0])
    if len(set(result.values())) != 3:
        raise ValueError("Huanyu audio marker IDs must be distinct")
    return result


@OmniModelBase.register(TRAINING_ARCHITECTURE, stage="thinker")
class Qwen36HuanyuThinkerAdapter(OmniModelBase):
    """Alias selects the adapter only; never rewrites hf_config.architectures."""

    @classmethod
    def get_strip_modules(cls, model_config):
        return []

    @classmethod
    def configure_tokenizer(cls, model_path, model_config):
        from verl.utils import hf_tokenizer

        validate_huanyu_config(model_config.hf_config)
        return hf_tokenizer(model_path, trust_remote_code=model_config.trust_remote_code)

    @classmethod
    def configure_processor(cls, model_path, model_config):
        from .aqa_position_ids import install_huanyu_aqa_position_ids
        from .audio_training import validate_audio_mode
        from .processor import build_huanyu_processor
        from .rollout_inputs import install_huanyu_rollout_inputs
        from .text_ab_capture import install_text_ab_capture

        validate_huanyu_config(model_config.hf_config)
        validate_audio_mode(model_config)
        processor = build_huanyu_processor(model_path, model_config)
        install_huanyu_rollout_inputs()
        install_huanyu_aqa_position_ids()
        from .agent_loop_opt_memory import install_generation_memory_patch

        install_generation_memory_patch()
        install_text_ab_capture()
        # This hook also runs inside AgentLoopWorker initialization. Keep the
        # scoring patch local to Huanyu and install before its first reward RPC.
        from verl_omni_ext.reward.agent_loop import install_compute_score_patch

        install_compute_score_patch()
        # Retry after plugin discovery: early imports can see partial modules.
        from .gen_timing import install as install_gen_timing

        install_gen_timing()
        return processor

    @classmethod
    def configure_model(cls, module, model_config):
        if os.environ.get("HUANYU_JOB_DETERMINISM") == "1":
            from .job_determinism import configure_job_determinism

            configure_job_determinism()
        from .audio_runtime import attach_huanyu_audio
        from .audio_training import (
            configure_trainable_audio,
            encode_trainable_huanyu_audio,
            resolve_audio_checkpointing,
            resolve_audio_train_components,
            validate_audio_mode,
        )
        from .entropy import install_huanyu_entropy_chunking
        from .forward import install_huanyu_forward
        from .fsdp_offload import install_huanyu_fsdp_offload
        from .precision import install_huanyu_actor_precision
        from .precision_policy import report_policy, install_fsdp_pin_audit
        from verl_omni_ext.models.qwen3_6_whisper.position_ids import install_tq_position_ids_patch

        validate_huanyu_config(module.config)
        if report_policy("actor/ref") == "full":
            install_fsdp_pin_audit()
        if _value(model_config, "use_remove_padding", True):
            raise ValueError("Huanyu initial training integration requires actor_rollout_ref.model.use_remove_padding=false")
        freeze_audio = validate_audio_mode(model_config)
        train_encoder, train_projector = resolve_audio_train_components(model_config)
        if os.environ.get("MINICPMO_USE_PRECOMPUTE", "0") == "1":
            raise ValueError("Set MINICPMO_USE_PRECOMPUTE=0 for Huanyu: Whisper caches are not compatible; use online encoding")
        engine_cache_dir = os.environ.get("HUANYU_ENGINE_EMBED_CACHE_DIR", "").strip()
        b800_tq = os.environ.get("B800_INPUT_TRANSPORT") == "tq"
        if b800_tq and not freeze_audio:
            raise ValueError("B800 TQ sends projected audio embeddings and requires a frozen audio encoder and projector")
        use_cache = b800_tq or bool(engine_cache_dir) or os.environ.get("HUANYU_USE_PRECOMPUTE", "0") == "1"
        if use_cache:
            if not b800_tq and not engine_cache_dir and not os.environ.get("HUANYU_EMBED_CACHE_DIR"):
                raise ValueError(
                    "Huanyu cached forward requires HUANYU_EMBED_CACHE_DIR "
                    "or HUANYU_ENGINE_EMBED_CACHE_DIR"
                )
            if os.environ.get("MINICPMO_TUNE_VISION", "0") == "1":
                raise ValueError("Huanyu cached forward requires frozen vision and audio")
            vision_config = _value(module.config, "vision_config")
            if _value(vision_config, "deepstack_visual_indexes", []):
                raise ValueError("Huanyu cached forward does not support deepstack visual features")
        # This adapter inherits OmniModelBase directly, so it does not run
        # Whisper's TQ restore hook. Video/image positions must keep all four
        # axes, with nested offsets describing tokens rather than channels.
        install_tq_position_ids_patch()
        module = super().configure_model(module, model_config)
        from .position_batch import install_huanyu_position_batch_fix

        install_huanyu_position_batch_fix()
        _flatten_text_config(module.config)
        language = getattr(module.model, "language_model", None)
        visual = getattr(module.model, "visual", None)
        token_ids = _audio_token_ids(_value(model_config, "tokenizer"), module.config)
        attach_huanyu_audio(module, model_config)
        # FSDP2 re-pads partial shards on the CPU inside Module.to(). The D2H
        # transfer must finish before that host copy, including initial load.
        install_huanyu_fsdp_offload(module)
        if os.environ.get("HUANYU_WEIGHT_SYNC_AUDIT_DIR", "").strip():
            from .weight_sync_audit import start_actor_audit

            start_actor_audit(module, model_config)

        visual = getattr(module.model, "visual", None)
        if visual is not None:
            tune_visual = os.environ.get("MINICPMO_TUNE_VISION", "0") == "1"
            visual.requires_grad_(tune_visual)
            visual.train(tune_visual)
            # Reuse only the existing visual FSDP hook, not the Whisper forward
            # builder (which also installs Whisper audio/cache behavior).
            from verl_omni_ext.models.qwen3_6_whisper.forward import (
                patch_rank_uniform_tower_unshard,
                patch_visual_fsdp_unshard,
            )

            # Frozen per-frame calls must not reshard between frames: ranks can
            # have different frame counts. Gather towers in the same order at
            # the top-level forward and release them uniformly afterwards.
            patch_rank_uniform_tower_unshard(module)
            patch_visual_fsdp_unshard(module)
        # Save the explicit mode in future checkpoints as well as the resolved
        # runtime config. Optimizer construction happens after this adapter.
        module.config.huanyu_freeze_audio = freeze_audio
        module.config.huanyu_train_audio_encoder = train_encoder
        module.config.huanyu_train_audio_projector = train_projector
        configure_trainable_audio(module, checkpoint_chunks=resolve_audio_checkpointing(model_config),
                                  train_encoder=train_encoder, train_projector=train_projector)
        cache_args = {}
        if use_cache:
            cache_args = dict(use_precompute=True, image_token_id=_value(module.config, "image_token_id"),
                              video_token_id=_value(module.config, "video_token_id"),
                              spatial_merge_size=_value(vision_config, "spatial_merge_size", 2))
        if not freeze_audio:
            cache_args = dict(encode_audio=encode_trainable_huanyu_audio, require_audio_only=True)
        install_huanyu_actor_precision(module)
        print(
            f"[huanyu-precision] actual attention backend pid={os.getpid()} "
            f"root={_value(module.config, '_attn_implementation')} "
            f"text={_value(getattr(language, 'config', None), '_attn_implementation')} "
            f"vision={_value(getattr(visual, 'config', None), '_attn_implementation')}",
            flush=True,
        )
        install_huanyu_forward(module, **token_ids, **cache_args)
        # old_log_prob may call the unchunked verl utility despite the engine
        # chunk flags. Install here, after Huanyu validation/loading succeeds.
        install_huanyu_entropy_chunking()
        # Opt in only for the long-context memory profile. Older verl builds
        # lack the engine's no-sync configuration field; use a Huanyu-scoped
        # compatibility guard rather than passing an unknown dataclass key.
        sync_each_microbatch = _value(module.config, "huanyu_sync_each_microbatch", False)
        if type(sync_each_microbatch) is not bool:
            raise ValueError("huanyu_sync_each_microbatch must be a boolean")
        if sync_each_microbatch:
            from .microbatch_sync import install_huanyu_microbatch_sync

            install_huanyu_microbatch_sync(module)
        logger.info("Huanyu training adapter selected: alias=%s, HF architecture=%s, huanyu_freeze_audio=%s, "
                    "train_encoder=%s, train_projector=%s, cache=%s",
                    TRAINING_ARCHITECTURE, module.config.architectures, freeze_audio,
                    train_encoder, train_projector, "strict" if use_cache else "off")
        return module
