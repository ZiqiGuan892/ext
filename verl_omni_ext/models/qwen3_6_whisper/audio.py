"""Connect Whisper features to the actor's language-model input embeddings.

Use the same variable-length encoder, projection, chunk mask, and pooling as
the rollout backend. Audio token positions are captured before HF/verl replaces
input_ids with multimodal inputs_embeds, so this also works for packed batches.
"""
from types import MethodType, SimpleNamespace

import torch

_MASK_KEY = "_q36_audio_token_mask"
_FLAG = "_q36_audio_forward_connected"


def audio_slot_mask(ids, config):
    # The checkpoint's audio_token_id=248076 is NOT an embedding slot.
    # Its processor emits <|audio_start|> + <unk>*N + <|audio_end|>.
    start_id = getattr(config, "audio_start_token_id", 248070)
    end_id = getattr(config, "audio_end_token_id", 248071)
    pad_id = getattr(config, "audio_pad_token_id", 248077)
    starts, ends = ids == start_id, ids == end_id
    depth = starts.long().cumsum(-1) - ends.long().cumsum(-1)
    if bool(((depth < 0) | (depth > 1)).any()) or bool((depth[..., -1] != 0).any()):
        raise ValueError("Unbalanced or nested audio_start/audio_end tokens in actor input")
    mask = (depth == 1) & ~starts
    if bool((mask & (ids != pad_id)).any()):
        raise ValueError("Audio embedding span contains tokens other than <unk>")
    return mask


def native_audio_classes():
    # Lazy: importing this module for CPU shape tests must not load vLLM.
    from vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni_llm import (
        MiniCPMWhisperEncoder,
        MiniCPMO50OmniLLMForConditionalGeneration,
        MultiModalProjector,
    )
    return MiniCPMWhisperEncoder, MiniCPMO50OmniLLMForConditionalGeneration, MultiModalProjector


def _feature_chunks(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [chunk for item in value for chunk in _feature_chunks(item)]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"audio_features must contain tensors, got {type(value).__name__}")
    if not value.numel():
        return []
    if value.dim() == 2:
        return [value]
    if value.dim() < 2:
        raise ValueError(f"Expected audio features [..., mel_bins, frames], got {value.shape}")
    return [chunk for item in value.unbind(0) for chunk in _feature_chunks(item)]


def _lengths(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [length for item in value for length in _lengths(item)]
    if isinstance(value, torch.Tensor):
        return value.detach().reshape(-1).cpu().tolist()
    return [value]


def encode_audio(model, audio_features, audio_feature_lens):
    chunks = _feature_chunks(audio_features)
    lengths = [int(length) for length in _lengths(audio_feature_lens)]
    if len(chunks) != len(lengths) or not chunks:
        raise ValueError(f"Audio feature/length mismatch: chunks={len(chunks)}, lengths={lengths}")
    for chunk, length in zip(chunks, lengths):
        if length <= 0 or length > chunk.shape[-1]:
            raise ValueError(f"Invalid audio length {length} for feature shape {tuple(chunk.shape)}")
    _, native, _ = native_audio_classes()
    context = SimpleNamespace(
        config=model.config, apm=model.audio_encoder,
        audio_projection_layer=model.audio_projection,
        audio_avg_pooler=torch.nn.AvgPool1d(model.config.audio_pool_step, stride=model.config.audio_pool_step),
        audio_encoder_layer=-1,
    )
    context.subsequent_chunk_mask = MethodType(native.subsequent_chunk_mask, context)
    context._get_feat_extract_output_lengths = MethodType(native._get_feat_extract_output_lengths, context)
    # Crop each chunk before the native encoder batches variable-length inputs.
    # A single length group preserves chunk order; scatter below uses token IDs,
    # not the per-sample bounds that become stale after sequence packing.
    features = [chunk[..., :length] for chunk, length in zip(chunks, lengths)]
    lens = torch.tensor(lengths, dtype=torch.long, device=features[0].device)
    data = {"audio_features": features, "audio_feature_lens": [lens]}
    from .media_precision import audio_items, enabled as isolate_media
    method = native.get_audio_hidden_states
    frozen = not any(parameter.requires_grad for parameter in model.audio_encoder.parameters())
    if isolate_media() and frozen and not getattr(method, "_q36_isolated_media", False):
        result = audio_items(method, context, data)
    else:
        result = method(context, data)
    return torch.cat(result, dim=0)


def install_audio_forward(module):
    """Install hooks around the existing HF/verl image/video embedding path."""
    if getattr(module, _FLAG, False):
        return module
    model = getattr(module, "model", None)
    if model is None or getattr(model, "audio_encoder", None) is None:
        raise RuntimeError("Qwen3.6 Whisper audio encoder must be loaded before installing audio forward")
    language_model = model.language_model

    def capture_positions(root, args, kwargs):
        features = kwargs.get("audio_features")
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        has_features = bool(_feature_chunks(features))
        if not has_features:
            start_id = getattr(root.config, "audio_start_token_id", 248070)
            if isinstance(ids, torch.Tensor) and bool((ids == start_id).any()):
                if bool(audio_slot_mask(ids, root.config).any()):
                    raise ValueError("Actor input has audio embedding slots but no audio_features")
            return
        if not isinstance(ids, torch.Tensor):
            raise ValueError("Audio forward requires input_ids to locate audio tokens before embedding")
        kwargs[_MASK_KEY] = audio_slot_mask(ids, root.config)
        return args, kwargs

    def inject_embeddings(llm, args, kwargs):
        mask = kwargs.pop(_MASK_KEY, None)
        features = kwargs.pop("audio_features", None)
        lengths = kwargs.pop("audio_feature_lens", None)
        kwargs.pop("audio_bounds", None)
        if not _feature_chunks(features):
            return args, kwargs
        inputs_embeds = kwargs.get("inputs_embeds")
        if mask is None or inputs_embeds is None:
            raise RuntimeError("Audio features reached language_model without token positions or inputs_embeds")
        if tuple(mask.shape) != tuple(inputs_embeds.shape[:-1]):
            raise ValueError(f"Audio mask {tuple(mask.shape)} does not match embeddings {tuple(inputs_embeds.shape)}")
        audio_embeds = encode_audio(model, features, lengths)
        slots = int(mask.sum().item())
        if slots != audio_embeds.shape[0] or inputs_embeds.shape[-1] != audio_embeds.shape[-1]:
            raise ValueError(f"Audio tokens/features mismatch: slots={slots}, features={tuple(audio_embeds.shape)}, "
                             f"hidden_size={inputs_embeds.shape[-1]}")
        audio_embeds = audio_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        kwargs["inputs_embeds"] = inputs_embeds.masked_scatter(mask[..., None].expand_as(inputs_embeds), audio_embeds)
        return args, kwargs

    module.register_forward_pre_hook(capture_positions, with_kwargs=True)
    language_model.register_forward_pre_hook(inject_embeddings, with_kwargs=True)
    setattr(module, _FLAG, True)
    print("[qwen36-audio] Whisper forward connected to language_model inputs_embeds (packed token mask)", flush=True)
    return module
