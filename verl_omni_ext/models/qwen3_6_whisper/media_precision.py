"""Encode each media item at its own shape in training and serving.

Variable-size batches change BF16 encoder arithmetic. Audio padding also changes
the encoder boundary unless each chunk is cropped before convolution. Frozen
towers stay unsharded through these local calls; the outer actor hook releases
them uniformly across ranks.
"""
from functools import wraps
import os
from types import MethodType

import torch


def enabled():
    return os.environ.get("MINICPMO_ISOLATE_MEDIA_ENCODERS", "1") == "1"


def split_vision_inputs(pixels, grids):
    if grids.ndim == 1:
        grids = grids.reshape(1, 3)
    if pixels.ndim >= 3:
        pixels = pixels.flatten(0, 1)
    lengths = grids.prod(-1).detach().cpu().tolist()
    if sum(lengths) != pixels.shape[0]:
        raise ValueError(f"Vision patch/grid mismatch: patches={pixels.shape[0]}, grids={lengths}")
    return list(zip(pixels.split(lengths, dim=0), grids.split(1, dim=0)))


def install_actor(module):
    if not enabled():
        return False
    visual = getattr(getattr(module, "model", None), "visual", None)
    if visual is None or getattr(visual, "_q36_isolated_media", False):
        return False
    # Trainable tower FSDP/autograd needs its existing collective schedule.
    if any(parameter.requires_grad for parameter in visual.parameters()):
        return False
    original = visual.forward.__func__

    @wraps(original)
    def forward(self, hidden_states, grid_thw, **kwargs):
        items = split_vision_inputs(hidden_states, grid_thw)
        if len(items) <= 1:
            return original(self, hidden_states, grid_thw=grid_thw, **kwargs)
        outputs = [original(self, pixels, grid_thw=grid, **kwargs) for pixels, grid in items]
        return type(outputs[0])(
            last_hidden_state=torch.cat([item.last_hidden_state for item in outputs], dim=0),
            pooler_output=torch.cat([item.pooler_output for item in outputs], dim=0),
        )

    visual.forward = MethodType(forward, visual)
    visual._q36_isolated_media = True
    print("[qwen36-media] frozen actor vision encodes each item at its own shape", flush=True)
    return True


def audio_items(original, module, data):
    """Preserve native audio grouping while removing cross-item padding."""
    raw = data["audio_features"]
    chunks = list(raw.unbind(0)) if isinstance(raw, torch.Tensor) else list(raw)
    raw_lengths = data["audio_feature_lens"]
    groups = list(raw_lengths.unbind(0)) if isinstance(raw_lengths, torch.Tensor) else list(raw_lengths)
    lengths = [torch.as_tensor(group).reshape(-1) for group in groups]
    flat_lengths = torch.cat(lengths)
    if len(chunks) != len(flat_lengths):
        raise ValueError(f"Audio feature/length mismatch: {len(chunks)} != {len(flat_lengths)}")
    outputs = []
    for chunk, length_tensor in zip(chunks, flat_lengths):
        length = int(length_tensor.item())
        if length <= 0 or length > chunk.shape[-1]:
            raise ValueError(f"Invalid audio length {length} for {tuple(chunk.shape)}")
        # Native rollout inputs are TensorSchema objects with string indexing,
        # not mappings. The native encoder consumes only these two fields.
        one = {"audio_features": [chunk[..., :length]],
               "audio_feature_lens": [length_tensor.reshape(1)]}
        outputs.append(original(module, one)[0])
    regrouped = []
    start = 0
    for group in lengths:
        stop = start + len(group)
        regrouped.append(torch.cat(outputs[start:stop], dim=0))
        start = stop
    return regrouped


def install_rollout():
    if not enabled():
        return False
    from vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni_llm import (
        MiniCPMO50OmniLLMForConditionalGeneration as Native,
    )
    if not hasattr(Native, "_q36_encode_vision"):
        return False
    if not getattr(Native._q36_encode_vision, "_q36_isolated_media", False):
        original_vision = Native._q36_encode_vision

        @wraps(original_vision)
        def vision(self, pixel_values, grid_thw):
            if self.visual is None:
                return original_vision(self, pixel_values, grid_thw)
            return tuple(result for pixels, grid in split_vision_inputs(pixel_values, grid_thw)
                         for result in original_vision(self, pixels, grid))

        vision._q36_isolated_media = True
        Native._q36_encode_vision = vision
    if not getattr(Native.get_audio_hidden_states, "_q36_isolated_media", False):
        original_audio = Native.get_audio_hidden_states

        @wraps(original_audio)
        def audio(self, data):
            return audio_items(original_audio, self, data)

        audio._q36_isolated_media = True
        Native.get_audio_hidden_states = audio
    print("[qwen36-media] rollout vision/audio encode each item at its own shape", flush=True)
    return True
