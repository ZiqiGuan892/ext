"""Isolate packed NaViT image slices in the checkpoint's eager attention."""

from types import MethodType

import torch


def install_segmented_vision_attention(vision):
    installed = 0
    for layer in vision.modules():
        if type(layer).__name__ != "SiglipAttention":
            continue
        original = layer.forward
        if getattr(original, "_minicpmo_segmented_vision", False):
            installed += 1
            continue

        def wrap(reference):
            def forward(self, hidden_states, attention_mask=None, cu_seqlens=None,
                        max_seqlens=None, output_attentions=False, **kwargs):
                if cu_seqlens is None or cu_seqlens.numel() <= 2:
                    return reference(hidden_states, attention_mask=attention_mask,
                                     cu_seqlens=cu_seqlens, max_seqlens=max_seqlens,
                                     output_attentions=output_attentions, **kwargs)
                if hidden_states.shape[0] != 1 or attention_mask is not None or output_attentions:
                    raise ValueError("Unsupported segmented MiniCPM vision attention inputs")
                offsets = [int(x) for x in cu_seqlens.tolist()]
                if offsets[0] != 0 or offsets[-1] != hidden_states.shape[1] or any(
                    a >= b for a, b in zip(offsets, offsets[1:])
                ):
                    raise ValueError("Invalid MiniCPM vision slice boundaries")
                lengths = [b - a for a, b in zip(offsets, offsets[1:])]
                if all(length == lengths[0] for length in lengths):
                    packed = hidden_states.reshape(len(lengths), lengths[0], hidden_states.shape[-1])
                    result = reference(packed, attention_mask=None, cu_seqlens=None,
                                       max_seqlens=None, output_attentions=False, **kwargs)[0]
                    return result.reshape_as(hidden_states), None
                chunks = [reference(hidden_states[:, a:b], attention_mask=None,
                                    cu_seqlens=None, max_seqlens=None,
                                    output_attentions=False, **kwargs)[0]
                          for a, b in zip(offsets, offsets[1:])]
                return torch.cat(chunks, dim=1), None

            forward._minicpmo_segmented_vision = True
            return forward

        layer.forward = MethodType(wrap(original), layer)
        installed += 1
    return installed
