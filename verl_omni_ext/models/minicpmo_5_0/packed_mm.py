"""MiniCPM-O packed multimedia helpers; fail closed on ambiguous boundaries."""

from types import MethodType

import torch
from torch.nn.utils.rnn import pad_sequence


def _rows(value, count, name):
    if isinstance(value, (list, tuple)) and len(value) == count:
        return list(value)
    if isinstance(value, torch.Tensor) and value.ndim >= 3 and value.shape[0] == count:
        return list(value.unbind(0))
    raise ValueError(f"Packed MiniCPM-O {name} must contain one entry for each of {count} samples")


def _bounds(value, length, name):
    value = torch.as_tensor(value, dtype=torch.long).reshape(-1, 2)
    if value.numel() and ((value[:, 0] < 0).any() or (value[:, 1] > length).any() or
                         (value[:, 0] >= value[:, 1]).any()):
        raise ValueError(f"Packed MiniCPM-O {name} is outside its sample of length {length}")
    return value


def repack_media(module, data, cu_seqlens):
    ids = data["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("Packed MiniCPM-O expects input_ids with shape (1, total_tokens)")
    offsets = [int(x) for x in cu_seqlens.tolist()]
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != ids.shape[1] or any(
        a >= b for a, b in zip(offsets, offsets[1:])
    ):
        raise ValueError("Invalid packed MiniCPM-O sequence boundaries")
    count = len(offsets) - 1
    bounds = _rows(data["image_bound"], count, "image_bound")
    sizes = _rows(data["tgt_sizes"], count, "tgt_sizes")
    pixels = _rows(data["pixel_values"], count, "pixel_values")
    audio_bounds = _rows(data["audio_bounds"], count, "audio_bounds")
    positions, image_parts, audio_parts, size_parts, pixel_parts = [], [], [], [], []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        image = _bounds(bounds[i], end - start, "image_bound").to(ids.device)
        audio = _bounds(audio_bounds[i], end - start, "audio_bounds").to(ids.device)
        size = torch.as_tensor(sizes[i], dtype=torch.long).reshape(-1, 2).to(ids.device)
        if image.shape[0] != size.shape[0]:
            raise ValueError("Packed MiniCPM-O image bounds and vision grids have different lengths")
        if image.numel():
            special = module._get_special_token_ids()
            starts = {special.get("im_start_id"), special.get("slice_start_id")}
            ends = {special.get("im_end_id"), special.get("slice_end_id")}
            for begin, finish in image.tolist():
                if begin == 0 or finish >= end - start or int(ids[0, start + begin - 1]) not in starts or int(ids[0, start + finish]) not in ends:
                    raise ValueError("Packed MiniCPM-O image bounds do not match sample sentinel tokens")
        pos, _ = module._compute_canvas_position_ids(ids[:, start:end], None, image, size)
        positions.append(pos)
        image_parts.append(image + start)
        audio_parts.append(audio + start)
        size_parts.append(size)
        pixel_parts.extend(p.to(ids.device) if isinstance(p, torch.Tensor) else p for p in pixels[i])
    if len(pixel_parts) != sum(x.shape[0] for x in image_parts):
        raise ValueError("Packed MiniCPM-O image slices and bounds have different lengths")
    data["image_bound"] = [torch.cat(image_parts)]
    data["audio_bounds"] = [torch.cat(audio_parts)]
    data["tgt_sizes"] = [torch.cat(size_parts)]
    data["pixel_values"] = [pixel_parts]
    if "audio_feature_lens" in data:
        lens = _rows(data["audio_feature_lens"], count, "audio_feature_lens")
        data["audio_feature_lens"] = [torch.cat([torch.as_tensor(x).flatten() for x in lens])]
    data["_minicpmo_packed_position_ids"] = torch.cat(positions, dim=-1)
    return data


def install_packed_position_override(module):
    original = module._compute_position_ids
    if getattr(original, "_minicpmo_packed_position", False):
        return

    def compute(self, data):
        if "_minicpmo_packed_position_ids" in data:
            return data["_minicpmo_packed_position_ids"]
        return original(data)

    compute._minicpmo_packed_position = True
    module._compute_position_ids = MethodType(compute, module)


def run_packed_gdn(original, hidden_states, cu_seqlens, cache_params=None, **kwargs):
    if cache_params is not None or hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
        raise ValueError("Packed MiniCPM-O GDN requires uncached (1, tokens, hidden) input")
    offsets = [int(x) for x in cu_seqlens.tolist()]
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != hidden_states.shape[1] or any(
        a >= b for a, b in zip(offsets, offsets[1:])
    ):
        raise ValueError("Invalid packed GDN sequence boundaries")
    seqs = [hidden_states[0, a:b] for a, b in zip(offsets, offsets[1:])]
    padded = pad_sequence(seqs, batch_first=True)
    lengths = torch.tensor([x.shape[0] for x in seqs], device=hidden_states.device)
    mask = torch.arange(padded.shape[1], device=hidden_states.device)[None, :] < lengths[:, None]
    for name in ("cu_seqlens", "cu_seqlens_cpu", "cu_seq_lens_q", "cu_seq_lens_k", "seq_idx"):
        kwargs.pop(name, None)
    result = original(padded, cache_params=None, attention_mask=mask, **kwargs)
    return torch.cat([result[i, :seq.shape[0]] for i, seq in enumerate(seqs)], dim=0).unsqueeze(0)


def install_packed_gdn(llm):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet

    installed = 0
    for layer in llm.modules():
        if not isinstance(layer, Qwen3_5MoeGatedDeltaNet):
            continue
        original = layer.forward
        if getattr(original, "_minicpmo_packed_gdn", False):
            continue

        def forward(self, hidden_states, cache_params=None, attention_mask=None, _original=original, **kwargs):
            cu = kwargs.get("cu_seqlens_cpu", kwargs.get("cu_seqlens"))
            if cu is None:
                return _original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
            packed_kwargs = dict(kwargs)
            packed_kwargs.pop("cu_seqlens", None)
            packed_kwargs.pop("cu_seqlens_cpu", None)
            return run_packed_gdn(_original, hidden_states, cu, cache_params=cache_params, **packed_kwargs)

        forward._minicpmo_packed_gdn = True
        layer.forward = MethodType(forward, layer)
        installed += 1
    if installed == 0:
        raise RuntimeError("Packed MiniCPM-O could not find any Qwen3.5 GDN layers")
    return installed
