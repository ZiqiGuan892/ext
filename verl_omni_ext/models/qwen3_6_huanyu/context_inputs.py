"""Bind vllm-omni native Stage 0 audio and prefill slices to the corresponding actor input rows."""

import numpy as np
import torch


def _left_padding(row, expected):
    # Left-padding of prompts and right-padding of responses happen independently.
    # Verify all unpadded IDs at their actual position, also after microbatch collate.
    if not expected:
        raise ValueError("empty native context trajectory")
    for i, value in enumerate(row):
        if value == expected[0] and row[i:i + len(expected)] == expected:
            return i
    raise ValueError("actor input IDs do not contain the scheduled vllm-omni trajectory")


def processor_inputs(input_ids, bundle, kwargs, hidden_size):
    ids = kwargs["duplex_context_ids"]
    audio = kwargs["duplex_context_spans"]
    prefill = kwargs["duplex_context_prefills"]
    if not isinstance(bundle, dict) or bundle["request_key"] != kwargs["duplex_context_request_id"]:
        raise ValueError("missing or mismatched vllm-omni context audio bundle")
    _left_padding(torch.as_tensor(input_ids).reshape(-1).tolist(), ids)
    # One scalar per scheduler slice keeps the TQ layout identical across samples.
    # -1 means the model consumes the same token that VeRL uses as its label.
    refeed_heads = [-1] * len(prefill)
    slice_index = {start: i for i, (start, _) in enumerate(prefill)}
    for position, token in kwargs.get("duplex_context_refeeds", ()):
        if position not in slice_index or type(token) is not int or token < 0:
            raise ValueError(f"invalid vllm-omni re-feed at prefill head {position}: {token}")
        index = slice_index[position]
        if refeed_heads[index] != -1:
            raise ValueError(f"duplicate vllm-omni re-feed at prefill head {position}")
        refeed_heads[index] = token
    shape = (sum(b - a for a, b in audio), hidden_size)
    if tuple(bundle["shape"]) != shape or not isinstance(bundle["bf16"], bytes):
        raise ValueError("vllm-omni context audio shape differs from scheduled spans")
    if len(bundle["bf16"]) != shape[0] * shape[1] * 2:
        raise ValueError("vllm-omni context audio byte count differs from its shape")
    words = np.frombuffer(bundle["bf16"], dtype="<u2").astype(np.uint16, copy=True)
    embeddings = torch.from_numpy(words).view(torch.bfloat16).reshape(shape)
    if not torch.isfinite(embeddings).all():
        raise ValueError("nonfinite vllm-omni context audio embedding")
    return {
        "huanyu_cache_enabled": torch.tensor([3]),
        "huanyu_context_shape": torch.tensor([[len(ids), len(audio), len(prefill), shape[0]]]),
        "huanyu_context_ids": torch.tensor(ids, dtype=torch.long),
        "huanyu_context_audio_bounds": torch.tensor(audio, dtype=torch.long).reshape(-1, 2),
        "huanyu_context_prefills": torch.tensor(prefill, dtype=torch.long).reshape(-1, 2),
        "huanyu_context_refeed_heads": torch.tensor(refeed_heads, dtype=torch.long),
        "huanyu_context_embeddings": embeddings,
    }


def _join(value, width=None):
    if isinstance(value, (tuple, list)):
        return torch.cat([_join(x, width) for x in value])
    return value.reshape(-1, width) if width is not None else value.reshape(-1)


def actor_samples(input_ids, packed, hidden_size, attention_mask=None):
    """Split flattened TQ tensors by sample and shift spans for the actual actor padding."""
    sizes = _join(packed["huanyu_context_shape"], 4).tolist()
    if len(sizes) != len(input_ids):
        raise ValueError("vllm-omni context metadata and actor batch differ")
    tokens = _join(packed["huanyu_context_ids"]).tolist()
    audio_bounds = _join(packed["huanyu_context_audio_bounds"], 2).tolist()
    prefill_bounds = _join(packed["huanyu_context_prefills"], 2).tolist()
    heads = packed.get("huanyu_context_refeed_heads")
    heads = _join(heads).tolist() if heads is not None else [-1] * len(prefill_bounds)
    if len(heads) != len(prefill_bounds):
        raise ValueError("vllm-omni re-feed metadata length differs from scheduled prefills")
    embeddings = _join(packed["huanyu_context_embeddings"], hidden_size)
    if embeddings.dtype != torch.bfloat16 or embeddings.requires_grad:
        raise ValueError("native audio replay requires frozen BF16 rows")
    counts = [len(tokens), len(audio_bounds), len(prefill_bounds), len(embeddings)]
    if [sum(col) for col in zip(*sizes, strict=True)] != counts:
        raise ValueError("vllm-omni context metadata and data lengths differ")
    samples, all_prefills = [], []
    t = a = p = e = 0
    has_row_masks = isinstance(attention_mask, torch.Tensor) and attention_mask.shape == input_ids.shape
    row_masks = attention_mask.bool().tolist() if has_row_masks else (None for _ in sizes)
    rows = input_ids.tolist()
    has_refeeds = False
    for row, valid, (nt, na, npref, ne) in zip(rows, row_masks, sizes, strict=True):
        expected = tokens[t:t + nt]
        if valid is None:
            pad = _left_padding(row, expected)
        else:
            if sum(valid) != nt or nt == 0:
                raise ValueError("actor attention length differs from vllm-omni context trajectory")
            pad = valid.index(True)
            if not all(valid[pad:pad + nt]) or row[pad:pad + nt] != expected:
                raise ValueError("actor attention covers different tokens from the scheduled vllm-omni trajectory")
        spans = audio_bounds[a:a + na]
        lengths = [end - start for start, end in spans]
        if sum(lengths) != ne or any(not 0 <= start < end <= nt for start, end in spans):
            raise ValueError("vllm-omni context spans do not match per-sample audio")
        pieces = embeddings[e:e + ne].split(lengths) if lengths else ()
        samples.append((pieces, [(start + pad, end + pad) for start, end in spans]))
        prefills = [(start + pad, end + pad) for start, end in prefill_bounds[p:p + npref]]
        for token, (start, end) in zip(heads[p:p + npref], prefills, strict=True):
            if token != -1:
                if token < 0 or not pad <= start < end <= pad + nt:
                    raise ValueError("vllm-omni re-feed outside the native prefill")
                row[start] = token
                has_refeeds = True
        if pad:
            prefills.insert(0, (0, pad))
        if pad + nt < len(row):
            # Masked batch padding follows all policy positions. Process the tail in
            # one block instead of running the native decode recurrence per pad ID.
            prefills.append((pad + nt, len(row)))
        all_prefills.append(tuple(prefills))
        t, a, p, e = t + nt, a + na, p + npref, e + ne
    model_ids = input_ids.new_tensor(rows) if has_refeeds else input_ids
    return samples, tuple(all_prefills), model_ids
