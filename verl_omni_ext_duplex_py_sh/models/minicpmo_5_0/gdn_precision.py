"""FP32 recurrent GDN for CANN builds whose recurrent op only accepts BF16.

The cache has layout [slots, value_heads, value_dim, key_dim]. Never cast the
whole cache: doing so rounds even slots belonging to unrelated requests on
every decode step. This implements the recurrent delta rule used by the HF
Qwen3.5 model, gathering and updating only the requested slots.
"""
import os

import torch


def recurrent_gdn_fp32(query, key, value, state, beta=None, scale=None,
                       actual_seq_lengths=None, ssm_state_indices=None,
                       num_accepted_tokens=None, g=None, gk=None):
    if gk is not None:
        raise ValueError("Qwen3.5 recurrent GDN does not use per-key decay gk")
    if state.dtype != torch.float32:
        raise ValueError("FP32 GDN requires a float32 recurrent cache")
    tokens, value_heads, _ = value.shape
    if tokens == 0:
        return torch.empty_like(value)
    if ssm_state_indices is None or actual_seq_lengths is None:
        raise ValueError("GDN requires sequence lengths and cache slot indices")
    indices = ssm_state_indices.reshape(-1).long()
    key_heads = key.shape[-2]
    if value_heads % key_heads:
        raise ValueError("value_heads must be divisible by key_heads")
    ratio = value_heads // key_heads
    q = query.float().repeat_interleave(ratio, dim=1)
    k = key.float().repeat_interleave(ratio, dim=1)
    q = q * (key.shape[-1] ** -0.5 if scale is None else scale)
    v = value.float()

    def step(h, token_indices):
        kt = k[token_indices]
        if g is not None:
            h = h * g[token_indices].float().exp()[..., None, None]
        residual = v[token_indices] - (h * kt[..., None, :]).sum(-1)
        if beta is not None:
            residual = residual * beta[token_indices].float()[..., None]
        h = h + residual[..., None] * kt[..., None, :]
        output = (h * q[token_indices][..., None, :]).sum(-1)
        return h, output.to(value.dtype)

    # Ordinary decode: one token per sequence, vectorized across requests.
    # The .item() check synchronizes with the host; -1 marks a padded cache slot.
    if (num_accepted_tokens is None and actual_seq_lengths.numel() == tokens + 1
            and bool((actual_seq_lengths[1:] == 1).all().item())):
        valid = indices >= 0
        slots = indices.clamp_min(0)
        h, output = step(state[slots], torch.arange(tokens, device=query.device))
        valid_slots = slots[valid]
        state.index_copy_(0, valid_slots, h[valid])
        return output.masked_fill(~valid[..., None, None], 0)

    # The Ascend API encodes lengths as [0, len(seq0), len(seq1), ...], not
    # cumulative offsets. Speculative decode stores each intermediate state.
    lengths = actual_seq_lengths.detach().cpu().tolist()
    if not lengths or lengths[0] != 0 or sum(lengths[1:]) != tokens:
        raise ValueError(f"Invalid Ascend GDN sequence lengths: {lengths}, tokens={tokens}")
    accepted = (num_accepted_tokens.detach().cpu().tolist()
                if num_accepted_tokens is not None else None)
    output = torch.zeros_like(value)
    start = 0
    for seq, length in enumerate(lengths[1:]):
        if length == 0:
            continue
        source = start if accepted is None else start + int(accepted[seq]) - 1
        source_slot = indices[source:source + 1]
        h = state[source_slot.clamp_min(0)]
        for token in range(start, start + length):
            token_index = torch.tensor([token], device=query.device)
            h, out = step(h, token_index)
            slot = indices[token:token + 1]
            valid = slot >= 0
            state.index_copy_(0, slot[valid], h[valid])
            output[token:token + 1] = out.masked_fill(~valid[..., None, None], 0)
        start += length
    return output


def install_fp32_gdn():
    """Install only in explicitly configured Qwen3.6 rollout workers."""
    if os.environ.get("MINICPMO_GDN_FP32_REFERENCE", "0") != "1":
        return False
    ops = torch.ops._C_ascend
    if not hasattr(ops, "npu_recurrent_gated_delta_rule"):
        return False  # The model-init hook retries after Ascend loads its ops.
    raw = ops.npu_recurrent_gated_delta_rule
    if getattr(raw, "_q36_fp32_state", False):
        return True

    def recurrent(*args, **kwargs):
        state = kwargs.get("state", args[3] if len(args) > 3 else None)
        if state is not None and state.dtype == torch.float32:
            return recurrent_gdn_fp32(*args, **kwargs)
        return raw(*args, **kwargs)

    recurrent._q36_fp32_state = True
    ops.npu_recurrent_gated_delta_rule = recurrent
    # Keep the working CANN prefill path. The alternative Ascend chunk pipeline
    # requires aclnnChunkGatedDeltaRuleFwdH, absent from this CANN build. Prefill
    # may round its boundary state once, but decode must not round all slots on
    # every token (including slots for requests not scheduled in this batch).
    print("[qwen36-gdn] FP32 recurrent state enabled; existing prefill retained", flush=True)
    return True
