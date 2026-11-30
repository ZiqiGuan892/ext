"""Evaluate one GDN prefill chunk without the reference's sequential row updates."""

import torch


def triangular_prefill(query, key, value, g, beta, initial_state):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import l2norm

    output_dtype = query.dtype
    query, key, value, g, beta = (
        tensor.transpose(1, 2).contiguous().float()
        for tensor in (l2norm(query, dim=-1, eps=1e-6), l2norm(key, dim=-1, eps=1e-6), value, g, beta)
    )
    query = query * key.shape[-1] ** -0.5
    key_beta = key * beta.unsqueeze(-1)
    value_beta = value * beta.unsqueeze(-1)
    cumulative_gate = g.cumsum(dim=-1)
    decay = (cumulative_gate.unsqueeze(-1) - cumulative_gate.unsqueeze(-2)).tril().exp().tril()

    # The strict lower matrix L is nilpotent. The row updates in the HF
    # reference produce I + L + L² + ... = (I - L)⁻¹ in FP32.
    length = key.shape[-2]
    lower = -((key_beta @ key.transpose(-1, -2)) * decay).tril(diagonal=-1)
    identity = torch.eye(length, dtype=lower.dtype, device=lower.device)
    operator = identity - lower
    weights = torch.linalg.solve_triangular(
        operator, identity.expand_as(operator), upper=False, unitriangular=True,
    )
    value = weights @ value_beta
    decayed_key = weights @ (key_beta * cumulative_gate.exp().unsqueeze(-1))
    if initial_state is None:
        initial_state = value.new_zeros((*key.shape[:2], key.shape[-1], value.shape[-1]))
    else:
        initial_state = initial_state.to(value)
    value = value - decayed_key @ initial_state
    attention = (query @ key.transpose(-1, -2)) * decay
    inter_chunk = (query * cumulative_gate.exp().unsqueeze(-1)) @ initial_state
    output = inter_chunk + attention @ value
    gate_at_end = cumulative_gate[..., -1:]
    key_at_end = key * (gate_at_end - cumulative_gate).exp().unsqueeze(-1)
    state = initial_state * gate_at_end.exp().unsqueeze(-1) + key_at_end.transpose(-1, -2) @ value
    return output.transpose(1, 2).contiguous().to(output_dtype), state
