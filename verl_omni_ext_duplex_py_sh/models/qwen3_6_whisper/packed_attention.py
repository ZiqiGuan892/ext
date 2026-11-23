"""Opt-in SDPA sequence isolation to remove dependence on a packed offset."""
import os

import torch


def isolated_sdpa(original, module, query, key, value, attention_mask, **kwargs):
    positions = kwargs.get('position_ids')
    if (not getattr(module, '_q36_isolate_packed_attention', False)
            or positions is None or positions.ndim != 2 or positions.shape[0] != 1
            or query.shape[0] != 1 or query.shape[-2] != key.shape[-2]
            or positions.shape[-1] != query.shape[-2]
            or kwargs.get('dropout', 0.0) != 0.0 or kwargs.get('prefix_grouper') is not None):
        return original(module, query, key, value, attention_mask, **kwargs)
    # These are the separate monotonic text positions, not the three M-RoPE
    # axes. HF already uses their zero resets to construct the packed mask.
    starts = (positions[0] == 0).nonzero().flatten().cpu().tolist()
    if not starts or starts[0] != 0:
        return original(module, query, key, value, attention_mask, **kwargs)
    outputs = []
    ends = starts[1:] + [query.shape[-2]]
    for start, end in zip(starts, ends):
        options = {**kwargs, 'position_ids':positions[:, start:end], 'is_causal':True}
        output, _ = original(module, query[:, :, start:end].contiguous(), key[:, :, start:end].contiguous(),
                             value[:, :, start:end].contiguous(), None, **options)
        outputs.append(output)
    return torch.cat(outputs, dim=1), None


def install_actor(model):
    if os.environ.get('MINICPMO_ISOLATE_FULL_ATTENTION', '0') != '1':
        return 0
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeAttention

    count = 0
    for child in model.modules():
        if isinstance(child, Qwen3_5MoeAttention) and not getattr(child, '_q36_isolate_packed_attention', False):
            child._q36_isolate_packed_attention = True
            count += 1
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    if not getattr(original, '_q36_isolate_packed_attention', False):
        def attention(module, query, key, value, attention_mask, **kwargs):
            return isolated_sdpa(original, module, query, key, value, attention_mask, **kwargs)
        attention._q36_isolate_packed_attention = True
        ALL_ATTENTION_FUNCTIONS['sdpa'] = attention
    print(f'[q36-precision] independent causal SDPA per packed sequence: {count} layers', flush=True)
    return count
