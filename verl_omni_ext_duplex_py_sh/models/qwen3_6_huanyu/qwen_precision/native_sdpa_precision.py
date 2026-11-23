"""Optional native text SDPA using the engine's existing paged KV cache.

Only attention arithmetic changes. The original backend still writes KV,
owns cache allocation/eviction and batches concurrent requests. Gathered K/V
and repeated heads live for one call; no media features are saved or reused.
"""
import os
from types import MethodType

import torch
import torch.nn.functional as F

_EXECUTED = False


def sdpa_chunk(query, key, value, scale, allowed=None):
    """One causal chunk in TND order; also differentiable on the actor side."""
    q = query.transpose(0, 1).unsqueeze(0)
    k, v = (tensor.transpose(0, 1).unsqueeze(0) for tensor in (key, value))
    groups = query.shape[1] // key.shape[1]
    if groups != 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    if allowed is None:
        qpos = torch.arange(len(key) - len(query), len(key), device=query.device)
        allowed = (torch.arange(len(key), device=query.device)[None, :] <= qpos[:, None])[None, None]
    result = F.scaled_dot_product_attention(
        q, k, v, attn_mask=allowed, dropout_p=0., is_causal=False, scale=scale,
    )
    return result[0].transpose(0, 1)


def cached_sdpa(backend, query, key, value, kv_cache, metadata, output):
    if not metadata.causal or backend.sliding_window is not None or backend.sinks is not None:
        raise ValueError('Huanyu native SDPA requires causal full text attention without sinks')
    if backend.num_heads % backend.num_kv_heads:
        raise ValueError('Huanyu native SDPA requires integral grouped-query heads')
    ends = list(metadata.actual_seq_lengths_q)
    lengths = list(metadata.seq_lens_list)
    if len(ends) != len(lengths) or not ends:
        raise ValueError('Huanyu native SDPA requires aligned per-request Q/KV lengths')
    queries = query.reshape(-1, backend.num_heads, backend.head_size)
    if ends[-1] > len(queries):
        raise ValueError('Huanyu native SDPA query metadata exceeds its token buffer')
    key_cache, value_cache = backend.key_cache, backend.value_cache
    if key_cache is None or value_cache is None:
        raise ValueError('Huanyu native SDPA must run after the normal KV cache write')
    if (key_cache.ndim != 4 or value_cache.shape != key_cache.shape
            or tuple(key_cache.shape[-2:]) != (backend.num_kv_heads, backend.head_size)):
        raise ValueError('Huanyu native SDPA requires the unquantized paged KV layout')
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise ValueError('Huanyu native SDPA requires matching Q/K/V dtypes')
    block_size = key_cache.shape[1]
    start = 0
    results = []
    for row, (end, length) in enumerate(zip(ends, lengths)):
        end, length = int(end), int(length)
        if not start < end or length < end - start:
            raise ValueError('Huanyu native SDPA has invalid request context lengths')
        count = (length + block_size - 1) // block_size
        blocks = metadata.block_tables[row, :count].to(device=query.device, dtype=torch.long)
        if len(blocks) != count:
            raise ValueError('Huanyu native SDPA block table does not cover its context')
        k = key_cache.index_select(0, blocks).reshape(-1, backend.num_kv_heads, backend.head_size)[:length]
        v = value_cache.index_select(0, blocks).reshape(-1, backend.num_kv_heads, backend.head_size)[:length]
        results.append(sdpa_chunk(queries[start:end], k, v, backend.scale))
        start = end
    output[:start].copy_(torch.cat(results, dim=0).reshape_as(output[:start]))
    return output


def attach(backend):
    if getattr(backend, '_huanyu_native_sdpa', False):
        return False
    if (getattr(backend, 'pcp_enabled', False)
            or getattr(backend, '_use_layer_aware_fia_graph_replay', False)):
        raise ValueError('Huanyu native SDPA requires eager execution without context parallelism')
    original = backend.forward_impl

    def forward(self, query, key, value, kv_cache, attn_metadata, output):
        global _EXECUTED
        if attn_metadata is None:
            return original(query, key, value, kv_cache, attn_metadata, output)
        result = cached_sdpa(self, query, key, value, kv_cache, attn_metadata, output)
        if not _EXECUTED:
            _EXECUTED = True
            print(f'[huanyu-attention] native cached SDPA executed pid={os.getpid()} '
                  f'queries={list(attn_metadata.actual_seq_lengths_q)} '
                  f'output_dtype={result.dtype}; existing KV cache only', flush=True)
        return result

    backend.forward_impl = MethodType(forward, backend)
    backend._huanyu_native_sdpa = True
    return True


def install_rollout(native):
    if os.environ.get('HUANYU_NATIVE_SDPA_REFERENCE', '0') != '1':
        return 0
    if os.environ.get('HUANYU_ACTOR_TEXT_ATTN_IMPLEMENTATION') != 'sdpa':
        raise ValueError('Huanyu native SDPA reference requires actor text SDPA')
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    language = getattr(native, 'llm', None)
    if language is None:
        language = native.thinker.llm
    count = sum(attach(child.attn.impl) for child in language.modules()
                if isinstance(child, Qwen3NextAttention))
    print(f'[huanyu-attention] native cached SDPA installed: {count} layers', flush=True)
    return count
