"""Optional actor SDPA matching native rollout prefill/decode call boundaries.

All operations retain standard autograd. Only integer segment metadata crosses
checkpoint boundaries; no projected tensors are reused across forwards.
"""
import os
from functools import wraps

import torch
import torch.nn.functional as F

from .native_sdpa_precision import sdpa_chunk
from .rollout_tp import effective_rollout_tp

_EXECUTED = False


def _head_layout(query_heads, kv_heads, partitions):
    if (partitions < 1 or kv_heads < 1 or query_heads < 1
            or query_heads % partitions or query_heads % kv_heads
            or max(kv_heads, partitions) % min(kv_heads, partitions)):
        raise ValueError(
            f'Invalid streamed SDPA head layout: query_heads={query_heads}, '
            f'kv_heads={kv_heads}, rollout TP={partitions}'
        )
    return query_heads // partitions, max(1, kv_heads // partitions), max(1, partitions // kv_heads)


def streamed_sdpa(query, key, value, attention_mask, segments, scaling, *, partitions, batch_tp=False):
    if query.shape[2] != key.shape[2] or key.shape != value.shape:
        raise ValueError('Actor streamed SDPA requires full self attention without a past cache')
    if len(segments) != query.shape[0]:
        raise ValueError('Actor streamed SDPA requires per-row integer segment metadata')
    if attention_mask is not None and (attention_mask.ndim != 4 or attention_mask.shape[1] != 1):
        raise ValueError('Actor streamed SDPA requires a shared-head 4-D causal mask or None')
    length = query.shape[2]
    qheads, kvheads, kv_replicas = _head_layout(query.shape[1], key.shape[1], partitions)
    batch_tp = batch_tp and partitions > 1
    positions = torch.arange(length, device=query.device) if batch_tp and attention_mask is None else None
    batches = []
    for batch, spans in enumerate(segments):
        if not spans or spans[0][0] != 0:
            raise ValueError('Actor streamed SDPA must begin with a prefill at token zero')
        cursor = 0
        ranges = []
        for start, end in spans:
            if not cursor <= start < end <= length:
                raise ValueError('Actor streamed SDPA received invalid prefill boundaries')
            ranges.extend((position, position + 1) for position in range(cursor, start))
            ranges.append((start, end))
            cursor = end
        ranges.extend((position, position + 1) for position in range(cursor, length))
        if batch_tp:
            # 各 TP 分片仍独立计算。提前准备 K/V，所有段共用带分片维的前缀视图。
            q_grouped = query[batch].unflatten(0, (partitions, qheads))
            repeats = query.shape[1] // key.shape[1]
            k_grouped, v_grouped = (
                tensor[batch].repeat_interleave(repeats, dim=0).unflatten(0, (partitions, qheads))
                for tensor in (key, value)
            )
        parts = []
        for start, end in ranges:
            allowed = None
            if attention_mask is not None:
                mask_batch = 0 if attention_mask.shape[0] == 1 else batch
                mask = attention_mask[mask_batch:mask_batch + 1, :, start:end, :end]
                allowed = (mask if mask.dtype == torch.bool else ~mask.bool()).contiguous()
            if batch_tp:
                if allowed is None:
                    allowed = (positions[:end][None, :] <= positions[start:end, None])[None, None]
                chunk = F.scaled_dot_product_attention(
                    q_grouped[:, :, start:end], k_grouped[:, :, :end], v_grouped[:, :, :end],
                    attn_mask=allowed, dropout_p=0., is_causal=False, scale=scaling,
                )
                parts.append(chunk.flatten(0, 1).transpose(0, 1))
                continue
            heads = []
            for rank in range(partitions):
                q_slice = slice(rank * qheads, (rank + 1) * qheads)
                # 对齐 vLLM QKVParallelLinear 的 KV head 复制与 rank 映射。
                kv_rank = rank // kv_replicas
                kv_slice = slice(kv_rank * kvheads, (kv_rank + 1) * kvheads)
                q = query[batch, q_slice, start:end].transpose(0, 1).contiguous()
                k = key[batch, kv_slice, :end].transpose(0, 1).contiguous()
                v = value[batch, kv_slice, :end].transpose(0, 1).contiguous()
                heads.append(sdpa_chunk(q, k, v, scaling, allowed))
            parts.append(torch.cat(heads, dim=1))
        batches.append(torch.cat(parts, dim=0))
    return torch.stack(batches), None


def install_actor(module):
    if os.environ.get('HUANYU_ACTOR_STREAM_SDPA_REFERENCE', '0') != '1':
        return 0
    if (os.environ.get('HUANYU_NATIVE_SDPA_REFERENCE') != '1'
            or os.environ.get('HUANYU_GDN_STREAM_REFERENCE') != '1'
            or os.environ.get('HUANYU_ACTOR_TEXT_ATTN_IMPLEMENTATION') != 'sdpa'):
        raise ValueError('Actor streamed SDPA requires native cached SDPA, streaming GDN, text SDPA')
    partitions = effective_rollout_tp()
    batch_tp = os.environ.get('HUANYU_SDPA_BATCH_TP', '0') == '1'
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf
    registry = hf.ALL_ATTENTION_FUNCTIONS
    original = registry.get_interface('sdpa', hf.eager_attention_forward)
    if not getattr(original, '_huanyu_streamed_sdpa', False):
        @wraps(original)
        def forward(layer, query, key, value, attention_mask, *args, **kwargs):
            global _EXECUTED
            segments = kwargs.get('huanyu_gdn_segments')
            layer_tp = getattr(layer, '_huanyu_streamed_sdpa_partitions', None)
            if layer_tp is None or segments is None:
                return original(layer, query, key, value, attention_mask, *args, **kwargs)
            if (args or kwargs.get('dropout', 0.) != 0.
                    or kwargs.get('is_causal', True) is False
                    or kwargs.get('position_bias') is not None):
                raise ValueError('Actor streamed SDPA requires keyword scaling and zero dropout')
            result = streamed_sdpa(
                query, key, value, attention_mask, segments, kwargs.get('scaling', layer.scaling),
                partitions=layer_tp, batch_tp=layer._huanyu_streamed_sdpa_batch_tp,
            )
            if not _EXECUTED:
                _EXECUTED = True
                print(f'[huanyu-attention] actor streamed SDPA executed pid={os.getpid()} '
                      f'segments={len(segments[0])} partitions={layer_tp} '
                      f'batch_tp={layer._huanyu_streamed_sdpa_batch_tp} grad_enabled={torch.is_grad_enabled()}', flush=True)
            return result
        forward._huanyu_streamed_sdpa = True
        registry.register('sdpa', forward)
    count = 0
    for layer in module.model.language_model.layers:
        attention = getattr(layer, 'self_attn', None)
        if attention is not None and not hasattr(attention, '_huanyu_streamed_sdpa_partitions'):
            _head_layout(attention.config.num_attention_heads, attention.config.num_key_value_heads, partitions)
            attention._huanyu_streamed_sdpa_partitions = partitions
            attention._huanyu_streamed_sdpa_batch_tp = batch_tp
            count += 1
    print(f'[huanyu-attention] actor streamed SDPA installed: {count} layers rollout_tp={partitions} batch_tp={batch_tp}', flush=True)
    return count
