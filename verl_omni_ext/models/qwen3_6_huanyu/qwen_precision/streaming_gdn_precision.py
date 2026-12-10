"""Optional differentiable actor GDN using native prefill/decode boundaries.

Only integer spans are passed through checkpoint kwargs. Projected tensors and
recurrent states live within each forward and are never reused across forwards.
"""
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from types import MethodType
import json
import os

import torch

_SEGMENTS = ContextVar('huanyu_gdn_stream_segments', default=None)
_REPORTED = set()


def derive_segments(sequence, unit, closure, audio_start, audio_end):
    # 只把后跟 <|audio_start|> 的 <unit> 当帧：冻结的参考版 system prompt 文本里
    # 含字面 <unit>（第 10 行“<unit> 与 </unit> 由运行时组织”，训练前缀 261 位），
    # 它不是帧；不过滤会抢占 index=0 豁免，让真正的 unit 0 帧触发 closure 校验。
    units = [i for i, token in enumerate(sequence)
             if token == unit and i + 1 < len(sequence) and sequence[i + 1] == audio_start]
    result = []
    for index, position in enumerate(units):
        if index and (position < 2 or sequence[position - 1] != closure):
            raise ValueError('Streaming GDN requires framed engine unit observations')
        start = 0 if not index else position - 2
        try:
            end = sequence.index(audio_end, position) + 1
        except ValueError as exc:
            raise ValueError('Streaming GDN unit has no audio_end') from exc
        if result and start < result[-1][1]:
            raise ValueError('Streaming GDN observation segments overlap')
        result.append((start, end))
    return tuple(result)


def stream_rule(reference, query, key, value, g, beta, segments, *, chunk_size=64,
                initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=True, cu_seqlens=None, short_prefill=False,
                use_triangular_prefill=False, partitions_per_row=1):
    """Use HF chunk algebra on observations and native pure FP32 decode steps."""
    if cu_seqlens is not None or initial_state is not None:
        raise ValueError('Streaming actor GDN supports full padded training sequences without a past cache')
    if not use_qk_l2norm_in_kernel or len(segments) * partitions_per_row != query.shape[0]:
        raise ValueError('Streaming GDN requires normalized Q/K and per-row boundaries')
    from .gdn_precision import actor_l2norm
    from .gdn_triangular_prefill import triangular_prefill
    outputs, states = [], []
    with torch.autocast(device_type=query.device.type, enabled=False):
        for batch, spans in enumerate(segments):
            rows = slice(batch * partitions_per_row, (batch + 1) * partitions_per_row)
            q, k, v, gb, bb = (tensor[rows] for tensor in (query, key, value, g, beta))
            state, cursor, parts = None, 0, []

            def decode_span(begin, stop, state):
                for position in range(begin, stop):
                    qt = actor_l2norm(q[:, position]).float() * key.shape[-1] ** -.5
                    kt = actor_l2norm(k[:, position]).float()
                    vt = v[:, position].float()
                    decay = gb[:, position].float().exp()
                    bt = bb[:, position].float()
                    h = state.transpose(-1, -2) * decay[..., None, None]
                    residual = (vt - (h * kt[..., None, :]).sum(-1)) * bt[..., None]
                    h = h + residual[..., None] * kt[..., None, :]
                    out = (h * qt[..., None, :]).sum(-1).to(value.dtype)[:, None]
                    parts.append(out)
                    state = h.transpose(-1, -2).contiguous()
                return state

            if not spans or spans[0][0] != 0:
                raise ValueError('Streaming GDN must begin with a prefill at token zero')
            for start, end in spans:
                if not cursor <= start < end <= q.shape[1]:
                    raise ValueError(f'Invalid streaming GDN segment {(start, end)} for length {q.shape[1]}')
                state = decode_span(cursor, start, state)
                inputs = (
                    q[:, start:end], k[:, start:end], v[:, start:end], gb[:, start:end], bb[:, start:end],
                )
                if use_triangular_prefill and end - start <= chunk_size:
                    out, state = triangular_prefill(*inputs, initial_state=state)
                else:
                    # 短 prefill 用一个实际长度的块，减少 padding 行的参考循环。
                    prefill_chunk_size = min(chunk_size, end - start) if short_prefill else chunk_size
                    out, state = reference(*inputs, chunk_size=prefill_chunk_size, initial_state=state,
                        output_final_state=True, use_qk_l2norm_in_kernel=True)
                parts.append(out)
                cursor = end
            state = decode_span(cursor, q.shape[1], state)
            outputs.append(torch.cat(parts, dim=1))
            states.append(state)
    return torch.cat(outputs, dim=0), torch.cat(states, dim=0) if output_final_state else None


def attach(attention, head_partitions, *, short_prefill=False, use_triangular_prefill=False,
           batch_tp=False, train_only=False):
    if getattr(attention, '_huanyu_streaming_gdn', False):
        return False
    reference = attention.chunk_gated_delta_rule
    if not getattr(reference, '_huanyu_fp32_guard', False):
        raise ValueError('Streaming GDN requires the actor HF FP32 chunk guard')

    @wraps(reference)
    def chunk(query, key, value, g, beta, **kwargs):
        spans = _SEGMENTS.get()
        if spans is None:
            return reference(query, key, value, g=g, beta=beta, **kwargs)
        use_batch_tp = batch_tp and (not train_only or attention.training)
        options = dict(short_prefill=short_prefill, use_triangular_prefill=use_triangular_prefill)
        if head_partitions == 1:
            result = stream_rule(
                reference, query, key, value, g, beta, spans, **options, **kwargs,
            )
        else:
            tensors = (query, key, value, g, beta)
            if any(t.shape[2] % head_partitions for t in tensors):
                raise ValueError("Streaming GDN heads must divide evenly across TP partitions")
            if use_batch_tp:
                # Each row's TP partitions share segment boundaries and retain
                # independent FP32 states. Batch them without merging their heads.
                grouped = (
                    tensor.unflatten(2, (head_partitions, -1)).transpose(1, 2).flatten(0, 1)
                    for tensor in tensors
                )
                output, state = stream_rule(
                    reference, *grouped, spans, partitions_per_row=head_partitions, **options, **kwargs,
                )
                output = output.unflatten(0, (-1, head_partitions)).transpose(1, 2).flatten(2, 3)
                if state is not None:
                    state = state.unflatten(0, (-1, head_partitions)).flatten(1, 2)
                result = output, state
            else:
                # Q/K 已扩展到 value heads，在与 rollout TP 相同的尺寸内计算。
                per_partition = zip(*(t.chunk(head_partitions, dim=2) for t in tensors), strict=True)
                parts = [stream_rule(reference, *inputs, spans, **options, **kwargs)
                         for inputs in per_partition]
                output = torch.cat([part[0] for part in parts], dim=2)
                state = torch.cat([part[1] for part in parts], dim=1) if parts[0][1] is not None else None
                result = output, state
        phase = attention.training if train_only else None
        if phase not in _REPORTED:
            _REPORTED.add(phase)
            print(f'[huanyu-gdn] streaming actor executed pid={os.getpid()} '
                  f'segments={len(spans[0])} batch={len(spans)} head_partitions={head_partitions} '
                  f'short_prefill={short_prefill} triangular_prefill={use_triangular_prefill} '
                  f'batch_tp={use_batch_tp} '
                  f'grad_enabled={torch.is_grad_enabled()}', flush=True)
        return result

    chunk._huanyu_fp32_guard = True
    chunk._huanyu_fp32_reference = reference._huanyu_fp32_reference
    original = attention.forward

    @wraps(original)
    def forward(self, *args, **kwargs):
        token = _SEGMENTS.set(kwargs.pop('huanyu_gdn_segments', None))
        try:
            return original(*args, **kwargs)
        finally:
            _SEGMENTS.reset(token)

    attention.chunk_gated_delta_rule = chunk
    attention.forward = MethodType(forward, attention)
    attention._huanyu_streaming_gdn = True
    return True


def _token_ids(module):
    directory = Path(module.config._name_or_path)
    mapping = directory / 'special_token_embedding_map.json'
    ids = {row['token']: row['target_id'] for row in json.loads(mapping.read_text())} if mapping.exists() else {}
    wanted = ('<unit>', '</unit>', '<|audio_start|>', '<|audio_end|>')
    if not all(token in ids for token in wanted):
        data = json.loads((directory / 'tokenizer.json').read_text())
        ids = {row['content']: row['id'] for row in data['added_tokens']}
    result = tuple(int(ids[token]) for token in wanted)
    if result[-1] != int(module.config.audio_end_token_id):
        raise ValueError('Streaming GDN tokenizer/config audio_end IDs disagree')
    return result


def install_actor(module, token_ids=None):
    if os.environ.get('HUANYU_GDN_STREAM_REFERENCE', '0') != '1':
        return 0
    language = module.model.language_model
    if getattr(language, '_huanyu_gdn_stream_hook', False):
        return 0
    token_ids = token_ids or _token_ids(module)
    from .rollout_tp import effective_rollout_tp

    head_partitions = effective_rollout_tp()
    # Native GDN 对 key 和 value 头分别切分，避免跨组分割 GQA。
    for layer in language.layers:
        attention = getattr(layer, "linear_attn", None)
        if attention is not None and (attention.num_k_heads % head_partitions
                                      or attention.num_v_heads % head_partitions):
            raise ValueError(f"GDN key/value heads must divide evenly across rollout TP={head_partitions}")

    def prepare(self, args, kwargs):
        from ..forward import _ACTIVE_AUDIO
        active = _ACTIVE_AUDIO.get()
        if active is None or active['owner'] is not module:
            return
        spans = active.get('scheduled_prefills', (None,) * len(active['ids']))
        if None in spans:
            # Plain B800 rows use their token framing, context rows keep the worker schedule.
            rows = active['ids'].detach().cpu().tolist()
            spans = tuple(derive_segments(row, *token_ids) if span is None else span
                          for row, span in zip(rows, spans, strict=True))
        if not any(spans):
            return
        if not all(spans):
            raise ValueError('Streaming GDN cannot mix streaming and unframed rows')
        return args, {**kwargs, 'huanyu_gdn_segments': spans}

    short_prefill = os.environ.get('HUANYU_GDN_SHORT_PREFILL', '0') == '1'
    use_triangular_prefill = os.environ.get('HUANYU_GDN_TRIANGULAR_PREFILL', '0') == '1'
    batch_tp = os.environ.get('HUANYU_GDN_BATCH_TP', '0') == '1'
    train_only = os.environ.get('HUANYU_GDN_BATCH_TRAIN_ONLY', '0') == '1'
    count = sum(attach(layer.linear_attn, head_partitions, short_prefill=short_prefill,
                      use_triangular_prefill=use_triangular_prefill, batch_tp=batch_tp,
                      train_only=train_only)
                for layer in language.layers if hasattr(layer, 'linear_attn'))
    language.register_forward_pre_hook(prepare, with_kwargs=True)
    language._huanyu_gdn_stream_hook = True
    print(f'[huanyu-gdn] streaming actor installed: {count} layers rollout_tp={head_partitions} '
          f'short_prefill={short_prefill} triangular_prefill={use_triangular_prefill} '
          f'batch_tp={batch_tp} train_only={train_only}', flush=True)
    return count
