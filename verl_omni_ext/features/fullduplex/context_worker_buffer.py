"""Session-scoped vllm-omni Stage 0 replay inputs, returned by a single TP worker."""

import math
from threading import Lock


_lock = Lock()
_sessions = {}
_requests = {}
_native_sessions = {}
_pending_bytes = 0
_limit = 1024 ** 3


def _runs(ids, placeholder):
    runs = []
    for i, token in enumerate(ids):
        if token == placeholder:
            if runs and runs[-1][1] == i:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1])
    return runs


def record_slice(duplex, request_id, offset, prompt_length, ids_tensor, embeds, full_ids, placeholder):
    """Record only the slice actually forwarded by duplex_preprocess, before sampling."""
    from .scheme01_worker import _bf16_bits

    sid, seq = duplex["session_id"], duplex["seq"]
    if not isinstance(request_id, str) or not request_id or not isinstance(sid, str) or not sid or type(seq) != int:
        raise ValueError("vllm-omni context receipt is missing a session, request ID or append sequence")
    if type(offset) != int or type(prompt_length) != int or not 0 <= offset < prompt_length:
        raise ValueError(f"vllm-omni context receipt {sid}/{seq}: invalid scheduler coordinates {offset}/{prompt_length}")
    ids = ids_tensor.detach().reshape(-1).tolist()
    if (not ids or len(embeds.shape) != 2 or len(ids) != embeds.shape[0] or offset + len(ids) > prompt_length
            or not isinstance(full_ids, (tuple, list)) or len(full_ids) != prompt_length
            or list(full_ids[offset:offset + len(ids)]) != ids):
        raise ValueError(f"vllm-omni context {sid}/{seq}: prompt IDs differ from scheduled embedding slice at {offset}")
    runs = _runs(ids, placeholder)
    data = b"".join(_bf16_bits(embeds[a:b]).tobytes() for a, b in runs)
    temperature = float(duplex["runtime_config"]["scheme01_actor_temperature"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("context replay requires a finite positive actor temperature")
    payload = duplex["payload"]
    kind = "prior" if payload.get("prior_unit") is True else "live"
    header = (request_id, kind, prompt_length, int(embeds.shape[1]), bool(payload.get("force_listen")),
              payload.get("prior_unit_index") if kind == "prior" else payload.get("scheme01_unit_index"))
    part = (ids, runs, data)
    global _pending_bytes
    with _lock:
        key = (request_id, seq)
        owner = _requests.get(key)
        if owner is not None and owner != (sid, temperature):
            raise ValueError(f"conflicting vllm-omni sampling owner for {key}")
        appends = _sessions.setdefault(sid, {})
        append = appends.setdefault(seq, {"header": header, "parts": {}, "samples": [], "bytes": 0})
        if append["header"] != header:
            raise ValueError(f"vllm-omni context {sid}/{seq}: append identity changed")
        # The runner can call its sampler on an intermediate chunk and discard
        # that row. Only a complete prompt (or its subsequent decode) has an
        # output token that belongs to this trajectory.
        append["prompt_complete"] = offset + len(ids) == prompt_length
        previous = append["parts"].get(offset)
        if previous is not None:
            if previous != part:
                raise ValueError(f"conflicting repeated vllm-omni prefill slice {sid}/{seq}@{offset}")
            return
        size = len(data) + 8 * len(ids)
        if _pending_bytes + size > _limit:
            raise RuntimeError("vllm-omni context transfer buffer exceeded 1 GiB per TP0 worker")
        _requests[key] = (sid, temperature)
        append["parts"][offset] = part
        append["bytes"] += size
        _pending_bytes += size


def sampling_owner(request_id, seq, session_id=None):
    with _lock:
        owner = _requests.get((request_id, seq))
        if owner is not None and session_id is not None and owner[0] != session_id:
            raise ValueError(f"vllm-omni {request_id}/{seq}: sampling row belongs to a different session")
        return owner


def track_native_session(sid, helper, incarnation):
    """Protect active native encoder sessions on all TP ranks until driver.close."""
    key = (sid, incarnation)
    with _lock:
        _native_sessions[sid] = (helper, key)


def active_native_sessions():
    with _lock:
        return set(_native_sessions)


def record_sample(sid, seq, token, logp, forced):
    with _lock:
        append = _sessions[sid][seq]
        if not append["prompt_complete"]:
            return
        if not math.isfinite(logp):
            raise ValueError(f"vllm-omni context {sid}/{seq} returned nonfinite raw model logprob for token {token}")
        append["samples"].append((token, logp, not forced and not append["header"][4] and append["header"][1] == "live"))


def _release(sid):
    global _pending_bytes
    for seq, append in _sessions.pop(sid, {}).items():
        _requests.pop((append["header"][0], seq), None)
        _pending_bytes -= append["bytes"]


def discard(sid):
    with _lock:
        _release(sid)
        owner = _native_sessions.pop(sid, None)
        if owner:
            helper, key = owner
            helper.sessions.pop(key, None)


def b800_context_live_tokens(self, session_id, unit_index):
    """Small read-only reply for the online b02 stopping rule. Audio moves only once."""
    with _lock:
        appends = _sessions.get(session_id)
        if not appends:
            return None
        seq = max(appends)
        append = appends[seq]
        if append["header"][1] != "live" or append["header"][5] != unit_index:
            raise ValueError(f"vllm-omni {session_id}: latest worker append does not match live unit {unit_index}")
        return {"sampled_ids": [s[0] for s in append["samples"]], "prompt_length": append["header"][2]}


def b800_take_context_inputs(self, session_id, prior_count, live_count):
    """Return a single ordered bundle once the live session has been drained."""
    with _lock:
        appends = _sessions.get(session_id)
        if appends is None:
            return None
        ordered = sorted(appends.items())
        if len(ordered) != prior_count + live_count:
            raise ValueError(f"vllm-omni {session_id}: saw {len(ordered)} appends, expected {prior_count}+{live_count}")
        receipts, chunks = [], []
        total = 0
        width = None
        for i, (seq, append) in enumerate(ordered):
            request_id, kind, plen, dim, force_listen, unit = append["header"]
            expected_kind = "prior" if i < prior_count else "live"
            expected_unit = i if i < prior_count else i - prior_count
            if kind != expected_kind or unit != expected_unit or (width is not None and width != dim):
                raise ValueError(f"vllm-omni context {session_id}/{seq}: wrong kind/index/width {kind}/{unit}/{dim}")
            width = dim
            parts = sorted(append["parts"].items())
            first = parts[0][0]
            ids, spans = [], []
            for offset, (part_ids, part_runs, data) in parts:
                base = len(ids)
                if offset != first + base:
                    raise ValueError(f"non-contiguous vllm-omni scheduled slices for {session_id}/{seq} at {offset}")
                ids.extend(part_ids)
                for begin, end in part_runs:
                    if spans and spans[-1][1] == begin + base:
                        spans[-1][1] = end + base
                    else:
                        spans.append([begin + base, end + base])
                    total += end - begin
                chunks.append(data)
            if first + len(ids) != plen:
                raise ValueError(f"incomplete vllm-omni prefill: {session_id}/{seq} stopped at {first + len(ids)}/{plen}")
            samples = append["samples"]
            if kind == "live" and not samples:
                raise ValueError(f"missing vllm-omni native sampler receipt for {session_id}/{seq}")
            receipts.append(dict(seq=seq, kind=kind, request_id=request_id, offset=first, prompt_length=plen,
                                 force_listen=force_listen, input_ids=ids, audio_spans=spans,
                                 prefill_lengths=[len(part_ids) for _, (part_ids, _, _) in parts],
                                 sampled_ids=[s[0] for s in samples], sampled_log_probs=[s[1] for s in samples],
                                 sampled_trainable=[s[2] for s in samples]))
        packet = {"session_id": session_id, "appends": receipts, "shape": [total, width], "bf16": b"".join(chunks)}
        _release(session_id)
        return packet
