"""Real duplex canvas positions, including visual delimiters and prior units.

The scheduler's prefix consists of dummy tokens. Its length is useful, but its
contents cannot reconstruct positions of earlier frames. Keep only CPU integer
positions on the native session state; they disappear with the session.
"""
from contextvars import ContextVar
import json
import os

import numpy as np
import torch


PREFILL_CONTEXT = ContextVar("duplex_mrope_prefill", default=None)


def build_positions(token_ids, grids, start_id, end_id, *, start_position=0):
    """Match HF Qwen3.5 positions for independent frames (spatial merge 2)."""
    chunks = []
    cursor = 0
    position = start_position
    for grid in grids:
        values = [int(v) for v in grid]
        if len(values) == 2:
            values = [1, *values]
        if len(values) != 3 or values[0] != 1 or min(values) <= 0:
            raise ValueError(f"Invalid duplex frame grid: {values}")
        _, height, width = values
        if height % 2 or width % 2:
            raise ValueError(f"Duplex frame grid must be divisible by merge size 2: {values}")
        begin = token_ids.index(start_id, cursor)
        end = token_ids.index(end_id, begin + 1)
        height, width = height // 2, width // 2
        if end - begin - 1 != height * width:
            raise ValueError(f"Duplex vision span has {end-begin-1} slots, expected {height*width}")
        # Both vision delimiters are ordinary text. Include start here; leave
        # end for the next text run (or final tail).
        text_length = begin + 1 - cursor
        chunks.append(np.broadcast_to(np.arange(text_length) + position, (3, text_length)))
        position += text_length
        chunks.append(np.indices((1, height, width)).reshape(3, -1) + position)
        position += max(height, width)
        cursor = end
    if start_id in token_ids[cursor:] and start_id >= 0:
        raise ValueError("Duplex vision span has no matching frame grid")
    length = len(token_ids) - cursor
    chunks.append(np.broadcast_to(np.arange(length) + position, (3, length)))
    return np.concatenate(chunks, axis=1).copy()


def append_positions(state, token_ids, grids, start_id, end_id, offset, identity):
    """Preserve all earlier grids across an append and ordinary decode gaps."""
    if not 0 <= offset <= len(token_ids):
        raise ValueError(f"Invalid duplex position offset {offset}/{len(token_ids)}")
    previous = getattr(state, "_ext_mrope_canvas", None)
    key = (identity, offset, tuple(token_ids), tuple(tuple(int(v) for v in g) for g in grids))
    if previous is not None and previous[0] == key:
        return previous[1]
    if previous is None:
        prefix = np.broadcast_to(np.arange(offset), (3, offset))
    else:
        prior = previous[1]
        prefix = prior[:, :offset]
        if prefix.shape[1] < offset:
            start = int(prefix.max()) + 1 if prefix.size else 0
            length = offset - prefix.shape[1]
            gap = np.broadcast_to(np.arange(length) + start, (3, length))
            prefix = np.concatenate((prefix, gap), axis=1)
    start = int(prefix.max()) + 1 if prefix.size else 0
    tail = build_positions(token_ids[offset:], grids, start_id, end_id, start_position=start)
    positions = np.concatenate((prefix, tail), axis=1)
    state._ext_mrope_canvas = (key, positions)
    return positions


def canvas_positions(self, token_ids, vision_tgt_sizes, *, device):
    helper = getattr(self, "_minicpmo50_duplex_data_plane_helper", None)
    start_id = end_id = -1
    for candidate in (helper, getattr(self, "thinker", None)):
        start_id = getattr(candidate, "image_start_token_id", getattr(candidate, "vision_start_token_id", -1))
        end_id = getattr(candidate, "image_end_token_id", getattr(candidate, "vision_end_token_id", -1))
        if isinstance(start_id, int) and isinstance(end_id, int) and min(start_id, end_id) >= 0:
            break
    grids = [] if vision_tgt_sizes is None else list(vision_tgt_sizes)
    if grids and min(start_id, end_id) < 0:
        raise ValueError("Duplex frame positions require vision delimiter IDs")
    context = PREFILL_CONTEXT.get()
    state = None
    if context is not None:
        duplex, offset = context
        session_key = (str(duplex.get("session_id") or ""), int(duplex.get("incarnation", 0)))
        state = getattr(helper, "sessions", {}).get(session_key)
    if state is None:
        positions = build_positions(token_ids, grids, start_id, end_id)
    else:
        positions = append_positions(state, token_ids, grids, start_id, end_id, offset,
                                     (duplex.get("epoch"), duplex.get("seq")))
    delta = int(positions.max()) + 1 - len(token_ids) if positions.size else 0
    dump_dir = os.environ.get("VLLM_OMNI_MROPE_DUMP_DIR", "").strip()
    if dump_dir and context is not None:
        os.makedirs(dump_dir, exist_ok=True)
        row = dict(session_id=duplex.get("session_id"), seq=duplex.get("seq"), offset=offset,
                   input_tokens=list(token_ids), grids=[[int(v) for v in g] for g in grids],
                   positions=positions.tolist(), delta=delta)
        with open(os.path.join(dump_dir, f"canvas_{os.getpid()}.jsonl"), "a") as handle:
            handle.write(json.dumps(row) + "\n")
    return torch.from_numpy(positions).long().to(device), delta
