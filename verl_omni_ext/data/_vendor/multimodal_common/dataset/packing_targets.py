"""Utilities for constructing language-model targets for packed samples."""

from __future__ import annotations

from collections.abc import Sequence
import os

import numpy as np


IGNORE_INDEX = -100


def build_segment_local_targets(
    input_ids: np.ndarray,
    context: np.ndarray,
    segment_ends: Sequence[int],
    tokenizer,
    *,
    synthesize_legacy_eos: bool,
) -> np.ndarray:
    'Build next-token labels without crossing packed segment boundaries.'

    input_ids = np.asarray(input_ids)
    context = np.asarray(context)
    if input_ids.ndim != 1 or context.ndim != 1:
        raise ValueError(
            "input_ids and context must both be one-dimensional, got "
            f"{input_ids.shape=} and {context.shape=}"
        )
    if input_ids.shape != context.shape:
        raise ValueError(
            "input_ids and context must have the same shape, got "
            f"{input_ids.shape=} and {context.shape=}"
        )

    normalized_ends = [int(end) for end in segment_ends]
    if not normalized_ends:
        if input_ids.size:
            raise ValueError("non-empty input_ids require at least one segment")
        return np.full(input_ids.shape, IGNORE_INDEX, dtype=np.int32)
    if normalized_ends[-1] != input_ids.size:
        raise ValueError(
            "last physical segment must end at the materialized input length: "
            f"{normalized_ends[-1]} != {input_ids.size}"
        )

    target = np.full(input_ids.shape, IGNORE_INDEX, dtype=np.int32)
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id
    im_start_id = tokenizer.im_start_id
    im_id_start_id = tokenizer.im_id_start_id

    # Restrict vectorization to the integer/bool training contract. Unusual
    # dtypes and tokenizer IDs retain scalar comparison/exception behavior.
    _vectorize = (
        os.environ.get('OMNI_DATALOADER') == '1'
        and input_ids.dtype.kind in 'bi'
        and context.dtype.kind in 'bi'
        # NumPy scalar and vector casts differ on overflowing int64 values.
        and (input_ids.dtype.itemsize <= 4
             or (input_ids.min(initial=0) >= -2147483648
                 and input_ids.max(initial=0) <= 2147483647))
        and all(_id is None or isinstance(_id, (int, np.integer))
                for _id in (bos_id, eos_id, im_start_id, im_id_start_id))
    )
    segment_start = 0
    for segment_end in normalized_ends:
        if segment_end <= segment_start:
            raise ValueError(
                "physical segment ends must be strictly increasing, got "
                f"start={segment_start}, end={segment_end}"
            )

        # Out-of-range intermediate ends must use the original indexing
        # path: clipping a NumPy slice would hide its original IndexError.
        if _vectorize and segment_end <= input_ids.size:
            _current = input_ids[segment_start + 1:segment_end]
            _previous = input_ids[segment_start:segment_end - 1]
            _context = context[segment_start + 1:segment_end]
            _out = target[segment_start:segment_end - 1]
            _allowed = (_current != bos_id) & (_previous != eos_id)
            _copy = (_context == 0) & _allowed
            _out[_copy] = _current[_copy]
            if synthesize_legacy_eos:
                _legacy = (
                    (_context == 1)
                    & (context[segment_start:segment_end - 1] == 0)
                    & _allowed
                    & (_current != im_start_id)
                    & (_current != im_id_start_id)
                )
                if np.any(_legacy):
                    _eot = tokenizer.eot_id if hasattr(tokenizer, 'eot_id') else eos_id
                    if isinstance(_eot, (int, np.integer)):
                        _out[_legacy] = _eot
                    else:
                        # Preserve scalar assignment errors for unusual EOT values.
                        for _position in np.flatnonzero(_legacy):
                            _out[_position] = _eot
            segment_start = segment_end
            continue

        for current_position in range(segment_start + 1, segment_end):
            current_id = input_ids[current_position]
            previous_id = input_ids[current_position - 1]
            if context[current_position] == 0:
                if current_id != bos_id and previous_id != eos_id:
                    target[current_position - 1] = current_id

            if (
                synthesize_legacy_eos
                and context[current_position] == 1
                and context[current_position - 1] == 0
                and current_id != bos_id
                and previous_id != eos_id
                and current_id != im_start_id
                and current_id != im_id_start_id
            ):
                if hasattr(tokenizer, "eot_id"):
                    target[current_position - 1] = tokenizer.eot_id
                else:
                    target[current_position - 1] = eos_id

        segment_start = segment_end

    return target
