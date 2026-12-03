"""Strict, single-sample audio/token alignment helpers.

These helpers do not tokenize, encode, pad, truncate, or change attention masks.
They are not yet wired into the training adapter. The caller must supply the
actual Huanyu encoder/projector output lengths for each chunk, in prompt order.
"""

from __future__ import annotations

from numbers import Integral
from typing import Sequence

import torch


def _integers(values, *, name: str) -> list[int]:
    if isinstance(values, torch.Tensor):
        if values.ndim != 1 or values.dtype == torch.bool or values.is_floating_point() or values.is_complex():
            raise TypeError(f"{name} must be a one-dimensional integer sequence")
        values = values.tolist()
    result = list(values)
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in result):
        raise TypeError(f"{name} must contain integers, not booleans or floats")
    return [int(value) for value in result]


def _placeholder_spans(
    ids: Sequence[int],
    *,
    start_token_id: int,
    end_token_id: int,
    placeholder_token_id: int,
) -> list[tuple[int, int]]:
    """Return interiors of placeholder-only spans, treating wrapper markers as text.

    The duplex chunked-prior template nests per-unit audio spans inside a chat
    audio wrapper (``<|audio_start|> ... <unit><|audio_start|> embeds
    <|audio_end|> ... <|audio_end|>``), and the v18.6b assistant variant closes
    the wrapper without reopening it. Those outer markers are ordinary text
    embeddings in the engine, so a start/end pair is an audio span only when
    its interior is a non-empty run of placeholders. Any other start/end pair
    is structural text; placeholder-backed spans nested inside a placeholder
    span are still invalid.

    This scanner is **training-domain only** (interiors are training
    placeholders). Engine-domain ids (ref slot ``<unit>``, unit body
    ``<|audio|>``) must first go through
    ``features/fullduplex/rollout/prior_units.py::normalize_prompt_audio_spans``;
    do not merge the two scanners—they agree only on training-domain prompts.
    """
    bounds: list[tuple[int, int]] = []
    # Each frame: [interior_start, has_placeholder, has_text].
    stack: list[list[int | bool]] = []
    closed_frames = 0
    for position, token in enumerate(ids):
        if token == start_token_id:
            if stack and bool(stack[-1][1]):
                raise ValueError(f"nested audio start token at position {position}")
            stack.append([position + 1, False, False])
        elif token == end_token_id:
            if not stack:
                # v18.6b closes the assistant chat audio wrapper without an
                # opener; the engine feeds that token as text too. A leading
                # end before any frame, however, is malformed.
                if closed_frames == 0:
                    raise ValueError(f"audio end token without start at position {position}")
                continue
            interior_start, has_placeholder, has_text = stack.pop()
            closed_frames += 1
            if has_placeholder:
                bounds.append((int(interior_start), position))
            # empty/text-only frame = structural wrapper, not an audio span
        elif stack:
            frame = stack[-1]
            if token == placeholder_token_id:
                if bool(frame[2]):
                    raise ValueError(f"non-placeholder token inside audio span at position {position}")
                frame[1] = True
            else:
                if bool(frame[1]):
                    raise ValueError(f"non-placeholder token {token} inside audio span at position {position}")
                frame[2] = True
    if stack:
        raise ValueError(f"unclosed audio span starting at position {int(stack[-1][0]) - 1}")
    return bounds


def _validate_markers(
    start_token_id: int, end_token_id: int, placeholder_token_id: int
) -> None:
    markers = _integers(
        [start_token_id, end_token_id, placeholder_token_id], name="audio token ids"
    )
    if min(markers) < 0 or len(set(markers)) != 3:
        raise ValueError("audio token ids must be distinct non-negative integers")


def audio_span_bounds(
    prompt_ids: Sequence[int] | torch.Tensor,
    *,
    start_token_id: int,
    end_token_id: int,
    placeholder_token_id: int,
) -> list[tuple[int, int]]:
    """扫描训练域 prompt 的音频 span 内部边界（不做 chunk 长度校验）。

    forward 需要先拿 span 数切 encoder chunk、再校验每个 chunk 的长度；用本
    函数一次扫描，bounds 同时用于计数与校验，避免同一 prompt 扫两遍。语义
    见 :func:`_placeholder_spans`（训练域：span 内部全是训练 placeholder）。

    与 ``features/fullduplex/rollout/prior_units.py::normalize_prompt_audio_spans``
    的分工：那个函数跑在 **engine 域**（ref 槽内部是 ``<unit>``，不是训练
    placeholder），只能在替换前用；两者只在训练域 prompt 上结论相同。
    """
    ids = _integers(prompt_ids, name="prompt_ids")
    _validate_markers(start_token_id, end_token_id, placeholder_token_id)
    return _placeholder_spans(
        ids,
        start_token_id=start_token_id,
        end_token_id=end_token_id,
        placeholder_token_id=placeholder_token_id,
    )


def count_audio_spans(
    prompt_ids: Sequence[int] | torch.Tensor,
    *,
    start_token_id: int,
    end_token_id: int,
    placeholder_token_id: int,
) -> int:
    """Count placeholder-backed audio spans, ignoring structural wrapper markers."""
    return len(
        audio_span_bounds(
            prompt_ids,
            start_token_id=start_token_id,
            end_token_id=end_token_id,
            placeholder_token_id=placeholder_token_id,
        )
    )


def validate_audio_chunk_lengths(
    bounds: Sequence[tuple[int, int]],
    expected_chunk_lengths: Sequence[int] | torch.Tensor,
) -> None:
    """校验每个音频 span 的 placeholder 数等于对应 chunk 的投影长度。"""
    lengths = _integers(expected_chunk_lengths, name="expected_chunk_lengths")
    if any(length <= 0 for length in lengths):
        raise ValueError("each expected audio chunk length must be positive")
    if len(bounds) != len(lengths):
        raise ValueError(f"audio span count {len(bounds)} != projected chunk count {len(lengths)}")
    for index, ((start, end), expected) in enumerate(zip(bounds, lengths)):
        if end - start != expected:
            raise ValueError(
                f"audio chunk {index}: placeholder length {end - start} != projected length {expected}"
            )


def find_audio_bounds(
    prompt_ids: Sequence[int] | torch.Tensor,
    expected_chunk_lengths: Sequence[int] | torch.Tensor,
    *,
    start_token_id: int,
    end_token_id: int,
    placeholder_token_id: int,
) -> list[tuple[int, int]]:
    """Validate audio spans and return half-open interior bounds ``[start, end)``.

    ``prompt_ids`` is one unpadded or already correctly masked prompt ``[S]``.
    Each audio span must consist of a start token, exactly ``T > 0`` placeholder
    tokens, and an end token. ``expected_chunk_lengths`` contains one projected
    chunk length per span, in the same order. Boundary tokens are excluded from
    returned bounds.

    Structural wrapper markers produced by the duplex chunked-prior template
    (outer chat audio ``start``/``end`` around per-unit spans, and the v18.6b
    assistant closer end) are text, not audio spans; see
    :func:`_placeholder_spans`. Nested placeholder spans, unclosed spans, and
    span/length mismatches still fail.

    Zero-token audio chunks are deliberately rejected: the caller must handle
    unsupported short audio/chunks before building prompt and feature lists.
    Placeholder tokens outside audio spans are left alone (they may be text).
    """
    bounds = audio_span_bounds(
        prompt_ids,
        start_token_id=start_token_id,
        end_token_id=end_token_id,
        placeholder_token_id=placeholder_token_id,
    )
    validate_audio_chunk_lengths(bounds, expected_chunk_lengths)
    return bounds


def insert_audio_embeddings(
    token_embeddings: torch.Tensor,
    audio_chunks: Sequence[torch.Tensor],
    bounds: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Return ``[S,H]`` embeddings with each span replaced by its ``[T,H]`` chunk.

    All bounds are half-open, positive-width, in sequence order, nonoverlapping,
    and within ``[0,S]``. Each chunk must exactly match its span length, hidden
    dimension, dtype and device. Validation completes before copying anything.
    The input is never mutated; gradients flow to audio features and to the
    token embeddings outside replaced spans. No masks or positions are changed.
    """
    if not isinstance(token_embeddings, torch.Tensor) or token_embeddings.ndim != 2:
        raise TypeError("token_embeddings must be a tensor with shape [S,H]")
    if not token_embeddings.is_floating_point() or token_embeddings.shape[1] == 0:
        raise ValueError("token_embeddings must be floating point with H > 0")
    chunks = list(audio_chunks)
    spans = list(bounds)
    if len(chunks) != len(spans):
        raise ValueError(f"audio chunk count {len(chunks)} != bound count {len(spans)}")
    sequence_length, hidden_size = token_embeddings.shape
    normalized = []
    previous_end = 0
    for index, (span, chunk) in enumerate(zip(spans, chunks)):
        pair = _integers(span, name=f"bounds[{index}]")
        if len(pair) != 2:
            raise ValueError(f"bounds[{index}] must contain exactly two positions")
        start, end = pair
        if not 0 <= start < end <= sequence_length:
            raise ValueError(f"invalid audio bound {index}: [{start}, {end}) for sequence length {sequence_length}")
        if start < previous_end:
            raise ValueError(f"audio bound {index} overlaps or is out of order")
        if not isinstance(chunk, torch.Tensor) or chunk.ndim != 2:
            raise TypeError(f"audio chunk {index} must be a tensor with shape [T,H]")
        if tuple(chunk.shape) != (end - start, hidden_size):
            raise ValueError(
                f"audio chunk {index} shape {tuple(chunk.shape)} != required {(end - start, hidden_size)}"
            )
        if chunk.dtype != token_embeddings.dtype or chunk.device != token_embeddings.device:
            raise ValueError(f"audio chunk {index} must match token embedding dtype and device")
        normalized.append((start, end))
        previous_end = end

    output = token_embeddings.clone()
    for (start, end), chunk in zip(normalized, chunks):
        output[start:end] = chunk
    return output
