"""Shared classification and DP consensus for recoverable Qwen3.5 TTS failures.

Ported from the GPU baseline; zero-loss construction supports MSAdapter.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple

import torch


_RECOVERABLE_MESSAGE_PREFIXES = (
    "s3tokenizer_skip:",
)


def classify_tts_forward_error(error: Optional[BaseException]) -> str:
    """Return ``ok``, ``recoverable``, or ``fatal`` for a local outcome."""
    if error is None:
        return "ok"
    message = str(error).strip()
    if type(error).__name__ == "TTSDataAlignmentError":
        return "recoverable"
    if message.startswith(_RECOVERABLE_MESSAGE_PREFIXES):
        return "recoverable"
    return "fatal"


def build_tts_forward_packet(
    *,
    rank: int,
    error: Optional[BaseException],
    tts_batch_size: int,
) -> Dict[str, Any]:
    """Build the bounded payload gathered by every data-parallel rank."""
    message = "" if error is None else str(error).replace("\n", " ")[:1024]
    return {
        "rank": int(rank),
        "kind": classify_tts_forward_error(error),
        "error_type": "" if error is None else type(error).__name__,
        "message": message,
        "tts_batch_size": int(tts_batch_size),
    }


def resolve_tts_forward_packets(
    packets: Iterable[Dict[str, Any]],
) -> Tuple[str, Tuple[int, ...], Tuple[int, ...]]:
    """Resolve gathered outcomes identically on every rank.

    Fatal failures take precedence over recoverable failures.  Malformed or
    duplicate packets are rejected instead of silently choosing a local path.
    """
    rows = list(packets)
    if not rows:
        raise ValueError("TTS forward consensus received no rank packets")
    ranks = []
    recoverable = []
    fatal = []
    for packet in rows:
        if not isinstance(packet, dict):
            raise ValueError(
                f"TTS forward consensus packet is not a dict: {packet!r}"
            )
        rank = packet.get("rank")
        kind = packet.get("kind")
        batch_size = packet.get("tts_batch_size")
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise ValueError(f"invalid TTS consensus rank: {rank!r}")
        if kind not in {"ok", "recoverable", "fatal"}:
            raise ValueError(f"invalid TTS consensus kind: {kind!r}")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError(
                f"invalid TTS consensus batch size on rank {rank}: "
                f"{batch_size!r}"
            )
        ranks.append(rank)
        if kind == "recoverable":
            recoverable.append(rank)
        elif kind == "fatal":
            fatal.append(rank)
    if len(set(ranks)) != len(ranks):
        raise ValueError(f"duplicate ranks in TTS consensus: {ranks!r}")
    expected_ranks = list(range(len(rows)))
    if sorted(ranks) != expected_ranks:
        raise ValueError(
            f"non-contiguous ranks in TTS consensus: {ranks!r}"
        )
    if fatal:
        return "fatal", tuple(sorted(recoverable)), tuple(sorted(fatal))
    if recoverable:
        return "skip", tuple(sorted(recoverable)), ()
    return "ok", (), ()


def zero_trainable_module_loss(
    module: torch.nn.Module,
    reference_loss: torch.Tensor,
) -> torch.Tensor:
    """Attach an exact zero loss to every trainable parameter in ``module``.

    This keeps the DeepSpeed/DDP gradient topology identical across ranks on
    a globally skipped TTS microbatch, including the rank whose TTS forward
    raised before it could build an autograd graph.
    """
    zero = torch.zeros_like(reference_loss.reshape(-1)[0])
    found = False
    for parameter in module.parameters():
        if parameter.requires_grad and parameter.numel() > 0:
            found = True
            zero = zero + parameter.reshape(-1)[0].to(
                dtype=reference_loss.dtype
            ) * 0.0
    if not found:
        raise RuntimeError("TTS module has no trainable parameters to anchor")
    return zero
