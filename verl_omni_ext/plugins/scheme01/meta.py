"""Reward meta_info builder for the formal duplex agent loop.

Round 2: keep the existing keys unchanged and add ``duplex_timeline`` (already
produced by ``DuplexStrategy``) so a scheme01 reward manager can derive
unit-level decisions/turn_eos without changing the rollout path.
"""
from __future__ import annotations

from typing import Any


def build_duplex_meta_info(extra: dict[str, Any] | None, kwargs: dict[str, Any] | None) -> dict[str, Any]:
    extra = extra or {}
    kwargs = kwargs or {}
    return {
        "qa": kwargs.get("qa") or [],
        "reply_meta": extra.get("reply_meta") or [],
        "duplex_timeline": extra.get("duplex_timeline") or [],
        "observed_until_t": extra.get("observed_until_t"),
        "global_steps": extra.get("global_steps"),
    }
