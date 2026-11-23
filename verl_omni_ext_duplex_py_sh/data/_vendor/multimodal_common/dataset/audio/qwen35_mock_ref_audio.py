'缺失 mock-reference 音频时的统一策略（`QWEN35_MISSING_MOCK_REF_POLICY`）。'

from __future__ import annotations

import os
from typing import Optional

POLICY_ENV = "QWEN35_MISSING_MOCK_REF_POLICY"
DEFAULT_POLICY = "skip"
VALID_POLICIES = frozenset({"skip", "error"})

UNAVAILABLE_EVENT = "mock_ref_audio_unavailable"


def resolve_policy() -> str:
    """读取并校验策略；非法值**大声失败**，不静默退回默认。"""
    policy = os.environ.get(POLICY_ENV, DEFAULT_POLICY).strip().lower()
    if policy not in VALID_POLICIES:
        raise ValueError(
            f"{POLICY_ENV} must be one of {sorted(VALID_POLICIES)}, got {policy!r}"
        )
    return policy


def load_mock_ref_audio(language, *, loader=None, source=None) -> Optional[bytes]:
    '取 mock 参考音频；资源不可用时按 `QWEN35_MISSING_MOCK_REF_POLICY` 处置。'
    if loader is None:
        from modelbest_audio_dataset.utils.conversation_utils import (
            get_refaudio as loader,
        )
    try:
        return loader(language)
    except (IndexError, OSError) as error:
        policy = resolve_policy()
        if policy == "error":
            raise RuntimeError(
                "MOCK_REF_AUDIO was requested but the master reference pool is "
                f"unavailable for language={language!r}"
            ) from error
        try:
            from multimodal_common.utils.drop_stats import (
                record_event as _record_event,
            )
            _record_event(UNAVAILABLE_EVENT, source=source)
        except Exception:
            pass
        return None


__all__ = (
    "POLICY_ENV",
    "DEFAULT_POLICY",
    "VALID_POLICIES",
    "UNAVAILABLE_EVENT",
    "resolve_policy",
    "load_mock_ref_audio",
)
