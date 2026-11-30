'Typed, allowlisted Qwen3.5 audio source-row filtering.'

from __future__ import annotations


QWEN35_FILTERABLE_AUDIO_SAMPLE_REASONS = frozenset(
    {
        "audio_alignment_failed",
        "audio_duration_below_minimum",
        "duplex_audio_unit_mismatch",
        "empty_messages",
        "input_too_long",
        "malformed_tts_markers",
        "structural_targets_only",
        "tts_split_time_invalid",
        "unsupported_lang",
        "video_frame_limit_exceeded",
    }
)


class Qwen35AudioSampleFilterError(ValueError):
    """A deterministic source-row rejection safe for committed filtering."""

    def __init__(self, reason: str, *, detail: str = "") -> None:
        normalized = str(reason).strip()
        if normalized not in QWEN35_FILTERABLE_AUDIO_SAMPLE_REASONS:
            raise ValueError(
                "unallowlisted Qwen3.5 audio sample filter reason: "
                f"{normalized!r}"
            )
        self.reason = normalized
        self.detail = str(detail).replace("\n", " ").strip()
        message = f"Qwen3.5 audio source row rejected: reason={self.reason}"
        if self.detail:
            message += f", {self.detail}"
        super().__init__(message)


__all__ = (
    "QWEN35_FILTERABLE_AUDIO_SAMPLE_REASONS",
    "Qwen35AudioSampleFilterError",
)
