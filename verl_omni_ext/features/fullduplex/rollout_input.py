"""Normalize a dataset sidecar into the stream and replay contract sent to rollout."""

from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

import numpy as np

from . import scheme01_audio as audio


@dataclass(frozen=True)
class DuplexRolloutInput:
    instructions: str | None
    initial_user_text: str | None
    replay: Literal["scheduled_appends"] | None = None
    request_key: str | None = None
    prefix_units: int = 0
    last_user_end_ms: float | None = None
    allow_ended_before_input: bool = False

    @classmethod
    def from_sidecar(cls, meta, config, *, request_id=None):
        source = meta.get("scheme01_source") or {}
        prefix = source.get("shared_prefix_units")
        full_episode = audio.uses_share_audio(meta)
        with_history = meta.get("scheme01_context_prefill") is True
        if not (full_episode or with_history):
            return cls(
                meta.get("instructions") or getattr(config, "instructions", None),
                meta.get("initial_user_text") or getattr(config, "initial_user_text", None),
                prefix_units=prefix if isinstance(prefix, int) and prefix > 0 else 0,
            )
        if full_episode and with_history:
            raise ValueError("B800 row specifies both a full episode and a cropped live window")
        if meta.get("ref_audio") is not None or meta.get("video_frames"):
            raise ValueError("Duplex audio replay requires a single live audio track")
        context_fields = ("prior_turns", "prior_text_chunks", "initial_user_text")
        if full_episode and any(meta.get(k) is not None and len(meta[k]) for k in context_fields):
            raise ValueError("Full-episode B800 replay cannot also inject prior context")
        key = request_id or meta.get("scheme01_cache_id")
        if with_history and not key:
            raise ValueError("Scheduled-append replay is missing its trajectory ID")
        if source.get("last_user_end_ms") is None:
            raise ValueError("An event window requires a target input endpoint")
        return cls(
            instructions=meta["instructions"],
            initial_user_text=None,
            replay="scheduled_appends",
            request_key=key or uuid4().hex,
            prefix_units=source["shared_prefix_units"],
            last_user_end_ms=source["last_user_end_ms"],
            allow_ended_before_input=source["kind"] == "u2o",
        )

    @property
    def live_listen_units(self):
        return self.prefix_units if self.replay == "scheduled_appends" else 0

    @property
    def session_listen_count(self):
        # vLLM counts the initial context append in its 1-based turn_seq.
        if self.prefix_units and not self.live_listen_units:
            return self.prefix_units + 2
        return 0

    def configure_replay(self, runtime, rollout, sample_rate):
        if self.replay is None:
            return
        if sample_rate != audio.SAMPLE_RATE or rollout.duplex.unit_ms != audio.UNIT_MS:
            raise ValueError("Duplex audio replay requires 16 kHz audio and 960 ms units")
        if self.replay != "scheduled_appends":
            raise ValueError(f"Unknown duplex replay format: {self.replay!r}")
        if runtime["duplex_stage_sampling_params"]["0"]["temperature"] <= 0:
            raise ValueError("Scheduled-append replay requires stochastic Stage 0 sampling")
        # This worker protocol captures scheduled inputs and sampled actions.
        # The presence of prior turns in the dataset independently controls history injection.
        runtime.update(scheme01_context_prefill=True, scheme01_input_transport="tq",
                       scheme01_actor_temperature=float(rollout.temperature), duplex_speak_head_inject=False)

    def stop_controller(self):
        if self.last_user_end_ms is None:
            return None
        from ...reward.duplex_audio.scheme01_stop import TurnStopController

        return TurnStopController(
            self.last_user_end_ms, self.prefix_units, allow_ended_before_input=self.allow_ended_before_input,
        )


def continuous_units(waveform, sample_rate, unit_seconds):
    """Fixed-stride PCM. Pad a partial last unit and commit it exactly once."""
    stride = round(sample_rate * unit_seconds)
    for index, start in enumerate(range(0, len(waveform), stride)):
        pcm = waveform[start:start + stride]
        valid = len(pcm)
        if valid < stride:
            pcm = np.pad(pcm, (0, stride - valid))
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        yield audio.AudioUnit(index, pcm, pcm[:0], valid, eof=start + stride >= len(waveform))
