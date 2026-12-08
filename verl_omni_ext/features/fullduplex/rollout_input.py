"""Normalize a dataset sidecar into the stream and replay contract sent to rollout."""

import os
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

import numpy as np

from . import scheme01_audio as audio


@dataclass(frozen=True)
class DuplexRolloutInput:
    instructions: str | None
    initial_user_text: str | None
    replay: Literal["audio_rows", "scheduled_appends"] | None = None
    request_key: str | None = None
    prefix_units: int = 0
    last_user_end_ms: float | None = None
    allow_ended_before_input: bool = False

    @classmethod
    def from_sidecar(cls, meta, config, *, request_id=None):
        source = meta.get("scheme01_source") or {}
        prefix = source.get("shared_prefix_units")
        audio_rows = audio.uses_share_audio(meta)
        scheduled = meta.get("scheme01_context_prefill") is True
        if not (audio_rows or scheduled):
            return cls(
                meta.get("instructions") or getattr(config, "instructions", None),
                meta.get("initial_user_text") or getattr(config, "initial_user_text", None),
                prefix_units=prefix if isinstance(prefix, int) and prefix > 0 else 0,
            )
        if audio_rows and scheduled:
            raise ValueError("Audio-row and scheduled-append replay are mutually exclusive")
        if meta.get("ref_audio") is not None or meta.get("video_frames"):
            raise ValueError("Duplex audio replay requires a single live audio track")
        context_fields = ("prior_turns", "prior_text_chunks", "initial_user_text")
        if audio_rows and any(meta.get(k) is not None and len(meta[k]) for k in context_fields):
            raise ValueError("Audio-row replay cannot encode extra context")
        key = request_id or meta.get("scheme01_cache_id")
        if scheduled and not key:
            raise ValueError("Scheduled-append replay is missing its trajectory ID")
        if source.get("last_user_end_ms") is None:
            raise ValueError("An event window requires a target input endpoint")
        return cls(
            instructions=meta["instructions"],
            initial_user_text=None,
            replay="scheduled_appends" if scheduled else "audio_rows",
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

    def waveform_key(self, fingerprint):
        return self.request_key if fingerprint and self.replay == "audio_rows" else fingerprint

    def configure_replay(self, runtime, model, rollout, sample_rate):
        if self.replay is None:
            return
        if sample_rate != audio.SAMPLE_RATE or rollout.duplex.unit_ms != audio.UNIT_MS:
            raise ValueError("Duplex audio replay requires 16 kHz audio and 960 ms units")
        runtime.update(scheme01_input_transport="tq", duplex_speak_head_inject=False)
        if self.replay == "scheduled_appends":
            if runtime["duplex_stage_sampling_params"]["0"]["temperature"] <= 0:
                raise ValueError("Scheduled-append replay requires stochastic Stage 0 sampling")
            runtime.update(scheme01_context_prefill=True, scheme01_actor_temperature=float(rollout.temperature))
        elif self.replay == "audio_rows":
            checkpoint = getattr(model, "local_path", None) or getattr(model, "path", None)
            if not checkpoint or getattr(model, "tokenizer", None) is None:
                raise ValueError("Audio-row replay requires the checkpoint path and tokenizer")
            prefix = f"<|im_start|>system\n{self.instructions}<|im_end|>" if self.instructions is not None else ""
            ids = list(model.tokenizer.encode(prefix, add_special_tokens=False))
            runtime.update(
                scheme01_input_schema=audio.INPUT_SCHEMA,
                scheme01_prefix_ids=ids,
                scheme01_checkpoint=os.path.abspath(os.path.expanduser(checkpoint)),
                duplex_first_append_context_tokens=len(ids),
            )
        else:
            raise ValueError(f"Unknown duplex replay format: {self.replay!r}")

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
