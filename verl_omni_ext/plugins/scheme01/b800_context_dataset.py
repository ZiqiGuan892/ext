"""Context-prefill variant of the B800 dataset.

Kept separate from ``b800_dataset.py`` so the original B800 class stays
untouched.  The original class remains the full-waveform path; this subclass
adds the prior-turn / live-slice projection on top of it.
"""
from __future__ import annotations

import hashlib
import math
from copy import deepcopy

import numpy as np

from verl_omni_ext.data.duplex_rollout_dataset import _waveform_fingerprint

from .b800_dataset import Scheme01B800Dataset

_SAMPLE_RATE = 16_000
_UNIT_SAMPLES = 15_360  # 960 ms at 16 kHz


class Scheme01B800ContextDataset(Scheme01B800Dataset):
    """B800 full-waveform path plus optional context-prefill projection.

    A source case is context-prefill when it carries ``prior_turn_spans``
    (possibly empty) or ``context_prefill: true``.  The legacy path continues
    to send the full waveform; the context path sends only the live slice,
    carries ``prior_turns`` and uses target-relative clocks.
    """

    @staticmethod
    def _is_context_prefill(case) -> bool:
        return bool(case.get("context_prefill")) or "prior_turn_spans" in case

    def __getitem__(self, index):
        event = self.get_event(index)
        case = event["scheme01_input"]["case"]
        if self._is_context_prefill(case):
            return self._context_prefill_item(index, event, case)
        return super().__getitem__(index)

    def _context_prefill_item(self, index, event, case):
        """Context prefill: prior turns + live waveform from the target start."""
        row = super().__getitem__(index)
        meta = row["duplex_meta"]
        full = np.asarray(row["raw_prompt"][-1]["content"][0]["audio"], dtype=np.float32)
        full = np.ascontiguousarray(full.reshape(-1))

        prior_turns = []
        pending_user_audio = None

        def _span_audio(span):
            start = int(round(float(span["start_time"]) * _SAMPLE_RATE))
            end = int(round(float(span["end_time"]) * _SAMPLE_RATE))
            if not (0 <= start < end <= len(full)):
                raise ValueError(f"prior span outside episode: {span}")
            return np.ascontiguousarray(full[start:end], dtype=np.float32)

        for span in case.get("prior_turn_spans") or []:
            role = str(span.get("role") or "")
            if role not in ("user", "assistant"):
                raise ValueError(f"unsupported prior role: {role!r}")
            if role == "user":
                # 一个 unit 的音频来自 user；先挂起，等紧随其后的 assistant
                # 文本到达后合并成同一个 turn。没有 assistant 文本时再作为
                # 纯 listen history 落盘。
                if pending_user_audio is not None:
                    prior_turns.append({"role": "user", "audio": pending_user_audio})
                pending_user_audio = _span_audio(span)
                continue
            # assistant turn 不携带 assistant 自己的音频；它和前一 user
            # 音频合并成一个 unit：user audio 作为输入，assistant 文本作为
            # <|speak|> 后的文本区。assistant span 的 start/end 只是原始
            # 会话时间，不参与训练音频切片。
            turn = {"role": "assistant"}
            if span.get("text"):
                turn["text"] = str(span["text"])
            if pending_user_audio is not None:
                turn["audio"] = pending_user_audio
                pending_user_audio = None
            prior_turns.append(turn)
        if pending_user_audio is not None:
            prior_turns.append({"role": "user", "audio": pending_user_audio})

        gt = event["gt"]
        opportunity, = gt["opportunities"]
        annotation = opportunity.get("event_annotation") or {}
        start_ms = float(annotation.get("start", opportunity["start_ms"] / 1000.0)) * 1000.0
        end_ms = float(annotation.get("end", opportunity["end_ms"] / 1000.0)) * 1000.0
        start_sample = int(round(start_ms / 1000.0 * _SAMPLE_RATE))
        if not (0 <= start_sample < len(full)):
            raise ValueError(f"target start outside episode: {start_ms} ms")
        live = np.ascontiguousarray(full[start_sample:], dtype=np.float32)

        # The rollout consumes the live slice; prior audio lives in prior_turns.
        row["raw_prompt"][-1]["content"][0]["audio"] = live
        row["raw_prompt"].insert(0, {"role": "system", "content": self._system_prompt})
        row["data_source"] = "duplex_b800_context"
        meta["instructions"] = self._system_prompt
        meta["prior_turns"] = prior_turns
        # This marker selects the full B800 audio-only validation contract. The
        # context path drives the same window feeder without it.
        meta.pop("scheme01_input_schema", None)
        meta["audio_fingerprint"] = _waveform_fingerprint(live, index)
        relative_end_ms = end_ms - start_ms
        meta["scheme01_source"] = {
            "sample_id": event["id"],
            "opportunities": gt["opportunities"],
            "evaluation": gt.get("evaluation"),
            "target_event_id": event["scheme01_input"]["target_event_id"],
            # Window feeder clocks are relative to the live slice.
            "shared_prefix_units": max(
                1,
                int(math.ceil(relative_end_ms / (1_000 * _UNIT_SAMPLES / _SAMPLE_RATE))),
            ),
            "resume_unit": case["resume_unit"],
            "kind": case["kind"],
            "last_user_end_ms": relative_end_ms,
            "max_observation_ms": case.get("max_observation_ms"),
            "stop_rule": case.get("stop_rule"),
            "pcm_sha256": case["pcm_sha256"],
            "audio_sha256": meta["audio_fingerprint"]["sha256"],
            "ground_truth": deepcopy(gt),
            "unit_audio_sha256": [
                hashlib.sha256(live[start:start + _UNIT_SAMPLES].tobytes()).hexdigest()
                for start in range(0, len(live), _UNIT_SAMPLES)
            ],
            "unit_audio_sha256_scope": "live_waveform_float32_15360_samples",
        }
        return row


__all__ = ["Scheme01B800ContextDataset"]
