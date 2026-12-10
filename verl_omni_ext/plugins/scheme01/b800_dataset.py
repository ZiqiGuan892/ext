"""Project share B800 training events into the duplex rollout input schema."""
from __future__ import annotations

import hashlib
from copy import deepcopy

from verl_omni_ext.data.duplex_b800_dataset import B800Dataset
from .b800_context import apply_context_prefill
from .system_prompt import load_system_prompt

_UNIT_SAMPLES = 15360  # 960 ms at 16 kHz


class Scheme01B800Dataset(B800Dataset):
    """Read B800 rows. Presence of case.prior_turn_spans (including []) selects context prefill."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._system_prompt = load_system_prompt()

    def __getitem__(self, index):
        row = super().__getitem__(index)
        event = row["event"]
        gt = event["gt"]
        inputs = event["scheme01_input"]
        case = inputs["case"]
        meta = row["duplex_meta"]
        meta["instructions"] = self._system_prompt
        meta["scheme01_input_schema"] = inputs["schema"]
        # B800Dataset projects a single, SHA-verified PCM16 WAV into a float32
        # user message. Keep its full timeline, even past the annotated event.
        waveform = row["raw_prompt"][-1]["content"][0]["audio"]
        meta["scheme01_source"] = {
            "sample_id": event["id"],
            "episode_offset_ms": 0,
            "opportunities": gt["opportunities"],
            "evaluation": gt.get("evaluation"),
            "target_event_id": inputs["target_event_id"],
            "shared_prefix_units": case["resume_unit"],
            "resume_unit": case["resume_unit"],
            "kind": case["kind"],
            "last_user_end_ms": case["last_user_end_ms"],
            "max_observation_ms": case.get("max_observation_ms"),
            "stop_rule": case.get("stop_rule"),
            "pcm_sha256": case["pcm_sha256"],
            "audio_sha256": meta["audio_fingerprint"]["sha256"],
            "ground_truth": deepcopy(gt),
            # The legacy reward compares these across members of the same group.
            # They fingerprint the input waveform before streaming and encoding.
            "unit_audio_sha256": [
                hashlib.sha256(waveform[start:start + _UNIT_SAMPLES].tobytes()).hexdigest()
                for start in range(0, len(waveform), _UNIT_SAMPLES)
            ],
            "unit_audio_sha256_scope": "source_waveform_float32_15360_samples",
        }
        if "prior_turn_spans" in case:
            return apply_context_prefill(row, index, case["prior_turn_spans"])
        return row
