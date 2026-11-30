"""Build B800 stage-0 inputs using share's streaming audio frontend."""

from __future__ import annotations

import base64
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256

from .scheme01_audio import INPUT_SCHEMA, LOOKAHEAD_MS, SAMPLE_RATE, UNITS_PER_SEGMENT, UNIT_SAMPLES
from .scheme01_reference_audio import encode_reference_audio


def enabled(config):
    return isinstance(config, dict) and config.get("scheme01_input_schema") == INPUT_SCHEMA


def prefix_ids(config):
    prefix = config.get("scheme01_prefix_ids")
    if not isinstance(prefix, list) or any(type(t) is not int or t < 0 for t in prefix):
        raise ValueError("B800 requires tokenized scheme01_prefix_ids from the shared system prompt")
    return prefix


def apply_prompt_budget(plan, config, payload):
    if not enabled(config):
        return plan
    prefix = prefix_ids(config)
    index = payload["scheme01_unit_index"]
    if type(index) is not int or index < 0:
        raise ValueError("B800 requires a nonnegative unit index")
    # First: system, unit + audio_start + 12 features + audio_end.
    # Later: previous terminator, unit_end, unit + audio frame.
    slots = len(prefix) + 15 if index == 0 else 17
    prompt = plan.prompt
    duplex = prompt["model_intermediate_buffer"]["duplex"]
    reserved = prompt["prompt_token_ids"]
    if len(reserved) != duplex["scheduler_token_budget"]:
        raise ValueError("Inconsistent native duplex append budget")
    if len(reserved) != slots:
        # plan_append runs before scheduling. Its tokens all represent the same
        # scheduler placeholder until the worker materializes this unit.
        token = duplex.get("scheduler_token_id", reserved[0] if reserved else None)
        if type(token) is not int or any(item != token for item in reserved):
            raise ValueError("B800 cannot resize a native plan carrying non-placeholder tokens")
        prompt["prompt_token_ids"] = [token] * slots
        duplex["scheduler_token_budget"] = slots
    return plan


def set_context(helper, state, config):
    if not enabled(config):
        return
    if not helper._use_2748_stream_grid(state):
        raise ValueError("B800 requires the 2748 native streaming audio encoder")
    helper._require_audio_span_token_ids()
    ids = [*prefix_ids(config), helper.unit_token_id, helper._audio_start_token_id()]
    state.context_embeds[:] = [helper._embed_token(token) for token in ids]
    state.context_token_ids[:] = ids
    state.context_suffix_pending = []


def _bf16_bits(tensor):
    import torch

    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"B800 audio input must be BF16, got {tensor.dtype}")
    return tensor.detach().contiguous().view(torch.uint16).cpu().numpy().astype("<u2", copy=False)


@dataclass
class Append:
    config: dict
    payload: dict
    identity: tuple
    observed: dict | None = None

    @classmethod
    def from_duplex(cls, duplex):
        if not isinstance(duplex, dict) or not duplex.get("data_plane") or not enabled(duplex.get("runtime_config")):
            return None
        identity = tuple(duplex.get(key) for key in ("session_id", "incarnation", "epoch", "seq"))
        return cls(duplex["runtime_config"], duplex["payload"], identity)

    @property
    def index(self):
        return self.payload["scheme01_unit_index"]

    def is_cached(self, state):
        return getattr(state, "_scheme01_last_append", None) == self.identity

    def prepare(self, helper, state):
        if self.is_cached(state):
            self.observed = state._scheme01_last_unit
            return
        if state.audio_chunk_idx != self.index or not helper._use_2748_stream_grid(state):
            raise ValueError(f"B800 unit {self.index} out of sequence or missing native grid")
        previous = self.payload.get("scheme01_previous_token_id")
        if ((self.index == 0 and previous is not None)
                or (self.index > 0 and (type(previous) is not int or previous < 0))):
            raise ValueError(f"Invalid B800 previous terminal in unit {self.index}")
        # Only the final sampled token of the previous unit is reinserted.
        # Earlier speak tokens already have KV entries from decoding.
        state.pending_reinject_units = []
        state.pending_reinject_tokens = []
        state.pending_terminator_token = previous
        state.speak_head_inject_enabled = False
        self.observed = {"schema": INPUT_SCHEMA, "unit_index": self.index, "previous_token_id": previous}

    def encode(self, helper, state, pcm, lookahead):
        import numpy as np

        if self.observed is None or self.is_cached(state):
            raise ValueError(f"Unexpected repeat encode of B800 unit {self.index}")
        valid = self.payload["scheme01_valid_samples"]
        final = self.payload["scheme01_encoder_final"]
        eof = self.payload["scheme01_eof"]
        segment_end = self.payload["scheme01_segment_end"]
        if any(type(flag) is not bool for flag in (final, eof, segment_end)):
            raise ValueError("B800 segment/EOF markers must be explicit booleans")
        if final != eof or segment_end != ((self.index + 1) % UNITS_PER_SEGMENT == 0):
            raise ValueError("B800 boundary and physical EOF markers disagree")
        if type(valid) is not int or not 0 < valid <= UNIT_SAMPLES or (not eof and valid != UNIT_SAMPLES):
            raise ValueError("Invalid B800 native audio frame metadata")
        core = np.asarray(pcm, dtype="<f4")
        right = np.asarray(lookahead if lookahead is not None else [], dtype="<f4")
        look_samples = 0 if segment_end or eof else SAMPLE_RATE * LOOKAHEAD_MS // 1000
        if core.shape != (UNIT_SAMPLES,) or np.any(core[valid:]) or right.shape != (look_samples,):
            raise ValueError(f"Invalid core or lookahead shape/padding for B800 unit {self.index}")
        wire = base64.b64decode(self.payload.get("lookahead") or "", validate=True)
        if right.tobytes() != wire:
            raise ValueError(f"Native 2748 worker did not receive the B800 lookahead in unit {self.index}")
        # The grid establishes frame boundaries. Share owns the spectral
        # features, block attention, projection, and per-session audio history.
        embeds, trace = encode_reference_audio(helper, state, self.config, self.index, core, right, eof)
        if embeds is None or embeds.ndim != 2 or embeds.shape[0] != 12:
            raise ValueError(f"B800 share encoder did not return 12 feature rows in unit {self.index}")
        import torch

        # The share frontend hands BF16 feature rows to the language model.
        embeds = embeds.to(dtype=torch.bfloat16)
        evidence = self.observed["encoder_input"] = {
            "core_samples": len(core), "lookahead_samples": len(right), "valid_samples": valid,
            "encoder_final": final, "segment_end": segment_end, "eof": eof, "embedding_shape": list(embeds.shape),
            "embedding_dtype": str(embeds.dtype), "encoder_backend": "share.HuanyuAudioFrontend",
            "encoder_trace": trace,
        }
        if self.config.get("scheme01_audit_inputs") is True:
            raw = _bf16_bits(embeds)
            evidence.update({
                "core_sha256": sha256(core.tobytes()).hexdigest(),
                "lookahead_sha256": sha256(right.tobytes()).hexdigest(),
                "embedding_sha256": sha256(raw.tobytes()).hexdigest(),
                "embedding_row_sha256": [sha256(row.tobytes()).hexdigest() for row in raw],
            })
        return embeds

    def finish(self, helper, state, result):
        if not isinstance(result, dict) or not result.get("success"):
            raise ValueError(f"Native 2748 stage failed to prefill B800 unit {self.index}")
        previous = self.payload.get("scheme01_previous_token_id")
        head = prefix_ids(self.config) if self.index == 0 else [previous, helper.unit_end_token_id]
        expected = [*head, helper.unit_token_id, helper._audio_start_token_id(),
                    *([helper._audio_embedding_placeholder_token_id()] * 12), helper._audio_end_token_id()]
        ids = result["input_token_ids"]
        if list(ids) != expected or result["inputs_embeds"].shape[0] != len(expected):
            raise ValueError(f"B800 native prefill differs from share in unit {self.index}: "
                             f"expected {len(expected)} tokens, got {len(ids)}; first 5={list(ids[:5])}")
        if self.observed is None or "encoder_input" not in self.observed:
            raise ValueError("B800 prefill did not observe the share audio encoder")
        self.observed["input_ids"] = list(ids)
        state._scheme01_last_unit = self.observed
        state._scheme01_last_append = self.identity

    def observe_scheduled_slice(self, content, offset, returned_ids, returned_embeds):
        """Check each scheduled slice against the validated IDs and encoded audio rows."""
        ids = self.observed["input_ids"]
        start = offset - (len(content) - len(ids))
        actual = returned_ids.detach().reshape(-1).tolist()
        end = start + len(actual)
        if start < 0 or end > len(ids) or actual != ids[start:end]:
            raise ValueError(f"B800 runner scheduled a different token span in unit {self.index}: [{start}, {end})")
        # finish() verified that the last 13 entries are the 12 feature rows
        # and the closing audio token. Only inspect rows present in this slice.
        audio_start = len(ids) - 13
        begin, stop = max(start, audio_start), min(end, len(ids) - 1)
        if begin < stop:
            evidence = self.observed["encoder_input"]
            rows = returned_embeds[begin - start : stop - start]
            if list(rows.shape) != [stop - begin, evidence["embedding_shape"][1]]:
                raise ValueError(f"Invalid B800 scheduled audio embedding shape in unit {self.index}")
            raw = _bf16_bits(rows)
            hashes = evidence["embedding_row_sha256"]
            for i, row in enumerate(raw, begin - audio_start):
                if sha256(row.tobytes()).hexdigest() != hashes[i]:
                    raise ValueError(f"B800 runner audio differs from the encoder in unit {self.index}, row {i}")
        seen = self.observed.setdefault("scheduled_input_ids", [None] * len(ids))
        seen[start:end] = actual
        if None in seen:
            return False
        self.observed["scheduled_audio_verified"] = True
        return True


CURRENT_APPEND: ContextVar[Append | None] = ContextVar("scheme01_stage0_append", default=None)
