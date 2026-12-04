"""B800 context prefill with a real, live causal prefix for the existing b02 scorer."""
from __future__ import annotations

import math
from copy import deepcopy
from decimal import Decimal

import numpy as np

from verl_omni_ext.data.duplex_rollout_dataset import _waveform_fingerprint
from verl_omni_ext.transform import _alloc_unit_texts
from .b800_dataset import Scheme01B800Dataset

RATE = 16_000
UNIT_MS = 960
UNIT_SAMPLES = 15_360
LOOKAHEAD_MS = 80


def live_window(opportunity):
    """Return original-grid offset and live units ending no later than the target onset."""
    utterance_ms = float(opportunity["start_ms"])
    annotation = opportunity.get("event_annotation") or {}
    onset_ms = float(annotation["start"]) * 1000 if "start" in annotation else utterance_ms
    original_prefix = math.floor((onset_ms - LOOKAHEAD_MS) / UNIT_MS)
    if not 0 <= utterance_ms <= opportunity["end_ms"] or original_prefix < 1:
        raise ValueError("B800/b02 requires at least one genuine causal prefix unit before the target")
    # Keep the entire target utterance (semantic events can start mid-utterance).
    # One genuine live prefix unit supplies the HTTP scorer's required prefix.
    offset_units = min(int(utterance_ms // UNIT_MS), original_prefix - 1)
    offset_ms = offset_units * UNIT_MS
    prefix = original_prefix - offset_units
    if "start" in annotation:
        live_onset = _shift(annotation["start"], offset_ms / 1000) * 1000
    else:
        live_onset = _shift(utterance_ms, offset_ms)
    if prefix * UNIT_MS + (0 if prefix % 31 == 0 else LOOKAHEAD_MS) > live_onset:
        prefix -= 1
    if prefix < 1:
        raise ValueError("target has no complete causal prefix before the live event")
    return offset_ms, prefix


def _shift(value, offset):
    # Source timings are decimal JSON seconds. Binary cancellation can make an
    # exactly 1040 ms event appear before its first 1040 ms decision in b02.
    return float(Decimal(str(value)) - Decimal(str(offset)))


def _shift_fields(record, keys, offset):
    for key in keys:
        if record.get(key) is not None:
            record[key] = _shift(record[key], offset)


def _shift_annotation(annotation, offset_s):
    _shift_fields(annotation, ("start", "end", "semantic_complete_at_s"), offset_s)


def reward_ground_truth(gt, offset_ms, live_prefix):
    """Translate the working scoring copy; source labels/provenance remain archival."""
    local = deepcopy(gt)
    offset_s = offset_ms / 1000
    for op in local["opportunities"]:
        _shift_fields(op, ("start_ms", "end_ms"), offset_ms)
        _shift_annotation(op.get("event_annotation") or {}, offset_s)
    for message in local.get("original_messages", []):
        _shift_fields(message, ("start", "end", "start_time", "end_time"), offset_s)
        for segment in message.get("segments") or []:
            _shift_fields(segment, ("start", "end", "start_time", "end_time"), offset_s)
    for event in local.get("original_events", []):
        _shift_annotation(event, offset_s)
    target = local.get("target") or {}
    _shift_fields(target, ("event_start_ms", "target_complete_ms"), offset_ms)
    if "resume_unit" in target:
        target["resume_unit"] = live_prefix
    _shift_annotation(target.get("original") or {}, offset_s)
    return local


def prior_turns(spans, full, stop_sample):
    """As in lhy's context dataset, pair each assistant text with the preceding user audio."""
    turns = []
    pending = None
    for span in spans:
        role = span["role"]
        if role not in ("user", "assistant"):
            raise ValueError(f"unsupported B800 prior role {role!r}")
        start = round(span["start_time"] * RATE)
        end = round(span["end_time"] * RATE)
        if not 0 <= start < end <= len(full):
            raise ValueError(f"invalid B800 prior span [{start}, {end})")
        if start >= stop_sample:
            continue
        if role == "user":
            if pending is not None:
                turns.append({"role": "user", "audio": pending})
            pending = full[start:min(end, stop_sample)]
        elif end <= stop_sample:
            # No character timestamps at this new cut. Only completed text is
            # demonstrably in history; forwarding a whole crossing span leaks ahead.
            turn = {"role": "assistant", "text": span["text"]}
            if pending is not None:
                turn["audio"], pending = pending, None
            turns.append(turn)
    if pending is not None:
        turns.append({"role": "user", "audio": pending})
    return turns


def prior_reply_units(spans, offset_ms):
    """Project the supplied history onto the original recording's 960 ms grid for display."""
    cutoff = offset_ms * RATE // 1000
    started = [s for s in spans if s["role"] == "assistant" and round(s["start_time"] * RATE) < cutoff]
    complete = [s for s in started if round(s["end_time"] * RATE) <= cutoff]

    def allocate(segments):
        return _alloc_unit_texts([{"from": "asst", "segments": segments}], offset_ms // UNIT_MS,
                                 UNIT_MS / 1000, offset_ms / 1000)

    units = [{"out_text": u["asst"]} for u in allocate(complete)]
    if len(complete) < len(started):
        # A crossing span has pre-cut annotated characters but no text in the
        # actual prior_turns prompt. Keep the distinction visible in the dump.
        for row, annotated in zip(units, allocate(started), strict=True):
            if annotated["asst"] != row["out_text"]:
                row["annotated_out_text"] = annotated["asst"]
    return units


class Scheme01B800ContextDataset(Scheme01B800Dataset):
    """Select with data.custom_cls, for converted B800 train or validation manifests."""

    def __getitem__(self, index):
        row = super().__getitem__(index)
        event = row["event"]
        gt, case = event["gt"], event["scheme01_input"]["case"]
        if "prior_turn_spans" not in case:
            raise ValueError(f"{event['id']}: convert this B800 manifest to context prefill first")
        opportunity, = gt["opportunities"]
        offset_ms, prefix = live_window(opportunity)
        start_sample = offset_ms * RATE // 1000
        full = row["raw_prompt"][-1]["content"][0]["audio"]
        if not start_sample < len(full) or opportunity["end_ms"] * RATE / 1000 > len(full) + 0.5:
            raise ValueError(f"{event['id']}: target is outside episode PCM")
        live = np.ascontiguousarray(full[start_sample:], dtype=np.float32)
        meta = row["duplex_meta"]
        meta["prior_turns"] = prior_turns(case["prior_turn_spans"], full, start_sample)
        meta["prior_reply_units"] = prior_reply_units(case["prior_turn_spans"], offset_ms)
        meta.pop("scheme01_input_schema")
        meta["scheme01_context_prefill"] = True
        meta["audio_fingerprint"] = _waveform_fingerprint(live, index)
        row["raw_prompt"][-1]["content"][0]["audio"] = live
        row["raw_prompt"].insert(0, {"role": "system", "content": self._system_prompt})
        row["data_source"] = "duplex_b800_context"
        scoring_gt = reward_ground_truth(gt, offset_ms, prefix)
        source = meta["scheme01_source"]
        source.update(
            opportunities=scoring_gt["opportunities"], ground_truth=scoring_gt,
            episode_offset_ms=offset_ms, shared_prefix_units=prefix, resume_unit=prefix,
            last_user_end_ms=opportunity["end_ms"] - offset_ms,
            audio_sha256=meta["audio_fingerprint"]["sha256"],
            # The origin is on the 960 ms grid; these frozen PCM chunks are
            # exactly the same slices the full-waveform dataset already hashed.
            unit_audio_sha256=source["unit_audio_sha256"][start_sample // UNIT_SAMPLES:],
            unit_audio_sha256_scope="live_waveform_float32_15360_samples",
        )
        if source.get("max_observation_ms") is not None:
            source["max_observation_ms"] -= offset_ms
        return row
