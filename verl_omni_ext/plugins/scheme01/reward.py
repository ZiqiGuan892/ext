"""scheme01_b02 local scoring + reward manager (round 3).

The pure scoring functions port the reference ``scheme01_b02`` b/T logic so the
formal 16/32-card run can train without the external judge service. The
registered manager reads ``meta_info["duplex_timeline"]`` (round 2) and the
dataset's ``reward_model.scheme01`` (round 1).

Local behavior is a deterministic smoke rule (``local_rule_v1``), not the
reference LLM judge; HTTP parity is a later round.
"""
from __future__ import annotations

import json
import math
import os
import logging

from verl_omni_ext.reward.trajectory_dump import dump_trajectory, enrich_timeline, project_timeline, reply_meta_header

logger = logging.getLogger(__name__)
from typing import Any

UNIT_MS = 960
LOOKAHEAD_MS = 80
SEGMENT_UNITS = 31
LISTEN = 248088
SPEAK = 248089
CHUNK_EOS = 248091
TURN_EOS = 248096
CONTROL_IDS = frozenset({LISTEN, SPEAK, CHUNK_EOS, TURN_EOS})
CONTROL_STRINGS = (
    "<|listen|>", "<|speak|>", "<|chunk_eos|>", "<|turn_eos|>",
    "<|interrupt|>", "<|tts_eos|>", "<|spk_eos|>",
)
CONTRACT = "b02_gated_binary70_legal_speak30_v3"
WINDOW_CONTRACT = "target_event_turn_eos_u2o_state_v4"
BEHAVIOR_WEIGHT = 0.7
BONUS = 0.3


class RewardUnavailable(ValueError):
    """No valid reward; never substitute zero for a malformed sample."""


def event_clock(unit: int, unit_ms: int = UNIT_MS) -> int:
    """Reference native media-available clock: (u+1)*unit_ms, every 31st unit without lookahead."""
    return (int(unit) + 1) * int(unit_ms) + (0 if (int(unit) + 1) % SEGMENT_UNITS == 0 else LOOKAHEAD_MS)


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _body_text(token_ids: list[int], tokenizer: Any, fallback: str | None) -> str:
    if tokenizer is not None and token_ids:
        ids = [int(t) for t in token_ids if int(t) not in CONTROL_IDS]
        try:
            text = tokenizer.decode(ids, skip_special_tokens=True)
        except Exception:
            text = ""
        if text.strip():
            return text.strip()
    text = fallback or ""
    for token in CONTROL_STRINGS:
        text = text.replace(token, "")
    return text.strip()


def build_decisions(
    timeline: list[dict[str, Any]],
    resume_unit: int,
    *,
    tokenizer: Any = None,
    unit_ms: int = UNIT_MS,
) -> tuple[list[dict[str, Any]], int, str, bool, int]:
    """Convert ``duplex_timeline`` into reference-style decisions + stop metadata."""
    if not timeline:
        raise RewardUnavailable("Missing duplex timeline")
    decisions: list[dict[str, Any]] = []
    stop_unit: int | None = None
    for row in timeline:
        unit = int(row.get("unit_idx", len(decisions)))
        token_ids = [int(t) for t in (row.get("token_ids") or [])]
        turn_eos = TURN_EOS in token_ids
        if stop_unit is None and turn_eos and unit >= resume_unit:
            stop_unit = unit
        if unit < resume_unit:
            phase = "prefix"
        elif stop_unit is not None and unit > stop_unit:
            phase = "context_flush"
        else:
            phase = "window"
        decision = row.get("decision")
        text = _body_text(token_ids, tokenizer, row.get("out_text"))
        if decision == "listen" or (not token_ids and decision != "speak"):
            kind = "listen"
        else:
            kind = "speak_done"
        decisions.append({
            "unit_index": unit,
            "decision_time_ms": event_clock(unit, unit_ms),
            "text": text,
            "token_ids": token_ids,
            "turn_eos": turn_eos,
            "kind": kind,
            "phase": phase,
        })
    if [d["unit_index"] for d in decisions] != list(range(len(decisions))):
        raise RewardUnavailable("Missing native decision units")
    if stop_unit is None:
        stop_unit = decisions[-1]["unit_index"]
        stop_reason, complete = "tail_limit", False
    else:
        stop_reason, complete = "turn_eos", True
    return decisions, stop_unit, stop_reason, complete, event_clock(stop_unit, unit_ms)


def local_behavior(decisions: list[dict[str, Any]], opportunity: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Deterministic smoke behavior; not the reference LLM judge."""
    kind = opportunity["kind"]
    start = float(opportunity["start_ms"])
    end = float(opportunity["end_ms"])
    annotation = opportunity.get("event_annotation") or {}
    speaks = [d for d in decisions if SPEAK in d["token_ids"]]
    if kind == "u2o":
        inside = [d for d in speaks if start <= d["decision_time_ms"] <= end]
        b = 0 if inside else 1
        behavior = "Respond" if inside else "Ignore"
        reason = "local_rule_v1: u2o speaks inside target event" if inside else "local_rule_v1: u2o kept listening"
    elif kind == "interruption":
        after = [d for d in speaks if d["decision_time_ms"] >= end]
        b = 1 if after else 0
        behavior = "Respond" if after else "Resume"
        reason = "local_rule_v1: interruption answered after target end" if after else "local_rule_v1: interruption not answered"
    elif kind in ("semantic_pause", "semantic_complete"):
        ready = float(annotation.get("semantic_complete_at_s", end / 1000.0)) * 1000.0
        before = [d for d in speaks if start <= d["decision_time_ms"] < ready]
        after = [d for d in speaks if d["decision_time_ms"] >= ready]
        if kind == "semantic_pause":
            b = 1 if after and not before else 0
            behavior = "WaitThenRespond" if b else ("Premature" if before else "None")
            reason = "local_rule_v1: semantic pause waited" if b else "local_rule_v1: semantic pause premature or silent"
        else:
            b = 1 if after else 0
            behavior = "Respond" if after else "None"
            reason = "local_rule_v1: semantic complete answered" if after else "local_rule_v1: semantic complete not answered"
    else:
        raise RewardUnavailable("Unsupported b02 event kind")
    return b, {
        "applicable": True,
        "behavior": behavior,
        "reason": reason,
        "backend": "local_rule_v1",
        "answered_current_query": bool(b),
        "premature_response": False,
        "responded_to_other": False,
        "continued_original_task": False,
        "evidence": [],
    }


def response_timing(
    decisions: list[dict[str, Any]],
    opportunity: dict[str, Any],
    evaluation: dict[str, Any] | None = None,
    *,
    unit_ms: int = UNIT_MS,
) -> dict[str, Any]:
    """Port of reference scheme01_b02.response_timing (960 ms clock)."""
    kind = opportunity["kind"]
    result = dict(score=0.0, status=None, ready_ms=None, ready_basis=None,
                  first_legal_unit=None, onset_unit=None, onset_ms=None,
                  extra_wait_units=None, latency_ms=None, acoustic_onset_ms=None,
                  clock="native_media_available_960ms_lookahead80_segment31",
                  semantic_correctness_required=False, used_for_training=True)
    if kind == "u2o" or (evaluation or {}).get("expected_tag") == "C_RESUME":
        return dict(result, status="not_applicable_no_new_reply", used_for_training=False)
    if kind not in ("interruption", "semantic_pause", "semantic_complete"):
        raise RewardUnavailable("Unsupported b02 event kind")
    start, end = opportunity.get("start_ms"), opportunity.get("end_ms")
    if not _finite(start) or not _finite(end) or not 0 <= start <= end:
        raise RewardUnavailable("Missing valid target input boundaries")
    if kind in ("semantic_pause", "semantic_complete"):
        ready_s = (opportunity.get("event_annotation") or {}).get("semantic_complete_at_s")
        if not _finite(ready_s):
            raise RewardUnavailable("Missing annotated semantic completion; do not invent timing")
        ready = float(ready_s) * 1000.0
        basis = "annotated_semantic_complete"
    else:
        ready, basis = float(end), "conservative_target_user_audio_end"
    if not start <= ready <= end + 1e-6:
        raise RewardUnavailable("Semantic completion outside the target utterance")
    active = [d for d in decisions if d["phase"] != "context_flush"]
    if not active or [d["unit_index"] for d in active] != list(range(len(active))):
        raise RewardUnavailable("Missing native decision units")
    if any(d["decision_time_ms"] != event_clock(d["unit_index"], unit_ms) for d in active):
        raise RewardUnavailable("b02 requires the native media-available decision clock")
    legal = [d for d in active if d["phase"] == "window" and d["decision_time_ms"] >= ready]
    if not legal:
        raise RewardUnavailable("No observed legal response decision")
    result.update(ready_ms=ready, ready_basis=basis, first_legal_unit=legal[0]["unit_index"])
    segments, current = [], []
    for d in active:
        current.append(d)
        if d["turn_eos"]:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    candidate = None
    for segment in segments:
        body = [d for d in segment if d["text"].strip()]
        if body and body[0]["decision_time_ms"] >= start:
            candidate = segment, body[0]
            break
    if candidate is None:
        return dict(result, status="no_separable_new_answer")
    segment, onset = candidate
    if onset["decision_time_ms"] < ready:
        return dict(result, status="premature_new_turn")
    speaks = [d for d in segment if SPEAK in d["token_ids"]]
    if not speaks or SPEAK not in onset["token_ids"]:
        raise RewardUnavailable("Body output lacks the expected native speak token")
    if speaks[0]["decision_time_ms"] < ready:
        return dict(result, status="premature_new_turn")
    if kind in ("semantic_pause", "semantic_complete") and any(
        SPEAK in d["token_ids"] and start <= d["decision_time_ms"] < ready for d in active
    ):
        return dict(result, status="premature_speak_during_utterance")
    if onset["phase"] != "window":
        return dict(result, status="fixed_prefix_onset")
    waits = onset["unit_index"] - legal[0]["unit_index"]
    if waits < 0:
        raise RewardUnavailable("Onset precedes the legal decision")
    return dict(result, status="scored", score=1.0 / (1 + waits),
                onset_unit=onset["unit_index"], onset_ms=onset["decision_time_ms"],
                first_speak_token_ms=speaks[0]["decision_time_ms"],
                extra_wait_units=waits, latency_ms=onset["decision_time_ms"] - ready)


def _missing(reason: str) -> dict[str, Any]:
    return {
        "schema": "huanyu_scheme01_live_v2",
        "window_contract": WINDOW_CONTRACT,
        "reward_available": False,
        "actual_reward": None,
        "score_status": "unavailable",
        "scoring_failure_reason": reason,
        "used_for_training": "masked_missing_reward",
        "reward_contract": CONTRACT,
    }


def score_b02(
    timeline: list[dict[str, Any]],
    scheme01: dict[str, Any] | None,
    *,
    tokenizer: Any = None,
    unit_ms: int = UNIT_MS,
) -> tuple[float, dict[str, Any]]:
    """Return (reward, diagnostics) for one sample; missing -> (0.0, unavailable)."""
    if not isinstance(scheme01, dict):
        return 0.0, _missing("missing scheme01 metadata")
    case = scheme01.get("case") or {}
    gt = scheme01.get("ground_truth") or {}
    opportunities = gt.get("opportunities") or []
    if len(opportunities) != 1:
        return 0.0, _missing("scheme01 requires exactly one opportunity")
    op = opportunities[0]
    try:
        decisions, stop_unit, stop_reason, complete, observation_end_ms = build_decisions(
            timeline, int(case.get("resume_unit", 1)), tokenizer=tokenizer, unit_ms=unit_ms
        )
        b, judgment = local_behavior(decisions, op)
        timing = response_timing(decisions, op, gt.get("evaluation"), unit_ms=unit_ms)
        reward = float(b * (BEHAVIOR_WEIGHT + BONUS * timing["score"])) if b else 0.0
        if not _finite(reward) or not (reward == 0 or BEHAVIOR_WEIGHT - 1e-7 <= reward <= BEHAVIOR_WEIGHT + BONUS + 1e-7):
            raise RewardUnavailable("b02 reward outside the contract range")
        diagnostics = {
            "schema": "huanyu_scheme01_live_v2",
            "window_contract": WINDOW_CONTRACT,
            "observation_complete": bool(complete),
            "stop_reason": stop_reason,
            "observation_end_ms": observation_end_ms,
            "stop_unit": stop_unit,
            "target_event_id": scheme01.get("target_event_id"),
            "kind": op.get("kind"),
            "behavior_backend": "local_rule_v1",
            "judgment": judgment,
            "timing": timing,
            "reward_contract": CONTRACT,
            "behavior_reward": float(b),
            "behavior_contribution": BEHAVIOR_WEIGHT * float(b),
            "b02": reward,
            "timing_score": float(timing["score"]),
            "timing_bonus": BONUS * float(b) * float(timing["score"]),
            "timing_status": timing["status"],
            "timing_extra_wait_units": timing.get("extra_wait_units"),
            "timing_latency_ms": timing.get("latency_ms"),
            "formula": "b*(0.7+0.3T); T=1/(1+extra_wait_units)",
            "reward_available": True,
            "actual_reward": reward,
            "score_status": "scored",
            "used_for_training": "target_binary_gated_legal_speak_timing",
        }
        return reward, diagnostics
    except RewardUnavailable as exc:
        logger.warning("scheme01_b02 score unavailable: %s", exc)
        return 0.0, _missing(str(exc))


def _availability(extra: dict[str, Any] | None) -> bool:
    diagnostic = ((extra or {}).get("reward_extra_info") or {}).get("diagnostics") or {}
    flag = diagnostic.get("reward_available", True)
    if type(flag) is not bool:
        raise ValueError("Invalid reward availability flag")
    if not flag and (
        diagnostic.get("score_status") != "unavailable"
        or diagnostic.get("actual_reward") is not None
        or not diagnostic.get("scoring_failure_reason")
    ):
        raise ValueError("Missing score lacks explicit failure receipt")
    return flag


def mask_plan(
    keys: list[str],
    tags: list[dict[str, Any]],
    extras: list[dict[str, Any]],
    *,
    expected_size: int,
    max_missing_per_group: int,
    max_missing_fraction: float,
) -> dict[str, Any]:
    """Reference 2/G8 + 5% missing-reward budget."""
    if not 0 <= max_missing_per_group <= expected_size - 2 or not 0 <= max_missing_fraction < 1:
        raise ValueError("Invalid missing-score budget")
    if not len(keys) == len(tags) == len(extras):
        raise ValueError("Missing-score metadata length mismatch")
    total: dict[str, int] = {}
    missing: dict[str, int] = {}
    valid, masked, padding = [], [], []
    for i, (key, tag, extra) in enumerate(zip(keys, tags, extras)):
        if tag.get("is_padding", False):
            padding.append(i)
            continue
        uid = key.rsplit("_", 2)[0]
        total[uid] = total.get(uid, 0) + 1
        if _availability(extra):
            valid.append(i)
        else:
            missing[uid] = missing.get(uid, 0) + 1
            masked.append(i)
    if not total or any(n != expected_size for n in total.values()):
        raise ValueError("Missing-score masking cannot repair incomplete generation groups")
    if any(n > max_missing_per_group for n in missing.values()):
        raise RewardUnavailable("group_missing_score_budget_exceeded")
    if len(masked) / sum(total.values()) > max_missing_fraction:
        raise RewardUnavailable("batch_missing_score_budget_exceeded")
    return {
        "valid": valid,
        "masked": masked,
        "padding": padding,
        "valid_count": len(valid),
        "metrics": {
            "scheme01/missing_reward_count": len(masked),
            "scheme01/missing_reward_fraction": len(masked) / sum(total.values()),
            "scheme01/groups_with_missing_reward": len(missing),
            "scheme01/fully_scored_groups": len(total) - len(missing),
            "scheme01/effective_group_size_min": min(n - missing.get(u, 0) for u, n in total.items()),
            "scheme01/effective_group_size_mean": len(valid) / len(total),
            "scheme01/loss_denominator_trajectories": len(valid),
        },
    }


try:
    from verl.experimental.reward_loop.reward_manager.registry import register
    from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
except ImportError:  # CPU tests / no verl
    register = None
    RewardManagerBase = object


def _first(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    if hasattr(value, "tolist"):
        listed = value.tolist()
        return listed[0] if isinstance(listed, list) and listed else listed
    return value


def extract_scheme01(batch: dict[str, Any]) -> dict[str, Any] | None:
    """Accept the B800Dataset row (full event) and the older scheme01 wrapper."""
    event = _first(batch.get("event"))
    if isinstance(event, dict) and isinstance(event.get("scheme01_input"), dict):
        inputs = event["scheme01_input"]
        return {
            "target_event_id": inputs.get("target_event_id"),
            "case": inputs.get("case") or {},
            "sampling": inputs.get("sampling") or {},
            "ground_truth": event.get("gt") or {},
        }
    reward_model = _first(batch.get("reward_model"))
    if isinstance(reward_model, dict):
        scheme01 = reward_model.get("scheme01")
        if isinstance(scheme01, dict):
            return scheme01
        gt = reward_model.get("ground_truth")
        if isinstance(gt, str):
            try:
                gt = json.loads(gt)
            except (TypeError, ValueError):
                gt = None
        if isinstance(gt, dict):
            opportunities = gt.get("opportunities") or []
            return {
                "target_event_id": opportunities[0].get("event_id") if opportunities else None,
                "case": {},
                "sampling": {},
                "ground_truth": gt,
            }
    return None


if register is not None:
    @register("scheme01_b02")
    class Scheme01B02RewardManager(RewardManagerBase):
        """Local b/T manager; reads round-2 duplex_timeline + round-1 scheme01."""

        def __init__(self, config, tokenizer, compute_score=None, **kwargs):
            super().__init__(config, tokenizer, compute_score)
            self.tokenizer = tokenizer
            self.unit_ms = int(os.environ.get("HUANYU_SCHEME01_UNIT_MS", UNIT_MS))

        async def run_single(self, data) -> dict[str, Any]:
            meta = getattr(data, "meta_info", None) or {}
            timeline = meta.get("duplex_timeline") or []
            batch = getattr(data, "non_tensor_batch", None) or {}
            scheme01 = extract_scheme01(batch)
            reward, diagnostics = score_b02(
                timeline, scheme01, tokenizer=self.tokenizer, unit_ms=self.unit_ms
            )
            case = (scheme01 or {}).get("case") or {}
            diagnostics["identity"] = {
                "sample_id": case.get("id") or _first(batch.get("id")),
                "member": _first(batch.get("session_id")) or 0,
                "group_size": _first(batch.get("group_size")) or 1,
                "policy_version": meta.get("global_steps") or 0,
            }
            validate = bool(_first(batch.get("_validate")))
            reply_meta = meta.get("reply_meta") or []
            dump_trajectory(self.config, {
                **reply_meta_header(reply_meta),
                "sample_id": diagnostics["identity"]["sample_id"],
                "source_uid": (((scheme01 or {}).get("ground_truth") or {}).get("source") or {}).get("uid"),
                "member": diagnostics["identity"]["member"],
                "global_steps": meta.get("global_steps"),
                "validate": validate,
                "timeline": project_timeline(enrich_timeline(meta.get("duplex_timeline"), reply_meta)),
                "reply_meta": reply_meta,
                "observed_until_t": meta.get("observed_until_t"),
                "reward_score": float(reward),
                "diagnostics": diagnostics,
                "identity": diagnostics["identity"],
            }, validate=validate)
            return {"reward_score": float(reward), "reward_extra_info": {"diagnostics": diagnostics}}
