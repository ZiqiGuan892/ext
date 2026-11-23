# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Streaming (timeline-driven) reward for the NQNA proactive rollout.

Invoked from ``ToolAgentLoop._compute_streaming_reward`` at the end of a streaming
trajectory (开发说明.md §2.6). It scores each reply against the ground-truth answer of
the question whose evaluation span the reply falls into, then aggregates per question.

The reward is factored into **two orthogonal axes**, each independently configurable:

1. **Scorer** — how a single ``(reply, question)`` pair is scored. ``STREAMING_REWARD_SCORER``:
   - ``verifier`` (default): rule-based verifiable reward reusing
     ``verl.utils.reward_score.video_r1.accuracy_reward`` (multiple choice / numerical /
     OCR / free-form / regression). No external server. Score range [0, 1].
   - ``llm``: LLM-as-judge similarity (OpenAI-compatible ``LLM_EVALUATOR_URL``). Score
     range [0, MAX_SCORES-1]. Falls back to ``verifier`` if the server is unreachable.

2. **Aggregator** — how a question's per-reply scores collapse to one number.
   ``STREAMING_REWARD_AGGREGATOR``:
   - ``pauc`` (default): timing-aware pAUC via ``area_under_line_ratio`` — rewards
     answering correctly *early* within the span, ported from MMDuet2. Works with ANY
     scorer (verifier or llm); pAUC is not tied to LLM-as-judge.
   - ``mean``: plain mean of the per-reply scores in the span (timing-agnostic).

Default = **pauc + verifier**. Both aggregators return a per-question value in [0, 1],
and the trajectory reward is the mean over questions.

``area_under_line_ratio`` is ported from
``MMDuet2/rl/verl/recipe/proactive/reward_function.py``.

MMDuet2 parity mode (opt-in, ``STREAMING_REWARD_COMPAT=mmduet2``)
-----------------------------------------------------------------

``area_under_line_ratio`` is line-for-line identical to
``MMDuet2_Evals/proactive_eval/evaluate.py``, but everything feeding it differs, so the
two produce different numbers on the same predictions. Setting this variable switches the
five semantic differences over to ``evaluate.py``'s conventions, for apples-to-apples
comparison against the official metric. **Unset (the default) changes nothing** — the RL
training reward keeps verl's own semantics. Each switch is tagged ``# [compat]`` below.

    aspect            default (verl)              mmduet2 parity
    ---------------   -------------------------   ------------------------------------
    judge rubric      1..5, ``max_y`` = 4         1..3, ``max_y`` = 2 (evaluate.py:22-28,
                                                  ``stat_scores(max_score=2)``)
    empty point set   0.5/4 = 0.125               0.5/2 = 0.25
    y semantics       this reply alone            all replies so far, joined
                                                  (evaluate.py:177)
    narrow spans      scored as pAUC              held out, reported as
                      (< 0.5 s)                   ``immediate_score`` (evaluate.py:227-232)
    repeated reply    dropped from point set      kept, reusing the previous point's score
                                                  (evaluate.py:173-175)
    unreached span    excluded from the mean      scored like any other

Two differences are deliberately NOT aligned, because they are upstream bugs rather than
measurement conventions — parity mode keeps verl's behaviour:

  * **judge parsing** — ``evaluate.py:75`` requires the reply to be exactly ``"3"``/``"2"``/
    ``"1"``, so a reasoning judge that emits its chain of thought scores 0 no matter what it
    concluded. ``parse_judge_score`` reads the trailing rating instead.
  * **judge failure** — ``evaluate.py:67`` initialises ``score = 0`` and keeps it after three
    failed retries, i.e. an unreachable judge silently marks answers WRONG. Here a failure
    returns ``None`` and drops out of the point set.

Aggregation cannot be aligned: ``stat_scores`` flattens every answer turn across every
example into one mean, while a reward function must return one scalar per trajectory for
GRPO to difference within a group. Both views are available offline in
``data_preprocess/nqna_debug_wh/run_rollout_pauc.py``.
"""

import asyncio
import json
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# pAUC aggregation (ported from MMDuet2 reward_function.py)
# ---------------------------------------------------------------------------


def area_under_line_ratio(points, max_x, max_y, floor_time_score_weight=0.5, start_score=0.5):
    """Ratio of the actual step-function area under the reply-score curve to the ideal.

    ``points`` is a list of ``(x, y)`` where x is the reply time offset within the span
    and y is the (scorer-agnostic) per-reply score. The curve is a step function (y jumps
    at each reply's x). ``floor_time_score_weight`` guarantees a reply near the end of the
    span still earns a base time score (a correct-but-late reply is still valuable).
    ``max_y`` is the maximum attainable per-reply score for the active scorer. Ported from
    MMDuet2, see 开发说明.md §2.6.
    """
    if not len(points):
        return start_score / max_y if max_y else 0.0
    points = sorted(points, key=lambda p: p[0])
    points = [(x * (1 - floor_time_score_weight), y) for x, y in points]
    points.append([max_x, points[-1][1]])
    prev_y, prev_x, area = start_score, 0, 0
    max_area = max_x * max_y
    for i in range(len(points)):
        x1, y1 = points[i]
        area += (x1 - prev_x) * prev_y
        prev_x, prev_y = x1, y1
    return area / max_area if max_area else 0.0


# ---------------------------------------------------------------------------
# LLM-as-judge (OpenAI-compatible; optional scorer backend)
# ---------------------------------------------------------------------------

SIMILARITY_INSTRUCTION_5 = (
    "You are an evaluator for a video question answering system. Your task is to rate whether "
    "the predicted answer covers the key points of the ground truth answer. Use the following scale:\n"
    "- 5: Fully covered; all key information with no significant inaccuracies.\n"
    "- 4: Mostly covered; all key information but minor inaccuracies or rephrasing.\n"
    "- 3: Partially covered; some correct information but missing key points.\n"
    "- 2: Largely incorrect; mostly inaccurate or irrelevant.\n"
    "- 1: Incorrect; not relevant to the question or very poor quality.\n"
    "Output the score only, do not add more explanations."
)

# MMDuet2 reward_function.py:56-58, reproduced verbatim (including the two typos
# "newr"/"convered" — judge prompts are not code, and the point of the port is to
# reproduce the upstream judge's behaviour).
REPETITION_INSTRUCTION = (
    "You are an evaluator for a multi-turn video question answering system. Your task is to judge whether a new reply generated by the model is repetitive (all its information is already convered by previous turns) or not.\n"
    "Output \"yes\" if all information in the new turn is already covered by previous turns. Output \"no\" if there is new information in the new turn.\n"
    "Only reply with \"yes\" or \"no\". Do not add any more explainations."
)

# MMDuet2 compat (STREAMING_REWARD_COMPAT=mmduet2): the 1..3 rubric from
# MMDuet2_Evals/proactive_eval/evaluate.py:22-28, reproduced VERBATIM — including the
# missing newline before "Output the score only" (upstream concatenates the "- 1:" line
# straight onto it). Judge prompts are not code: a whitespace difference changes the
# ratings, and the point of this mode is numeric parity with the official metric.
SIMILARITY_INSTRUCTION_3 = (
    "You are an evaluator for a video question answering system. Your task is to rate the whether "
    "the predicted answer covers the key points of the ground truth answer. Use the following scale "
    "to assign a score:\n"
    "- 3: Mostly covered; the predicted answer covers all key information in the ground truth answer, "
    "though it may have minor inaccuracies or rephrases.\n"
    "- 2: Partially covered; the predicted answer has some correct information, but also contains "
    "significant inaccuracies or missing key points.\n"
    "- 1: Incorrect; the predicted answer may be related to the ground truth answer, but most of the "
    "information is missing, or the predicted answer is not relevant to the question or in very poor "
    "quality."
    "Output the score only, do not add more explanations."
)

# evaluate.py splits answer turns on span width: narrower than this is an "immediate reply",
# scored on its own raw 0..max_y scale and kept OUT of the PAUC average
# (evaluate.py:160, 227-232). Only used in MMDuet2 compat mode.
IMMEDIATE_SPAN_SEC = 0.5


def parse_judge_score(raw: str, max_scores: int = 5) -> Optional[float]:
    """Extract a 1..``max_scores`` rating from a judge reply; return it 0-based, or None.

    The rubric asks for a bare digit, but reasoning models ignore that and emit their whole
    chain of thought — with or without ``<think>`` tags, and often with the tags unbalanced
    (a closing ``</think>`` and no opening one is common). The rating is always last, so:

      1. If a closing think tag is present, keep only what follows it. The reasoning itself
         is full of digits ("Given the exact match, 1 is appropriate"), so searching the
         whole reply would happily return one of those instead of the verdict.
      2. Take the trailing integer of what remains.

    Handles ``"5"``, ``"<think>…</think>\\n4"``, ``"…Final Output: 5.cw</think>\\n\\n5"``,
    ``"Score: 3"``. Returns None unless the final line *is* the rating (optionally behind a
    short ``label:`` prefix or ``**`` markup). Prose that merely mentions digits — "I
    cannot decide between 1 and 5." — is rejected rather than mined for a number: a wrong
    score corrupts the reward silently, while a dropped one is at least logged.
    """
    if not raw:
        return None
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1]
    text = raw.replace("<think>", "").strip()
    if not text:
        return None
    last_line = text.splitlines()[-1].strip()
    # optional short "Score:"/"Final answer:" prefix, optional ** markup, then the number
    match = re.fullmatch(r"(?:[^:\n]{0,20}:\s*)?\**(\d+)\**\s*[.。]?", last_line)
    if not match:
        return None
    value = int(match.group(1))
    if 1 <= value <= max_scores:
        return float(value - 1)
    return None


def is_silence(raw: str) -> bool:
    """True when a reply is an abstention ("NO REPLY") rather than an attempted answer.

    Silence must be dropped from the pAUC point set, not scored as a wrong answer — see the
    call site in ``compute`` for why that distinction changes the reward by ~6x.

    Matches the WHOLE reply (after stripping think tags, markdown and trailing punctuation),
    never a substring. A model that answers ``Stirring goes from "NO REPLY"`` — which really
    occurs in the v4 dumps — is making a genuine attempt and must still be scored; treating
    it as silence would quietly discard a real data point.

    Covers the variants actually observed in those dumps: ``""``, ``"NO REPLY"``,
    ``"No reply"``, ``"No reply."``, ``"**NO REPLY**"``, ``"No reply needed"`` and the
    ``</think>``-prefixed forms.
    """
    if not raw:
        return True
    text = raw
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.replace("<think>", "").replace("*", "").strip()
    if not text:
        return True
    # collapse whitespace, drop trailing punctuation, casefold
    text = " ".join(text.split()).rstrip(".。!！").casefold()
    # Token-efficient reply-timing format (specialtok, 改造需求-RL.md): a model trained on
    # it stays silent by emitting "\n\n<|vision_start|>" — "give me the next chunk" instead
    # of a reply. The sentinel is configurable via STREAMING_SILENT_SENTINEL (exact match
    # after the same normalization; unset keeps the legacy behaviour bit-for-bit).
    sentinel = os.environ.get("STREAMING_SILENT_SENTINEL", "").strip()
    if sentinel and text == " ".join(sentinel.split()).rstrip(".。!！").casefold():
        return True
    # print(f"not silent: {text}")
    return text in {"no reply", "no reply needed", "no response", "silence", "<|silent|>"}


class StreamingRewardFunction:
    """Compute trajectory reward from per-reply metadata + ground-truth qa.

    Two orthogonal axes (see module docstring): ``scorer`` (verifier|llm) and
    ``aggregator`` (pauc|mean). Default = pauc + verifier.
    """

    def __init__(self, rollout_config, tokenizer):
        self.rollout_config = rollout_config
        self.tokenizer = tokenizer

        self.scorer = os.environ.get("STREAMING_REWARD_SCORER", "verifier").lower()
        self.aggregator = os.environ.get("STREAMING_REWARD_AGGREGATOR", "pauc").lower()
        # Opt-in MMDuet2 parity mode. Default "" = verl's own semantics; nothing about the
        # training reward changes unless this is explicitly set. See compute() for the five
        # behaviours it switches, each tagged `# [compat]`.
        self.compat = os.environ.get("STREAMING_REWARD_COMPAT", "mmduet2").lower()
        self.mmduet2_compat = self.compat == "mmduet2"
        # print(f"self.mmduet2_compat: {self.mmduet2_compat}")
        # LLM-as-judge config (only used when scorer == "llm").
        self.judge_url = os.environ.get("LLM_EVALUATOR_URL")
        self.judge_model = os.environ.get("LLM_EVALUATOR_MODEL", "Qwen/Qwen3-32B")
        self.judge_api_key = os.environ.get("LLM_EVALUATOR_API_KEY")
        # [compat] evaluate.py's rubric has 3 grades, not 5. The rubric and max_scores must
        # move together: normalising a 0..4 rating by max_y=2 would push area ratios above 1.
        default_max_scores = 3 if self.mmduet2_compat else 5
        self.max_scores = int(os.environ.get("LLM_EVALUATOR_MAX_SCORES", default_max_scores))

        # Out-span penalty, ported from MMDuet2 recipe/proactive/reward_function.py:232-234,
        # 320: replies that land in NO question's span are neither rewarded nor penalised by
        # the pAUC mean, so a policy can drift to silence (out-span chatter costs nothing but
        # every wrong in-span attempt does) — exactly the degeneration observed in the
        # qwen3_6_35b_a3b RL run. MMDuet2's term: for each turn the rollout spoke outside
        # every span, subtract OUTSPAN_WEIGHT * (#out-span non-silence replies / #out-span
        # turns). Silence out-span is free; silence in-span is still the trained default.
        # Weight is read from the same env var MMDuet2's run scripts export
        # (LLM_EVALUATOR_OUTSPAN_WEIGHT=0.5 there), with a STREAMING_REWARD_-prefixed
        # alias. Default 0 keeps the historical reward unchanged.
        #
        # Annealed variant (STREAMING_REWARD_OUTSPAN_WEIGHT_START/_END/_WARMUP_STEPS/
        # _ANNEAL_STEPS): a constant penalty from step 0 over-corrects before the model has
        # ever been rewarded for speaking — the penalty_outside run collapsed to total
        # silence within 20 steps (评测结果分析.md §七). The schedule holds START through
        # WARMUP_STEPS, then ramps linearly to END over ANNEAL_STEPS. ``compute`` receives
        # the trainer's global step from the agent loop; with END unset it falls back to the
        # constant weight above.
        self.outspan_weight = float(
            os.environ.get(
                "STREAMING_REWARD_OUTSPAN_WEIGHT",
                os.environ.get("LLM_EVALUATOR_OUTSPAN_WEIGHT", "0"),
            )
        )
        self.outspan_weight_start = float(os.environ.get("STREAMING_REWARD_OUTSPAN_WEIGHT_START", "nan"))
        self.outspan_weight_end = float(
            os.environ.get("STREAMING_REWARD_OUTSPAN_WEIGHT_END", os.environ.get("STREAMING_REWARD_OUTSPAN_WEIGHT", "nan"))
        )
        self.outspan_warmup_steps = int(os.environ.get("STREAMING_REWARD_OUTSPAN_WARMUP_STEPS", "0"))
        self.outspan_anneal_steps = int(os.environ.get("STREAMING_REWARD_OUTSPAN_ANNEAL_STEPS", "0"))
        # 按次计罚 (per-turn out-span penalty): the ratio term (-w * replies/turns) is
        # scale-free, so one out-span reply and fifty pay nearly the same once the
        # silence/speech split is similar — measured on the STREAMO_SAMPLED run the ratio
        # sat at 0.3%, i.e. weight 0.5 was simply not binding. This term charges each
        # out-span NON-SILENCE reply a flat amount instead, so the cost grows with how
        # many times the policy spoke out of place. Default 0 = off.
        self.outspan_per_turn = float(os.environ.get("STREAMING_REWARD_OUTSPAN_PER_TURN", "0"))
        # 窗口外沉默正奖励 (out-span silence bonus): silence has never carried a POSITIVE
        # reward — out-span silence is merely free while in-span speech pays, and the
        # resulting asymmetry produced the always-speak policy (web eval: ~7 replies per
        # 16s video, replies at 91% of the 2s gate ticks). This term pays
        # BONUS * (#out-span silence turns / #out-span turns), so abstaining where no
        # question is pending finally earns something. It follows the same anneal shape as
        # the out-span weight (0 during warmup so an untrained policy is not paid for
        # muting before it has learned to speak in-span — the penalty_outside collapse).
        # Default 0 = off.
        self.outspan_silence_bonus = float(os.environ.get("STREAMING_REWARD_OUTSPAN_SILENCE_BONUS", "0"))
        self.outspan_silence_bonus_start = float(os.environ.get("STREAMING_REWARD_OUTSPAN_SILENCE_BONUS_START", "nan"))
        self.outspan_silence_bonus_end = float(
            os.environ.get("STREAMING_REWARD_OUTSPAN_SILENCE_BONUS_END", os.environ.get("STREAMING_REWARD_OUTSPAN_SILENCE_BONUS", "nan"))
        )
        self.outspan_silence_bonus_warmup_steps = int(os.environ.get("STREAMING_REWARD_OUTSPAN_SILENCE_BONUS_WARMUP_STEPS", "0"))
        self.outspan_silence_bonus_anneal_steps = int(os.environ.get("STREAMING_REWARD_OUTSPAN_SILENCE_BONUS_ANNEAL_STEPS", "0"))
        # Near-window shaping (评测结果分析.md §七-2): the pAUC cliff — a reply 1s outside a
        # span scores nothing while 1s inside may score full marks — gives GRPO no gradient
        # for almost-right timing. With SPAN_PROXIMITY_SEC = p > 0, a reply within p seconds
        # OUTSIDE a span counts for that span with a linearly decaying multiplier
        # (1 - dist/p), instead of counting as out-span chatter. 0 (default) = off.
        self.span_proximity_sec = float(os.environ.get("STREAMING_REWARD_SPAN_PROXIMITY_SEC", "0"))
        # 漏答惩罚 weights (see the class-level rationale above the _max_y property).
        self.miss_weight = float(os.environ.get("STREAMING_REWARD_MISS_WEIGHT", "0"))
        self.miss_weight_start = float(os.environ.get("STREAMING_REWARD_MISS_WEIGHT_START", "nan"))
        self.miss_weight_end = float(
            os.environ.get("STREAMING_REWARD_MISS_WEIGHT_END", os.environ.get("STREAMING_REWARD_MISS_WEIGHT", "nan"))
        )
        self.miss_warmup_steps = int(os.environ.get("STREAMING_REWARD_MISS_WARMUP_STEPS", "0"))
        self.miss_anneal_steps = int(os.environ.get("STREAMING_REWARD_MISS_ANNEAL_STEPS", "0"))
        # Scale keeper for the pAUC component so the two terms stay comparable when the
        # out-span term is enabled (MMDuet2 combines them the same way).
        self.pauc_weight = float(os.environ.get("STREAMING_REWARD_PAUC_WEIGHT", "1"))
        # Repetition + common-prefix penalties, ported from MMDuet2
        # (recipe/proactive/reward_function.py; their run scripts set both weights to 2).
        # The penalty_outside_v2 run spoke 8→42 replies/item with repetition climbing
        # 7→28%: the pAUC term rewards new information but a chatty policy that repeats
        # itself keeps earning points, so re-reporting must cost.
        #   * repetition — chronological non-silence replies are deduped against ALL
        #     previous replies (MMDuet2's REPETITION_IN_ALL_SPANS=1 semantics); an exact
        #     repeat flags 1 immediately, a brand-new text goes to the LLM judge ("is all
        #     its information already covered by previous turns?"). reward = -mean(flags)
        #     × weight. Judge calls fire only when the weight is non-zero.
        #   * common prefix — pure rule-based: a reply sharing a ≥ COMMON_PREFIX_THRES
        #     character prefix with any earlier reply flags 1.
        self.repetition_weight = float(
            os.environ.get(
                "STREAMING_REWARD_REPETITION_WEIGHT",
                os.environ.get("LLM_EVALUATOR_REPETITION_WEIGHT", "0"),
            )
        )
        self.common_prefix_weight = float(
            os.environ.get(
                "STREAMING_REWARD_COMMON_PREFIX_WEIGHT",
                os.environ.get("LLM_EVALUATOR_COMMON_PREFIX_WEIGHT", "0"),
            )
        )
        self.common_prefix_thres = float(
            os.environ.get(
                "STREAMING_REWARD_COMMON_PREFIX_THRES",
                os.environ.get("LLM_EVALUATOR_COMMON_PREFIX_THRES", "50"),
            )
        )

        if self.scorer == "llm" and not self.judge_url:
            logger.warning("STREAMING_REWARD_SCORER=llm but LLM_EVALUATOR_URL unset; using verifier scorer.")
            self.scorer = "verifier"
        if self.compat and not self.mmduet2_compat:
            logger.warning("unknown STREAMING_REWARD_COMPAT=%r; ignoring (using verl semantics)", self.compat)

    # 漏答惩罚 (miss penalty): the mirror image of the out-span term. pAUC scores a
    # reached-but-empty span at a CONSTANT floor (start_score/max_y = 0.25 in mmduet2
    # parity) -- silence costs nothing relative to a mediocre reply, and the specialtok
    # gate run collapsed to total silence within ~50 steps on exactly that (web eval:
    # 118 replies at the SFT base -> 8 at RL step 20 -> 0 at step 50). For each REACHED
    # span with NO in-span reply point at all (pure silence, or silence/duplicate-only
    # turns inside the span), subtract MISS_WEIGHT * (#missed / #scoreable spans).
    # Wrong-content replies keep their (low) pAUC value and do NOT count as missed --
    # "answered wrongly" and "never answered" must stay distinguishable for GRPO.
    # Immediate spans (parity mode) are excluded -- they are scored separately.
    # Weight/schedule env vars mirror the out-span term; default 0 = off (the historical
    # reward, bit-for-bit).

    @property
    def _max_y(self) -> float:
        """Maximum attainable per-reply score for the active scorer (pAUC normalizer).

        [compat] Follows the rubric size, so MMDuet2 parity mode gives 3-1 = 2 —
        matching ``evaluate.py``'s ``stat_scores(..., max_score=2)``. That halves the
        empty-point-set baseline too: ``start_score/max_y`` goes 0.5/4 = 0.125 -> 0.5/2 = 0.25.
        """
        return float(self.max_scores - 1) if self.scorer == "llm" else 1.0

    def _miss_weight_at(self, global_step: Optional[int]) -> float:
        """Effective miss weight at a training step (same schedule shape as out-span)."""
        start, end = self.miss_weight_start, self.miss_weight_end
        if start != start:  # NaN -> schedule not configured
            return self.miss_weight
        if end != end:
            end = self.miss_weight
        if global_step is None:
            return end
        if global_step <= self.miss_warmup_steps:
            return start
        if self.miss_anneal_steps <= 0:
            return end
        frac = min(1.0, (global_step - self.miss_warmup_steps) / self.miss_anneal_steps)
        return start + (end - start) * frac

    def _outspan_silence_bonus_at(self, global_step: Optional[int]) -> float:
        """Effective out-span silence bonus at a training step (same schedule shape as out-span)."""
        start, end = self.outspan_silence_bonus_start, self.outspan_silence_bonus_end
        if start != start:  # NaN -> schedule not configured
            return self.outspan_silence_bonus
        if end != end:
            end = self.outspan_silence_bonus
        if global_step is None:
            return end
        if global_step <= self.outspan_silence_bonus_warmup_steps:
            return start
        if self.outspan_silence_bonus_anneal_steps <= 0:
            return end
        frac = min(1.0, (global_step - self.outspan_silence_bonus_warmup_steps) / self.outspan_silence_bonus_anneal_steps)
        return start + (end - start) * frac

    def _outspan_weight_at(self, global_step: Optional[int]) -> float:
        """Effective out-span weight at a training step (annealing schedule).

        No schedule configured (START unset, NaN) -> the constant ``outspan_weight``. Step
        unknown (None, e.g. an offline caller) -> the END weight: the schedule's whole
        point is to end there, and validation rollouts should be scored under the same
        term the final policy was trained under.
        """
        start, end = self.outspan_weight_start, self.outspan_weight_end
        if start != start:  # NaN -> schedule not configured
            return self.outspan_weight
        if end != end:
            end = self.outspan_weight
        if global_step is None:
            return end
        if global_step <= self.outspan_warmup_steps:
            return start
        if self.outspan_anneal_steps <= 0:
            return end
        frac = min(1.0, (global_step - self.outspan_warmup_steps) / self.outspan_anneal_steps)
        return start + (end - start) * frac

    async def compute(
        self,
        reply_meta: list[dict],
        qa: list[dict],
        observed_until_t: Optional[float] = None,
        global_step: Optional[int] = None,
    ) -> tuple[float, dict[str, Any]]:
        """Return (scalar_reward, extra_info_dict).

        ``observed_until_t`` is how far into the video the rollout actually streamed. A
        question whose span starts after it was never shown to the model, so scoring it
        would credit (or blame) the model for something it had no chance to answer: with
        pAUC an unreached span contributes a flat ``start_score/max_y``, a constant that
        survives into the trajectory mean and shrinks the within-group reward spread GRPO
        turns into advantage. Such questions are dropped from the average and reported
        under ``num_unreached_questions``. ``None`` (the default) disables the filter, so
        callers that do not know the horizon keep the old behaviour.

        ``global_step`` is the trainer's step, used only by the out-span weight's annealing
        schedule (see module docstring); ``None`` scores under the schedule's END weight.

        A trajectory that reached nothing at all still returns 0.0 rather than dividing by
        an empty set.
        """
        # 1. For each question, gather the replies falling in its eval span and score each.
        #    A reply counts for a question if its end_t is within the question's span,
        #    regardless of whether it was triggered by a video or a question event (a
        #    proactive video-triggered reply can still answer the upcoming question).
        scoring_jobs: list[dict] = []

        # Out-span accounting, ported from MMDuet2 reward_function.py:232-234. A turn is
        # "in-span" if its end_t falls inside ANY question's span (the union, same as
        # upstream's `inspan_reply_times`); everything else is out-span. Out-span silence is
        # the trained default and free; out-span speech is what the penalty counts.
        #
        # Near-window shaping (docstring §3): with span_proximity_sec = p > 0, a turn within
        # p seconds OUTSIDE every hard span is classified "soft" — it scores for the NEAREST
        # span with a linearly decaying multiplier (1 - dist/p) instead of counting as
        # out-span chatter. Charging a soft reply twice (discounted score AND the penalty)
        # would re-create the cliff the shaping exists to fix, so "soft" is excluded from
        # the penalty count below.
        spans = [
            (
                float(q.get("span", {}).get("start_t", q.get("t", 0.0))),
                float(q.get("span", {}).get("end_t", q.get("t", 0.0))),
            )
            for q in qa
        ]
        span_prox = self.span_proximity_sec
        turn_kind: list[str] = []
        turn_soft: list[tuple[int, float]] = []  # (qa index, multiplier) for "soft" turns
        n_outspan_turns = 0
        n_outspan_replies = 0
        # Repetition + common-prefix bookkeeping (MMDuet2 reward_function.py:188-203,
        # 262-275): a chronological walk over NON-SILENCE replies — silence never
        # participates. Exact repeats flag 1 on sight; brand-new texts go to the LLM
        # repetition judge when the weight is on. `added_all_spans` is the global dedup
        # sequence (MMDuet2's REPETITION_IN_ALL_SPANS=1: previous replies from ALL spans
        # count as "already said", not just the current span's).
        added_all_spans: list[str] = []
        repetition_jobs: list[tuple[float, str, str]] = []  # (end_t, prev joined, new)
        repetition_list: list[float] = []  # exact dups fill in during the walk; judge results after
        prefix_flags: list[int] = []
        w_rep = self.repetition_weight if self.judge_url else 0.0  # judge unavailable -> exact dups only
        for m in reply_meta:
            t = float(m.get("end_t", 0.0))
            text = m.get("text", "")
            if is_silence(text):
                # silence is an abstention: no repetition, no prefix, no out-span speech
                if any(s <= t <= e for s, e in spans):
                    turn_kind.append("in")
                elif span_prox > 0 and spans and min((max(s - t, t - e, 0.0), i) for i, (s, e) in enumerate(spans))[0] <= span_prox:
                    turn_kind.append("soft")
                else:
                    turn_kind.append("out")
                    n_outspan_turns += 1
                turn_soft.append((None, 1.0))
                continue
            # non-silence: repetition walk (global dedup) — mirrors reward_function.py:262-275
            if self.repetition_weight or self.common_prefix_weight:
                if any(len(os.path.commonprefix([prev, text])) >= self.common_prefix_thres for prev in added_all_spans):
                    prefix_flags.append(1)
                else:
                    prefix_flags.append(0)
                if text in added_all_spans:
                    repetition_list.append(1.0)  # exact repeat: judge unnecessary
                else:
                    if w_rep:
                        repetition_jobs.append((t, " ".join(added_all_spans), text))
                    added_all_spans.append(text)
            if any(s <= t <= e for s, e in spans):
                turn_kind.append("in")
                turn_soft.append((None, 1.0))
                continue
            if span_prox > 0 and spans:
                dist, qi = min(
                    (max(s - t, t - e, 0.0), i) for i, (s, e) in enumerate(spans)
                )
                if dist <= span_prox:
                    turn_kind.append("soft")
                    turn_soft.append((qi, 1.0 - dist / span_prox))
                    continue
            turn_kind.append("out")
            turn_soft.append((None, 1.0))
            n_outspan_turns += 1
            if not is_silence(m.get("text", "")):
                n_outspan_replies += 1
        w_outspan = self._outspan_weight_at(global_step)
        n_skipped_silence = 0
        n_skipped_dup = 0
        # [compat] evaluate.py keeps a repeated reply as a point, reusing the score of the
        # previous point in that span (evaluate.py:173-175). Each entry is
        # (qid, x, index of the job whose score to copy); resolved in step 2 once scores land.
        dup_points: list[tuple[Any, float, int]] = []
        last_job_by_q: dict[Any, int] = {}
        for qi, q in enumerate(qa):
            qid = q.get("question_id")
            span = q.get("span", {})
            s = float(span.get("start_t", q.get("t", 0.0)))
            e = float(span.get("end_t", q.get("t", 0.0)))
            seen_preds: list[str] = []
            for mi, m in enumerate(reply_meta):
                kind, (owner_qi, mult) = turn_kind[mi], turn_soft[mi]
                if kind == "in":
                    pass  # hard membership re-checked below
                elif kind == "soft":
                    if owner_qi != qi:
                        continue  # this near-window reply belongs to another span
                else:
                    continue  # out-span chatter
                t = float(m.get("end_t", 0.0))
                text = m.get("text", "")
                if not text or (kind == "in" and not (s <= t <= e)):
                    continue
                if is_silence(text):
                    # Silence is an abstention, NOT a wrong answer. Scoring it would hand the
                    # gold answer a 0 and — because pAUC is a STEP function — that 0 wipes out
                    # the credit already earned by an earlier correct reply in the same span.
                    # Measured on one real MMDuet2 trajectory: a 0.3131 answer at the span
                    # start collapsed to 0.0549 once the two following "NO REPLY" turns were
                    # scored. That punishes exactly the behaviour the model was trained for
                    # (answer once, then stay quiet until there is something new to add).
                    # Upstream does the same, reward_function.py:217 `if pred_sent ==
                    # NO_REPLY_STR: continue`.
                    n_skipped_silence += 1
                    continue
                if text in seen_preds:
                    # Repeating the same sentence adds no information; upstream drops it too
                    # (reward_function.py:218). Keeping it would let a model farm the curve by
                    # echoing one lucky answer every chunk.
                    n_skipped_dup += 1
                    # [compat] evaluate.py instead extends the curve at the previous height.
                    # That never lowers the area, so a repeat is harmless there rather than
                    # removed — reproduce it only in parity mode.
                    if self.mmduet2_compat and qid in last_job_by_q:
                        dup_points.append((qid, t - s, last_job_by_q[qid]))
                    continue
                seen_preds.append(text)
                # [compat] evaluate.py scores the CONCATENATION of every reply so far in this
                # span against gold (evaluate.py:177), so its y-value reads "how well
                # everything said up to now covers the answer" and improves monotonically as
                # information accumulates. verl's default scores each reply on its own, which
                # makes one bad reply drag the step function down for the rest of the span.
                # This is the single most consequential semantic difference between the two.
                last_job_by_q[qid] = len(scoring_jobs)
                # Near-window replies are clamped onto the span's own time axis (early hits
                # land on the span start, late ones on the end) and discounted by their
                # distance multiplier — the shaping gradient (docstring §3).
                x = t - s
                if kind == "soft":
                    x = min(max(x, 0.0), e - s)
                scoring_jobs.append(
                    {
                        "qid": qid,
                        "x": x,  # time offset within the span
                        "span_len": e - s,
                        "question": q.get("question", ""),
                        "gold": q.get("answer", ""),
                        "problem_type": q.get("problem_type", "free-form"),
                        "pred": " ".join(seen_preds) if self.mmduet2_compat else text,
                    }
                )

        scores = await self._score_all(scoring_jobs)

        # Repetition judge (MMDuet2 reward_function.py:262-275): paraphrased repeats —
        # new text whose INFORMATION is already covered — only the LLM can catch, so
        # each brand-new reply was queued with everything said before it as context.
        # Exact repeats already flagged 1 during the walk. Judge "yes"/"no" → 1/0; an
        # unparseable reply drops out of the mean rather than inventing a verdict.
        if repetition_jobs and w_rep:
            rep_results = await self._judge_repetition_all(repetition_jobs)
            for (_t, _prev, _text), res in zip(repetition_jobs, rep_results, strict=True):
                if res is not None:
                    repetition_list.append(1.0 if res else 0.0)

        # 2. Group scored points by question. A near-window reply's score carries its
        #    proximity multiplier, so being 1s outside the span earns almost as much as
        #    being 1s inside — the gradient the hard cliff never gave GRPO.
        points_by_q: dict[Any, list] = {}
        span_len_by_q: dict[Any, float] = {}
        for job, sc in zip(scoring_jobs, scores, strict=True):
            span_len_by_q[job["qid"]] = job["span_len"]
            if sc is not None:
                points_by_q.setdefault(job["qid"], []).append((job["x"], sc * job.get("mult", 1.0)))
        # [compat] Repeated replies re-enter the point set at the previous point's height.
        # A None source score stays dropped: copying "unknown" would invent a data point.
        for qid, x, src in dup_points:
            if scores[src] is not None:
                points_by_q.setdefault(qid, []).append((x, scores[src]))

        # 3. Aggregate per question, then average over questions.
        per_q_values: dict[Any, float] = {}
        # 漏答 (miss) bookkeeping: see the class-level rationale above _max_y.
        missed_spans: list[str] = []
        n_scoreable_spans = 0
        pauc_questions: list[dict] = []
        unreached: list[Any] = []
        # [compat] evaluate.py reports narrow-span "immediate replies" as a SEPARATE metric
        # and keeps them out of the PAUC average (evaluate.py:227-232).
        immediate_scores: list[float] = []
        max_y = self._max_y
        for q in qa:
            qid = q.get("question_id")
            span = q.get("span", {})
            s = float(span.get("start_t", q.get("t", 0.0)))
            e = float(span.get("end_t", q.get("t", 0.0)))
            pts = points_by_q.get(qid, [])
            max_x = span_len_by_q.get(qid, 1.0) or 1.0
            # Never streamed to the model (rollout stopped before this span opened). Score
            # it anyway and the value is a model-independent constant; see compute()'s
            # docstring. A span the model DID see but stayed silent through still scores
            # normally — only genuinely unreachable ones are excluded.
            # [compat] evaluate.py has no horizon concept: it scores every gold answer turn,
            # so parity mode keeps them in. Fine for offline eval over finished predictions;
            # it is exactly what the filter exists to prevent during RL, where a truncated
            # rollout would otherwise feed GRPO a constant.
            is_unreached = (
                not self.mmduet2_compat
                and observed_until_t is not None
                and not pts
                and s > float(observed_until_t) + 1e-6
            )
            is_immediate = self.mmduet2_compat and (e - s) < IMMEDIATE_SPAN_SEC
            if self.aggregator == "mean":
                value = (sum(y for _, y in pts) / len(pts) / max_y) if pts else 0.0
            else:  # pauc (default)
                value = area_under_line_ratio(pts, max_x, max_y)
            # 漏答 accounting: a span the rollout DID stream through (not unreached)
            # that is scored on the normal PAUC track (immediate spans are scored
            # separately) and collected NO in-span reply point is a MISS -- the model
            # had the window and said nothing that counted. Wrong-content replies DO
            # produce points, so they land in per_q_values and are not missed.
            if not is_unreached and not is_immediate:
                n_scoreable_spans += 1
                if not pts:
                    missed_spans.append(str(qid))
            if is_immediate:
                # evaluate.py takes the FIRST reply's RAW score (not the area, not normalised),
                # and a literal 0.5 when nothing landed in the window. Reproduced as-is; the
                # 0.5 shares a value with start_score but is on the 0..max_y scale, which is
                # an upstream quirk rather than a normalisation.
                #
                # Not reproduced: evaluate.py:160-165 also rewrites an immediate span to the
                # timestamp where the question was actually raised during inference, using the
                # replay's user turns. The reward function never sees those, and since
                # immediate questions are excluded from PAUC the rewrite only shifts which
                # reply counts as "first" here.
                immediate_scores.append(min(pts, key=lambda p: p[0])[1] if pts else 0.5)
            elif is_unreached:
                unreached.append(qid)
            else:
                per_q_values[qid] = value
            # Per-question curve detail for the offline viewer (spans + scored reply points,
            # x = time offset within the span so the viewer can place them at end_t = s + x).
            # span_len here is the TRUE span width (e - s); the reward's max_x defaults to 1.0
            # for empty-point questions but that never affects the returned value, so we do
            # not want that quirk leaking into the chart geometry.
            # print(value)
            pauc_questions.append(
                {
                    "qid": str(qid),
                    "span_start": round(s, 4),
                    "span_end": round(e, 4),
                    "span_len": round(max(e - s, 1e-6), 4),
                    "points": [
                        {"x": round(x, 4), "end_t": round(s + x, 4), "score": round(float(y), 4)}
                        for x, y in sorted(pts, key=lambda p: p[0])
                    ],
                    "value": round(value, 4),
                    # True when the rollout never streamed this span, so `value` is shown
                    # for reference but was NOT averaged into the reward.
                    "unreached": is_unreached,
                    # [compat] True when this span was scored as an immediate reply and so
                    # kept out of the PAUC average (parity mode only; always False otherwise).
                    "immediate": is_immediate,
                }
            )

        reward_pauc = sum(per_q_values.values()) / len(per_q_values) if per_q_values else 0.0
        # MMDuet2's combination (reward_function.py:320): the pAUC mean plus the weighted
        # out-span speech ratio. With outspan_weight = 0 (the default) this is exactly the
        # historical reward; with 0.5 it matches MMDuet2's run scripts. Both components stay
        # individually recorded in `extra` so a run can be audited either way.
        reward_outspan = -1 * (n_outspan_replies / n_outspan_turns if n_outspan_turns else 0)
        # 按次计罚: -per_turn × (#out-span non-silence replies), an absolute count so the
        # cost of chatter scales with how MANY times the policy spoke out of place (the
        # ratio term above is scale-free and measured non-binding at 0.003).
        reward_outspan_per_turn = -1.0 * n_outspan_replies
        # 窗口外沉默正奖励: the share of out-span turns where the policy abstained.
        # n_outspan_turns counts both kinds (silence branch and non-silence branch both
        # increment it), so silence-out = turns - replies.
        n_outspan_silence = n_outspan_turns - n_outspan_replies
        reward_outspan_silence = n_outspan_silence / n_outspan_turns if n_outspan_turns else 0.0
        w_outspan_silence_bonus = self._outspan_silence_bonus_at(global_step)
        # 漏答惩罚: fraction of reached spans that received no in-span reply point.
        # A fully-silent trajectory misses every span -> -w_miss on top of the flat
        # pAUC floor, which is what breaks the silence attractor (see class-level note).
        w_miss = self._miss_weight_at(global_step)
        reward_miss = -1 * (len(missed_spans) / n_scoreable_spans if n_scoreable_spans else 0)
        # MMDuet2's two repetition terms (reward_function.py:318-320): the LLM-judged
        # semantic-repetition mean and the rule-based char-prefix mean, both as negative
        # components. Empty flag lists score 0 (no repetition observed, no penalty).
        reward_repetition = -1 * (sum(repetition_list) / len(repetition_list) if repetition_list else 0)
        reward_common_prefix = -1 * (sum(prefix_flags) / len(prefix_flags) if prefix_flags else 0)
        reward = (
            self.pauc_weight * reward_pauc
            + w_outspan * reward_outspan
            + self.outspan_per_turn * reward_outspan_per_turn
            + w_outspan_silence_bonus * reward_outspan_silence
            + w_miss * reward_miss
            + self.repetition_weight * reward_repetition
            + self.common_prefix_weight * reward_common_prefix
        )
        extra = {
            "streaming_reward_scorer": self.scorer,
            "streaming_reward_aggregator": self.aggregator,
            # "" unless MMDuet2 parity mode is on. Recorded so an offline viewer can tell
            # which yardstick produced a number — the two are not comparable.
            "streaming_reward_compat": self.compat,
            # Out-span penalty (ported from MMDuet2). reward_pauc is the pre-penalty pAUC
            # mean; reward = pauc_weight * reward_pauc + outspan_weight * reward_outspan,
            # with the weight possibly annealed at this global step.
            "streaming_reward_pauc_weight": self.pauc_weight,
            "streaming_reward_outspan_weight": w_outspan,
            "streaming_reward_pauc_mean": round(float(reward_pauc), 4),
            "streaming_reward_outspan": round(float(reward_outspan), 4),
            "num_outspan_turns": n_outspan_turns,
            "num_outspan_replies": n_outspan_replies,
            # 按次计罚 + 窗口外沉默正奖励: the flat per-reply charge, its (negative) value,
            # the silence-bonus weight (possibly annealed), the raw silence share, and the
            # counts. With both env vars unset these are inert bookkeeping.
            "streaming_reward_outspan_per_turn": self.outspan_per_turn,
            "streaming_reward_outspan_per_turn_value": round(float(reward_outspan_per_turn), 4),
            "streaming_reward_outspan_silence_bonus_weight": w_outspan_silence_bonus,
            "streaming_reward_outspan_silence": round(float(reward_outspan_silence), 4),
            "num_outspan_silence": n_outspan_silence,
            # 漏答 (miss) components: weight (possibly annealed), the negative missed-span
            # ratio, and the counts. num_missed_spans == num_scoreable_spans means the
            # trajectory never answered anything it could have.
            "streaming_reward_miss_weight": w_miss,
            "streaming_reward_miss": round(float(reward_miss), 4),
            "num_missed_spans": len(missed_spans),
            "num_scoreable_spans": n_scoreable_spans,
            # Repetition components (MMDuet2): the LLM-judged semantic-repetition mean and
            # the rule-based char-prefix mean (both ≤ 0), plus their sample counts.
            "streaming_reward_repetition_weight": self.repetition_weight,
            "streaming_reward_common_prefix_weight": self.common_prefix_weight,
            "streaming_reward_repetition": round(float(reward_repetition), 4),
            "streaming_reward_common_prefix": round(float(reward_common_prefix), 4),
            "num_repetition_flags": len(repetition_list),
            "num_prefix_flags": len(prefix_flags),
            "num_questions": len(qa),
            # Questions excluded from the average because the rollout stopped before their
            # span opened. A steady climb here means max_assistant_turns / response_length
            # is truncating the data, not that the model got worse.
            "num_unreached_questions": len(unreached),
            "num_scored_questions": len(per_q_values),
            # In-span replies dropped before scoring: abstentions ("NO REPLY") and verbatim
            # repeats. Both are excluded rather than scored as wrong answers (see compute()).
            # If num_silence_skipped is ~= the turn count the model is essentially mute.
            "num_silence_skipped": n_skipped_silence,
            "num_duplicate_skipped": n_skipped_dup,
            # [compat] Narrow spans held out of PAUC and reported separately, mirroring
            # evaluate.py's "immediate score". Outside parity mode the key is dropped below
            # (a None value crashes process_validation_metrics' np_mean).
            "num_immediate_questions": len(immediate_scores),
            "immediate_score": (
                sum(immediate_scores) / len(immediate_scores) if immediate_scores else None
            ),
            # JSON-encoded: verl's process_validation_metrics averages every reward-extra
            # field; strings are skipped, but a dict value crashes its np_mean -- the
            # 2026-11-16 maxunits1 ablation died here.
            "per_question_scores": json.dumps(
                {str(k): round(v, 4) for k, v in per_q_values.items()},
                ensure_ascii=False,
                sort_keys=True,
                # numpy scalars (e.g. np.float32) are not JSON-native; default=float
                # keeps the training path crash-free if a score slips in as one.
                default=float,
            ),
            # Everything the viewer needs to redraw the pAUC step-area curve (matches the
            # area_under_line_ratio defaults used above). JSON-encoded for the same
            # validation-aggregation reason as per_question_scores.
            "pauc_detail": json.dumps(
                {
                    "aggregator": self.aggregator,
                    "scorer": self.scorer,
                    "compat": self.compat,
                    "max_y": max_y,
                    "start_score": 0.5,
                    "floor_time_score_weight": 0.5,
                    "reward": round(float(reward), 4),
                    "questions": pauc_questions,
                },
                ensure_ascii=False,
                sort_keys=True,
                default=float,
            ),
        }
        # Validation-aggregation contract (same as genrm_verifier): numeric fields
        # aggregate, strings are skipped, dict/None crash np_mean. Outside parity mode
        # there is no immediate mean, so drop the key instead of carrying None.
        if extra["immediate_score"] is None:
            del extra["immediate_score"]
        return float(reward), extra

    # ----- per-reply scorers -----

    async def _score_all(self, jobs: list[dict]) -> list[Optional[float]]:
        """Score every ``(reply, question)`` job with the active scorer.

        Returns a list aligned with ``jobs``; ``None`` means the score is unavailable
        (e.g. a failed judge request) and is dropped from the pAUC/mean point set.
        """
        if not jobs:
            return []
        if self.scorer == "llm":
            tasks = [
                self._judge_similarity(gold=j["gold"], pred=j["pred"], question=j["question"]) for j in jobs
            ]
            return list(await asyncio.gather(*tasks))
        # verifier (default): synchronous rule-based scoring
        return [self._verifier_score(gold=j["gold"], pred=j["pred"], problem_type=j["problem_type"]) for j in jobs]

    def _verifier_score(self, gold: str, pred: str, problem_type: str) -> Optional[float]:
        from .video_r1 import accuracy_reward

        # video_r1.accuracy_reward expects <answer>..</answer> markers; wrap if absent.
        completion = pred if "<answer>" in pred else f"<answer> {pred} </answer>"
        solution = str(gold) if "<answer>" in str(gold) else f"<answer> {gold} </answer>"
        try:
            return float(accuracy_reward(completion, solution, problem_type=problem_type))
        except Exception as e:
            logger.warning("verifier accuracy_reward failed: %s", e)
            return None

    async def _judge_repetition_all(self, jobs: list[tuple[float, str, str]]) -> list[Optional[bool]]:
        """LLM-judge semantic repetition for each (prev joined, new reply) job.

        Mirrors MMDuet2's ``calculate_is_repetition`` (reward_function.py:123-130): the
        judge answers "yes" when ALL information in the new turn is already covered by the
        previous turns. Returns True (repetitive) / False (new information) / None (failed
        or unparseable — dropped from the mean rather than silently counting as a verdict).
        """
        import aiohttp

        async def one(prev_sents: str, pred: str) -> Optional[bool]:
            model_input = f"Previous Turns: {prev_sents}\nNew Turn: {pred}\n"
            if "qwen3" in self.judge_model.lower():
                model_input += "/no_think"
            payload = {
                "model": self.judge_model,
                "messages": [
                    {"role": "system", "content": REPETITION_INSTRUCTION},
                    {"role": "user", "content": model_input},
                ],
            }
            headers = {"Content-Type": "application/json"}
            if self.judge_api_key:
                headers["Authorization"] = f"Bearer {self.judge_api_key}"
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(self.judge_url, json=payload, headers=headers, timeout=600) as resp:
                        resp.raise_for_status()
                        out = (await resp.json())["choices"][0]["message"]["content"]
            except Exception as e:
                logger.warning("repetition judge request failed: %s: %r", type(e).__name__, e)
                return None
            if not out:
                return None
            # strip reasoning tags the same way parse_judge_score / is_silence do
            if "</think>" in out:
                out = out.rsplit("</think>", 1)[-1]
            low = out.lower().replace("*", "").strip()
            if low.startswith("yes"):
                return True
            if low.startswith("no"):
                return False
            logger.warning("repetition judge reply not yes/no: %r", low[:120])
            return None

        return list(await asyncio.gather(*[one(prev, pred) for _t, prev, pred in jobs]))

    async def _judge_similarity(self, gold: str, pred: str, question: Optional[str] = None) -> Optional[float]:
        """Query the judge server for a 1..MAX score; returns (score-1) or None on failure."""
        import aiohttp

        model_input = f"Question: {question or ''}\nGround Truth Answer: {gold}\nPredicted Answer: {pred}\n"
        if "qwen3" in self.judge_model.lower():
            model_input += "/no_think"
        payload = {
            "model": self.judge_model,
            "messages": [
                # [compat] 1..3 rubric in MMDuet2 parity mode, 1..5 otherwise.
                {"role": "system",
                 "content": SIMILARITY_INSTRUCTION_3 if self.mmduet2_compat else SIMILARITY_INSTRUCTION_5},
                {"role": "user", "content": model_input},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.judge_api_key:
            headers["Authorization"] = f"Bearer {self.judge_api_key}"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.judge_url, json=payload, headers=headers, timeout=600) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
                    out = data["choices"][0]["message"]["content"]
        except Exception as e:
            # Empty message on a timeout, hence the repr and the type name.
            logger.warning("judge request failed: %s: %r", type(e).__name__, e)
            return None

        score = parse_judge_score(out, self.max_scores)
        if score is None:
            # Do NOT stay silent here. An unparseable reply is dropped from the pAUC point
            # set, which is indistinguishable from the model never having replied, so the
            # question silently scores start_score/max_y and the reward loses all
            # discrimination. That failure mode ran undetected for several training runs.
            logger.warning("judge reply not parseable as a 1..%d score: %r", self.max_scores, out)
        return score

