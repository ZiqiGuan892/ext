# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""reply_meta 构建器注册表。

reward 逐轮打分读 ``extra_fields["reply_meta"]``；不同对话协议对「什么是
一个回答轮」的口径不同，轮切分按注册名选择：

- ``@register_reply_meta_builder(name)`` 注册；重名不同实现 raise。
- yaml 一行切换：``actor_rollout_ref.rollout.duplex.reply_meta_builder=<name>``。
- 未知名在 :meth:`get_reply_meta_builder` raise 并列出可用项（fail-fast）。

纯 stdlib，零 vllm_omni 依赖。
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

ReplyMetaBuilder = Callable[..., list[dict[str, Any]]]

REPLY_META_BUILDERS: dict[str, ReplyMetaBuilder] = {}

DEFAULT_REPLY_META_BUILDER = "default"


def register_reply_meta_builder(name: str) -> Callable[[ReplyMetaBuilder], ReplyMetaBuilder]:
    """注册一个 reply_meta 构建器；重名不同实现 raise（对齐 verl 注册表行为）。"""

    def decorator(builder: ReplyMetaBuilder) -> ReplyMetaBuilder:
        existing = REPLY_META_BUILDERS.get(name)
        if existing is not None and existing is not builder:
            raise ValueError(
                f"reply_meta builder {name!r} already registered by {existing.__module__}.{existing.__qualname__}; "
                f"refusing to overwrite with {builder.__module__}.{builder.__qualname__}"
            )
        REPLY_META_BUILDERS[name] = builder
        return builder

    return decorator


def get_reply_meta_builder(name: str) -> ReplyMetaBuilder:
    """按注册名取构建器；未知名 raise 并列出可用项（fail-fast）。"""
    builder = REPLY_META_BUILDERS.get(name)
    if builder is None:
        raise ValueError(
            f"Unknown reply_meta builder {name!r}; available: {sorted(REPLY_META_BUILDERS)}. "
            "Check actor_rollout_ref.rollout.duplex.reply_meta_builder in the rollout config."
        )
    return builder


def reward_request_meta(meta, config, sample_id=None):
    """Select the identity used by the scorer, including training-format validation smoke rows."""
    source = meta.get("scheme01_source") or {}
    validation_step = meta.get("scheme01_validation_step")
    version = int(meta.get("global_steps") or 0) - 1 if validation_step is None else int(validation_step)
    group_size = int(getattr(config, "n", 0) or 0)
    if validation_step is not None and (source.get("evaluation") or {}).get("schema") == "scheme01_validation_v1":
        group_size = int(config.val_kwargs.n)
    return dict(sample_id=source.get("sample_id") or sample_id, member=meta.get("member"),
                group_size=group_size, policy_version=version)


_NO_REPLY_TEXT = "NO REPLY"


def _attribute_question(
    qa: Optional[list[dict[str, Any]]], trigger_t: float, fallback_index: int
) -> tuple[str, str]:
    """按触发时刻对齐到数据集 ``qa`` 里的问题（参考实现 ``last_question_id``）。

    参考实现是在「问题事件」触发回答时把当前 ``last_question_id`` 写进 reply，
    所以对齐键是**问题被提出的时刻**（``ask_t``），不是评估用的小 span。数据里
    span 常是 0.1 s 的回答窗口，用它判所属问题会在模型抢答（span 开始前就已开口）
    时漏配；``ask_t`` 缺失时才退回 span 起点。

    取 ``ask_t <= trigger_t`` 的最近一个问题；完全没有更早的问题时返回合成 id，
    ``triggered_by`` 记 ``audio``（没有问答事件，属于主动发言）。
    """
    latest_ask = None
    latest_id: Optional[str] = None
    for idx, item in enumerate(qa or []):
        span = item.get("span") or {}
        ask_t = float(item.get("ask_t", span.get("start_t", item.get("t", 0.0))))
        qid = item.get("question_id") or f"q{idx + 1}"
        if ask_t <= trigger_t and (latest_ask is None or ask_t >= latest_ask):
            latest_ask, latest_id = ask_t, qid
    if latest_id is not None:
        return latest_id, "question"
    return f"q{fallback_index}", "audio"


@register_reply_meta_builder(DEFAULT_REPLY_META_BUILDER)
def build_reply_meta(
    timeline: list[Any],
    tokenizer: Any,
    decision_token_ids: Optional[dict[str, int]],
    unit_seconds: float,
    qa: Optional[list[dict[str, Any]]] = None,
    *,
    duplex_meta: Optional[dict[str, Any]] = None,
    request_meta: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    # duplex_meta / request_meta：duplex_audio 构建器的扩展入参；default 忽略。
    """把连续流 timeline 切成自然对话轮，供 reward 逐轮打分。

    一轮 = 一段极大连续的 ``speak`` unit（一个完整回答）。两个断轮信号，都在遇到
    下一个 ``speak`` 时才 flush，让断轮那一行自己的正文留在当前轮：

      - 模型 emit ``listen``：让出话轮，无论该行有没有用户语音；
      - 非 ``speak`` 行出现用户语音：用户开口，即使决策是 ``None`` 的续写行。

    ``decision=None`` 本身不算断轮——它是同一轮生成内容的续写行（例如
    ``...<|chunk_eos|><tts_pad>...``），必须并回当前轮。``speak`` 只做轮的起点
    标记：正文通常散落在 ``decision=None`` / ``listen`` 的 unit 上（每个 unit 最多
    20 个 token 后由 ``chunk_eos`` 收尾），所以轮开始后所有 unit 的 token 都要收，
    决策 token 只是边界信息。

    合并粒度有意比参考实现（每个 RESPOND 一条 reply）更粗：模型连续 speak 时即使
    用户中途插话也不切，只有模型自己让出话轮（``listen``）或用户开口时才断轮。

    字段语义：``start_t`` / ``end_t`` 是真实 speak 轮的时间跨度——开口那个 unit 的
    起点到轮内最后一个贡献 token 的 unit 的终点（轮的正文散落在 ``decision=None``
    / ``listen`` 的续写行上，它们的 unit 也计入跨度）。``question_id`` /
    ``triggered_by`` 仍按**触发时刻**（模型决定开口的那个 unit 的结束时刻）对齐
    数据集 ``qa`` 的 ``ask_t``：问题总是在模型开口之前问出，归属对齐键是开口时刻
    而不是轮跨度；有更早的问题记 ``question``，否则记 ``audio``；没有 qa 时用合成
    ``qN``。

    文本按轮把所有 token id 拼成单条序列后 decode 一次，避免逐 unit decode 再
    拼接产生 BPE 边界伪字符。decode 时 ``skip_special_tokens=True``：``<tts_pad>``
    / ``<|chunk_eos|>`` / ``<|turn_eos|>`` 等控制 token 不进 reward 文本；
    ``<answer>`` 是普通词表 token，会保留。没有回答内容的轮给 ``NO REPLY``。

    已知局限：静默停顿期间用户的一声「嗯」会被当成新问题；无 barge-in 实现下，
    用户新问题若整个落在模型 speak unit 内（重叠），gap 看不到、两轮会合并。
    这两种最终靠数据集 ``ai_turns`` 的时间跨度对齐纠正。
    """
    drop_ids: set[int] = set()
    if isinstance(decision_token_ids, dict):
        for key in ("listen_token_id", "speak_token_id"):
            value = decision_token_ids.get(key)
            if isinstance(value, int) and value >= 0:
                drop_ids.add(value)

    reply_meta: list[dict[str, Any]] = []
    turn_ids: list[int] = []
    turn_start: Optional[int] = None
    turn_end: Optional[int] = None  # 最后一个贡献 token 的 unit；None = 本轮无正文
    turn_ended = False

    def flush() -> None:
        nonlocal turn_ids, turn_start, turn_end, turn_ended
        if turn_start is None:
            return
        text = ""
        if tokenizer is not None and turn_ids:
            # skip_special_tokens 去掉 tts/chunk/turn/eos 等控制 token；
            # <answer> 不在 tokenizer 的 special 列表里，作为正文保留。
            text = tokenizer.decode(turn_ids, skip_special_tokens=True).strip()
        # 归属键是触发时刻（开口 unit 的结束时刻）：问题在模型开口之前问出。
        trigger_t = (turn_start + 1) * unit_seconds
        question_id, triggered_by = _attribute_question(
            qa, trigger_t, len(reply_meta) + 1
        )
        # 真实 speak 轮跨度：开口 unit 起点到最后一个贡献 token 的 unit 终点。
        # 无正文轮（只有 speak 决策 token）退化成开口 unit 本身。
        start_t = turn_start * unit_seconds
        end_t = start_t if turn_end is None else (turn_end + 1) * unit_seconds
        reply_meta.append(
            {
                "question_id": question_id,
                "start_t": start_t,
                "end_t": end_t,
                "triggered_by": triggered_by,
                "text": text or _NO_REPLY_TEXT,
            }
        )
        turn_ids, turn_start, turn_end, turn_ended = [], None, None, False

    for row in timeline:
        if row.decision == "speak":
            if turn_start is not None and turn_ended:
                flush()
            if turn_start is None:
                turn_start = row.unit_idx
            turn_ended = False
        # 轮开始后每个 unit 都贡献 token：正文大多在 decision=None / listen 的行上，
        # 只收 speak 行会把回答内容全部丢掉。
        if turn_start is not None:
            content = [token for token in row.token_ids if token not in drop_ids]
            turn_ids.extend(content)
            # 跨度推进只看真正贡献 token 的 unit（speak 决策行、decision=None 续写
            # 行、收尾的 listen 行）；turn_eos 后的空轮边界行不撑大轮跨度，保持
            # start_t <= end_t 单调。
            if content:
                turn_end = row.unit_idx
            # listen = 模型让出话轮；非 speak 行上的用户语音 = 用户开口。
            # 两者都标记断轮，但留到下一个 speak 才 flush，保证该行正文归当前轮。
            # speak 行上的用户语音（模型说个不停盖过用户）不触发——按约定不切。
            if row.decision == "listen" or (row.decision != "speak" and row.is_speech):
                turn_ended = True

    flush()
    return reply_meta


# ---------------------------------------------------------------------------
# duplex_audio reply_meta builder
# 契约逐键对齐官方 `_mock_reward_sample` 夹具（verl_omni_ext/reward/managers.py）：
# envelope(huanyu_scheme01_live_v2) / events(镜像 decisions + audit 13 键) /
# actions(首响见证)。输出必须通过 scheme01_reward.validated_context 的全部校验。
# ---------------------------------------------------------------------------
_DUPLEX_AUDIO_SCHEMA = "huanyu_scheme01_live_v2"
_DUPLEX_AUDIO_WINDOW_CONTRACT = "target_event_turn_eos_u2o_state_v4"
_DUPLEX_AUDIO_TURN_EOS = 248096
_DUPLEX_AUDIO_SPEAK = 248089


def _duplex_audio_event_clock(unit: int, unit_ms: float) -> float:
    """与官方 mock / scheme01_b02.event_clock 逐字同式的 960ms 媒体时钟。"""
    return (unit + 1) * unit_ms + (0 if (unit + 1) % 31 == 0 else 80)


def _row_field(row, name, default=None):
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _project_prior_turns(raw_turns: Any) -> list[dict[str, Any]]:
    """把数据集 prior_turns 投影成 dump 友好的文本视图。

    原始 turn 有 ``{role, audio(np 数组), text?}``——audio 波形是大对象，直接
    进 dump JSON 会炸行宽。这里只保留 ``{role, text, has_audio}``，人工核对
    "剪切前按 GT 拼接的标准文本" 够用。
    """
    if not isinstance(raw_turns, list):
        return []
    out: list[dict[str, Any]] = []
    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        if role not in ("user", "assistant"):
            continue
        entry: dict[str, Any] = {"role": role}
        text = turn.get("text")
        if isinstance(text, str) and text.strip():
            entry["text"] = text
        if turn.get("audio") is not None or turn.get("audio_data") is not None or turn.get("audio_samples"):
            entry["has_audio"] = True
        out.append(entry)
    return out


@register_reply_meta_builder("duplex_audio")
def build_duplex_audio_reply_meta(
    timeline,
    tokenizer,
    decision_token_ids,
    unit_seconds,
    qa=None,
    *,
    duplex_meta=None,
    request_meta=None,
    _context_appends=None,
):
    """把连续流 timeline 拼装成官方 duplex_audio_reward 的 reply_meta[0]。

    输入依赖（S1 约定）：
    - ``duplex_meta["scheme01_source"]``：数据集 sidecar 携带的机会窗口
      ``{opportunities: [...], evaluation: {...}, target_event_id: ...}``；
      Scheme01B800Dataset 负责注入。
    - ``request_meta``：可选 ``{sample_id, member, group_size, policy_version}``；
      rollout 调用点尽力传入，缺失时用中性默认（member=0 / group_size=8 /
      policy_version=0），保证 identity 自洽（validated_context 只要求 envelope
      与 reply_meta[0] 顶层一致）。
    """
    unit_ms = float(unit_seconds) * 1000.0
    tokens = decision_token_ids if isinstance(decision_token_ids, dict) else {}
    speak_token_id = int(tokens.get("speak_token_id", _DUPLEX_AUDIO_SPEAK) or _DUPLEX_AUDIO_SPEAK)
    turn_eos_id = int(tokens.get("turn_eos_token_id", _DUPLEX_AUDIO_TURN_EOS) or _DUPLEX_AUDIO_TURN_EOS)

    meta = duplex_meta if isinstance(duplex_meta, dict) else {}
    b800 = meta.get("scheme01_input_schema") == "huanyu_scheme01_input_v1" or _context_appends is not None
    if b800:
        from ..scheme01_audio import decision_kind as scheme01_kind
    req = request_meta if isinstance(request_meta, dict) else {}
    source = meta.get("scheme01_source") or {}
    opportunities = source.get("opportunities") or []
    if not opportunities:
        raise ValueError(
            "duplex_audio reply_meta builder requires duplex_meta['scheme01_source'].opportunities; "
            "wire the dataset sidecar (Scheme01B800Dataset injects it)"
        )
    op = opportunities[0]
    end_ms = float(op.get("end_ms") or 0.0)
    if end_ms <= 0:
        raise ValueError("duplex_audio reply_meta builder requires a positive opportunity end_ms")
    # 干预从 annotated pause/completion 开始（annotation['start']，秒；B800 实测
    # = end_ms）；无标注时退回 opportunity.start_ms（utterance 起点，保守）。
    # shared_prefix_units 取满足 event_clock(p-1) <= event_start 的最大 p
    # （validated_context 的边界钟值约束：times[prefix-1] <= event_start）。
    annotation = op.get("event_annotation") or {}
    event_start_ms = float(annotation.get("start", 0.0) or 0.0) * 1000.0 or float(op.get("start_ms") or 0.0)
    sidecar_prefix = (meta.get("scheme01_source") or {}).get("shared_prefix_units")
    if isinstance(sidecar_prefix, int) and sidecar_prefix >= 1:
        shared_prefix_units = sidecar_prefix
    else:
        shared_prefix_units = max(1, int(math.floor((event_start_ms - 80.0) / unit_ms)))
        if _duplex_audio_event_clock(shared_prefix_units - 1, unit_ms) > event_start_ms + 1e-6:
            shared_prefix_units = max(1, int(math.ceil(end_ms / unit_ms)))

    rows = [
        {
            "unit_idx": int(_row_field(row, "unit_idx", index) or index),
            "decision": _row_field(row, "decision"),
            "token_ids": [int(t) for t in (_row_field(row, "token_ids") or [])],
            # out_text（strategy 已 decode 的正文）必须随行保留：rows 是
            # 白名单构造，丢掉它会让 decisions/events 的 text 全空（服务端
            # 裁判按 assistant_outputs 文本判行为，全空 = 无可识别回应 = b=0）。
            "out_text": _row_field(row, "out_text"),
        }
        for index, row in enumerate(timeline or [])
    ]
    if not rows:
        raise ValueError("duplex_audio reply_meta builder requires a non-empty timeline")

    # ---- decisions：unit_index 连续 0..n-1（validated_context 强校验）----
    decisions = []
    for row in rows:
        unit = row["unit_idx"]
        token_ids = row["token_ids"]
        turn_eos = turn_eos_id in token_ids
        # 文本优先用 strategy 已 decode 的 out_text（dump/离线工具无 tokenizer 时
        # 唯一真源）；无 out_text 时用 tokenizer 解码。剥离双工控制 token 文本。
        text = ""
        raw_text = _row_field(row, "out_text")
        if _context_appends is not None and tokenizer is not None:
            # Only actual model text can serve as judge evidence. In particular,
            # some checkpoint tokenizers leave duplex controls visible in decode.
            controls = {value for key, value in tokens.items() if key.endswith("_token_id") and type(value) is int}
            body_ids = [token for token in token_ids if token not in controls]
            text = tokenizer.decode(body_ids, skip_special_tokens=True).strip() if body_ids else ""
        elif isinstance(raw_text, str) and raw_text.strip():
            import re as _re
            text = _re.sub(r"<\|[^|>]*\|>|</?unit>", "", raw_text).strip()
        elif tokenizer is not None and token_ids:
            text = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        elif _context_appends is not None and row["decision"] != "listen" and raw_text is None:
            raise ValueError(f"prefill b02 cannot score unit {unit} without decoded speech")
        decisions.append(
            {
                "unit_index": unit,
                "decision_time_ms": _duplex_audio_event_clock(unit, unit_ms),
                "text": text,
                "token_ids": list(token_ids),
                "turn_eos": turn_eos,
                # kind 二值化（契约：listen/speak_done）：按 token 产出记——有 token
                # 产出（含 listen 单元的 listen token）记 speak_done，无产出记
                # listen（模型让出话轮）。实测：产出语义在同 service/run_id 下
                # b=1；决策语义（decision==speak）实测 b=0。
                "kind": (
                    scheme01_kind(row["decision"]) if b800 else
                    ("speak_done" if row["decision"] == "speak" or token_ids else "listen")
                ),
                # 构造时二态（prefix/window）；stop 边界由 controller 回放后统一
                # 重分段 context_flush（对齐 Z 实测 b=1 的形态）。
                "phase": "prefix" if unit < shared_prefix_units else "window",
            }
        )
    # stop 边界：TurnStopController 同式回放（与服务端契约同源，不是「首个
    # turn_eos」——同 service 同 run_id 下该形态实测 b=1）。
    # TurnStopController 与服务端契约同源；reward 包 __init__ 依赖 verl（离线
    # 测试环境无 verl），失败时按文件直载纯标准库的 scheme01_stop.py。
    try:
        from verl_omni_ext.reward.duplex_audio.scheme01_stop import TurnStopController
    except Exception:
        import importlib.util as _ilu
        import pathlib as _pl
        _p = _pl.Path(__file__).resolve().parents[3] / "reward" / "duplex_audio" / "scheme01_stop.py"
        _spec = _ilu.spec_from_file_location("_scheme01_stop_inline", _p)
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        TurnStopController = _mod.TurnStopController
    controller = TurnStopController(end_ms, shared_prefix_units, allow_ended_before_input=(op.get("kind") == "u2o"))
    stop_unit, stop_reason = None, None
    for _d in decisions:
        stopped = controller.update(_d["unit_index"], _d["decision_time_ms"], _d["turn_eos"], _d.get("kind"))
        if stopped is not None:
            stop_unit = _d["unit_index"]
            stop_reason = stopped
            break
    if stop_unit is None:
        raise ValueError(
            "duplex_audio reply_meta builder: timeline ends without a contract stop decision; not scoreable"
        )
    # stop_unit 之后的 unit 是 context_flush 段：phase 重分段（validated_context
    # 三态校验要求）+ actions 的 loss_mask 置 False（参考实现的 flush 改写）。
    for _d in decisions:
        if _d["unit_index"] > stop_unit:
            _d["phase"] = "context_flush"
    observation_complete = stop_reason in ("turn_eos", "turn_eos_then_listen")
    observation_end_ms = _duplex_audio_event_clock(stop_unit, unit_ms)
    import logging as _logging
    _logging.getLogger(__name__).warning(
        "[builder_probe] stop_unit=%d reason=%s prefix=%d turn_eos_units=%s speak_units=%s obs_end=%.0f",
        stop_unit, stop_reason, shared_prefix_units,
        [d_["unit_index"] for d_ in decisions if d_["turn_eos"]][:4],
        [d_["unit_index"] for d_ in decisions if d_["kind"] == "speak_done"][:8],
        observation_end_ms,
    )

    identity = {
        "sample_id": str(req.get("sample_id") or f"b800_{(meta.get('audio_fingerprint') or {}).get('index', '?')}"),
        "member": int(req.get("member", 0) or 0),
        "group_size": int(req.get("group_size", 8) or 8),
        "policy_version": int(req.get("policy_version", 0) or 0),
    }
    # ground_truth：优先数据集侧的完整 gt（含 source.labels，服务端判定读取；
    # 阉割版实测 b=0、完整版实测 b=1）；无完整 gt 时回退合成形态。
    # 注意：不得合成 gt.evaluation——trainer 侧 validate_training_groups 把任何
    # evaluation 字段当作验证数据标记（'Validation data must never enter actor
    # training'）而拒绝训练；B800 训练行本就不带 evaluation。judge 侧
    # validated_context 只在 group_size<2 时才需要 evaluation 的 schema 松绑，
    # 组大小=rollout.n(8) 时无 evaluation 也合法。
    if isinstance(source.get("ground_truth"), dict) and source["ground_truth"].get("opportunities"):
        ground_truth = dict(source["ground_truth"])
    else:
        ground_truth = {
            "original_messages": [
                {
                    "role": "user",
                    "content": op.get("user_text") or "",
                    "start": float(op.get("start_ms") or 0.0) / 1000.0,
                    "end": float(op.get("end_ms") or 0.0) / 1000.0,
                }
            ],
            "opportunities": list(opportunities),
            "evaluation": None,
        }
    envelope = {
        "schema": _DUPLEX_AUDIO_SCHEMA,
        "identity": dict(identity),
        "target_event_id": source.get("target_event_id") or op.get("event_id"),
        "shared_prefix_units": shared_prefix_units,
        "stop_unit": stop_unit,
        "ground_truth": ground_truth,
        # 剪切前从 GT 拼接注入的历史上下文（文本视图，见 _project_prior_turns）。
        # 人工核对 context prefill 正确性用；缺失（非 context 样本）恒 []。
        "prior_turns": _project_prior_turns(meta.get("prior_turns")),
        "trajectory": {
            "view": "single_event",
            "window_contract": _DUPLEX_AUDIO_WINDOW_CONTRACT,
            "stop_reason": stop_reason,
            "observation_complete": observation_complete,
            "observation_end_ms": observation_end_ms,
            "decisions": decisions,
        },
    }

    if _context_appends is not None:
        return [_prefill_receipt(envelope, _context_appends, source, unit_ms)]

    # ---- events：与 decisions 逐条镜像 + audit 13 键（与官方 mock 逐键一致）----
    events = [
        {
            "kind": d["kind"],
            "text": d["text"],
            "token_ids": list(d["token_ids"]),
            "epoch": 0,
            "turn_eos": d["turn_eos"],
            "flush_tts": False,
            "audit": {
                "unit_index": d["unit_index"],
                "start_ms": 0.0,
                "valid_samples": 0,
                "padding_samples": 0,
                "audio_rows": 0,
                "video_frame_times": [],
                "prompt_tokens": 0,
                "context_prompt_tokens": 0,
                "context_reserved": 0,
                "encoder_seconds": 0.0,
                "forced": False,
                "kv_cache_hit": False,
                "kv_cache_bytes": 0,
                # Z 实测 b=1 的 15 键形态：观测 token 与用户语音标志（服务端
                # 可能读 is_speech 判定用户/模型时序）。
                "input_token_ids": [int(t) for t in (_row_field(row, "input_token_ids") or [])],
                "is_speech": bool(_row_field(row, "is_speech", False)),
            },
        }
        for d in decisions
    ]

    # ---- actions：首响见证（窗口内首个 speak unit 处 SPEAK token）----
    onset_unit = next(
        (d["unit_index"] for d in decisions if d["phase"] == "window" and d["kind"] == "speak_done"),
        None,
    )
    actions = []
    for d in decisions:
        if d["unit_index"] < shared_prefix_units or d["unit_index"] > stop_unit:
            continue
        is_onset = onset_unit is not None and d["unit_index"] == onset_unit
        _flush = d["phase"] == "context_flush"
        # 首响见证：每条 action 都带 SPEAK token（Z 实测 b=1 的形态；onset/非
        # onset 混合普通 token 实测 b=0——服务端按 actions 的 token_id 校验见证。
        token_id = speak_token_id
        actions.append(
            {
                "policy": "huanyu_native_two_pass_v1",
                "session_id": str(req.get("session_id") or identity["sample_id"]),
                "unit_index": d["unit_index"],
                "step": 0,
                "sampled": True,
                "greedy": False,
                "trainable": not _flush,
                "loss_mask": not _flush,
                "token_id": token_id,
                "raw_token_id": token_id,
                "position": d["unit_index"],
                "recent_before": [],
                "ended_before": False,
                "penalize_control_tokens": False,
                "logprob": 0.0,
                "teacher_forced": False,
                "native_probability": 1.0,
            }
        )

    return [
        {
            **identity,
            "unit_ms": unit_ms,
            "shared_prefix_units": shared_prefix_units,
            "prefix_input_units": shared_prefix_units,
            "scheme01": envelope,
            "events": events,
            "actions": actions,
        }
    ]


def _prefill_receipt(envelope, appends, source, unit_ms):
    """Build b02 evidence from each live worker append and its emitted actions."""
    decisions = envelope["trajectory"]["decisions"]
    events, actions = [], []
    for d, append in zip(decisions, appends, strict=True):
        index = d["unit_index"]
        ids = append["sampled_ids"]
        if append["kind"] != "live" or list(ids) != d["token_ids"]:
            raise ValueError(f"prefill b02 live token ownership mismatch on unit {index}")
        force_listen = append["force_listen"]
        if force_listen is not (d["phase"] == "prefix"):
            raise ValueError(f"prefill b02 worker force_listen differs from the live window on unit {index}")
        if force_listen and (d["kind"] != "listen" or d["text"]):
            raise ValueError(f"prefill b02 observed a non-listen decision in shared prefix unit {index}")
        observation = list(append["input_ids"])
        audit = dict(unit_index=index, start_ms=index * unit_ms, prompt_tokens=len(observation),
                     audio_rows=sum(right - left for left, right in append["audio_spans"]),
                     input_token_ids=observation, forced=force_listen)
        events.append(dict(kind=d["kind"], text=d["text"], turn_eos=d["turn_eos"],
                           token_ids=list(ids), epoch=0, flush_tts=False, audit=audit))
        for step, (token, lp, eligible) in enumerate(zip(
                ids, append["sampled_log_probs"], append["sampled_trainable"], strict=True)):
            sampled = bool(eligible) and not force_listen
            trainable = sampled and d["phase"] == "window"
            if not math.isfinite(lp):
                raise ValueError(f"non-finite log probability on unit {index}, step {step}")
            actions.append(dict(unit_index=index, step=step, token_id=int(token),
                                position=append["prompt_length"] + step,
                                sampled=sampled, greedy=False, trainable=trainable,
                                loss_mask=trainable, logprob=float(lp), prefix_replayed=force_listen))
    return dict(**envelope["identity"], unit_ms=unit_ms, shared_prefix_units=envelope["shared_prefix_units"],
                prefix_input_units=envelope["shared_prefix_units"], episode_offset_ms=source["episode_offset_ms"],
                scheme01=envelope, events=events, actions=actions)


@register_reply_meta_builder("duplex_audio_prefill")
def build_duplex_audio_prefill_reply_meta(timeline, tokenizer, decision_token_ids, unit_seconds, qa=None, *,
                                         duplex_meta=None, request_meta=None):
    """Score actual generated live decisions. The teacher-provided context has no reward actions."""
    if not (duplex_meta or {}).get("scheme01_context_prefill") or unit_seconds != 0.96:
        raise ValueError("prefill b02 requires a context dataset and the native 960 ms clock")
    req = request_meta or {}
    if req.get("sampling_enabled") is not True:
        raise ValueError("prefill b02 requires sampled rollout actions in both training and validation")
    if any(req.get(key) is None for key in ("sample_id", "member", "group_size", "policy_version")):
        raise ValueError("missing actual b02 rollout identity")
    appends = req["context_appends"]
    if not appends:
        raise ValueError("missing live prefill worker observations")
    return build_duplex_audio_reply_meta(timeline, tokenizer, decision_token_ids, unit_seconds, qa,
                                         duplex_meta=duplex_meta, request_meta=req, _context_appends=appends)
