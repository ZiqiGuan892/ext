"""把逐轨迹的 reward 诊断追加到 trainer 的 dump 目录。

rollout 与 validation 轨迹分别写 ``trainer.rollout_data_dir`` /
``trainer.validation_data_dir``，文件名带 pid 防多 worker 互覆；目录未配置时
不落盘。写盘异常只打印，不影响训练。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_TIMELINE_FIELDS = (
    "unit_idx",
    "phase",
    "is_speech",
    "decision",
    "new_tokens",
    "turn_eos",
    "start_ms",
    "end_ms",
    "cumulative_token_count",
    "in_text",
    "out_text",
)


def enrich_timeline(timeline: Any, reply_meta: Any = None, *, unit_ms: float | None = None) -> list[dict[str, Any]]:
    """把 reply_meta 决策的 phase / turn_eos / start_ms / end_ms 灌进 timeline 行。

    ``stop_unit``（``context_flush`` 段的分界）由 reply_meta 构建器的
    TurnStopController 回放才能确定，strategy 发射 timeline 时还未知；因此 phase
    只能在 dump 时按 ``reply_meta[0].scheme01.trajectory.decisions`` 与 unit_idx
    join 得到。``decision_time_ms`` 既是决策时钟（``(u+1)*unit_ms`` 及 lookahead），
    ``start_ms`` 直接复用；``end_ms = start_ms + unit_ms``。

    无 reply_meta 或 decisions 缺失时原样返回（phase 等字段不出现），不报错。
    """
    rows: list[dict[str, Any]] = []
    decisions_by_unit: dict[int, dict[str, Any]] = {}
    effective_unit_ms = unit_ms
    for record in reply_meta or []:
        if not isinstance(record, dict):
            continue
        if effective_unit_ms is None:
            candidate = record.get("unit_ms")
            if isinstance(candidate, (int, float)) and candidate > 0:
                effective_unit_ms = float(candidate)
        scheme01 = record.get("scheme01")
        trajectory = scheme01.get("trajectory") if isinstance(scheme01, dict) else None
        for decision in (trajectory or {}).get("decisions") or []:
            if not isinstance(decision, dict):
                continue
            unit = decision.get("unit_index")
            if isinstance(unit, int) and unit >= 0:
                decisions_by_unit[unit] = decision
    for row in timeline or []:
        out = dict(row) if isinstance(row, dict) else dict(row.as_dict()) if hasattr(row, "as_dict") else {}
        unit = out.get("unit_idx")
        decision = decisions_by_unit.get(int(unit)) if isinstance(unit, int) else None
        if decision is not None:
            if decision.get("phase") is not None:
                out["phase"] = decision["phase"]
            if decision.get("turn_eos") is not None:
                out["turn_eos"] = bool(decision["turn_eos"])
            start = decision.get("decision_time_ms")
            if isinstance(start, (int, float)) and start >= 0:
                out["start_ms"] = int(round(start))
                if effective_unit_ms:
                    out["end_ms"] = out["start_ms"] + int(round(effective_unit_ms))
        rows.append(out)
    return rows


def reply_meta_header(reply_meta: Any) -> dict[str, Any]:
    """把 reply_meta[0] 的剪切时间 / 共享前缀 / 停边界提到 dump 行顶层。

    这些字段在 reply_meta 里已是结构化携带（``episode_offset_ms`` /
    ``shared_prefix_units`` 顶层 + ``scheme01.stop_unit`` 嵌套），这里是它们的
    轨迹行投影，方便人工分析时不解包 reply_meta 直接肉眼对照。
    """
    first = next((r for r in reply_meta or [] if isinstance(r, dict)), None)
    if first is None:
        return {}
    scheme01 = first.get("scheme01")
    header = {}
    for key in ("episode_offset_ms", "shared_prefix_units"):
        value = first.get(key)
        if isinstance(value, (int, float)):
            header[key] = int(value)
    stop_unit = scheme01.get("stop_unit") if isinstance(scheme01, dict) else None
    if isinstance(stop_unit, int):
        header["stop_unit"] = stop_unit
    return header


def _data_dir(config: Any, validate: bool) -> str | None:
    """按 rollout / validation 取 trainer 的 dump 根目录。"""
    trainer = config.get("trainer") if hasattr(config, "get") else getattr(config, "trainer", None)
    if trainer is None:
        return None
    key = "validation_data_dir" if validate else "rollout_data_dir"
    value = trainer.get(key) if hasattr(trainer, "get") else getattr(trainer, key, None)
    return str(value) if value else None


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def project_timeline(timeline: Any, fields: tuple[str, ...] = DEFAULT_TIMELINE_FIELDS) -> list[dict[str, Any]]:
    """只保留轨迹行里的文本与 unit 序号，丢弃 token / logprob 等大数据字段。"""
    return [{key: row.get(key) for key in fields} for row in (timeline or [])]


def dump_trajectory(config: Any, row: dict[str, Any], *, validate: bool, name: str = "trajectory") -> None:
    """把一条轨迹 row 追加到 ``<name>_<rollout|validation>_<pid>.jsonl``。"""
    try:
        root = _data_dir(config, validate)
        if not root:
            return
        directory = Path(root)
        directory.mkdir(parents=True, exist_ok=True)
        mode = "validation" if validate else "rollout"
        path = directory / ("%s_%s_%d.jsonl" % (name, mode, os.getpid()))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
    except Exception as exc:  # dump 永不打断训练
        logger.warning("[trajectory_dump] failed: %r", exc)
