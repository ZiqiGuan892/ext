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
"""双工 rollout 上手用的观测 reward：打印 rollout，不打真分。

duplex rollout 自己的报告（per-unit listen/speak 时间线、解码文本、logprob
统计）通过 ``extra_info`` 走到这里——reward function 是训练器里 rollout 结果和样本
ground truth 第一次相遇的地方。score 仍是占位值（模型有没有说话）；本模块存在的
意义是让真实 verl run 能像 smoke 脚本一样被阅读，不必再开一条进 worker 的调试
通路。

配置（recipe）：
  reward:
    custom_reward_function:
      path: verl_omni_ext/features/fullduplex/rollout/duplex_rollout_report.py
      name: compute_score
"""

import json
import logging

logger = logging.getLogger(__name__)


def _timeline_report(timeline: list[dict]) -> dict:
    speech_rows = [row for row in timeline if row.get("is_speech")]
    onset = next((row.get("unit_idx") for row in speech_rows), None)
    return {
        "units": len(timeline),
        "speech_units": len(speech_rows),
        "speak_during_speech": sum(1 for row in speech_rows if row.get("decision") == "speak"),
        "listen_during_speech": sum(1 for row in speech_rows if row.get("decision") == "listen"),
        "onset": onset,
    }


def compute_score(solution_str: str, ground_truth: str, extra_info: dict | None = None, **kwargs) -> dict:
    """打印一条 duplex rollout 与其 ground truth 的对照；返回占位分。"""
    extra = dict(extra_info or {})
    timeline = extra.get("duplex_timeline") or []
    duplex_text = extra.get("duplex_text") or ""
    log_probs = extra.get("old_log_probs")
    label = "[%-16s]" % "duplex-rollout"

    logger.info(
        "%s interaction=%s user=%s duration=%.1fs",
        label,
        extra.get("interaction_id"),
        extra.get("user_speaker"),
        float(extra.get("duration_s", -1.0)),
    )
    stats = _timeline_report(timeline)
    logger.info(
        "%s units=%d speech_units=%d speak_during_speech=%d listen_during_speech=%d onset=%s "
        "stop_distance=%s truncated=%s",
        label,
        stats["units"],
        stats["speech_units"],
        stats["speak_during_speech"],
        stats["listen_during_speech"],
        stats["onset"],
        extra.get("duplex_stop_distance"),
        extra.get("duplex_max_units_truncated"),
    )
    total = 0
    for row in timeline:
        new_tokens = int(row.get("new_tokens") or 0)
        total += new_tokens
        logger.info(
            "%s   unit=%03d speech=%d decision=%-7s new_tokens=%2d total=%d in_text=%r out_text=%r",
            label,
            int(row.get("unit_idx", -1)),
            int(bool(row.get("is_speech"))),
            row.get("decision") or "none",
            new_tokens,
            total,
            row.get("in_text"),
            row.get("out_text"),
        )
    logger.info("%s text=%r", label, duplex_text)
    reply_meta = extra.get("reply_meta")
    logger.info(
        "%s reply_meta=%s",
        label,
        json.dumps(reply_meta, ensure_ascii=False) if reply_meta is not None else "absent",
    )
    logger.info("%s response=%r", label, solution_str)
    if log_probs:
        values = [float(v) for v in log_probs]
        logger.info(
            "%s logprob: n=%d mean=%.4f min=%.4f max=%.4f zeros=%d",
            label,
            len(values),
            sum(values) / len(values),
            min(values),
            max(values),
            sum(1 for v in values if v == 0.0),
        )
    else:
        logger.info("%s logprob: absent", label)
    logger.info("%s user_text=%r", label, extra.get("user_text"))
    logger.info("%s ground_truth=%r", label, ground_truth)

    spoke = bool(duplex_text.strip())
    # val 聚合会把每个 extra key 平均，所以不存在的值必须整键省略，不能带 None。
    stop_distance = extra.get("duplex_stop_distance")
    payload = {
        "score": 1.0 if spoke else 0.0,
        "duplex_text": duplex_text,
        "duplex_timeline": json.dumps(timeline),
        "duplex_stop_distance": -1 if stop_distance is None else stop_distance,
        "duplex_max_units_truncated": extra.get("duplex_max_units_truncated"),
        "has_old_log_probs": extra.get("has_old_log_probs"),
    }
    return {key: value for key, value in payload.items() if value is not None}
