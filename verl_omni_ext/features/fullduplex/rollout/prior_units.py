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
"""chunk context prefill（v18.6 chunked prior units）的 verl 侧客户端适配。

vllm-omni 的 chunk context prefill 通道：会话打开后、live 音频流之前，引擎按
``duplex_prior_unit_count`` 条 ``prior_unit=True`` 的合成 append 逐条注入历史
上下文（音频按 960 ms 切分、文本按引擎计划分配），每条 append 的
scheduler 预算直取 ``runtime_config["duplex_prior_unit_budgets"][j]``，worker
stage-0 按同一 ``MiniCPMO50DuplexPolicy.prior_turns_chunked_plan`` 单源重建
``state.prior_units_plan``（两端 tokenizer 相同 → 计划逐 token 对齐）。

数据集把「上一轮模型的输出文本」以 ``list[list]`` 交给 rollout（外层 = 输出
chunk 序列，内层元素 = 该 chunk 的文本片段）。本模块负责：

- :func:`coerce_prior_turns_payload` —— 把该形态归一化成 vllm-omni 的
  ``prior_turns_payload``（``[{role, text}]``）。整段上一轮输出是**一条**
  assistant 回答，归一成单个 assistant turn（chunk 间/片段间换行拼接）——
  拆成多条连续 assistant turn 会凭空注入多余的 ``<|im_end|>`` 边界。
- :func:`attach_chunked_prior_units` —— 用与引擎 worker 单源的
  ``prior_turns_chunked_plan`` 计算逐 append 预算，并把
  ``duplex_prior_units_chunked`` / ``duplex_prior_unit_budgets`` /
  ``duplex_prior_unit_count`` / ``duplex_first_append_context_tokens``
  钉进 session ``runtime_config``；driver 开会话后按它 pump ``prior_unit``
  append（见 :meth:`DuplexSessionDriver.pump_prior_units`）。

本模块**不在 import 期导入 vllm_omni**（遵守 CPU import 契约）：policy 类在
:func:`attach_chunked_prior_units` 内懒加载，纯归一化函数可离线测试。

"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def coerce_prior_turns_payload(raw: Any) -> Optional[list[dict[str, Any]]]:
    """把数据集给的上一轮模型输出文本归一化成 ``prior_turns_payload``。

    支持的输入形态（先 dict 形态后文本形态判定）：

    - ``list[dict]``：已是 wire 形态 ``[{role, text}]``（或 ``{role, audio,
      text, text_start_s, text_end_s}``，将来支持 user 音频 + assistant
      文本穿插历史）。校验角色与内容后原样透传。
    - ``list[list[str]]``：``prior_text_chunks``——外层 = 上一轮模型输出的
      chunk 序列，每个内层元素是该 chunk 的文本片段列表。整段输出 = 一条
      assistant 回答，归一成单个 assistant turn。
    - ``list[str]``：文本片段平铺列表，同上归一成单个 assistant turn。

    空/缺省返回 ``None``（不启用 chunk context prefill）。文本全为空白也
    返回 ``None``——没有可注入的内容，装了空 turn 只会让 budgets 错位。
    """
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        return None
    if isinstance(raw[0], dict):
        turns: list[dict[str, Any]] = []
        for index, entry in enumerate(raw):
            if not isinstance(entry, dict):
                raise ValueError(f"prior_turns[{index}] must be an object, got {type(entry).__name__}")
            role = entry.get("role")
            if role not in ("user", "assistant"):
                raise ValueError(f"prior_turns[{index}] role must be 'user' or 'assistant', got {role!r}")
            has_text = isinstance(entry.get("text"), str) and bool(entry["text"].strip())
            has_audio = bool(entry.get("audio") or entry.get("audio_data"))
            if not has_text and not has_audio:
                raise ValueError(f"prior_turns[{index}] turn requires text or audio")
            turns.append(dict(entry))
        return turns or None
    # 文本形态：拆成行片段 → 单条 assistant turn。
    pieces: list[str] = []
    for index, chunk in enumerate(raw):
        if isinstance(chunk, str):
            piece = chunk
        elif isinstance(chunk, (list, tuple)):
            if not all(isinstance(item, str) for item in chunk):
                raise ValueError(f"prior_text_chunks[{index}] entries must be strings")
            # chunk 内的空片段不产生空行（保持片段序列的表达，不引入多余换行）。
            piece = "\n".join(item for item in chunk if item.strip())
        else:
            raise ValueError(
                f"prior_text_chunks[{index}] must be str or list[str], got {type(chunk).__name__}"
            )
        if piece.strip():
            pieces.append(piece)
    if not pieces:
        return None
    return [{"role": "assistant", "text": "\n".join(pieces)}]


def normalize_prior_turns(
    raw: Any,
    audio_to_waveform: Any = None,
) -> Optional[list[dict[str, Any]]]:
    """把数据集的穿插历史 turns 归一化成 ``prior_turns_payload``（含音频）。

    每 turn 形态 ``{role, audio?, text?, text_start_s?, text_end_s?}``。
    *audio_to_waveform* 由调用方注入（verl 侧 ``_normalize_utterance``：
    任意音频 item → 16 kHz 单声道 float32），本层转成引擎 worker
    ``prior_audio_cache`` 消费的 wire 形态（base64 pcm_f32le + 样本数）。

    与 chunk context prefill 的三类 per-append 内容一一对应：

    - ``{role: user, audio}`` —— 纯语音 unit（listen 态无文本区）；
    - ``{role: assistant, audio, text, text_start_s?, text_end_s?}`` ——
      文本+语音：assistant turn 的 960 ms unit append 携带音频 embeds +
      该 unit 分到的文本区（时间戳窗内分派，缺省铺满整段音频）；
    - ``{role: assistant, text}`` —— 纯文本 turn（单 append，无 unit 结构）。

    口径与官方 wire 一致：user turn 带音频时忽略 text（转写文本不进 prompt；
    listen 态无文本区）；assistant 允许音频与文本同时存在。``audio_data``
    （已 base64）+ ``audio_samples`` 预编码形态直通，供数据集自行编码。

    空/缺省返回 ``None``；任何结构性错误直接 raise（预算/注入错位比崩溃贵）。
    """
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        return None
    import base64
    import numpy as np

    turns: list[dict[str, Any]] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"prior_turns[{index}] must be an object, got {type(entry).__name__}")
        role = entry.get("role")
        if role not in ("user", "assistant"):
            raise ValueError(f"prior_turns[{index}] role must be 'user' or 'assistant', got {role!r}")
        text = entry.get("text")
        text = text.strip() if isinstance(text, str) else ""
        out: dict[str, Any] = {"role": role}
        audio_item = entry.get("audio")
        if audio_item is not None:
            if not callable(audio_to_waveform):
                raise RuntimeError(
                    f"prior_turns[{index}] carries raw audio but no audio normalizer was provided"
                )
            waveform = np.asarray(audio_to_waveform(audio_item), dtype=np.float32).reshape(-1)
            if waveform.size == 0:
                raise ValueError(f"prior_turns[{index}] audio normalized to an empty waveform")
            out["audio_data"] = base64.b64encode(waveform.tobytes()).decode("ascii")
            out["audio_samples"] = int(waveform.size)
        elif isinstance(entry.get("audio_data"), str) and entry["audio_data"]:
            out["audio_data"] = entry["audio_data"]
            raw_samples = entry.get("audio_samples")
            try:
                samples = int(raw_samples)
            except (TypeError, ValueError):
                samples = 0
            if samples <= 0:
                samples = len(base64.b64decode(entry["audio_data"], validate=True)) // 4
            out["audio_samples"] = samples
        if role == "user" and "audio_data" in out:
            # 官方 wire 语义：user turn 纯音频，转写文本不进 prompt。
            text = ""
        if text:
            out["text"] = text
        for key in ("text_start_s", "text_end_s"):
            value = entry.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[key] = float(value)
        has_audio = "audio_data" in out
        if not has_audio and not out.get("text"):
            raise ValueError(f"prior_turns[{index}] turn requires audio or text")
        turns.append(out)
    return turns or None


def _ref_audio_sample_count(runtime_config: dict[str, Any]) -> int:
    """从 ``runtime_config`` 读参考音频的 PCM f32le 样本数（0 = 无 ref）。"""
    import base64 as _base64

    ref_data = runtime_config.get("ref_audio_data")
    if not isinstance(ref_data, str) or not ref_data:
        return 0
    try:
        return len(_base64.b64decode(ref_data, validate=True)) // 4
    except Exception:  # noqa: BLE001 - 解码失败按无 ref 处理，锁预算时再报
        return 0


def attach_chunked_prior_units(
    runtime_config: dict[str, Any],
    tokenizer: Any,
    instructions: Optional[str],
    initial_user_text: Optional[str],
    prior_turns_payload: list[dict[str, Any]],
    unit_state_wrap: bool = False,
) -> dict[str, Any]:
    """Plan each history append with the same policy and tokenizer as Stage 0."""
    if tokenizer is None:
        raise RuntimeError(
            "chunk context prefill requires the model tokenizer to lock prior-unit budgets; "
            "model_config.tokenizer is None"
        )
    from vllm_omni.experimental.fullduplex.minicpmo50.policy import MiniCPMO50DuplexPolicy

    ref_samples = _ref_audio_sample_count(runtime_config)
    prefix, suffix = MiniCPMO50DuplexPolicy.session_context_texts(
        instructions, ref_samples > 0, initial_user_text
    )
    try:
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    except Exception as exc:
        raise RuntimeError(
            "Cannot tokenize the chunked session-context prefix/suffix; without the exact "
            f"reserve the engine prefills pad embeddings and misaligns every position: {exc}"
        ) from exc
    ref_tokens = MiniCPMO50DuplexPolicy.audio_token_count(ref_samples) if ref_samples else 0

    def _chunked_len(text: object) -> int:
        return len(tokenizer.encode(str(text), add_special_tokens=False))

    def _prior_text_char_starts(text: object) -> list[int] | None:
        # v18.10：与 serving adapter / worker stage0 同口径的 span_fn ——
        # fast tokenizer offsets 的 token 首 char 偏移。unit_state_wrap 的
        # assistant 音频 turn 按 token 时间戳归 chunk；缺这个函数时 plan 会
        # 回退 ceil 均分，per-append 预算与 worker 注入逐 unit 错位
        # （总量相同但某条 append 多/少 1 token → KV pad 污染）。
        s = str(text)
        if not s:
            return None
        try:
            enc = tokenizer(s, add_special_tokens=False, return_offsets_mapping=True)
            starts = [int(offset[0]) for offset in enc.offset_mapping]
            if len(starts) != len(tokenizer.encode(s, add_special_tokens=False)):
                return None
            return starts
        except (TypeError, ValueError, AttributeError):
            return None

    try:
        plan = MiniCPMO50DuplexPolicy.prior_turns_chunked_plan(
            prior_turns_payload, _chunked_len, text_span_fn=_prior_text_char_starts
        )
    except Exception as exc:
        raise RuntimeError(f"prior_turns_chunked_plan failed for this sample: {exc}") from exc
    if not plan:
        raise ValueError("vllm-omni returned an empty append plan for nonempty history")
    # Stage 0 already includes each separator in the boundary count.
    keys = {"boundary", "audio", "state", "text", "tail"}
    budgets = []
    for index, descriptor in enumerate(plan):
        counts = descriptor.get("token_counts")
        if (not isinstance(counts, dict)
                or any(type(v) is not int or v < 0 for v in counts.values())
                or any(counts[k] for k in counts.keys() - keys)):
            raise ValueError(f"unsupported vllm-omni prior token budget: {counts!r}")
        budget = sum(counts.values())
        if budget <= 0:
            raise ValueError(f"empty vllm-omni prior append {index}: {counts!r}")
        budgets.append(budget)
    budgets[0] += len(prefix_ids) + ref_tokens + len(suffix_ids)
    stored_payload = [dict(turn) for turn in prior_turns_payload]
    runtime_config["prior_turns_payload"] = stored_payload
    runtime_config["duplex_prior_units_chunked"] = True
    if unit_state_wrap:
        runtime_config["duplex_unit_state_wrap"] = True
    runtime_config["duplex_prior_unit_budgets"] = budgets
    runtime_config["duplex_prior_unit_count"] = len(budgets)
    runtime_config["duplex_prior_audio_count"] = sum(descriptor["kind"] == "unit" for descriptor in plan)
    runtime_config["duplex_first_append_context_tokens"] = budgets[0]
    logger.info(
        "chunked prior units enabled: turns=%d appends=%d first_budget=%d (ref_samples=%d)",
        len(stored_payload),
        len(budgets),
        budgets[0],
        ref_samples,
    )
    return runtime_config


__all__ = [
    "coerce_prior_turns_payload",
    "normalize_prior_turns",
    "attach_chunked_prior_units",
]
