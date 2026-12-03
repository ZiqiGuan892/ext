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
上下文（音频按 1 s unit 切、文本按 unit 均分/时间戳分派），每条 append 的
scheduler 预算直取 ``runtime_config["duplex_prior_unit_budgets"][j]``，worker
stage-0 按同一 ``MiniCPMO50DuplexPolicy.prior_turns_chunked_plan`` 单源重建
``state.prior_units_plan``（两端 tokenizer 相同 → 计划逐 token 对齐）。

数据集把「上一轮模型的输出文本」以 ``list[list]`` 交给 rollout（外层 = 输出
chunk 序列，内层元素 = 该 chunk 的文本片段）。本模块负责：

- :func:`coerce_prior_turns_payload` —— 唯一校验入口。文本形态（``list[str]``
  / ``list[list]``）归一化成单条 assistant turn；已是 wire 形态的
  ``list[dict]`` 校验后直通。整段上一轮输出是**一条** assistant 回答，归一成
  单个 assistant turn（chunk 间/片段间换行拼接）——拆成多条连续 assistant
  turn 会凭空注入多余的 ``<|im_end|>`` 边界。raw audio 条目在这里是契约违约
  （fail-fast）：归一化只发生在 agent loop。
- :func:`attach_chunked_prior_units` —— 用与引擎 worker 单源的
  ``prior_turns_chunked_plan`` 计算逐 append 预算，并把
  ``duplex_prior_units_chunked`` / ``duplex_prior_unit_budgets`` /
  ``duplex_prior_unit_count`` / ``duplex_first_append_context_tokens``
  钉进 session ``runtime_config``；driver 开会话后按它 pump ``prior_unit``
  append（见 :meth:`DuplexSessionDriver.pump_prior_units`）。

本模块**不在 import 期导入 vllm_omni**（遵守 CPU import 契约）：policy 类在
:func:`attach_chunked_prior_units` 内懒加载，纯归一化函数可离线测试。

设计与 vllm-omni serving 路径的对账详见 ``docs/duplex_chunk_prior_units.md``。
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# 引擎 worker stage-0 与 serving adapter 共用的 chunked plan 单源。仅 5.0
# policy 实现了 chunked 通道（4.5 / omni4b 的 prior 上下文走一次性 context
# 注入，不在此列）。引擎进程能 import vllm_omni，懒加载失败直接 raise
# （预算算错 = KV pad 污染，比启动即炸更贵）。
_PRIOR_POLICY_PATH = "vllm_omni.experimental.fullduplex.minicpmo50.policy:MiniCPMO50DuplexPolicy"

_POLICY_CACHE: Optional[Any] = None


def _mini_cpmo50_policy() -> Any:
    """懒加载 ``MiniCPMO50DuplexPolicy``（带缓存），拿不到直接 raise。"""
    global _POLICY_CACHE
    if _POLICY_CACHE is not None:
        return _POLICY_CACHE
    import importlib

    module_name, sep, attr = _PRIOR_POLICY_PATH.partition(":")
    if not sep or not module_name or not attr:
        raise RuntimeError(f"Invalid chunked prior-unit policy path {_PRIOR_POLICY_PATH!r}")
    try:
        module = importlib.import_module(module_name)
        policy_cls = getattr(module, attr)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"Cannot resolve chunked prior-unit policy {_PRIOR_POLICY_PATH!r}; the installed "
            f"vllm-omni does not expose the chunk context prefill plan (v18.6+ required): {exc}"
        ) from exc
    for required in ("prior_turns_chunked_plan", "session_context_texts", "audio_token_count"):
        if not callable(getattr(policy_cls, required, None)):
            raise RuntimeError(f"Chunked prior-unit policy {_PRIOR_POLICY_PATH!r} is missing {required!r}.")
    _POLICY_CACHE = policy_cls
    logger.info("chunked prior-unit policy: %s", _PRIOR_POLICY_PATH)
    return policy_cls


def _prior_turn_role(entry: Any, *, index: int) -> str:
    """把一条 prior turn 校验成 ``user``/``assistant``，返回 role。"""
    if not isinstance(entry, dict):
        raise ValueError(f"prior_turns[{index}] must be an object, got {type(entry).__name__}")
    role = entry.get("role")
    if role not in ("user", "assistant"):
        raise ValueError(f"prior_turns[{index}] role must be 'user' or 'assistant', got {role!r}")
    return role


def _decode_pcm_f32le(encoded: str, *, index: int) -> Any:
    """base64 pcm_f32le → 1-D float32 ndarray；坏 wire 直接 raise。"""
    import base64

    import numpy as np

    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as exc:  # noqa: BLE001 - 坏 wire 数据必须炸
        raise ValueError(f"prior_turns[{index}] audio_data is not valid base64: {exc}") from exc
    if len(raw) % 4:
        raise ValueError(
            f"prior_turns[{index}] audio_data byte length {len(raw)} is not a multiple of 4 (pcm_f32le)"
        )
    return np.frombuffer(raw, dtype=np.float32).reshape(-1)


def _declared_samples(value: Any) -> Optional[int]:
    """解析 ``audio_samples``；缺省/不可解析返回 None（调用方按解码长度兜底）。"""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _copy_text_span(entry: dict[str, Any], out: dict[str, Any]) -> None:
    """把可选时间戳 ``text_start_s`` / ``text_end_s`` 按 float 拷进 wire turn。"""
    for key in ("text_start_s", "text_end_s"):
        value = entry.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = float(value)


def _wire_turn(
    entry: Any,
    *,
    index: int,
    audio_to_waveform: Any = None,
) -> dict[str, Any]:
    """校验单个 prior turn 并返回 wire 形态（coerce / normalize 共用的唯一实现）。

    *audio_to_waveform* 提供时按归一化模式处理 raw ``audio``（任意 item →
    16 kHz 单声道 float32 → base64 pcm_f32le）；不提供时只收 ``audio_data``，
    raw audio 直接 RuntimeError（strategy 消费端契约）。未知字段不进入 wire
    形态：引擎 policy 只读 role/text/audio_data/audio_samples/text_span。
    """
    role = _prior_turn_role(entry, index=index)
    text = entry.get("text")
    text = text.strip() if isinstance(text, str) else ""
    audio_item = entry.get("audio")
    encoded = entry.get("audio_data")
    encoded = encoded if isinstance(encoded, str) and encoded else None
    out: dict[str, Any] = {"role": role}
    if audio_item is not None and (audio_to_waveform is not None or encoded is None):
        if not callable(audio_to_waveform):
            raise RuntimeError(
                f"prior_turns[{index}] carries a raw audio item but no normalizer was provided; "
                "normalize prior turns in the agent loop (normalize_prior_turns) before they "
                "reach the wire payload"
            )
        import base64

        import numpy as np

        waveform = np.asarray(audio_to_waveform(audio_item), dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            raise ValueError(f"prior_turns[{index}] audio normalized to an empty waveform")
        out["audio_data"] = base64.b64encode(waveform.tobytes()).decode("ascii")
        out["audio_samples"] = int(waveform.size)
    elif encoded:
        samples = _declared_samples(entry.get("audio_samples"))
        if not samples or samples <= 0:
            samples = int(_decode_pcm_f32le(encoded, index=index).size)
        if samples <= 0:
            raise ValueError(f"prior_turns[{index}] audio_data decodes to an empty waveform")
        out["audio_data"] = encoded
        out["audio_samples"] = samples
    if role == "user" and "audio_data" in out:
        # 官方 wire 语义：user turn 纯音频，转写文本不进 prompt。
        text = ""
    if text:
        out["text"] = text
    _copy_text_span(entry, out)
    if "audio_data" not in out and not out.get("text"):
        raise ValueError(f"prior_turns[{index}] turn requires audio or text")
    return out


def coerce_prior_turns_payload(raw: Any) -> Optional[list[dict[str, Any]]]:
    """把数据集给的上一轮上下文归一化成 ``prior_turns_payload``（wire 形态）。

    支持的输入形态（先 dict 形态后文本形态判定）：

    - ``list[dict]``：已是 **wire** 形态 ``{role, audio_data, audio_samples,
      text?, text_start_s?, text_end_s?}``。逐 turn 校验后直通；raw ``audio``
      条目拒绝——归一化只发生在 agent loop（:func:`normalize_prior_turns`），
      这里放行会让 numpy 数组进 ``prior_turns_chunked_plan``，预算按纯文本记、
      音频静默丢失。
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
        return [_wire_turn(entry, index=index) for index, entry in enumerate(raw)] or None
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
      文本+语音：assistant turn 的 1 s unit append 携带音频 embeds +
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
    turns = [
        _wire_turn(entry, index=index, audio_to_waveform=audio_to_waveform)
        for index, entry in enumerate(raw)
    ]
    return turns or None


def attach_chunked_prior_units(
    runtime_config: dict[str, Any],
    tokenizer: Any,
    instructions: Optional[str],
    initial_user_text: Optional[str],
    prior_turns_payload: list[dict[str, Any]],
) -> dict[str, Any]:
    """把 chunk context prefill 通道所需槽位钉进 ``runtime_config``。

    与 vllm-omni ``MiniCPMO50ServingRuntimeAdapter`` 的预算推导同源（同一
    ``prior_turns_chunked_plan`` + 同一逐键求和）：

    - ``duplex_prior_unit_count`` / ``duplex_prior_unit_budgets`` —— driver
      按个数 pump、引擎 runtime 按预算建 prompt（缺失即 raise）；
    - ``duplex_prior_units_chunked = True`` —— worker stage-0 启动期据此把
      历史分成 ``prior_units_plan``、live 流不再把历史拼进首 append 的
      context；
    - ``duplex_first_append_context_tokens`` —— 首个（j==0）prior append
      的预算 = 计划 token + 会话前缀/后缀 token（该 append 在 worker 侧
      先注入 ``state.context_embeds`` 再注入 unit 体）。

    v29 wrap-only 口径（vllm-omni 7ff502e 对齐）：ref audio 不进 session
    context、不进预算（serving ``ref_sample_count 不再折算 token``），
    ``budgets[0]`` 不再加 ref_tokens；unit 无角色 opener/closer，逐 append
    求和键位 = ``boundary + audio + state + text + tail``（boundary 已含
    分隔符/opener 角色，无独立键）；``unit_state_wrap`` 开关退役。

    *tokenizer* 必须是引擎 worker 同款的 checkpoint tokenizer：预算里的
    boundary/audio/state/text/tail token 数与 worker 逐段断言逐 token
    对齐，不一致会在引擎侧 fail loud。
    """
    if tokenizer is None:
        raise RuntimeError(
            "chunk context prefill requires the model tokenizer to lock prior-unit budgets; "
            "model_config.tokenizer is None"
        )
    policy_cls = _mini_cpmo50_policy()
    prefix, suffix = policy_cls.session_context_texts(
        instructions,
        False,
        initial_user_text,
    )
    try:
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    except Exception as exc:
        raise RuntimeError(
            "Cannot tokenize the chunked session-context prefix/suffix; without the exact "
            f"reserve the engine prefills pad embeddings and misaligns every position: {exc}"
        ) from exc

    def _chunked_len(text: object) -> int:
        return len(tokenizer.encode(str(text), add_special_tokens=False))

    def _prior_text_char_starts(text: object) -> list[int] | None:
        # 与 serving adapter / worker stage0 同口径的 span_fn ——
        # fast tokenizer offsets 的 token 首 char 偏移。assistant 音频
        # turn 的文本按 token 时间戳归 chunk；缺这个函数时 plan 会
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
        plan = policy_cls.prior_turns_chunked_plan(
            prior_turns_payload,
            _chunked_len,
            text_span_fn=_prior_text_char_starts,
        )
    except Exception as exc:
        raise RuntimeError(f"prior_turns_chunked_plan failed for this sample: {exc}") from exc
    if not plan:
        logger.warning("chunked prior units produced an empty plan; skipping chunk context prefill")
        return runtime_config
    budgets: list[int] = []
    for descriptor in plan:
        counts = descriptor.get("token_counts") or {}
        # v29 wrap-only：boundary 已含分隔符/opener 角色（无独立键）。
        total = (
            int(counts.get("boundary", 0))
            + int(counts.get("audio", 0))
            + int(counts.get("state", 0))
            + int(counts.get("text", 0))
            + int(counts.get("tail", 0))
        )
        budgets.append(total)
    # 首个 prior append 在 worker 侧先注入整份会话 context 再注入 unit 体，
    # 预算含前缀 + 后缀（adapter 同款相加）；ref 不折算 token（不进 context）。
    budgets[0] += len(prefix_ids) + len(suffix_ids)
    stored_payload = [dict(turn) for turn in prior_turns_payload]
    runtime_config["prior_turns_payload"] = stored_payload
    runtime_config["duplex_prior_units_chunked"] = True
    runtime_config["duplex_prior_unit_budgets"] = budgets
    runtime_config["duplex_prior_unit_count"] = len(budgets)
    # 引擎 embed cache 的 live unit index 必须从 0 开始；audio_chunk_idx 在
    # prior 泵后已累加到 prior 音频 unit 数，缓存写入侧要减掉这个偏移。
    runtime_config["duplex_prior_audio_count"] = sum(
        1 for descriptor in plan if descriptor.get("kind") == "unit"
    )
    runtime_config["duplex_first_append_context_tokens"] = budgets[0]
    logger.info(
        "chunked prior units enabled: turns=%d appends=%d first_budget=%d",
        len(stored_payload),
        len(budgets),
        budgets[0],
    )
    return runtime_config


def prior_audio_clips(
    prior_turns_payload: Optional[list[dict[str, Any]]],
    *,
    unit_samples: int = 15360,
) -> list[Any]:
    """把 prior payload 的每段历史音频切成引擎同款 960 ms unit clip。

    训练侧 ``multi_modal_data["audios"]`` 必须与 prompt 里 prior 音频 span 一一
    对应。引擎 prior plan 的切分是 ``audio_slice = [i*15360, min((i+1)*15360,
    samples)]`` + 尾片补零（policy / stage0 单源），这里完全同构；顺序 = payload
    的 turn 顺序、turn 内 unit 顺序（纯文本 turn 无 audio item）。返回 1-D
    float32 numpy 数组列表（未转 tensor）。

    默认 15360 = v29 训练网格（960 ms × 16 kHz）；调用方应显式传
    ``unit_samples=unit_samples``（rollout.duplex.unit_ms 同源），不要用 16000。
    """
    if not prior_turns_payload:
        return []
    import numpy as np

    unit = int(unit_samples)
    if unit <= 0:
        raise ValueError(f"prior_audio_clips requires positive unit_samples, got {unit_samples}")
    clips: list[Any] = []
    for index, turn in enumerate(prior_turns_payload):
        if not isinstance(turn, dict):
            raise ValueError(f"prior_turns[{index}] must be an object, got {type(turn).__name__}")
        encoded = turn.get("audio_data")
        if not isinstance(encoded, str) or not encoded:
            continue
        waveform = _decode_pcm_f32le(encoded, index=index)
        samples = _declared_samples(turn.get("audio_samples"))
        if samples is None:
            samples = int(waveform.size)
        if samples < 0 or samples > waveform.size:
            raise ValueError(
                f"prior_turns[{index}] audio_samples {samples} is outside decoded waveform "
                f"({waveform.size} samples)"
            )
        waveform = waveform[:samples]
        count = max(1, -(-samples // unit))
        for unit_index in range(count):
            start = unit_index * unit
            clip = waveform[start : start + unit]
            if clip.size < unit:
                clip = np.pad(clip, (0, unit - clip.size))
            clips.append(np.ascontiguousarray(clip, dtype=np.float32))
    return clips


def normalize_prompt_audio_spans(
    token_ids: list[int],
    *,
    audio_start_token_id: int,
    audio_end_token_id: int,
    placeholder_token_id: int,
) -> tuple[list[int], list[int]]:
    """把引擎 prompt 里的音频 span 内部统一成训练 processor 的占位符。

    引擎 context 的 ref audio 槽由 ``<unit>`` 占位、prior unit body 由
    ``<|audio|>`` 占位；训练 ``HuanyuProcessor.build_multi_modal_inputs`` 的
    ``find_audio_bounds`` 只认同一种 placeholder（``<unk>``）。本函数扫描整个
    prompt，把每个音频 span 的内部 token 全替换成 *placeholder_token_id*，并返回
    span 长度列表，供调用方与 ``multi_modal_data["audios"]`` 逐项对账。

    v18.6b 非 wrap 的 prior 模板会在每个 1 s unit 的音频 span 外再套一层 chat
    audio wrapper（``<|audio_start|> ... <unit><|audio_start|> embeds
    <|audio_end|> ... <|audio_end|>``；assistant 变体只补 closer end）。引擎把
    wrapper 的 marker 当普通文本 embedding，只有内部 unit span 是音频，因此这里
    按「是否含嵌套 start」区分：含嵌套的 span 是 wrapper（原样保留），不含嵌套的
    span 是音频（内部整体替换）。unmatched end 与 wrapper 一样按文本保留；
    placeholder span 内出现嵌套 start 仍然 raise。

    任何结构性异常（placeholder span 嵌套 / 未闭合 / ``audio_end`` 先出现且无
    wrapper）直接 raise：span 错一位就代表训练序列与引擎不是同一条，静默修比崩贵。

    与 ``audio_alignment._placeholder_spans`` 的分工（**不要合并这两套扫描**）：
    本函数跑在 **engine 域**（音频 span 内部是 ``<unit>`` / ``<|audio|>``，不是
    训练 placeholder），因此按「非嵌套、非空」判音频；训练域的
    ``_placeholder_spans`` / ``find_audio_bounds`` 按「内部全是训练 placeholder」
    判音频，用于替换后的最终训练 prompt。两套只在训练域 prompt 上结论相同
    （``verl_omni_ext/models/qwen3_6_huanyu/tests/test_audio_alignment_on_cpu.py``
    有交叉用例），engine 域的 ref 槽只有本函数能处理。
    """
    if audio_start_token_id < 0 or audio_end_token_id < 0 or placeholder_token_id < 0:
        raise ValueError(
            "normalize_prompt_audio_spans requires resolved audio_start/audio_end/placeholder ids; "
            f"got start={audio_start_token_id}, end={audio_end_token_id}, placeholder={placeholder_token_id}"
        )
    out: list[int] = []
    spans: list[int] = []
    # frame: [interior_len, has_nested_start]
    stack: list[list[int]] = []

    def _close(frame: list[int]) -> None:
        interior_len, has_nested = int(frame[0]), bool(frame[1])
        if interior_len == 0 or has_nested:
            return
        out[-interior_len:] = [placeholder_token_id] * interior_len
        spans.append(interior_len)

    for token in token_ids:
        token = int(token)
        if token == audio_start_token_id:
            if stack:
                # 外层 wrapper 允许包含多个内层 unit span；一旦出现嵌套 start，
                # 该外层即判定为结构性 wrapper（不替换内部 token）。
                stack[-1][1] = 1
            stack.append([0, 0])
            out.append(token)
        elif token == audio_end_token_id:
            if not stack:
                # v18.6b assistant closer：引擎把它当文本喂入，这里保持原样。
                # 但音频 span 之前出现的孤立 end 仍视为坏 prompt。
                if not spans:
                    raise ValueError("prompt audio span has audio_end without audio_start")
                out.append(token)
                continue
            frame = stack.pop()
            _close(frame)
            out.append(token)
        else:
            if stack:
                stack[-1][0] = int(stack[-1][0]) + 1
            out.append(token)
    if stack:
        raise ValueError("prompt audio span is not closed")
    return out, spans


def _recover_unmarked_audio_runs(
    token_ids: list[int],
    expected: list[int],
    *,
    start: int,
    placeholder_token_id: int,
) -> Optional[tuple[list[int], list[int]]]:
    """把没有 start/end、只保留 unit body run 的 prior 快照归一成训练形态。

    B800 prior append 的引擎 token 形态是 ``unit body``：一段连续同值 token，
    没有 chat wrapper。按 ``expected`` 的 clip token 数逐段匹配；只有全部命中
    才替换为训练 placeholder，否则返回 None 走原 fail-fast。
    """
    if not expected:
        return None
    out = [int(token) for token in token_ids]
    spans: list[int] = []
    index = 0
    cursor = max(0, int(start))
    while cursor < len(out) and index < len(expected):
        end = cursor + 1
        while end < len(out) and out[end] == out[cursor]:
            end += 1
        run_len = end - cursor
        if run_len == int(expected[index]):
            out[cursor:end] = [int(placeholder_token_id)] * run_len
            spans.append(run_len)
            index += 1
        cursor = end
    if index != len(expected):
        return None
    return out, spans


def _validate_unit_frame_sequence(
    token_ids: list[int],
    *,
    unit_token_id: Optional[int],
    unit_end_token_id: Optional[int],
    audio_start_token_id: int,
    boundary_token_ids: Any = (),
) -> None:
    """校验 prompt 的 unit frame 闭合，错误时直接 fail-fast。

    这是 GDN streaming actor ``derive_segments`` 的同一不变式：第一个 unit
    可以没有前置 ``</unit>``，之后每个 ``<unit><|audio_start|>`` 前必须是
    ``</unit>``，或者引擎 prior 历史使用的显式 ``<|chunk_eos|>`` /
    ``<|turn_eos|>`` 边界（``boundary_token_ids``）。这里不补 token，只把
    越界位置和原始窗口打出来，避免训练侧静默改变引擎采样条件。
    """
    if unit_token_id is None or unit_end_token_id is None:
        return
    boundaries = {int(token) for token in boundary_token_ids} if boundary_token_ids else set()
    frames = [
        index
        for index in range(len(token_ids) - 1)
        if token_ids[index] == int(unit_token_id)
        and token_ids[index + 1] == int(audio_start_token_id)
    ]
    for ordinal, position in enumerate(frames):
        if ordinal == 0:
            continue
        if position > 0 and (
            token_ids[position - 1] == int(unit_end_token_id)
            or token_ids[position - 1] in boundaries
        ):
            continue
        previous = position - 1
        window_start = max(0, previous - 6)
        window_end = min(len(token_ids), position + 3)
        raise RuntimeError(
            "duplex chunk context prefill: prompt unit frame is not closed before "
            f"frame #{ordinal} at token {position}: expected {int(unit_end_token_id)} "
            f"before {int(unit_token_id)}, got "
            f"{token_ids[previous] if previous >= 0 else None}; "
            f"window={token_ids[window_start:window_end]}. "
            "Refusing to train on a sequence that GDN streaming cannot frame; "
            "fix the prior snapshot/append boundary instead of repairing tokens here."
        )


def assemble_training_prompt_ids(
    prior_token_ids: list[int],
    *,
    baseline_prompt_ids: list[int],
    ref_tokens: int = 0,
    prior_audio_token_counts: Any = (),
    audio_start_token_id: int,
    audio_end_token_id: int,
    placeholder_token_id: int,
    prior_prompt_tokens: int = 0,
    unit_token_id: Optional[int] = None,
    unit_end_token_id: Optional[int] = None,
    boundary_token_ids: Any = (),
) -> tuple[list[int], list[int]]:
    """把引擎 prior prompt 快照校验并转成训练 prompt token ids。

    输入是 pump 期间采集的引擎真实 token（``DuplexSessionResult.prior_token_ids``，
    j==0 段以 session context 开头）。本函数**不重建 token 序列**：引擎快照即
    真值，训练侧自行重建等于复刻引擎模板（漂移入口）。「assemble」由三步完成：

    1. 音频 span 内部统一成训练 processor 的 placeholder（引擎 ref 槽是 `<unit>`、
       unit body 是 `<|audio|>`）——这是唯一的实质变换（marker 翻译，长度不变）；
    2. 校验快照前缀逐 token 等于 agent loop 构造的 baseline session context
       —— ref 来源/裁剪、tokenizer、快照形态任一处不同都在这里炸；
    3. 校验 prompt 内音频 span 长度列表 == ``[ref_tokens?] + prior 1s clip tokens``，
       保证 ``multi_modal_data["audios"]`` 与 span 一一对应。

    返回 ``(training_prompt_ids, span_lengths)``。
    """
    mapped, spans = normalize_prompt_audio_spans(
        prior_token_ids,
        audio_start_token_id=audio_start_token_id,
        audio_end_token_id=audio_end_token_id,
        placeholder_token_id=placeholder_token_id,
    )
    baseline = [int(token) for token in baseline_prompt_ids]
    context_len = len(baseline)
    if len(mapped) < context_len or mapped[:context_len] != baseline:
        # NPU thinker-only 的 RequestOutput.prompt_token_ids 只含 append 体
        # （session context 在 stage0 内部注入 KV，不在请求 prompt 里）；
        # 若总长正好是 prior 预算总和，说明缺的只是 context，补回 baseline
        # 后音频 span 仍按引擎快照校验。context 真的不一致时长度会超出预算，
        # 仍 fail-fast。
        if 0 < prior_prompt_tokens and len(mapped) <= prior_prompt_tokens:
            logger.debug(
                "duplex chunk context prefill: engine snapshot omits session context "
                "(%d <= prior budget %d); prepending the agent-loop baseline context",
                len(mapped), prior_prompt_tokens,
            )
            mapped = baseline + mapped
        else:
            raise RuntimeError(
                "duplex chunk context prefill: engine prompt snapshot does not start with the "
                f"training session context (engine={len(mapped)} tokens, context={context_len}). "
                "The engine context and the agent-loop context disagree (ref audio source/trim, "
                "tokenizer, or snapshot format); refusing to train on a shifted sequence."
            )
    expected = ([int(ref_tokens)] if int(ref_tokens) > 0 else []) + [
        int(count) for count in prior_audio_token_counts
    ]
    if spans != expected:
        prior_start = context_len if mapped[:context_len] == baseline else 0
        recovered = _recover_unmarked_audio_runs(
            mapped,
            expected,
            start=prior_start,
            placeholder_token_id=placeholder_token_id,
        )
        if recovered is not None:
            mapped, spans = recovered
    if spans != expected:
        raise RuntimeError(
            "duplex chunk context prefill: training prompt audio spans "
            f"{spans} != expected [ref?] + prior clips {expected}. The engine session context "
            "and the training prompt disagree (ref audio source/trim or prior audio slicing "
            "mismatch); refusing to train on a shifted sequence."
        )
    _validate_unit_frame_sequence(
        mapped,
        unit_token_id=unit_token_id,
        unit_end_token_id=unit_end_token_id,
        audio_start_token_id=int(audio_start_token_id),
        boundary_token_ids=boundary_token_ids,
    )
    return mapped, spans


__all__ = [
    "coerce_prior_turns_payload",
    "normalize_prior_turns",
    "attach_chunked_prior_units",
    "prior_audio_clips",
    "normalize_prompt_audio_spans",
    "assemble_training_prompt_ids",
]
