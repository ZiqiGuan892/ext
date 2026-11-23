"""Streaming Omni 风格的逐 unit 训练序列拼接。

参考实现（``verl-streaming-omni-submit`` 的 ``ToolAgentLoop._run_streaming``）在
rollout 时维护一条不断增长的 token 流：

    context (prompt, 无梯度)
      + [unit0_input(mask=0) + unit0_output(mask=1)]
      + [unit1_input(mask=0) + unit1_output(mask=1)]
      + ...

其中 ``unit*_input`` 是环境/用户观察（音频 unit、视频帧等），``unit*_output``
是模型生成的 stage-0 token。训练侧按 ``response_mask`` 切出 prompt / response，
只有 mask=1 的生成 token 参与策略梯度。

本模块把同一套拼接语义落到双工音频路径上：

- prompt  = system 上下文（+ ref audio）
- response = 每个 unit 的 ``</unit><unit> + 音频 span``（mask=0）
             + 该 unit 新生成的 token（mask=1）

音频 span 使用训练 processor 已支持的 ``<|audio_start|> + <unk>×n +
<|audio_end|>`` 形式，因此 ``HuanyuProcessor.build_multi_modal_inputs`` 可以直接
按 span 绑定对应 unit 的音频特征。unit 帧 ``</unit><unit>`` 与引擎的日期格式
对齐；音频占位符数量由与 ``audio_chunking.py`` 相同的公式计算，1 s = 12 token。

注意：这是“训练侧可绑定”的近似；引擎 stage-0 的音频占位符是 ``<|audio|>``、
ref audio 用 ``<unit>`` 占位。要做到逐 token 字节级 parity，还需要 processor /
forward 支持引擎占位符的绑定（见 ``docs`` / 后续工作）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

_DEFAULT_INSTRUCTIONS = "Streaming Omni Conversation."


def _token_id(tokenizer: Any, token: str) -> Optional[int]:
    """解析单 token id；不可用返回 None。"""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(convert):
        return None
    value = convert(token)
    if isinstance(value, list):
        value = value[0] if len(value) == 1 else None
    try:
        token_id = int(value) if value is not None else -1
    except (TypeError, ValueError):
        return None
    unk = getattr(tokenizer, "unk_token_id", None)
    if token_id < 0 or (unk is not None and token_id == unk):
        return None
    return token_id


def _optional_token_id(tokenizer: Any, token: str, fallback: Optional[int]) -> int:
    """优先按 token 字符串解析，失败用 fallback（processor 属性）。"""
    parsed = _token_id(tokenizer, token)
    if parsed is not None:
        return parsed
    if isinstance(fallback, int) and fallback >= 0:
        return fallback
    raise ValueError(
        f"duplex streaming assembly: token {token!r} is not in the tokenizer vocabulary "
        "and the processor has no valid fallback id"
    )


def _control_token_id(tokenizer, token):
    # Legacy/synthetic callers do not require these controls; exact mode
    # validates their presence explicitly after resolving the token contract.
    try:
        return _optional_token_id(tokenizer, token, -1)
    except ValueError:
        return -1


@dataclass(frozen=True)
class DuplexTokenIds:
    """拼接所需的特殊 token id。"""

    unit: int
    unit_end: int
    audio_start: int
    audio_end: int
    audio_placeholder: int
    listen: int
    speak: int = -1
    chunk_eos: int = -1
    turn_eos: int = -1

    @classmethod
    def resolve(cls, tokenizer: Any, processor: Any = None) -> "DuplexTokenIds":
        audio_start_fallback = getattr(processor, "audio_start_token_id", -1) if processor is not None else -1
        audio_end_fallback = getattr(processor, "audio_end_token_id", -1) if processor is not None else -1
        placeholder_fallback = (
            getattr(processor, "audio_placeholder_token_id", -1) if processor is not None else -1
        )
        # HuanyuProcessor 的 placeholder 是 <unk>；若 tokenizer 里 <unk> 恰好是
        # unk_token_id，_token_id 会判失败，用 processor 的同名属性兜底。
        placeholder = _optional_token_id(tokenizer, "<unk>", placeholder_fallback)
        return cls(
            unit=_optional_token_id(tokenizer, "<unit>", -1),
            unit_end=_optional_token_id(tokenizer, "</unit>", -1),
            audio_start=_optional_token_id(tokenizer, "<|audio_start|>", audio_start_fallback),
            audio_end=_optional_token_id(tokenizer, "<|audio_end|>", audio_end_fallback),
            audio_placeholder=placeholder,
            listen=_optional_token_id(tokenizer, "<|listen|>", -1),
            speak=_control_token_id(tokenizer, "<|speak|>"),
            chunk_eos=_control_token_id(tokenizer, "<|chunk_eos|>"),
            turn_eos=_control_token_id(tokenizer, "<|turn_eos|>"),
        )


def audio_token_count(
    num_samples: int,
    *,
    sampling_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    encoder_downsample: int = 4,
    projector_downsample: int = 2,
    chunk_seconds: float = 30.0,
) -> int:
    """与 ``qwen3_6_huanyu/audio_chunking.py`` 同构的音频 token 数。

    该公式不能 drift：训练 processor 会按同样的 chunk 规则生成 ``<unk>`` 占位符，
    数量不一致时 ``find_audio_bounds`` / forward 会直接报错或错位。
    """
    if num_samples <= 0:
        return 0
    limit = max(1, int(sampling_rate * chunk_seconds))
    total = 0
    for offset in range(0, int(num_samples), limit):
        original = min(limit, int(num_samples) - offset)
        frames = (original - n_fft) // hop_length + 1
        tokens = ((frames + encoder_downsample - 1) // encoder_downsample) // projector_downsample
        if frames < 1 or tokens < 1:
            target = n_fft + (encoder_downsample * projector_downsample - 1) * hop_length
            frames = (target - n_fft) // hop_length + 1
            tokens = ((frames + encoder_downsample - 1) // encoder_downsample) // projector_downsample
        total += max(0, tokens)
    return total


def _session_context_texts(
    instructions: Optional[str],
    has_ref_audio: bool,
    initial_user_text: Optional[str],
) -> tuple[str, str]:
    """与 engine policy 的 session context 文本一致；解析失败时用同构 fallback。

    fallback 逐字对齐 ``MiniCPMO50DuplexPolicy.session_context_texts``，避免 CPU /
    无 vllm 环境 import 失败时 prompt 文本发生静默变化。
    """
    try:
        from .rollout.policy import resolve_duplex_policy

        policy = resolve_duplex_policy()
        return policy.session_context_texts(instructions, has_ref_audio, initial_user_text)
    except Exception as exc:  # noqa: BLE001 - fallback 是显式同构实现
        logger.debug("duplex streaming assembly: policy context unavailable, using fallback: %s", exc)

    system_prompt = instructions if isinstance(instructions, str) and instructions else _DEFAULT_INSTRUCTIONS
    prefix = f"<|im_start|>system\n{system_prompt}"
    suffix = "<|im_end|>"
    if has_ref_audio:
        prefix += "\n<|audio_start|>"
        suffix = "<|audio_end|>" + suffix
    if isinstance(initial_user_text, str) and initial_user_text:
        suffix += f"\n<|im_start|>user\n{initial_user_text}<|im_end|>\n<|im_start|>assistant\n"
    return prefix, suffix


def _trim_ref_audio(ref_audio: Any, samples_per_token: int = 1600) -> Any:
    """裁到整数个池化音频帧，与 ``attach_native_ref_audio`` 的引擎侧语义一致。"""
    try:
        import numpy as np

        waveform = np.ascontiguousarray(np.asarray(ref_audio, dtype=np.float32).reshape(-1))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"ref_audio must be a 1-D float waveform: {exc}") from exc
    usable = (int(waveform.size) // samples_per_token) * samples_per_token
    return waveform[:usable] if usable else waveform


def build_system_prompt_ids(
    tokenizer: Any,
    *,
    instructions: Optional[str],
    ref_audio: Any = None,
    initial_user_text: Optional[str] = None,
    token_ids: Optional[DuplexTokenIds] = None,
) -> tuple[list[int], Optional[Any], int]:
    """构造 prompt：system 文本 + 可选 ref audio span。

    Returns:
        ``(prompt_ids, trimmed_ref_audio, ref_audio_tokens)``。没有 ref 时后两者
        为 ``None/0``。
    """
    ids = token_ids
    if ids is None:
        # 只有 ref audio 时才需要 placeholder；没有 ref 时避免强制解析 token。
        ids = DuplexTokenIds.resolve(tokenizer)
    trimmed_ref = _trim_ref_audio(ref_audio) if ref_audio is not None else None
    # 空波形等价于“没有参考音色”：engine 侧也不会注入 ref span。必须在
    # 生成 prefix/suffix 之前决定 has_ref，避免留下空的 audio_start/end。
    has_ref = trimmed_ref is not None and int(trimmed_ref.size) > 0
    if not has_ref:
        trimmed_ref = None
    prefix, suffix = _session_context_texts(instructions, has_ref, initial_user_text)
    prompt_ids = list(tokenizer.encode(prefix, add_special_tokens=False))
    ref_tokens = audio_token_count(len(trimmed_ref)) if has_ref else 0
    if has_ref:
        prompt_ids.extend([ids.audio_placeholder] * ref_tokens)
    prompt_ids.extend(tokenizer.encode(suffix, add_special_tokens=False))
    return prompt_ids, trimmed_ref, ref_tokens


def build_unit_input_ids(
    token_ids: DuplexTokenIds,
    *,
    unit_index: int,
    audio_tokens: int,
    include_unit_frames: bool = True,
) -> list[int]:
    """一个 unit 的观察 token：unit 帧 + 音频 span（mask=0）。

    引擎侧第 0 个 unit 以 ``<unit>`` 开头，后续 unit 以 ``</unit><unit>``
    开头；这里保持一致。音频 span 使用训练 processor 的
    ``<|audio_start|> + <unk>×n + <|audio_end|>``。
    """
    parts: list[int] = []
    if include_unit_frames:
        if unit_index > 0:
            parts.append(token_ids.unit_end)
        parts.append(token_ids.unit)
    if audio_tokens < 0:
        raise ValueError(f"audio_tokens must be non-negative, got {audio_tokens}")
    parts.append(token_ids.audio_start)
    parts.extend([token_ids.audio_placeholder] * int(audio_tokens))
    parts.append(token_ids.audio_end)
    return parts


def _unit_audio(waveform: Any, unit_index: int, unit_samples: int) -> Any:
    """取第 unit_index 个 1 s 音频；尾部不足补零（与 engine ``_unitize_waveform`` 一致）。"""
    import numpy as np

    array = np.ascontiguousarray(np.asarray(waveform, dtype=np.float32).reshape(-1))
    start = int(unit_index) * int(unit_samples)
    if start >= array.size:
        raise IndexError(
            f"duplex streaming assembly: unit {unit_index} starts at {start}, "
            f"but waveform has only {array.size} samples"
        )
    unit = array[start : start + int(unit_samples)]
    if unit.size < unit_samples:
        unit = np.pad(unit, (0, int(unit_samples) - unit.size))
    return np.ascontiguousarray(unit, dtype=np.float32)


@dataclass
class StreamingAssemblyResult:
    """逐 unit 拼接结果；字段与 ``AgentLoopOutput`` 直接对接。"""

    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: Optional[list[float]]
    audios: list[Any]
    kept_timeline: list[dict[str, Any]] = field(default_factory=list)
    kept_units: int = 0
    truncated: bool = False
    required_response_length: int = 0
    ref_audio_tokens: int = 0


def _group_audio(waveform: Any, group_start: int, count: int, unit_samples: int) -> Any:
    """把连续 ``count`` 个 1 s unit 合成一个音频 clip（末尾补零）。

    组模式用于降低 audio span / encoder chunk 数量；组越大，训练时组内
    unit 之间的“未来音频”可见性越强，因此默认 group=1 保持逐 unit 精确。
    """
    import numpy as np

    array = np.ascontiguousarray(np.asarray(waveform, dtype=np.float32).reshape(-1))
    start = int(group_start) * int(unit_samples)
    target = int(count) * int(unit_samples)
    if start >= array.size:
        raise IndexError(
            f"duplex streaming assembly: group {group_start} starts at {start}, "
            f"but waveform has only {array.size} samples"
        )
    clip = array[start : start + target]
    if clip.size < target:
        clip = np.pad(clip, (0, target - clip.size))
    return np.ascontiguousarray(clip, dtype=np.float32)


def _normalize_engine_observation(
    tokens: Sequence[int],
    token_ids: DuplexTokenIds,
) -> tuple[list[int], int]:
    """把引擎真实观测区里的音频占位符统一成训练 processor 的占位符。

    引擎按 ``<|audio_start|> + <|audio|>×12 + <|audio_end|>`` 构建每个 unit；
    训练 processor 的 ``find_audio_bounds`` 要求 span 内部 token 等于
    ``audio_placeholder_token_id``（Huanyu 是 ``<unk>``）。这里只重写音频
    span 内部，span 外 token（unit 帧、控制 token）保持原样。

    Returns:
        ``(normalized_tokens, audio_span_token_count)``。
    """
    out: list[int] = []
    in_span = False
    span_tokens = 0
    for token in tokens:
        token = int(token)
        if token == token_ids.audio_start:
            if in_span:
                raise ValueError("duplex streaming assembly: nested audio_start in engine observation")
            in_span = True
            out.append(token)
        elif token == token_ids.audio_end:
            if not in_span:
                raise ValueError("duplex streaming assembly: audio_end without audio_start in engine observation")
            in_span = False
            out.append(token)
        elif in_span:
            out.append(token_ids.audio_placeholder)
            span_tokens += 1
        else:
            out.append(token)
    if in_span:
        raise ValueError("duplex streaming assembly: unclosed audio span in engine observation")
    return out, span_tokens


def _assemble_exact_stream(
    *,
    timeline: Sequence[Mapping[str, Any]],
    waveform: Any,
    system_prompt_ids: list[int],
    ref_audio: Any,
    output_log_probs: Optional[Sequence[float]],
    response_length: int,
    unit_samples: int,
    sample_rate: int,
    allow_truncation: bool,
    max_units: Optional[int],
    stream_token_ids: Sequence[int],
    ids: DuplexTokenIds,
) -> StreamingAssemblyResult:
    """exact-stream 模式：按引擎真实流逐 token 重建训练序列。

    引擎流（``duplex_stream_token_ids`` = 调度器 ``req_state.prompt_token_ids``
    的末次快照，``VLLM_OMNI_REAL_STREAM=1`` 时 worker 逐 forward 发布）的结构
    实测（2026-11-18，g16s3 对拍 32/32 EXACT）：

    - 输入位置（context 文本、ref audio、每 unit 的音频）在流里全部是
      ``<unit>`` 预留槽（不透明，真实内容走 embedding），槽位数 =
      ``len(prompt_ids)`` + 逐 unit 观测长度（实测 2198 = 203 + 133*15 精确
      闭合）；
    - 生成位置是真实采样 id；生成序列与 timeline 扁平序（token 级跳过
      ``<|listen|>`` / ``<|chunk_eos|>`` / ``<|turn_eos|>``）逐 token 同序
      相等——engine_order 时代的"标记后移"启发式不再需要，位置由流直接给出；
    - 引擎从不回填 listen（静默）/ chunk_eos / turn_eos；流尾缺最后窗口采样
      后未 forward 的若干 token（实测 <=7），用 timeline 剩余生成 token 补齐
      （mask=1，logprob 随 token）。token 级 listen 跳过顺带修复 drop_listen
      的盲区：``[txt.., listen]`` 行的 listen token 不再误入训练序列。

    任何结构失配（槽位对不上行、生成 token 对不上队列）直接 raise：宁可训练
    起不来，也不静默错位。
    """
    prompt_ids = list(system_prompt_ids)
    ref_trimmed = _trim_ref_audio(ref_audio) if ref_audio is not None else None
    if ref_trimmed is not None and int(ref_trimmed.size) == 0:
        ref_trimmed = None
    ref_tokens = audio_token_count(len(ref_trimmed)) if ref_trimmed is not None else 0
    audios: list[Any] = [ref_trimmed] if ref_trimmed is not None else []
    response_ids: list[int] = []
    response_mask: list[int] = []
    response_logprobs: list[float] = []
    kept_timeline: list[dict[str, Any]] = []
    logprobs_usable = output_log_probs is not None
    if logprobs_usable:
        expected_logprobs = sum(len(row.get("token_ids") or []) for row in timeline)
        if len(output_log_probs) != expected_logprobs:
            logger.warning(
                "duplex streaming assembly (exact): output logprobs length %d != generated token length %d; "
                "dropping rollout logprobs (trainer will recompute)",
                len(output_log_probs),
                expected_logprobs,
            )
            logprobs_usable = False

    total_units = len(timeline)
    max_units_int = int(max_units) if max_units is not None and int(max_units) > 0 else None

    # ---- 逐行观测（剥 context 前缀）与槽位数 ----
    # pending 行（决策先于快照到达的错位窗口）的 ``input_token_ids`` 是空/过期
    # 切片，framing 校验不适用；它们的观测由真实流（stream）在槽位消费时回填。
    pending_rows: set[int] = {
        idx for idx, row in enumerate(timeline) if bool(row.get("snapshot_pending"))
    }
    prefix_len = len(prompt_ids)
    row_obs: list[list[int]] = []
    for idx, row in enumerate(timeline):
        obs = [int(t) for t in (row.get("input_token_ids") or [])]
        if idx in pending_rows:
            # 占位：观测由 _consume_rows 从对应槽位 run 的真实流切片回填。
            row_obs.append([])
            continue
        if idx == 0 and obs and obs[0] != ids.unit:
            if len(obs) <= prefix_len or obs[prefix_len] != ids.unit:
                raise ValueError(
                    "duplex streaming assembly (exact): cannot strip the session prefix from unit 0's "
                    f"engine observation (prompt={prefix_len} tokens, observation={len(obs)} tokens); the "
                    "engine session context and the training prompt lengths disagree"
                )
            obs = obs[prefix_len:]
        starts_unit = bool(obs and obs[0] == ids.unit)
        starts_closure = idx > 0 and obs[:2] == [ids.unit_end, ids.unit]
        previous_tokens = list(timeline[idx - 1].get("token_ids") or []) if idx else []
        starts_refeed = (
            idx > 0 and len(obs) >= 3
            and obs[0] in (ids.listen, ids.chunk_eos, ids.turn_eos)
            and previous_tokens and obs[0] == int(previous_tokens[-1])
            and obs[1:3] == [ids.unit_end, ids.unit]
        )
        # Native builds differ: some forward only <unit> + media; others
        # include the prior sampled terminator and </unit> as input embeddings.
        # Preserve the entire observation. The real stream's slot runs verify
        # its length; removing a re-fed control would shift every later token.
        if not (starts_unit or starts_closure or starts_refeed):
            raise ValueError(
                f"duplex streaming assembly (exact): unit {idx} observation has invalid unit framing "
                f"(first tokens={obs[:8]})"
            )
        row_obs.append(obs)

    # ---- 生成队列：token 级跳过 listen/chunk_eos/turn_eos，logprob 随 token ----
    gen_queue: list[tuple[int, float]] = []
    cursor = 0
    for row in timeline:
        for token in row.get("token_ids") or []:
            token = int(token)
            if token not in (ids.listen, ids.chunk_eos, ids.turn_eos):
                gen_queue.append((token, float(output_log_probs[cursor]) if logprobs_usable else 0.0))
            cursor += 1  # 游标按原始长度推进：平铺 logprobs 覆盖全部行（含被跳过的 token）

    # ---- 流骨架解析：[槽位 run][生成 run] 交替；槽位 run 按行序消费 ----
    stream = [int(t) for t in stream_token_ids]
    if not stream or stream[0] != ids.unit:
        raise ValueError(
            "duplex streaming assembly (exact): engine stream does not start with <unit> slots "
            f"(context); first tokens={stream[:8]}"
        )
    n = len(stream)
    pos = 0
    while pos < n and stream[pos] == ids.unit:
        pos += 1
    lead_slots = pos - prefix_len
    if lead_slots < 0:
        raise ValueError(
            f"duplex streaming assembly (exact): engine stream leading slots {pos} < context/prompt {prefix_len}"
        )
    segments: list[tuple[list[int], list[int]]] = []
    row_i = 0
    batch: list[int] = []

    def _consume_rows(slots: int, run_desc: str, run_tokens: list[int] | None = None) -> list[int]:
        nonlocal row_i
        taken: list[int] = []

        while slots > 0 and row_i < total_units:
            obs_len = len(row_obs[row_i])
            if obs_len == 0 and row_i in pending_rows:
                # pending 行：观测未知，从本槽位 run 的真实流切片回填。逐 unit
                # append 下一个 run 恰好对应一个 unit 的观测（run 内可能含
                # 单个 unit 的完整 ``<unit>…<|audio_end|>`` 帧 + 音频占位）；
                # 一个 run 压多个 ``<unit>`` 的形态（多 unit 合一 prefill）
                # 会因 obs_len > slots 在下方 fail-fast——不静默均分。
                if run_tokens is None:
                    raise ValueError(
                        "duplex streaming assembly (exact): unit %d is a pending row but no "
                        "stream tokens are available for backfill (run=%s)" % (row_i, run_desc)
                    )
                unit_marks = [j for j, t in enumerate(run_tokens) if t == ids.unit]
                if not unit_marks or unit_marks[0] != 0:
                    raise ValueError(
                        "duplex streaming assembly (exact): pending unit %d backfill stream run does not "
                        "start with <unit>; first tokens=%s" % (row_i, run_tokens[:8])
                    )
                row_obs[row_i] = list(run_tokens)
                obs_len = len(run_tokens)
            if obs_len > slots:
                raise ValueError(
                    "duplex streaming assembly (exact): %s splits unit %d "
                    f"(run={slots} slots, unit needs {obs_len})"
                    % (run_desc, row_i)
                )
            taken.append(row_i)

            row_i += 1
            slots -= obs_len
        if slots != 0:
            raise ValueError(
                "duplex streaming assembly (exact): %s left %d slots after consuming %d units"
                % (run_desc, slots, row_i)
            )
        return taken

    # lead run 的槽位区在 context（前 prefix_len 个 token）之后；pending 行回填
    # 用的切片必须跳过 context，否则会以 <|im_start|> 开头而通过不了 <unit> 校验。
    segments.append(
        (
            _consume_rows(
                lead_slots,
                "leading slot run",
                stream[prefix_len : prefix_len + lead_slots] if pending_rows and lead_slots > 0 else None,
            ),
            [],
        )
    )
    while pos < n:
        gen_start = pos
        while pos < n and stream[pos] != ids.unit:
            pos += 1
        segments[-1] = (segments[-1][0], stream[gen_start:pos])
        if pos >= n:
            break
        run_start = pos
        while pos < n and stream[pos] == ids.unit:
            pos += 1
        segments.append((_consume_rows(pos - run_start, "slot run", stream[run_start:pos]), []))
    if row_i != total_units:
        raise ValueError(
            "duplex streaming assembly (exact): engine stream covers only %d of %d units; "
            "the real-stream snapshot is incomplete (session truncated early?)" % (row_i, total_units)
        )

    # ---- 逐段发射：输入槽（mask=0 + 音频）与生成 run（mask=1 + logprob）----
    truncated = False
    gen_ptr = 0
    consumed = 0
    for batch_rows, gen_toks in segments:
        if max_units_int is not None and consumed >= max_units_int:
            truncated = True
            break
        seg_len = sum(len(row_obs[i]) for i in batch_rows) + len(gen_toks)
        if len(prompt_ids) + len(response_ids) + seg_len > int(response_length):
            if not allow_truncation:
                raise RuntimeError(
                    "duplex streaming assembly (exact): response budget exceeded at unit "
                    f"{consumed}: prompt={len(prompt_ids)} + response={len(response_ids) + seg_len} > "
                    f"response_length={response_length}. Increase MAX_RESPONSE_LENGTH "
                    "(133 s 样本建议 >= 4096) or set DUPLEX_STREAMING_ALLOW_TRUNCATION=1."
                )
            truncated = True
            break
        for i in batch_rows:
            row = timeline[i]
            group_input_ids, span_tokens = _normalize_engine_observation(row_obs[i], ids)
            group_audio = _group_audio(waveform, i, 1, unit_samples)
            n_group_tokens = audio_token_count(len(group_audio), sampling_rate=sample_rate)
            if span_tokens != n_group_tokens:
                raise ValueError(
                    "duplex streaming assembly (exact): engine audio span length "
                    f"{span_tokens} != training encoder tokens {n_group_tokens} for unit {i} "
                    f"({len(group_audio)} samples); the training audio frontend and the engine "
                    "audio contract disagree"
                )
            response_ids.extend(group_input_ids)
            response_mask.extend([0] * len(group_input_ids))
            if logprobs_usable:
                response_logprobs.extend([0.0] * len(group_input_ids))
            audios.append(group_audio)
            kept_timeline.append(dict(row))
            consumed += 1
        for token in gen_toks:
            if gen_ptr >= len(gen_queue):
                raise ValueError(
                    "duplex streaming assembly (exact): engine stream has token "
                    f"{token} but the timeline generated queue is exhausted"
                )
            pair_token, pair_lp = gen_queue[gen_ptr]
            if pair_token != token:
                raise ValueError(
                    "duplex streaming assembly (exact): engine stream token "
                    f"{token} != timeline token {pair_token} at generated position {gen_ptr}; "
                    "the real stream and the timeline disagree"
                )
            gen_ptr += 1
            response_ids.append(pair_token)
            response_mask.append(1)
            if logprobs_usable:
                response_logprobs.append(pair_lp)
        if max_units_int is not None and consumed >= max_units_int and consumed < total_units:
            truncated = True
            break

    # ---- 尾巴：引擎最后窗口采样后未 forward 的生成 token（timeline 剩余）----
    if not truncated:
        while gen_ptr < len(gen_queue):
            if len(prompt_ids) + len(response_ids) >= int(response_length):
                if not allow_truncation:
                    raise RuntimeError(
                        "duplex streaming assembly (exact): response budget exceeded in the "
                        f"unfed tail ({len(gen_queue) - gen_ptr} tokens left); increase "
                        "MAX_RESPONSE_LENGTH or set DUPLEX_STREAMING_ALLOW_TRUNCATION=1."
                    )
                truncated = True
                break
            pair_token, pair_lp = gen_queue[gen_ptr]
            gen_ptr += 1
            response_ids.append(pair_token)
            response_mask.append(1)
            if logprobs_usable:
                response_logprobs.append(pair_lp)
    required = len(response_ids)

    return StreamingAssemblyResult(
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        response_mask=response_mask,
        response_logprobs=response_logprobs if logprobs_usable else None,
        audios=audios,
        kept_timeline=kept_timeline,
        kept_units=len(kept_timeline),
        truncated=truncated,
        required_response_length=required,
        ref_audio_tokens=ref_tokens,
    )


def assemble_streaming_sequence(
    *,
    tokenizer: Any,
    processor: Any,
    timeline: Sequence[Mapping[str, Any]],
    waveform: Any,
    system_prompt_ids: list[int],
    ref_audio: Any = None,
    output_log_probs: Optional[Sequence[float]] = None,
    response_length: int = 4096,
    unit_samples: int = 16000,
    sample_rate: int = 16000,
    include_unit_frames: bool = True,
    allow_truncation: bool = False,
    drop_listen_out: bool = False,
    engine_order: bool = False,
    exact_stream: bool = False,
    stream_token_ids: Optional[Sequence[int]] = None,
    max_units: Optional[int] = None,
    audio_group_units: int = 1,
    observation_source: str = "synthetic",
    token_ids: Optional[DuplexTokenIds] = None,
) -> StreamingAssemblyResult:
    """按 ``prompt + [unit input(0) + unit output(1)]*`` 拼接训练序列。

    - ``timeline`` 每行必须带 ``token_ids``（该 unit 新生成的 token）。
    - ``observation_source="engine"`` 时使用 ``timeline[row]["input_token_ids"]``
      作为该 unit 的观测区（mask=0），并去掉第 0 个 unit 里附带的 session
      前缀；音频 span 内部的引擎占位符统一成训练 processor 的占位符。
      该模式要求 ``audio_group_units=1``：引擎观测是逐 unit 的，合并音视频
      span 后无法再逐 unit 对齐。默认 ``"synthetic"`` 保持旧行为。
    - ``audios`` 的顺序与训练 input_ids 中的 audio span 一一对应：
      ``[ref_audio?] + [unit0_audio, unit1_audio, ...]``。
    - 预算不足时默认抛错（避免静默截断 reward 覆盖的 unit）；显式
      ``allow_truncation=True`` 时在 unit 边界停止并标记 ``truncated``。
    """
    if observation_source not in ("synthetic", "engine"):
        raise ValueError(
            f"duplex streaming assembly: observation_source must be 'synthetic' or 'engine', "
            f"got {observation_source!r}"
        )
    ids = token_ids or DuplexTokenIds.resolve(tokenizer, processor)
    if drop_listen_out and ids.listen < 0:
        raise ValueError(
            "duplex streaming assembly: DUPLEX_STREAMING_DROP_LISTEN_OUT=1 but the "
            "<|listen|> token id cannot be resolved from the tokenizer"
        )
    if engine_order and (ids.speak < 0 or ids.chunk_eos < 0):
        raise ValueError(
            "duplex streaming assembly: DUPLEX_STREAMING_ENGINE_ORDER=1 but <|speak|> "
            "or <|chunk_eos|> cannot be resolved from the tokenizer"
        )
    if exact_stream and engine_order:
        raise ValueError(
            "duplex streaming assembly: DUPLEX_STREAMING_EXACT_STREAM=1 supersedes "
            "DUPLEX_STREAMING_ENGINE_ORDER; unset ENGINE_ORDER"
        )
    if exact_stream:
        # exact 模式结构守卫：需要真实流 + engine 观测 + 特殊 token 全部可解析。
        # drop_listen_out 被 token 级跳过收编（更正确），显式声明不冲突。
        if not stream_token_ids:
            raise ValueError(
                "duplex streaming assembly: DUPLEX_STREAMING_EXACT_STREAM=1 requires the "
                "engine real stream (duplex_stream_token_ids); enable VLLM_OMNI_REAL_STREAM=1 "
                "on the engine side"
            )
        if observation_source != "engine":
            raise ValueError(
                "duplex streaming assembly: DUPLEX_STREAMING_EXACT_STREAM=1 requires "
                f"DUPLEX_STREAMING_OBSERVATION_SOURCE=engine (got {observation_source!r})"
            )
        if ids.unit < 0 or ids.listen < 0 or ids.chunk_eos < 0 or ids.turn_eos < 0:
            raise ValueError(
                "duplex streaming assembly: DUPLEX_STREAMING_EXACT_STREAM=1 but <unit>/<|listen|>/"
                "<|chunk_eos|>/<|turn_eos|> cannot be resolved from the tokenizer"
            )
        return _assemble_exact_stream(
            timeline=timeline,
            waveform=waveform,
            system_prompt_ids=system_prompt_ids,
            ref_audio=ref_audio,
            output_log_probs=output_log_probs,
            response_length=response_length,
            unit_samples=unit_samples,
            sample_rate=sample_rate,
            allow_truncation=allow_truncation,
            max_units=max_units,
            stream_token_ids=stream_token_ids,
            ids=ids,
        )
    prompt_ids = list(system_prompt_ids)
    ref_trimmed = _trim_ref_audio(ref_audio) if ref_audio is not None else None
    if ref_trimmed is not None and int(ref_trimmed.size) == 0:
        ref_trimmed = None
    ref_tokens = audio_token_count(len(ref_trimmed)) if ref_trimmed is not None else 0

    audios: list[Any] = [ref_trimmed] if ref_trimmed is not None else []
    response_ids: list[int] = []
    response_mask: list[int] = []
    response_logprobs: list[float] = []
    kept_timeline: list[dict[str, Any]] = []
    logprob_cursor = 0
    logprobs_usable = output_log_probs is not None

    if logprobs_usable:
        expected_logprobs = sum(len(row.get("token_ids") or []) for row in timeline)
        if len(output_log_probs) != expected_logprobs:
            logger.warning(
                "duplex streaming assembly: output logprobs length %d != generated token length %d; "
                "dropping rollout logprobs (trainer will recompute)",
                len(output_log_probs),
                expected_logprobs,
            )
            logprobs_usable = False

    truncated = False
    required = len(prompt_ids)
    group_size = max(1, int(audio_group_units or 1))
    if observation_source == "engine" and group_size != 1:
        raise ValueError(
            "duplex streaming assembly: observation_source='engine' requires audio_group_units=1; "
            f"got {group_size}. Per-unit engine observations cannot be merged into group spans."
        )
    if drop_listen_out and group_size != 1:
        raise ValueError(
            "duplex streaming assembly: drop_listen_out requires audio_group_units=1 "
            f"(got {group_size}); listen skipping is per-unit semantics and merged group "
            "spans cannot keep logprob pairing exact."
        )
    if engine_order and group_size != 1:
        raise ValueError(
            "duplex streaming assembly: engine_order requires audio_group_units=1 "
            f"(got {group_size}); out regrouping is per-unit semantics."
        )
    engine_pending_marker = None
    total_units = len(timeline)
    max_units_int = int(max_units) if max_units is not None and int(max_units) > 0 else None

    for group_start in range(0, total_units, group_size):
        # 显式 unit 上限：用于大规模/长样本的内存与形状排查。它是“有意截断”，
        # 不受 allow_truncation 影响；reward 侧会按 kept_units 裁剪。
        if max_units_int is not None and group_start >= max_units_int:
            truncated = True
            break
        group_end = min(group_start + group_size, total_units)
        if max_units_int is not None:
            group_end = min(group_end, max_units_int)
        group_rows = list(timeline[group_start:group_end])
        if not group_rows:
            break

        out_ids: list[int] = []
        for row in group_rows:
            row_ids = list(row.get("token_ids") or [])
            if not row_ids and int(row.get("new_tokens") or 0) > 0:
                raise ValueError(
                    "duplex streaming assembly: timeline row has new_tokens>0 but no token_ids; "
                    "update DuplexStrategy.process_output to emit token_ids"
                )
            out_ids.extend(row_ids)

        # listen-only 输出可排除出 loss。引擎在下一 unit 重注入它时，下面仍保留
        # 真实观测中的 listen（mask=0），确保后续生成 token 的上下文完全一致。
        # 平铺 logprob 游标必须按原始长度推进：output_log_probs 覆盖所有 timeline
        # 行（含 listen 行），错位推进会污染后续 speak token 的 logprob 配对。
        raw_out_ids = out_ids
        if drop_listen_out and out_ids == [ids.listen]:
            out_ids = []

        # ==== 实验性（临时验证，勿用于生产）：按引擎真实流序重排 out ====
        # 2026-11-17 mrope 实测：引擎真实流里每个语音回合 = [speak 标记 + 文本]
        # 相邻（标记在文本前）；timeline 却把文本归到下一 unit 的输出、标记挂在
        # 文本之后（[text, chunk_eos, speak]），标记与它的文本被 unit 音频隔开——
        # 这是 listen 修复之后残留的训推不一致根因。ENGINE_ORDER=1 时把前一行挂
        # 起的 speak 标记与本行文本相邻拼接（logprob 随 token 走），chunk_eos
        # 不入序列（引擎流里没有它）。未知形态整行原样输出，防静默错位。
        out_pair = None
        if engine_order:
            row_lps = None
            if logprobs_usable:
                row_lps = [float(v) for v in output_log_probs[logprob_cursor : logprob_cursor + len(raw_out_ids)]]
                logprob_cursor += len(raw_out_ids)
            toks = list(raw_out_ids)
            if toks and len(toks) >= 3 and toks[-1] == ids.speak and toks[-2] == ids.chunk_eos:
                text_toks = toks[:-2]
                head_toks = [engine_pending_marker[0]] if engine_pending_marker else []
                if row_lps:
                    head_lps = [engine_pending_marker[1]] if engine_pending_marker else []
                    out_pair = list(zip(head_toks + text_toks, head_lps + row_lps[:-2]))
                    engine_pending_marker = (toks[-1], row_lps[-1])
                else:
                    out_pair = list(zip(head_toks + text_toks, [0.0] * (len(head_toks) + len(text_toks))))
                    engine_pending_marker = (toks[-1], 0.0)
            elif toks and toks == [ids.speak]:
                engine_pending_marker = (toks[0], row_lps[0] if row_lps else 0.0)
                out_pair = []
            elif toks and toks == [ids.listen]:
                out_pair = []  # 引擎把 listen 当静默不入流
            else:
                out_pair = list(zip(toks, row_lps if row_lps else [0.0] * len(toks)))
            out_ids = [t for t, _ in out_pair]

        # group_size=1 时与逐 unit 语义完全一致；>1 时把连续 unit 合成一个
        # audio span，降低 encoder chunk / insertion span 数量（稳定性模式）。
        group_audio = _group_audio(waveform, group_start, len(group_rows), unit_samples)
        if observation_source == "engine":
            # 引擎观测是逐 unit 真值：第 0 个 unit 的 input_token_ids 还带 session
            # 前缀（探针确认 = prompt 长度），后面 unit 只有本 unit 的
            # ``<unit><|audio_start|>×12<|audio|><|audio_end|>``。
            row = group_rows[0]
            raw_observation = [int(token) for token in (row.get("input_token_ids") or [])]
            if not raw_observation:
                raise ValueError(
                    "duplex streaming assembly: observation_source='engine' requires "
                    f"input_token_ids on every timeline row; unit {group_start} is empty"
                )
            if group_start == 0 and raw_observation and raw_observation[0] != ids.unit:
                prefix_len = len(prompt_ids)
                if len(raw_observation) <= prefix_len or raw_observation[prefix_len] != ids.unit:
                    raise ValueError(
                        "duplex streaming assembly: cannot strip the session prefix from unit 0's "
                        f"engine observation (prompt={prefix_len} tokens, observation={len(raw_observation)} "
                        f"tokens, first tokens={raw_observation[:8]}); the engine session context and the "
                        "training prompt lengths disagree"
                    )
                raw_observation = raw_observation[prefix_len:]
            frame_offset = 0
            if group_start > 0:
                previous_ids = list(timeline[group_start - 1].get("token_ids") or [])
                if (previous_ids and len(raw_observation) >= 3
                        and raw_observation[0] == previous_ids[-1]
                        and raw_observation[1:3] == [ids.unit_end, ids.unit]):
                    # The engine re-feeds a sampled stop token which was not
                    # decoded into KV. It is already in our previous output,
                    # except listen-only outputs intentionally excluded from
                    # the loss/sequence. Keep those as observed context here.
                    if drop_listen_out and previous_ids == [ids.listen]:
                        frame_offset = 1
                    else:
                        raw_observation = raw_observation[1:]
            starts_unit = bool(raw_observation and raw_observation[0] == ids.unit)
            starts_closure = raw_observation[frame_offset:frame_offset + 2] == [ids.unit_end, ids.unit]
            if not starts_unit and not starts_closure:
                raise ValueError(
                    "duplex streaming assembly: engine observation does not start with the unit token "
                    f"(unit {group_start}, first tokens={raw_observation[:8]})"
                )
            group_input_ids, span_tokens = _normalize_engine_observation(raw_observation, ids)
            n_group_tokens = audio_token_count(len(group_audio), sampling_rate=sample_rate)
            if span_tokens != n_group_tokens:
                raise ValueError(
                    "duplex streaming assembly: engine audio span length "
                    f"{span_tokens} != training encoder tokens {n_group_tokens} for unit {group_start} "
                    f"({len(group_audio)} samples); the training audio frontend and the engine "
                    "audio contract disagree"
                )
        else:
            n_group_tokens = audio_token_count(len(group_audio), sampling_rate=sample_rate)
            group_input_ids = build_unit_input_ids(
                ids,
                unit_index=group_start // group_size,
                audio_tokens=n_group_tokens,
                include_unit_frames=include_unit_frames,
            )
        required = len(response_ids) + len(group_input_ids) + len(out_ids)
        if len(prompt_ids) + required > int(response_length):
            if not allow_truncation:
                raise RuntimeError(
                    "duplex streaming assembly: response budget exceeded at unit "
                    f"{group_start}: prompt={len(prompt_ids)} + response={required} > "
                    f"response_length={response_length}. Increase MAX_RESPONSE_LENGTH "
                    "(133 s 样本建议 >= 4096) or set DUPLEX_STREAMING_ALLOW_TRUNCATION=1."
                )
            truncated = True
            break

        response_ids.extend(group_input_ids)
        response_mask.extend([0] * len(group_input_ids))
        if logprobs_usable:
            response_logprobs.extend([0.0] * len(group_input_ids))

        if out_pair is not None:
            # engine_order：token 与 logprob 已在 transform 阶段逐个配对，游标已推进。
            for _tok, _lp in out_pair:
                response_ids.append(_tok)
                response_mask.append(1)
                if logprobs_usable:
                    response_logprobs.append(_lp)
        else:
            response_ids.extend(out_ids)
            response_mask.extend([1] * len(out_ids))
            if logprobs_usable:
                # 只取实际入序列的 out token 对应的 logprob（listen 行被丢弃时一个都不
                # 取，否则 response_logprobs 会比 response_ids 长一个 listen 行——
                # 2026-11-17 修复验证 run 的 301 vs 306 shape 崩溃即此）。
                # 游标仍按 raw 长度推进：平铺 output_log_probs 覆盖所有 timeline 行
                # （含被丢弃的 listen 行），少推进会污染后续 speak 行的配对。
                response_logprobs.extend(
                    float(v) for v in output_log_probs[logprob_cursor : logprob_cursor + len(out_ids)]
                )
                logprob_cursor += len(raw_out_ids)

        audios.append(group_audio)
        kept_timeline.extend(dict(row) for row in group_rows)

        if max_units_int is not None and group_end >= max_units_int and group_end < total_units:
            truncated = True
            break

    if engine_order and engine_pending_marker is not None:
        # 最后一行挂起的 speak 标记没有后续文本可配对：按挂起原位追加（logprob 随行）。
        response_ids.append(engine_pending_marker[0])
        response_mask.append(1)
        if logprobs_usable:
            response_logprobs.append(engine_pending_marker[1])
        required = len(response_ids)

    return StreamingAssemblyResult(
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        response_mask=response_mask,
        response_logprobs=response_logprobs if logprobs_usable else None,
        audios=audios,
        kept_timeline=kept_timeline,
        kept_units=len(kept_timeline),
        truncated=truncated,
        required_response_length=required,
        ref_audio_tokens=ref_tokens,
    )
