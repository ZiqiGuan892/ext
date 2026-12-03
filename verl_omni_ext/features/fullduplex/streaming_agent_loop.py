"""Streaming Omni 风格的逐 unit agent loop（双工音频）。

参考 ``verl-streaming-omni-submit`` 的 ``ToolAgentLoop._run_streaming``：

- prompt 只放 system 上下文（+ ref audio），不把整段用户音频塞进 prompt；
- 每个 unit 的 observation（音频 span / unit 帧）追加到 response 区，mask=0；
- 每个 unit 模型生成的 token 追加到 response 区，mask=1；
- 最终训练序列 = ``prompt + [unit input(0) + unit output(1)] * N``。

本仓的引擎仍然是 ``DuplexStrategy``（单 session 连续流），因此这里的做法是：
先让引擎跑完整条样本拿到 per-unit ``token_ids``，再用
:mod:`verl_omni_ext.features.fullduplex.streaming_assembly` 重建训练序列。

chunk context prefill（数据集带 ``prior_turns`` / ``prior_text_chunks``）：
agent loop 是 prior 归一化的唯一入口——wire payload 原样传给 strategy/引擎
（strategy 只消费、不再归一化），引擎注入与训练 prompt 是同一段字节；训练侧
必须与 rollout 同条件，无逃生开关。generate 之后用引擎 pump 期间回传的
``duplex_prior_token_ids`` 把历史拼进训练 prompt，并把 prior 1 s 音频 clip
放到 ``multi_modal_data["audios"]`` 的 ref 之后、live unit 之前（详见
``docs/duplex_chunk_prior_units.md`` §8）。

启用方式（默认关闭，保持旧 ``omni_single_turn_agent`` 行为）::

    export DUPLEX_STREAMING_ASSEMBLY=1
    export MAX_RESPONSE_LENGTH=4096   # 133 s 样本约 2.4k token

``AgentLoopWorkerTQDuplex`` 会在该 env 下把 ``agent_name`` 切到
``duplex_streaming_agent``。
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import numpy as np

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    register,
)

from .scheme01_audio import embedding_cache_identity, uses_share_audio
from .streaming_assembly import (
    DuplexTokenIds,
    assemble_scheme01_sequence,
    assemble_streaming_sequence,
    audio_token_count,
    build_system_prompt_ids,
)
from .rollout.prior_units import (
    assemble_training_prompt_ids,
    coerce_prior_turns_payload,
    normalize_prior_turns,
    prior_audio_clips,
)

logger = logging.getLogger(__name__)

# 每个 worker 进程只打印一次拼接规模；Ray worker 的 logging 可能没配 handler，
# 用 print(flush=True) 保证能在 driver 日志里 grep 到。
_LOGGED_ONCE: set[str] = set()


def _log_once(tag: str, message: str) -> None:
    if tag in _LOGGED_ONCE:
        return
    _LOGGED_ONCE.add(tag)
    # Ray worker 的 logging 配置因版本而异；warning 级别通常一定会进 driver 日志，
    # print 再兜底一次。
    logger.warning(message)
    print(message, flush=True)


def _as_waveform(value: Any) -> np.ndarray:
    """把 dataset 送来的音频 item 转成 1-D float32。"""
    if isinstance(value, np.ndarray):
        array = value
    elif hasattr(value, "detach"):
        array = value.detach().cpu().float().numpy()
    elif isinstance(value, (list, tuple)) and value and not isinstance(value[0], (int, float)):
        array = np.asarray(value[0], dtype=np.float32)
    else:
        array = np.asarray(value, dtype=np.float32)
    array = np.ascontiguousarray(array.astype(np.float32).reshape(-1))
    if array.size == 0:
        raise ValueError("duplex streaming agent loop requires non-empty user audio")
    return array


def _concat_user_audio(audios: list[Any]) -> np.ndarray:
    if not audios:
        raise ValueError("duplex streaming agent loop requires at least one user audio item")
    clips = [_as_waveform(item) for item in audios]
    return clips[0] if len(clips) == 1 else np.concatenate(clips)


def _streaming_images(frames: Any, unit_seconds: float, kept_units: int) -> list[Any]:
    """Use the same camera frames as the engine, in unit order."""
    from .rollout.strategy import _bucket_video_frames

    grouped = _bucket_video_frames(frames, unit_seconds)
    if not grouped:
        return []
    import base64
    from io import BytesIO
    from PIL import Image

    images = []
    for unit, encoded_frames in grouped.items():
        if unit >= kept_units:
            break
        for encoded in encoded_frames:
            with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
                images.append(image.convert("RGB"))
    return images


@register("duplex_streaming_agent")
class DuplexStreamingAgentLoop(AgentLoopBase):
    """逐 unit 拼接的 agent loop（见模块 docstring）。"""

    def _duplex_config(self) -> Any:
        return getattr(self.rollout_config, "duplex", None)

    def _instructions(self, duplex_meta: dict[str, Any]) -> tuple[str | None, str | None]:
        if uses_share_audio(duplex_meta):
            return duplex_meta["instructions"], None
        cfg = self._duplex_config()
        instructions = duplex_meta.get("instructions") or getattr(cfg, "instructions", None)
        initial_user_text = duplex_meta.get("initial_user_text") or getattr(cfg, "initial_user_text", None)
        return instructions, initial_user_text

    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])
        multi_modal_data = await self.process_multi_modal_info(messages)
        audios = multi_modal_data.get("audios") or []
        waveform = _concat_user_audio(audios)

        # sidecar 由 AgentLoopWorkerTQDuplex._attach_duplex_sidecar 注入到
        # agent_loop.mm_processor_kwargs；不要从 kwargs 里找（worker 已 pop）。
        duplex_meta = dict((self.mm_processor_kwargs or {}).get("duplex_meta") or {})
        if not duplex_meta:
            logger.warning(
                "duplex_streaming_agent: duplex_meta missing; instructions/ref_audio fall back to config defaults"
            )
        instructions, initial_user_text = self._instructions(duplex_meta)
        ref_audio = duplex_meta.get("ref_audio")

        cfg = self._duplex_config()
        unit_ms = int(getattr(cfg, "unit_ms", 1000) or 1000)
        sample_rate = int(getattr(cfg, "input_sample_rate_hz", 16000) or 16000)
        unit_samples = int(round(sample_rate * unit_ms / 1000.0))
        response_length = int(getattr(self.rollout_config, "response_length", 4096) or 4096)
        include_unit_frames = os.environ.get("DUPLEX_STREAMING_INCLUDE_UNIT_FRAMES", "1") != "0"
        allow_truncation = os.environ.get("DUPLEX_STREAMING_ALLOW_TRUNCATION", "0") == "1"
        drop_listen_out = os.environ.get("DUPLEX_STREAMING_DROP_LISTEN_OUT", "0") == "1"
        engine_order = os.environ.get("DUPLEX_STREAMING_ENGINE_ORDER", "0") == "1"
        exact_stream = os.environ.get("DUPLEX_STREAMING_EXACT_STREAM", "0") == "1"
        observation_source = os.environ.get("DUPLEX_STREAMING_OBSERVATION_SOURCE", "synthetic").strip().lower()
        if observation_source not in {"synthetic", "engine"}:
            raise ValueError(
                "duplex_streaming_agent: DUPLEX_STREAMING_OBSERVATION_SOURCE must be "
                f"'synthetic' or 'engine', got {observation_source!r}"
            )
        try:
            max_units = int(os.environ.get("DUPLEX_STREAMING_MAX_UNITS", "0") or 0)
        except (TypeError, ValueError):
            max_units = 0
        try:
            audio_group_units = int(os.environ.get("DUPLEX_STREAMING_AUDIO_GROUP_UNITS", "1") or 1)
        except (TypeError, ValueError):
            audio_group_units = 1
        engine_cache_dir = os.environ.get("HUANYU_ENGINE_EMBED_CACHE_DIR", "").strip()
        scheme01 = uses_share_audio(duplex_meta)
        request_id = uuid4().hex
        if scheme01 and (not engine_cache_dir or ref_audio is not None or duplex_meta.get("video_frames")):
            raise ValueError("B800 replay requires a shared engine embedding cache and a single user audio input")
        if scheme01:
            duplex_meta["scheme01_cache_id"] = request_id
        if engine_cache_dir and audio_group_units != 1:
            raise ValueError(
                "duplex_streaming_agent: HUANYU_ENGINE_EMBED_CACHE_DIR requires "
                f"DUPLEX_STREAMING_AUDIO_GROUP_UNITS=1, got {audio_group_units}; the cache stores "
                "per-unit embeddings, group spans cannot use them"
            )

        # chunk context prefill：先归一化 prior turns，prompt 的 session context
        # 需要据此选择 engine policy 原文（v29 prefix 止于 <unit><|audio_start|>，
        # ref 不进 context）；归一化只做一次，产物原样塞回 engine sidecar。
        raw_prior_turns = duplex_meta.get("prior_turns")
        if raw_prior_turns:
            prior_payload = normalize_prior_turns(raw_prior_turns, lambda item: _as_waveform(item))
        else:
            prior_payload = coerce_prior_turns_payload(duplex_meta.get("prior_text_chunks"))
        token_ids = DuplexTokenIds.resolve(self.tokenizer, self.processor)
        prompt_ids, ref_trimmed, ref_tokens = build_system_prompt_ids(
            self.tokenizer,
            instructions=instructions,
            ref_audio=None if prior_payload else ref_audio,
            initial_user_text=initial_user_text,
            token_ids=token_ids,
            # 策略类按 checkpoint 判别（4.5 / 5.0 / Huanyu），agent loop 只拿得到
            # ``actor_rollout_ref.model``，policy 会从它的 ``path`` 读 config.json。
            model_config=getattr(self.config.actor_rollout_ref, "model", None),
            prior_units_chunked=bool(prior_payload),
        )
        # 训练必须与 rollout 同条件：引擎注入了 prior 历史，actor 就必须在同一份
        # prompt 上重算 logprob。这里没有逃生开关——数据集给了 prior turns 时两端
        # 永远一起生效，训推一致性不允许被关掉。
        prior_clips = (
            prior_audio_clips(prior_payload, unit_samples=unit_samples) if prior_payload else []
        )
        # 引擎 embed cache：prior clip 按内容 sha 寻址（不是 live waveform +
        # index）；这里与引擎侧 prior 写入用同一份 float32 字节。
        from verl_omni_ext.models.qwen3_6_huanyu import engine_cache

        prior_audio_shas = [engine_cache.waveform_sha256(clip) for clip in prior_clips]

        # 引擎音频 embedding 缓存的内容 key。user audio 直接用 dataset 已算好、
        # strategy 会逐字节校验的 fingerprint sha256；ref audio 在这里对 trim 后
        # 的波形做内容哈希（引擎与训练用同一段）。
        fingerprint = duplex_meta.get("audio_fingerprint")
        waveform_sha256 = fingerprint.get("sha256") if isinstance(fingerprint, Mapping) else None
        if not isinstance(waveform_sha256, str) or not waveform_sha256:
            # context-prefill sidecar 可能只有 scheme01_source.audio_sha256，
            # 没有顶层 audio_fingerprint；同一份 live waveform 的 sha 直接复用。
            source = duplex_meta.get("scheme01_source")
            if isinstance(source, Mapping):
                waveform_sha256 = source.get("audio_sha256") or source.get("pcm_sha256")
        if not isinstance(waveform_sha256, str) or not waveform_sha256:
            waveform_sha256 = None
        waveform_sha256 = embedding_cache_identity(duplex_meta, waveform_sha256)
        ref_audio_sha256 = None
        if ref_trimmed is not None and int(ref_trimmed.size) > 0:
            ref_audio_sha256 = hashlib.sha256(
                np.ascontiguousarray(ref_trimmed, dtype=np.float32).tobytes()
            ).hexdigest()

        # 引擎请求仍走 DuplexStrategy：prompt_ids 对它只是占位，真正的输入是
        # audio_data + duplex_meta（session context / ref audio / 指纹）。
        engine_mm = dict(self._get_mm_processor_kwargs(None))
        engine_mm.setdefault("sampling_rate", sample_rate)
        engine_duplex_meta = dict(duplex_meta)
        if prior_payload:
            # 引擎侧用这份规范化后的 wire payload 锁预算/注入；strategy 直接消费
            # 这份 wire 形态（不再归一化）。payload 为空时不覆盖（dataset 可能给了
            # 空 list）——strategy 走无 prior 的旧路径，与训练侧不拼 prior 同条件。
            engine_duplex_meta["prior_turns"] = prior_payload
        if waveform_sha256:
            engine_duplex_meta["waveform_sha256"] = waveform_sha256
        if ref_audio_sha256:
            engine_duplex_meta["ref_audio_sha256"] = ref_audio_sha256
        engine_mm["duplex_meta"] = engine_duplex_meta
        _log_once(
            "reply_meta_probe",
            "[reply_meta_probe] agent_loop sending duplex_meta keys=%s scheme01_source=%s",
        ) if False else logger.warning(
            "[reply_meta_probe] agent_loop sending duplex_meta keys=%s scheme01_source=%s",
            sorted(engine_duplex_meta.keys()), "scheme01_source" in engine_duplex_meta,
        )

        output = await self.server_manager.generate(
            request_id=request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            image_data=None,
            video_data=None,
            audio_data=[waveform],
            mm_processor_kwargs=engine_mm,
            priority=int(priority),
        )

        extra = dict(getattr(output, "extra_fields", None) or {})
        timeline = list(extra.get("duplex_timeline") or [])
        stream_token_ids = list(extra.get("duplex_stream_token_ids") or [])
        if not timeline:
            raise RuntimeError(
                "duplex_streaming_agent: engine returned no duplex_timeline; "
                "check DuplexStrategy.process_output emits per-unit token_ids"
            )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[duplex-streaming] engine observation probe: %s",
                " | ".join(
                    f"unit{row.get('unit_idx')} n={len(row.get('input_token_ids') or [])} "
                    f"in={(row.get('in_text') or '')[:160]!r} "
                    f"out={(row.get('out_text') or '')[:80]!r}"
                    for row in timeline[:3]
                ),
            )

        # chunk context prefill：把引擎 prior append 的真实 prompt token 拼成训练
        # prompt，并把历史音频 clip 按 span 顺序放进 multi_modal_data。
        #
        # 引擎的 prior 历史只存在于 KV/embeds 里，回传的只有 token ids；训练端必须
        # 用同一串 token 当 prompt，actor 重算的 logprob 才与 rollout 采样条件一致，
        # 同时 exact-stream 的 ``lead_slots = 开头 <unit> run - len(prompt)`` 才重新
        # 成立。音频 span 内部统一换成训练 processor 的 placeholder（引擎 ref 槽
        # 是 <unit>、unit body 是 <|audio|>）。
        training_prompt_ids = prompt_ids
        training_prior_audios: list[Any] = []
        if prior_payload:
            prior_token_ids = [int(t) for t in (extra.get("duplex_prior_token_ids") or [])]
            if prior_token_ids:
                training_prompt_ids, _ = assemble_training_prompt_ids(
                    prior_token_ids,
                    baseline_prompt_ids=prompt_ids,
                    ref_tokens=ref_tokens,
                    prior_audio_token_counts=[
                        audio_token_count(len(clip), sampling_rate=sample_rate) for clip in prior_clips
                    ],
                    audio_start_token_id=token_ids.audio_start,
                    audio_end_token_id=token_ids.audio_end,
                    placeholder_token_id=token_ids.audio_placeholder,
                    prior_prompt_tokens=int(extra.get("duplex_prior_prompt_tokens") or 0),
                    unit_token_id=token_ids.unit,
                    unit_end_token_id=token_ids.unit_end,
                    boundary_token_ids=(token_ids.chunk_eos, token_ids.turn_eos),
                )
                training_prior_audios = list(prior_clips)
            else:
                engine_prior_units = int(extra.get("duplex_prior_unit_count") or 0)
                if engine_prior_units > 0:
                    raise RuntimeError(
                        "duplex chunk context prefill: engine pumped "
                        f"{engine_prior_units} prior units but returned no prior prompt tokens; "
                        "the training prompt cannot be aligned with the sampled condition "
                        "(worker snapshot channel missing). Refusing to train on a mismatched "
                        "sequence; fix the worker snapshot channel before training with prior "
                        "turns."
                    )
                logger.warning(
                    "duplex chunk context prefill: prior turns were provided but the engine "
                    "injected no prior units (empty plan); keeping the baseline training prompt"
                )
            # 装配已消费完：prior token 列表不再需要跨 TQ 复制（extra_fields 会随
            # rollout.n 存进 TransferQueue），只保留计数供诊断。
            extra.pop("duplex_prior_token_ids", None)

        # Keep the engine's unmodified observations when an assembly assertion
        # fails, so missing metadata or reserve padding can be diagnosed without
        # storing audio waveforms or rerunning the full recording.
        diagnostic_dir = os.environ.get("ROLLOUT_CORR_DUMP_DIR", "").strip()
        if diagnostic_dir:
            import json
            from pathlib import Path

            directory = Path(diagnostic_dir)
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f"engine_timeline_{os.getpid()}.jsonl").open("a") as diagnostic:
                diagnostic.write(json.dumps({
                    "prompt_ids": prompt_ids,
                    "ref_audio_samples": int(ref_trimmed.size) if ref_trimmed is not None else 0,
                    "waveform_samples": int(waveform.size),
                    "timeline": timeline,
                    "stream_token_ids": stream_token_ids,
                    "output_log_probs": list(getattr(output, "log_probs", None) or []),
                }, ensure_ascii=False) + "\n")
            (directory / f"engine_timeline_{os.getpid()}_{uuid4().hex}.json").write_text(
                json.dumps({"prompt_ids": prompt_ids, "timeline": timeline,
                            "ref_audio_samples": len(ref_trimmed) if ref_trimmed is not None else 0,
                            "waveform_samples": len(waveform)}), encoding="utf-8")

        import logging as _logging
        _probe = lambda tag, seq: _logging.getLogger(__name__).warning(
            "[assembly_probe] %s len=%d head=%s tail=%s", tag, len(seq), list(seq[:16]), list(seq[-16:]))
        _probe("prompt", prompt_ids)
        # prompt 上限：rollout 预算与数据侧 max_prompt_length 取更紧的一个（历史
        # 拼进 prompt 后必须显式受控，否则长 prior 样本会顶到引擎 max_model_len）。
        prompt_limit = int(getattr(self.rollout_config, "prompt_length", 0) or 0)
        try:
            data_max_prompt = int(self.data_config.get("max_prompt_length", 0) or 0)
        except (TypeError, ValueError, AttributeError):
            data_max_prompt = 0
        if data_max_prompt > 0:
            prompt_limit = min(prompt_limit, data_max_prompt) if prompt_limit > 0 else data_max_prompt

        if scheme01 and not prior_payload:
            # 纯 B800 / 无 prior：保留原生 receipt 回放。
            # context prefill 的 prior prompt 不在 scheme01 timeline 里，
            # 必须走通用 assembly，否则 prior token 会被整段丢掉。
            envelopes = extra.get("reply_meta") or []
            envelope = (envelopes[0].get("scheme01") or {}) if envelopes else {}
            prefix_units = duplex_meta["scheme01_source"]["shared_prefix_units"]
            if envelope.get("shared_prefix_units") != prefix_units or envelope.get("stop_unit") is None:
                raise ValueError("B800 replay requires the duplex_audio builder's validated event-window boundaries")
            assembly = assemble_scheme01_sequence(
                timeline, token_ids, shared_prefix_units=prefix_units, stop_unit=envelope["stop_unit"],
                prompt_length=self.rollout_config.prompt_length, response_length=response_length,
                output_log_probs=getattr(output, "log_probs", None),
            )
            observation_source = "scheme01_native_receipt"
        else:
            assembly = assemble_streaming_sequence(
                tokenizer=self.tokenizer,
                processor=self.processor,
                timeline=timeline,
                waveform=waveform,
                system_prompt_ids=training_prompt_ids,
                ref_audio=ref_trimmed,
                output_log_probs=getattr(output, "log_probs", None),
                response_length=response_length,
                unit_samples=unit_samples,
                sample_rate=sample_rate,
                include_unit_frames=include_unit_frames,
                allow_truncation=allow_truncation,
                drop_listen_out=drop_listen_out,
                engine_order=engine_order,
                exact_stream=exact_stream,
                stream_token_ids=stream_token_ids or None,
                max_units=max_units or None,
                audio_group_units=audio_group_units,
                observation_source=observation_source,
                token_ids=token_ids,
                prior_audios=training_prior_audios or None,
                has_prior_context=bool(prior_payload),
                # 只有注入 prior 的样本启用 prompt/response 独立预算；无 prior 的
                # 旧样本保持「prompt + response ≤ response_length」合并口径不变。
                prompt_length=(prompt_limit or None) if prior_payload else None,
            )
        _probe("response", assembly.response_ids)

        # 训推一致性诊断：落盘装配结果（完整训练序列 + timeline 元数据），与
        # VLLM_OMNI_MROPE_DUMP_DIR 的引擎实际流做同轮逐 token diff。env 门控，
        # 异常只打印不打断训练。
        _dump_dir = os.environ.get("ROLLOUT_CORR_DUMP_DIR", "").strip()
        if _dump_dir:
            try:
                import json as _json

                os.makedirs(_dump_dir, exist_ok=True)
                _path = os.path.join(_dump_dir, "assembly_%d.jsonl" % os.getpid())
                _stream = [int(t) for t in (stream_token_ids or [])]
                _timeline_tokens = [int(t) for row in timeline for t in (row.get("token_ids") or [])]
                _row = {
                    "prompt_ids": [int(t) for t in assembly.prompt_ids],
                    "response_ids": [int(t) for t in assembly.response_ids],
                    "response_mask": [int(m) for m in assembly.response_mask],
                    "engine_log_probs": [float(v) for v in (getattr(output, "log_probs", None) or [])],
                    "timeline_input_lengths": [len(row.get("input_token_ids") or []) for row in timeline],
                    "timeline_token_lengths": [len(row.get("token_ids") or []) for row in timeline],
                    "timeline_decisions": [str(row.get("decision")) for row in timeline],
                    "stream_len": len(_stream),
                    "stream_listen_count": _stream.count(token_ids.listen) if token_ids.listen >= 0 else -1,
                    "timeline_listen_count": _timeline_tokens.count(token_ids.listen) if token_ids.listen >= 0 else -1,
                    "timeline_unit_count": _timeline_tokens.count(token_ids.unit) if token_ids.unit >= 0 else -1,
                    "timeline_obs_lens": [len(row.get("input_token_ids") or []) for row in timeline],
                    "prior_audio_items": len(training_prior_audios),
                    "prior_audio_lengths": [int(np.asarray(a).size) for a in training_prior_audios],
                    "prior_audio_shas": list(prior_audio_shas),
                    "audios": [
                        {
                            "samples": int(np.asarray(a).size),
                            "sha256": hashlib.sha256(
                                np.ascontiguousarray(np.asarray(a, dtype=np.float32)).tobytes()
                            ).hexdigest()[:16],
                        }
                        for a in assembly.audios
                    ],
                    "prompt_audio_spans": int(assembly.prompt_ids.count(token_ids.audio_start)),
                    "response_audio_spans": int(assembly.response_ids.count(token_ids.audio_start)),
                    "timeline": [
                        {
                            "unit_idx": _i,
                            "token_ids": [int(t) for t in (row.get("token_ids") or [])],
                            "input_head": [int(t) for t in (row.get("input_token_ids") or [])[:12]],
                            "input_tail": [int(t) for t in (row.get("input_token_ids") or [])[-12:]],
                            "input_len": len(row.get("input_token_ids") or []),
                            "out_text": (row.get("out_text") or "")[:120],
                        }
                        for _i, row in enumerate(timeline)
                    ],
                }
                if assembly.response_logprobs is not None:
                    _row["response_logprobs"] = [float(v) for v in assembly.response_logprobs]
                if scheme01:
                    _row.update(request_id=request_id, scheme01_input_schema=duplex_meta["scheme01_input_schema"],
                                sample_id=duplex_meta["scheme01_source"]["sample_id"],
                                mask_source=assembly.scheme01_mask_source)
                if stream_token_ids:
                    # 引擎真实流（最后一次完整 prompt 快照）：exact-stream 重建与
                    # 离线对拍的 ground truth。每行重复携带（约 2.7k int/行）。
                    _row["stream_token_ids"] = [int(t) for t in stream_token_ids]
                with open(_path, "a", encoding="utf-8") as _f:
                    _f.write(_json.dumps(_row, ensure_ascii=False) + "\n")
                print("[assembly_dump] wrote %d response tokens -> %s" % (len(assembly.response_ids), _path))
            except Exception as _exc:  # 诊断 dump 永不打断训练
                print("[assembly_dump] failed: %r" % (_exc,))

        audio_items = len(assembly.scheme01_audio_spans) if scheme01 else len(assembly.audios)
        _log_once(
            "assembly",
            "[duplex-streaming] "
            f"prompt={len(assembly.prompt_ids)} response={len(assembly.response_ids)} "
            f"units={assembly.kept_units}/{len(timeline)} audio_items={audio_items} "
            f"prior_audio_items={len(training_prior_audios)} "
            f"required={assembly.required_response_length} response_length={response_length} "
            f"ref_tokens={assembly.ref_audio_tokens} max_units={max_units or 'all'} "
            f"audio_group_units={audio_group_units} observation={observation_source} "
            f"engine_cache={'on' if engine_cache_dir else 'off'} "
            f"include_unit_frames={include_unit_frames} truncated={assembly.truncated}",
        )
        if not assembly.truncated and assembly.required_response_length > int(response_length * 0.9):
            _log_once(
                "budget_warning",
                "[duplex-streaming] WARNING response budget is above 90%: "
                f"required={assembly.required_response_length} response_length={response_length}; "
                "raise MAX_RESPONSE_LENGTH or cap DUPLEX_STREAMING_MAX_UNITS",
            )
        unit_seconds = unit_ms / 1000.0
        kept_timeline = list(assembly.kept_timeline)
        extra["duplex_timeline"] = kept_timeline
        extra["duplex_response_mask"] = list(assembly.response_mask)
        extra["has_old_log_probs"] = assembly.response_logprobs is not None
        if assembly.response_logprobs is not None:
            # 与 response_ids 等长（观测位置 0.0），避免旧字段是“只含生成 token”
            # 的短列表，被下游误当成 response 对齐 logprob。
            extra["old_log_probs"] = list(assembly.response_logprobs)
        else:
            extra.pop("old_log_probs", None)
        extra["duplex_streaming_assembly"] = {
            "enabled": True,
            "kept_units": assembly.kept_units,
            "required_response_length": assembly.required_response_length,
            "response_length": response_length,
            "prompt_tokens": len(training_prompt_ids),
            "prior_audio_items": len(training_prior_audios),
            "ref_audio_tokens": assembly.ref_audio_tokens,
            "unit_samples": unit_samples,
            "include_unit_frames": include_unit_frames,
            "observation_source": observation_source,
            "engine_cache_dir": engine_cache_dir or None,
            "max_units": max_units or None,
            "audio_group_units": audio_group_units,
            "audio_items": audio_items,
        }
        if assembly.truncated:
            kept_end_t = assembly.kept_units * unit_seconds
            extra["duplex_max_units_truncated"] = True
            extra["reply_meta"] = [
                row
                for row in (extra.get("reply_meta") or [])
                if float(row.get("end_t", 0.0)) <= kept_end_t + 1e-6
            ]
            observed = extra.get("observed_until_t")
            if observed is not None:
                extra["observed_until_t"] = min(float(observed), kept_end_t)
            logger.warning(
                "duplex_streaming_agent: response budget truncated at %d/%d units "
                "(required=%d, response_length=%d); reward kept only to t=%.1fs",
                assembly.kept_units,
                len(timeline),
                assembly.required_response_length,
                response_length,
                kept_end_t,
            )

        # 与上游 agent loop 一致：直接传 dict，由 AgentLoopOutput 的
        # AgentLoopMetrics 字段解析；避免额外 import 一个可能随版本漂移的类。
        metrics = {
            "num_preempted": -1,
            "generate_sequences": float(extra.get("generate_sequences", 0.0) or 0.0),
        }

        processor_kwargs = {
            "sampling_rate": sample_rate,
            "duplex_waveform_sha256": waveform_sha256,
            "duplex_ref_audio_sha256": ref_audio_sha256,
            "duplex_prior_audio_sha256": prior_audio_shas,
            "duplex_prior_audio_count": len(prior_clips),
        }
        if scheme01:
            extra["duplex_streaming_assembly"]["mask_source"] = assembly.scheme01_mask_source
            processor_kwargs.update(
                duplex_waveform_sha256=request_id,
                scheme01_audio_spans=assembly.scheme01_audio_spans,
                scheme01_audio_placeholder_id=assembly.scheme01_audio_placeholder_id,
                scheme01_embedding_digests=[
                    row["scheme01_unit"]["encoder_input"].get("embedding_sha256") for row in timeline
                ],
            )
        training_media = {"audios": assembly.audios}
        images = _streaming_images(duplex_meta.get("video_frames"), unit_seconds, assembly.kept_units)
        if images:
            training_media["images"] = images

        return AgentLoopOutput(
            prompt_ids=assembly.prompt_ids,
            response_ids=assembly.response_ids,
            response_mask=assembly.response_mask,
            response_logprobs=assembly.response_logprobs,
            multi_modal_data=training_media,
            mm_processor_kwargs=processor_kwargs,
            num_turns=len(kept_timeline) + 1,
            metrics=metrics,
            extra_fields=extra,
        )