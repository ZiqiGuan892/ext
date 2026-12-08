"""Streaming Omni 风格的逐 unit agent loop（双工音频）。

参考 ``verl-streaming-omni-submit`` 的 ``ToolAgentLoop._run_streaming``：

- prompt 只放 system 上下文（+ ref audio），不把整段用户音频塞进 prompt；
- 每个 unit 的 observation（音频 span / unit 帧）追加到 response 区，mask=0；
- 每个 unit 模型生成的 token 追加到 response 区，mask=1；
- 最终训练序列 = ``prompt + [unit input(0) + unit output(1)] * N``。

本仓的引擎仍然是 ``DuplexStrategy``（单 session 连续流），因此这里的做法是：
先让引擎跑完整条样本拿到 per-unit ``token_ids``，再用
:mod:`verl_omni_ext.features.fullduplex.streaming_assembly` 重建训练序列。

启用方式（``duplex_streaming_agent`` 是唯一的双工装配路径，重建依赖引擎真实流）::

    export MAX_RESPONSE_LENGTH=4096   # 133 s 样本约 2.4k token

``AgentLoopWorkerTQDuplex`` 把 ``agent_name`` 固定切到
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

from .prefill_assembly_dump import prefill_record, write_prefill_assembly
from .scheme01_audio import embedding_cache_identity, uses_share_audio
from .streaming_assembly import (
    DuplexTokenIds,
    assemble_context_receipts,
    assemble_scheme01_sequence,
    assemble_streaming_sequence,
    build_system_prompt_ids,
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
        prior_reply_units = duplex_meta.pop("prior_reply_units", None)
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
        # max_units 唯一真源是 config.duplex.max_units（yaml `duplex.max_units`，
        # CLI ++actor_rollout_ref.rollout.duplex.max_units=N 覆盖）。
        max_units = int(getattr(cfg, "max_units", 0) or 0)
        scheme01 = uses_share_audio(duplex_meta)
        context_prefill = duplex_meta.get("scheme01_context_prefill") is True
        # b800/context 统一走 TQ 内存传输（b800_take_inputs RPC），无 file 落盘模式。
        transport = "tq" if (scheme01 or context_prefill) else None
        request_id = uuid4().hex
        if scheme01 and (ref_audio is not None or duplex_meta.get("video_frames")):
            raise ValueError("B800 replay requires a single user audio input")
        if context_prefill:
            # context prefill 走 vllm-omni TQ 传输：单条 live 音轨、960ms 原生时钟。
            if ref_audio is not None or duplex_meta.get("video_frames"):
                raise ValueError("B800 context prefill requires a single live audio track")
        if scheme01 or context_prefill:
            duplex_meta["scheme01_cache_id"] = request_id

        token_ids = DuplexTokenIds.resolve(self.tokenizer, self.processor)
        prompt_ids, ref_trimmed, _ = build_system_prompt_ids(
            self.tokenizer,
            instructions=instructions,
            ref_audio=ref_audio,
            initial_user_text=initial_user_text,
            token_ids=token_ids,
            # 策略类按 checkpoint 判别（4.5 / 5.0 / Huanyu），agent loop 只拿得到
            # ``actor_rollout_ref.model``，policy 会从它的 ``path`` 读 config.json。
            model_config=getattr(self.config.actor_rollout_ref, "model", None),
        )

        # 引擎音频 embedding 缓存的内容 key。user audio 直接用 dataset 已算好、
        # strategy 会逐字节校验的 fingerprint sha256；ref audio 在这里对 trim 后
        # 的波形做内容哈希（引擎与训练用同一段）。
        fingerprint = duplex_meta.get("audio_fingerprint")
        waveform_sha256 = fingerprint.get("sha256") if isinstance(fingerprint, Mapping) else None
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
        if waveform_sha256:
            engine_duplex_meta["waveform_sha256"] = waveform_sha256
        if ref_audio_sha256:
            engine_duplex_meta["ref_audio_sha256"] = ref_audio_sha256
        engine_mm["duplex_meta"] = engine_duplex_meta
        logger.warning(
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
        audio_bundle = extra.pop("scheme01_audio_bundle", None)
        context_packet = extra.pop("duplex_context_inputs", None)
        if context_prefill:
            if (not isinstance(context_packet, dict) or context_packet.get("request_key") != request_id
                    or not context_packet.get("session_id") or audio_bundle is not None):
                raise ValueError(f"context prefill {request_id}: missing or mismatched vllm-omni receipt")
        elif context_packet is not None:
            raise ValueError("unexpected vllm-omni context receipt on a non-context trajectory")
        elif transport == "tq":
            if not isinstance(audio_bundle, dict) or audio_bundle.get("request_key") != request_id:
                raise ValueError(f"B800 TQ request {request_id}: missing or mismatched audio bundle")
            if not isinstance(audio_bundle.get("session_id"), str) or not audio_bundle["session_id"]:
                raise ValueError(f"B800 TQ request {request_id}: audio bundle has no native session ID")
        elif audio_bundle is not None:
            raise ValueError("B800 audio bundle received outside TQ transport")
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

        assembly_dir = os.environ.get("DUPLEX_ASSEMBLY_DUMP_DIR", "").strip()
        readable = None
        if context_prefill and assembly_dir:
            try:
                readable = prefill_record(duplex_meta, prior_reply_units, timeline, request_id, self.tokenizer)
            except (KeyError, TypeError, ValueError):
                logger.exception("Could not build the prefill assembly timeline for request %s", request_id)

        _probe = lambda tag, seq: logger.warning(
            "[assembly_probe] %s len=%d head=%s tail=%s", tag, len(seq), list(seq[:16]), list(seq[-16:]))

        _probe("prompt", prompt_ids)
        if context_prefill or scheme01:
            envelopes = extra.get("reply_meta") or []
            envelope = (envelopes[0].get("scheme01") or {}) if envelopes else {}
            prefix_units = duplex_meta["scheme01_source"]["shared_prefix_units"]
            if envelope.get("shared_prefix_units") != prefix_units or envelope.get("stop_unit") is None:
                raise ValueError("B800 replay requires the duplex_audio builder's validated event-window boundaries")
            limits = dict(shared_prefix_units=prefix_units, stop_unit=envelope["stop_unit"],
                          prompt_length=self.rollout_config.prompt_length, response_length=response_length)
            if context_prefill:
                assembly = assemble_context_receipts(context_packet, timeline, **limits)
                observation_source = "vllm_omni_native_receipt"
                trace_dir = os.getenv("B800_PREFILL_TRACE_DIR", "").strip()
                if trace_dir:
                    import json
                    from pathlib import Path
                    path = Path(trace_dir) / f"{request_id}.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    source = duplex_meta["scheme01_source"]
                    trace = {
                        "sample_id": source["sample_id"], "request_id": request_id,
                        "session_id": context_packet["session_id"], "prompt_ids": assembly.prompt_ids,
                        "episode_offset_ms": source["episode_offset_ms"],
                        "reward_opportunities": source["opportunities"],
                        "reward_target": source["ground_truth"].get("target"),
                        "response_ids": assembly.response_ids, "response_mask": assembly.response_mask,
                        "expected_rollout_logprobs": assembly.response_logprobs,
                        "audio_spans": assembly.scheme01_audio_spans, "scheduled_prefills": assembly.scheduled_prefills,
                        "context_refeeds": assembly.context_refeeds,
                        "appends": [
                            {key: receipt[key] for key in ("seq", "kind", "offset", "prompt_length", "sampled_ids",
                                                            "sampled_log_probs", "sampled_trainable")}
                            for receipt in context_packet["appends"]
                        ],
                    }
                    path.write_text(json.dumps(trace) + "\n", encoding="utf-8")
            else:
                assembly = assemble_scheme01_sequence(
                    timeline, token_ids, **limits, output_log_probs=getattr(output, "log_probs", None),
                )
                observation_source = "scheme01_native_receipt"
        else:
            assembly = assemble_streaming_sequence(
                tokenizer=self.tokenizer,
                processor=self.processor,
                timeline=timeline,
                waveform=waveform,
                system_prompt_ids=prompt_ids,
                ref_audio=ref_trimmed,
                output_log_probs=getattr(output, "log_probs", None),
                response_length=response_length,
                unit_samples=unit_samples,
                sample_rate=sample_rate,
                stream_token_ids=stream_token_ids or None,
                max_units=max_units or None,
                token_ids=token_ids,
            )
            observation_source = "engine_stream"
        _probe("response", assembly.response_ids)

        if readable is not None and assembly_dir:
            readable.update(prompt_length=len(assembly.prompt_ids), response_length=len(assembly.response_ids))
            try:
                path = write_prefill_assembly(assembly_dir, readable)
                _log_once("assembly_dump", f"[assembly_dump] {path}")
            except OSError:
                logger.exception("Could not write assembly dump for request %s to %s", request_id, assembly_dir)

        audio_items = len(assembly.scheme01_audio_spans) if (scheme01 or context_prefill) else len(assembly.audios)
        _log_once(
            "assembly",
            "[duplex-streaming] "
            f"prompt={len(assembly.prompt_ids)} response={len(assembly.response_ids)} "
            f"units={assembly.kept_units}/{len(timeline)} audio_items={audio_items} "
            f"required={assembly.required_response_length} response_length={response_length} "
            f"ref_tokens={assembly.ref_audio_tokens} max_units={max_units or 'all'} "
            f"observation={observation_source} truncated={assembly.truncated}",
        )
        if not assembly.truncated and assembly.required_response_length > int(response_length * 0.9):
            _log_once(
                "budget_warning",
                "[duplex-streaming] WARNING response budget is above 90%: "
                f"required={assembly.required_response_length} response_length={response_length}; "
                "raise MAX_RESPONSE_LENGTH or cap duplex.max_units",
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
            "ref_audio_tokens": assembly.ref_audio_tokens,
            "unit_samples": unit_samples,
            "observation_source": observation_source,
            "max_units": max_units or None,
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
        }
        if context_prefill:
            extra["duplex_streaming_assembly"].update(
                input_transport="tq", mask_source=assembly.scheme01_mask_source,
                request_id=request_id, native_session_id=context_packet["session_id"],
                sample_id=duplex_meta["scheme01_source"]["sample_id"],
                prompt_tokens=len(assembly.prompt_ids),
            )
            processor_kwargs.update(
                duplex_context_request_id=request_id,
                duplex_context_ids=assembly.prompt_ids + assembly.response_ids,
                duplex_context_refeeds=assembly.context_refeeds,
                duplex_context_spans=assembly.scheme01_audio_spans,
                duplex_context_prefills=assembly.scheduled_prefills,
            )
        elif scheme01:
            extra["duplex_streaming_assembly"]["mask_source"] = assembly.scheme01_mask_source
            extra["duplex_streaming_assembly"]["input_transport"] = transport
            processor_kwargs.update(
                duplex_waveform_sha256=request_id,
                scheme01_input_transport=transport,
                scheme01_audio_spans=assembly.scheme01_audio_spans,

                scheme01_audio_placeholder_id=assembly.scheme01_audio_placeholder_id,
                scheme01_embedding_digests=[
                    row["scheme01_unit"]["encoder_input"].get("embedding_sha256") for row in timeline
                ],
            )
        training_media = {"audios": assembly.audios}
        if context_prefill:
            training_media["duplex_context_audio"] = {key: context_packet[key] for key in ("request_key", "shape", "bf16")}
        if audio_bundle is not None:
            training_media["scheme01_audio_bundle"] = audio_bundle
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
