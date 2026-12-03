"""把原 ``../vllm-omni`` 工作树里的 RL 改动迁进 ext（模型 worker 侧）。

服务进程侧见 ``vllm_omni_compat``；本模块只装 worker 进程里生效的东西：

- ``NPUARModelRunner._build_multimodal_outputs``：text-only stage 不再整块
  ``return None``，保留非 tensor payload（``duplex_prompt_token_ids`` /
  ``duplex_token_offset`` 必须回到客户端）。
- ``MiniCPMO45OmniForConditionalGeneration`` / ``MiniCPMO50DuplexStage0Mixin``
  的 RL logprob：1-stage duplex 采样器绕过了 vLLM 默认 sampler，必须自己用
  「训练侧会重算的分布」（全词表、惩罚 + 温度）构造 ``LogprobsTensors``。
  同时补 ``duplex_token_offset`` 元数据和 4.5 NPU 单 token decode 的 squeeze
  修正。

安装点：Huanyu 的 ``worker_extension_cls`` 在 worker 构造模型之前 import，
模块级调用 ``install_vllm_omni_worker_patches()``；安装失败直接抛，worker 起不来
好过训练时静默无 logprob。

未迁移的子项：``num_nans`` / ``num_nans_in_logits`` 透传。它只是 NaN 计数诊断，
不影响 rollout/logprob 正确性；宿主 vLLM 0.28 里两个字段都是可选默认值。真要
透传需整段复制 ``NPUARModelRunner.execute_model``，收益不匹配风险。
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
from typing import Any

import torch
import torch.nn.functional as F

from verl_omni_ext._patchkit import idempotent_patch
from .. import scheme01_worker

logger = logging.getLogger(__name__)

_MODEL_MODULES = {
    "minicpmo45": "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni",
    "minicpmo50": "vllm_omni.model_executor.models.minicpmo_5_0.duplex_stage0",
    "minicpmo50_omni": "vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni",
}
_STAGE0_RUNTIME_MODULE = "vllm_omni.experimental.fullduplex.minicpmo50.stage0"
_NPU_RUNNER_MODULE = "vllm_omni.platforms.npu.worker.npu_ar_model_runner"

_TEMPERATURE_DEFAULT = 0.7
_REPETITION_PENALTY = 1.05
_REPETITION_HISTORY_SIZE = 512


def _build_logprobs_tensors(
    *,
    sampled_ids: list[int],
    sampled_logprobs: list[tuple[float, torch.Tensor | None]],
    num_logprobs: int,
    scored_token_ids: dict[int, list[int]],
    device: torch.device | str,
):
    """按 vLLM 约定构造 ``LogprobsTensors``。

    ``num_logprobs == 0`` 也返回 ``[rows, 1]``： scheduler 认为「请求要了
    logprobs」就必须有 tensor，返回 None 违约。列布局：col 0 = 实际发出的
    token，其后是 top-k 或显式请求的 token id。
    """
    from vllm.v1.outputs import LogprobsTensors

    num_rows = len(sampled_ids)
    scored_width = max((len(scored_token_ids.get(row, ())) for row in range(num_rows)), default=0)
    num_cols = 1 + max(num_logprobs, scored_width)
    logprob_token_ids = torch.zeros((num_rows, num_cols), dtype=torch.int32, device=device)
    logprobs = torch.full((num_rows, num_cols), float("-inf"), dtype=torch.float32, device=device)
    selected_token_ranks = torch.zeros((num_rows,), dtype=torch.int32, device=device)
    vocab_size = 0
    for row_idx, (sampled_id, (logp, row_lprobs)) in enumerate(zip(sampled_ids, sampled_logprobs)):
        logprob_token_ids[row_idx, 0] = int(sampled_id)
        logprobs[row_idx, 0] = float(logp)
        if row_lprobs is None:
            continue
        vocab_size = row_lprobs.shape[-1]
        selected_token_ranks[row_idx] = int((row_lprobs > float(logp)).sum().item())
        scored_row = [int(tid) for tid in scored_token_ids.get(row_idx, ()) if 0 <= int(tid) < vocab_size]
        if scored_row:
            requested = torch.as_tensor(scored_row, dtype=torch.int64, device=device)
            logprob_token_ids[row_idx, 1 : len(scored_row) + 1] = requested.to(torch.int32)
            logprobs[row_idx, 1 : len(scored_row) + 1] = row_lprobs[requested]
        elif num_logprobs > 0:
            top_lprobs, top_ids = torch.topk(row_lprobs, k=num_logprobs, dim=-1)
            logprob_token_ids[row_idx, 1:] = top_ids.to(torch.int32)
            logprobs[row_idx, 1:] = top_lprobs
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=logprobs,
        selected_token_ranks=selected_token_ranks,
    )


def _logprob_demand(sampling_metadata) -> tuple[bool, int, dict[int, list[int]], int]:
    """返回 (wants, num_logprobs, scored_token_ids, 上限降级标记)。"""
    max_num_logprobs = getattr(sampling_metadata, "max_num_logprobs", None)
    scored_token_ids = getattr(sampling_metadata, "logprob_token_ids", None) or {}
    wants = max_num_logprobs is not None or bool(scored_token_ids)
    num_logprobs = 0 if max_num_logprobs is None else int(max_num_logprobs)
    return wants, num_logprobs, scored_token_ids, max_num_logprobs


def _prefill_report_temperature(prefix: str) -> float | None:
    if prefix != "minicpmo50" or os.environ.get("HUANYU_RAW_ROLLOUT_LOGPROBS") != "1":
        return None
    value = os.environ.get("DUPLEX_PREFILL_REPORT_TEMPERATURE")
    if value is None:
        return None
    temperature = float(value)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"DUPLEX_PREFILL_REPORT_TEMPERATURE must be finite and positive, got {value!r}")
    return temperature


def _report_distribution(self, logits, sampling_metadata, row_idx: int, *, prefix: str):
    """采样时用的行为分布（全词表、惩罚 + 温度），返回 log_softmax 行。

    force-listen 行拿到的是 one-hot mask 后的 logits，必须换成 mask 前的快照
    （``prepare_duplex_sampling`` wrapper 保存），否则 logprob 恒为 0。

    x16 smoke 在 raw 模式用 actor 的温度归一化门控前的 logits。
    其他 raw 调用沿用温度 1。原生采样器已在进入这里之前选好 token。
    """
    report_logits_map = getattr(self, f"_verl_{prefix}_force_listen_report_logits", None) or {}
    report = report_logits_map.pop(row_idx, None)
    temperature = _prefill_report_temperature(prefix)
    if temperature is not None:
        before_gate = getattr(self, "_verl_prefill_report_logits", {}).pop(row_idx, None)
        if before_gate is None:
            raise RuntimeError(f"x16 prefill: missing pre-gate logits for sampled row {row_idx}")
        result = F.log_softmax(before_gate.float() / temperature, dim=-1).squeeze(0)
        _report_duplex_snapshot_once(
            "prefill_actor_logprobs",
            f"[prefill-smoke-logprob] source=pre_gate actor_temperature={temperature:g}",
        )
        return result
    report_logits = (report if report is not None else logits).clone()
    if os.environ.get("HUANYU_RAW_ROLLOUT_LOGPROBS", "0") == "1":
        return F.log_softmax(report_logits.float(), dim=-1).squeeze(0)

    state_for_row = getattr(self, f"_{prefix}_duplex_state_for_row")
    state = state_for_row(row_idx)
    output_token_ids = getattr(sampling_metadata, "output_token_ids", None) or []
    raw_recent = output_token_ids[row_idx] if row_idx < len(output_token_ids) else []
    recent_tokens = [int(token_id) for token_id in raw_recent if isinstance(token_id, int) and token_id >= 0]
    repetition_tokens = getattr(state, "generated_tokens", None) or recent_tokens
    for token_id in set(repetition_tokens[-_REPETITION_HISTORY_SIZE:]):
        if 0 <= token_id < report_logits.shape[-1]:
            report_logits[0, token_id] /= _REPETITION_PENALTY

    temperature = float(
        self._sampling_metadata_value(sampling_metadata, "temperature", row_idx, _TEMPERATURE_DEFAULT)
    )
    if temperature > 0:
        report_logits = report_logits / temperature
    return F.log_softmax(report_logits.float(), dim=-1).squeeze(0)


def _wrap_prepare_duplex_sampling(original, *, prefix: str):
    report_attr = f"_verl_{prefix}_force_listen_report_logits"

    def prepare_duplex_sampling(self, logits, sampling_metadata, rows):
        # row -> (request_id, seq)：decode-order 落盘在 sampler 侧按行取。
        try:
            self._verl_duplex_row_request_seqs = {
                row.row_idx: (row.request_id, row.seq)
                for row in rows
                if row.row_idx is not None and row.seq is not None
            }
        except Exception:  # noqa: BLE001 - 标注失败不阻断正常采样
            self._verl_duplex_row_request_seqs = {}
        actor_report = _prefill_report_temperature(prefix) is not None
        if actor_report:
            self._verl_prefill_report_logits = {}
        clones: dict[int, torch.Tensor] = {}
        if getattr(self, "model_stage", None) == "llm" and logits.ndim == 2:
            for row in rows:
                row_idx = row.row_idx
                if 0 <= row_idx < logits.shape[0]:
                    clones[row_idx] = logits[row_idx : row_idx + 1].clone()
        setattr(self, report_attr, {})
        original(self, logits, sampling_metadata, rows)
        if actor_report and _logprob_demand(sampling_metadata)[0]:
            # The native prepare hook can also gate rows with multiple legal tokens.
            # Keep the pre-gate rows until the sampler returns the emitted IDs.
            self._verl_prefill_report_logits = clones

        token_ids = getattr(self, f"_{prefix}_native_duplex_token_ids")()
        listen_id = int(token_ids.get("listen_token_id", -1))
        if listen_id < 0 or listen_id >= logits.shape[-1]:
            return
        report: dict[int, torch.Tensor] = {}
        for row_idx, clone in clones.items():
            row = logits[row_idx]
            masked = int(torch.isneginf(row).sum().item()) == row.numel() - 1 and float(row[listen_id].item()) == 0.0
            if masked:
                report[row_idx] = clone
        setattr(self, report_attr, report)

    return prepare_duplex_sampling


def _sample_minicpmo45_native_duplex_stage0(self, logits, sampling_metadata, *, duplex_rows=None):
    """4.5 stage-0 采样器 + RL logprob（复刻 ``../vllm-omni`` 的行为）。"""
    if self.model_stage != "llm" or logits.ndim != 2 or logits.shape[0] == 0:
        return None
    token_ids = self._minicpmo45_native_duplex_token_ids()
    unit_id = token_ids.get("unit_token_id", -1)
    if unit_id < 0:
        return None
    native_rows = self._minicpmo45_native_duplex_prompt_rows(
        sampling_metadata,
        unit_id,
        logits.shape[0],
        duplex_rows=duplex_rows,
    )
    if not native_rows or len(native_rows) != logits.shape[0]:
        if getattr(self, "_minicpmo45_active_duplex_rows", None):
            logger.warning(
                "MiniCPM-o duplex rows are batched with non-duplex rows; "
                "falling back to the generic sampler for this step."
            )
        return None

    wants, num_logprobs, scored_token_ids, max_num_logprobs = _logprob_demand(sampling_metadata)
    if max_num_logprobs is not None and int(max_num_logprobs) >= logits.shape[-1]:
        # ``logprobs=-1`` 被当成词表大小；AR scheduler 要求 rank-2 行，退回
        # 「只报采样 token」而不是物化 [rows, vocab+1]。
        logger.warning(
            "MiniCPM-o duplex stage-0 sampler does not support full-vocabulary logprobs; "
            "reporting the sampled token only."
        )
        num_logprobs = 0

    from vllm.v1.outputs import SamplerOutput

    sampled_ids: list[int] = []
    sampled_logprobs: list[tuple[float, torch.Tensor | None]] = []
    for row_idx in range(logits.shape[0]):
        row_logits = logits[row_idx : row_idx + 1].clone()
        emitted = self._sample_minicpmo45_native_duplex_row(
            row_logits,
            sampling_metadata,
            row_idx=row_idx,
            token_ids=token_ids,
        )
        self._record_minicpmo45_duplex_terminator(row_idx, emitted, token_ids)
        sampled_ids.append(int(emitted))
        if wants:
            row_lprobs = _report_distribution(self, row_logits, sampling_metadata, row_idx, prefix="minicpmo45")
            sampled_logprobs.append((float(row_lprobs[int(emitted)].item()), row_lprobs))

    logprobs_tensors = None
    if wants:
        logprobs_tensors = _build_logprobs_tensors(
            sampled_ids=sampled_ids,
            sampled_logprobs=sampled_logprobs,
            num_logprobs=num_logprobs,
            scored_token_ids=scored_token_ids,
            device=logits.device,
        )
    return SamplerOutput(
        sampled_token_ids=torch.tensor(sampled_ids, device=logits.device, dtype=torch.int32).unsqueeze(-1),
        logprobs_tensors=logprobs_tensors,
    )


def _wrap_preprocess_45(original):
    """4.5 的 ``preprocess`` 与 5.0 的 ``duplex_preprocess`` 返回形状相同。"""

    def preprocess(self, input_ids, input_embeds=None, **kwargs):
        result = original(self, input_ids, input_embeds, **kwargs)
        if not isinstance(result, tuple) or len(result) != 3:
            return result
        info = result[2]
        duplex = info.get("duplex") if isinstance(info, dict) else None
        if isinstance(duplex, dict) and "duplex_prompt_token_ids" in duplex and "duplex_token_offset" not in duplex:
            try:
                offset = max(0, int(kwargs.get("duplex_token_offset", 0)))
            except (TypeError, ValueError):
                offset = 0
            duplex["duplex_token_offset"] = offset
        return result

    return preprocess


def _wrap_forward_45(original):
    """4.5 forward 补 squeeze 修正 + ``duplex_token_offset`` 行。"""

    def forward(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if getattr(self, "model_stage", None) != "llm" or not hasattr(result, "_replace"):
            return result

        text_hidden_states = result.text_hidden_states
        if isinstance(text_hidden_states, torch.Tensor) and text_hidden_states.ndim == 1:
            # NPU 单 token decode：thinker 已经丢掉 batch 维，盲 squeeze(0) 会把
            # (1, 4096) 压成 (4096,) 并弄坏 lm_head matmul。
            text_hidden_states = text_hidden_states.unsqueeze(0)

        multimodal_outputs = result.multimodal_outputs
        if isinstance(multimodal_outputs, dict):
            latent = multimodal_outputs.get("latent")
            if isinstance(latent, torch.Tensor) and latent.ndim == 1:
                multimodal_outputs["latent"] = latent.unsqueeze(0)
            runtime_info = kwargs.get("runtime_additional_information")
            if isinstance(runtime_info, list) and runtime_info:
                offset_rows = []
                for req_info in runtime_info:
                    duplex = req_info.get("duplex") if isinstance(req_info, dict) else None
                    offset = duplex.get("duplex_token_offset") if isinstance(duplex, dict) else None
                    offset_rows.append(int(offset) if isinstance(offset, int) and offset >= 0 else None)
                if any(row is not None for row in offset_rows):
                    multimodal_outputs["duplex_token_offset"] = offset_rows
        return result._replace(text_hidden_states=text_hidden_states)

    return forward


_ENGINE_CACHE_REPORTED: set[str] = set()
_DUPLEX_SNAPSHOT_REPORTED: set[str] = set()
_DECODE_ORDER_SUBDIR = "duplex_decode_order"
# request_id -> (full prompt token ids, new-span offset).  Published from the
# engine worker to the same data-plane output; never persisted.
_DUPLEX_PROMPT_SNAPSHOTS: dict[str, tuple[list[int], int]] = {}
# request_id/session_id -> exact B800 unit observation (input_ids).  Same
# data-plane output, no per-unit file.
_SCHEME01_UNIT_SNAPSHOTS: dict[str, dict] = {}
# 一次性诊断：dump 双工行原始分布 top-k（env 门控）。
_DUPLEX_LOGIT_DUMP_ENV = "HUANYU_DUPLEX_LOGIT_DUMP_DIR"
_DUPLEX_LOGIT_DUMP_MAX_ROWS = 2000


def _write_duplex_decode_order(records: list[tuple[str, int, int]]) -> None:
    """把引擎 sampler 实际发出的 token 按 decode 顺序追加到共享 cache。"""
    if not records:
        return
    try:
        from verl_omni_ext.models.qwen3_6_huanyu import engine_cache

        root = engine_cache.cache_dir()
        if not root:
            return
        directory = os.path.join(root, _DECODE_ORDER_SUBDIR)
        os.makedirs(directory, exist_ok=True)
        by_request: dict[str, list[str]] = {}
        for request_id, seq, token in records:
            by_request.setdefault(str(request_id), []).append(
                json.dumps({"request_id": str(request_id), "seq": int(seq), "token": int(token)})
            )
        for request_id, lines in by_request.items():
            with open(os.path.join(directory, f"{request_id}.jsonl"), "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        _report_duplex_snapshot_once(
            "decode_order_written",
            f"[duplex-decode-order] wrote {len(records)} tokens across {len(by_request)} requests",
        )
    except Exception as exc:  # noqa: BLE001 - 观测旁路不能拖垮引擎
        _report_duplex_snapshot_once(
            "decode_order_error",
            f"[duplex-decode-order] write failed: {type(exc).__name__}: {exc}",
        )


def _report_duplex_snapshot_once(tag: str, message: str) -> None:
    if tag in _DUPLEX_SNAPSHOT_REPORTED:
        return
    _DUPLEX_SNAPSHOT_REPORTED.add(tag)
    logger.warning(message)
    print(message, flush=True)


def _dump_duplex_row_distribution(self, row_idx: int, emitted: int, row_lprobs) -> None:
    """诊断（env 门控，默认关）：dump 双工 decode 行的**原始**分布。

    用于判定引擎报告 logprob 的口径：若发出 token（如 unit 头的 speak）在
    原始分布里排在 top5 之外、logprob 很低，而上报值却接近 0，说明报告被
    gate 重归一化；若原始分布本来就偏向它，则差异在训练侧上下文。
    """
    directory = os.environ.get(_DUPLEX_LOGIT_DUMP_ENV, "").strip()
    if not directory:
        return
    tp0 = getattr(self, "_minicpmo50_duplex_tp0", None)
    if callable(tp0):
        try:
            if not tp0():
                return
        except Exception:  # noqa: BLE001
            pass
    counter = int(getattr(self, "_duplex_logit_dump_count", 0))
    if counter >= _DUPLEX_LOGIT_DUMP_MAX_ROWS:
        return
    self._duplex_logit_dump_count = counter + 1
    try:
        top_lp, top_ids = torch.topk(row_lprobs, k=5, dim=-1)
        payload = {
            "pid": os.getpid(),
            "seq_no": counter,
            "row_idx": int(row_idx),
            "emitted": int(emitted),
            "emitted_raw_logprob": float(row_lprobs[int(emitted)].item()),
            "top5": [
                [int(t), round(float(v), 4)]
                for t, v in zip(top_ids.reshape(-1).tolist(), top_lp.reshape(-1).tolist())
            ],
        }
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "duplex_logit_dump_%d.jsonl" % os.getpid())
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
    except Exception as exc:  # noqa: BLE001 - 诊断 dump 永不打断推理
        _report_duplex_snapshot_once(
            "logit_dump_error",
            f"[duplex-logit-dump] failed: {type(exc).__name__}: {exc}",
        )


def _report_engine_cache_once(tag: str, message: str) -> None:
    if tag in _ENGINE_CACHE_REPORTED:
        return
    _ENGINE_CACHE_REPORTED.add(tag)
    logger.warning(message)
    print(message, flush=True)


def _engine_cache_state(args, kwargs):
    state = kwargs.get("state")
    if state is None and args:
        state = args[0]
    return state


def _engine_cache_runtime_config(args, kwargs) -> dict:
    runtime_config = kwargs.get("runtime_config")
    if runtime_config is None and len(args) >= 3:
        runtime_config = args[2]
    return runtime_config if isinstance(runtime_config, dict) else {}


def _placeholder_runs(token_ids: list[int], placeholder: int) -> list[tuple[int, int]]:
    """返回 ``placeholder`` 连续段（半开 ``[start, end)``）。

    live unit 缓存、prior unit 缓存两处共用；
    只认同一类占位 token，wrapper/文本 token 自然切断连续段。
    """
    runs: list[tuple[int, int]] = []
    index = 0
    total = len(token_ids)
    while index < total:
        if int(token_ids[index]) != placeholder:
            index += 1
            continue
        end = index
        while end < total and int(token_ids[end]) == placeholder:
            end += 1
        runs.append((index, end))
        index = end
    return runs


def _write_engine_unit_embeddings(self, state, result, start_index: int) -> None:
    from verl_omni_ext.models.qwen3_6_huanyu import engine_cache

    root = engine_cache.cache_dir()
    if not root or state is None or not isinstance(result, dict) or not result.get("success"):
        return
    waveform_sha = getattr(state, "_duplex_waveform_sha256", None)
    if not isinstance(waveform_sha, str) or not waveform_sha:
        _report_engine_cache_once(
            "waveform_hash_missing",
            "[huanyu-engine-cache] dataset audio sha256 missing on session state; per-unit cache "
            "disabled. Check that duplex_meta.audio_fingerprint.sha256 reaches runtime_config.",
        )
        return
    token_ids = list(result.get("input_token_ids") or [])
    embeds = result.get("inputs_embeds")
    if not token_ids or embeds is None:
        return
    append = scheme01_worker.CURRENT_APPEND.get()
    if append is not None:
        if int(state.audio_chunk_idx) > start_index:
            # finish() verified the suffix of this exact append. The system
            # text is free to quote an audio pad and must not create a span.
            key = engine_cache.unit_key(waveform_sha, append.index)
            engine_cache.write_entry(root, key, embeds[-13:-1])
        return
    try:
        placeholder = int(self._audio_embedding_placeholder_token_id())
    except Exception:
        _report_engine_cache_once(
            "placeholder",
            "[huanyu-engine-cache] runtime exposes no audio placeholder id; per-unit cache disabled",
        )
        return
    built = int(getattr(state, "audio_chunk_idx", 0)) - int(start_index)
    if built <= 0:
        # 准备结果的重复读取：本次 append 没有新建 unit，不写缓存。
        return
    runs = _placeholder_runs(token_ids, placeholder)
    if len(runs) != built:
        _report_engine_cache_once(
            "count",
            f"[huanyu-engine-cache] unit observation mismatch built={built} runs={len(runs)}; "
            "skip caching this append",
        )
        return
    for offset, (begin, end) in enumerate(runs):
        # audio_chunk_idx 在 prior 泵后包含 prior audio units；缓存契约只认
        # live 0-based unit index，必须减掉 prior 偏移，否则训练读到的
        # unit_key 与引擎写入的错位。
        prior_count = int(getattr(state, "_duplex_prior_audio_count", 0) or 0)
        unit_index = int(start_index) - prior_count + offset
        if unit_index < 0:
            _report_engine_cache_once(
                "negative_unit",
                f"[huanyu-engine-cache] live unit index {unit_index} < 0 "
                f"(start={start_index}, prior={prior_count}); skip caching this append",
            )
            return
        try:
            engine_cache.write_entry(
                root,
                engine_cache.unit_key(waveform_sha, unit_index),
                embeds[begin:end],
            )
        except Exception as error:  # noqa: BLE001 - 缓存是加速项，不能中断 rollout
            _report_engine_cache_once(
                "write",
                f"[huanyu-engine-cache] unit {unit_index} write failed: "
                f"{type(error).__name__}: {error}",
            )
            return
    _report_engine_cache_once(
        "unit_written",
        f"[huanyu-engine-cache] unit entries written: units={len(runs)} "
        f"first={int(embeds[runs[0][0]:runs[0][1]].shape[0])} tokens "
        f"waveform={waveform_sha[:12]}",
    )


def _write_engine_ref_embedding(self, state, result) -> None:
    from verl_omni_ext.models.qwen3_6_huanyu import engine_cache

    root = engine_cache.cache_dir()
    if not root or state is None or result is None:
        return
    ref_sha = getattr(state, "_duplex_ref_audio_sha256", None)
    if not isinstance(ref_sha, str) or not ref_sha:
        _report_engine_cache_once(
            "ref_hash_missing",
            "[huanyu-engine-cache] ref audio sha256 missing on session state; the training ref span "
            "will miss the cache. Check that duplex_meta.ref_audio_sha256 reaches runtime_config.",
        )
        return
    try:
        engine_cache.write_entry(root, engine_cache.ref_key(ref_sha), result)
        _report_engine_cache_once(
            "ref_written",
            f"[huanyu-engine-cache] ref entry written: tokens={int(result.shape[0])} "
            f"ref={ref_sha[:12]}",
        )
    except Exception as error:  # noqa: BLE001
        _report_engine_cache_once(
            "ref_write",
            f"[huanyu-engine-cache] ref write failed: {type(error).__name__}: {error}",
        )


# 引擎 worker 侧 duplex session 状态逐出上限（防跨 step 累积泄漏）。
_DUPLEX_SESSION_CACHE_LIMIT_ENV = "HUANYU_DUPLEX_SESSION_CACHE_LIMIT"
_DUPLEX_SESSION_CACHE_LIMIT_DEFAULT = 64


def _evict_duplex_worker_sessions(model_stage) -> None:
    """逐出已完成 session 的引擎 worker 侧 stage0 状态（防单调内存泄漏）。

    引擎 ``duplex_preprocess`` 在 ``helper.sessions``（``(session_id, incarnation)``
    键）里保存逐 session 的流式编码器/上下文 embeds/音频缓冲状态；session 关闭
    只清 control plane 注册表，worker 侧字典只增不减——训练每步 256 个 session、
    每个 ~10-20MB（含 NPU 上的 context embeds 张量），长跑 host 与 NPU 内存单调
    上涨（2026-12-01 64 卡 75 步 run 实测 ~3GB/step，最终 OOM）。session 结束
    后不会再有 append：按插入序逐出最老条目是安全的；上限需远大于并发 session
    数（=ROLLOUT_MAX_NUM_SEQS），活跃 session 不会被误逐。0 关闭。
    """
    try:
        limit = int(os.environ.get(
            _DUPLEX_SESSION_CACHE_LIMIT_ENV, str(_DUPLEX_SESSION_CACHE_LIMIT_DEFAULT)))
    except ValueError:
        limit = _DUPLEX_SESSION_CACHE_LIMIT_DEFAULT
    if limit <= 0:
        return
    try:
        helper = getattr(model_stage, "_minicpmo50_duplex_data_plane_helper", None)
        if helper is None:
            accessor = getattr(model_stage, "_duplex_data_plane_helper", None)
            helper = accessor() if callable(accessor) else accessor
        sessions = getattr(helper, "sessions", None)
        if isinstance(sessions, dict) and len(sessions) > limit:
            stale = list(sessions.keys())[: len(sessions) - limit]
            for key in stale:
                sessions.pop(key, None)
            _report_duplex_snapshot_once(
                "session_evict",
                "[duplex-sessions] evicted %d finished worker-side session states "
                "(kept=%d limit=%d)" % (len(stale), len(sessions), limit),
            )
    except Exception:  # noqa: BLE001 - 泄漏防护不能打断推理
        pass


@idempotent_patch(
    name="vllm_omni_minicpmo50_duplex_input_snapshot",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexStage0Mixin",
    fingerprint="vllm_omni-xy",
    expected_signature="duplex_preprocess",
    probe_signature=True,
)
def _patch_50_duplex_input_snapshot(original, __patch_signature__=None):
    """在单次 preprocess 调用中关联 B800 包与实际编码，再写入请求快照。"""
    del __patch_signature__

    def duplex_preprocess(self, input_ids, input_embeds=None, **kwargs):
        _evict_duplex_worker_sessions(self)
        append = scheme01_worker.Append.from_duplex(kwargs.get("duplex"))
        token = scheme01_worker.CURRENT_APPEND.set(append)
        try:
            result = original(self, input_ids, input_embeds, **kwargs)
            if isinstance(result, tuple) and len(result) == 3:
                # prior append 不走 B800 append 分支（append.observed 为空），
                # 但 update_result 仍带完整 prompt + 本次 exact input_token_ids。
                # 无条件写快照，否则 prior 只剩 request 的 compact prompt。
                info = result[2]
                if isinstance(info, dict):
                    duplex_info = info.get("duplex")
                    if isinstance(duplex_info, dict):
                        content = duplex_info.get("duplex_prompt_token_ids")
                        unit_ids = duplex_info.get("input_token_ids")
                        if (
                            isinstance(content, (list, tuple))
                            and isinstance(unit_ids, (list, tuple))
                            and unit_ids
                            and len(unit_ids) <= len(content)
                            and list(content[-len(unit_ids):]) == [int(t) for t in unit_ids]
                        ):
                            offset = max(0, len(content) - len(unit_ids))
                            duplex_info["duplex_token_offset"] = offset
                            snapshot = ([int(t) for t in content], offset)
                            duplex_in = kwargs.get("duplex")
                            for key in (
                                kwargs.get("request_id"),
                                duplex_in.get("session_id") if isinstance(duplex_in, dict) else None,
                            ):
                                if isinstance(key, str) and key:
                                    _DUPLEX_PROMPT_SNAPSHOTS[key] = snapshot
                if append is not None and append.observed is not None:
                    info = result[2]
                    content = info.get("duplex", {}).get("duplex_prompt_token_ids") if isinstance(info, dict) else None
                    ids = append.observed["input_ids"]
                    if not isinstance(content, (list, tuple)) or list(content[-len(ids):]) != ids:
                        raise ValueError(f"B800 worker prompt tail differs from prefill at unit {append.index}")
                    duplex_info = info.get("duplex")
                    if isinstance(duplex_info, dict):
                        unit_snapshot = {
                            "unit_index": int(append.index),
                            "input_ids": [int(t) for t in ids],
                            "previous_token_id": append.observed.get("previous_token_id"),
                        }
                        duplex_info["scheme01_unit"] = unit_snapshot
                        duplex_in = kwargs.get("duplex")
                        for key in (
                            kwargs.get("request_id"),
                            duplex_in.get("session_id") if isinstance(duplex_in, dict) else None,
                        ):
                            if isinstance(key, str) and key:
                                _SCHEME01_UNIT_SNAPSHOTS[key] = unit_snapshot
                    if append.config.get("scheme01_audit_inputs") is True:
                        offset = int(kwargs.get("duplex_token_offset", 0))
                        if not append.observe_scheduled_slice(content, offset, result[0], result[1]):
                            # Chunked prefill will re-enter with the same unit and its next slice.
                            return result
                    # Publish the exact prompt slice boundary on the data plane.
                    # B800 appends do not populate duplex_token_offset in the
                    # engine; the current append span is the tail of the full
                    # prompt snapshot, so its start is unambiguous.
                    try:
                        try:
                            span_len = int(input_ids.shape[0])
                        except (AttributeError, TypeError, ValueError):
                            try:
                                span_len = len(input_ids)
                            except TypeError:
                                span_len = 0
                        # prior/live 的 update_result 带有本次 append 的 exact
                        # input_token_ids；request span 可能只是 compact 10 token，
                        # 用它算 offset 会把音频 marker 切掉。优先按 exact body
                        # 对齐 full prompt 的尾部。
                        unit_ids = duplex_info.get("input_token_ids")
                        if (
                            isinstance(content, (list, tuple))
                            and isinstance(unit_ids, (list, tuple))
                            and unit_ids
                            and len(unit_ids) <= len(content)
                            and list(content[-len(unit_ids):]) == [int(t) for t in unit_ids]
                        ):
                            span_len = len(unit_ids)
                        if span_len > 0 and isinstance(info, dict):
                            duplex_info = info.get("duplex")
                            if isinstance(duplex_info, dict):
                                duplex_info["duplex_token_offset"] = max(0, len(content) - span_len)
                        request_id = kwargs.get("request_id")
                        session_id = kwargs.get("duplex", {}).get("session_id") if isinstance(kwargs.get("duplex"), dict) else None
                        if span_len > 0:
                            snapshot = ([int(token) for token in content], max(0, len(content) - span_len))
                            for key in (request_id, session_id):
                                if isinstance(key, str) and key:
                                    _DUPLEX_PROMPT_SNAPSHOTS[key] = snapshot
                    except Exception as exc:  # noqa: BLE001 - 观测旁路不能拖垮引擎
                        _report_duplex_snapshot_once(
                            "write_error", f"[duplex-snapshot] write failed: {type(exc).__name__}: {exc}",
                        )
            return result
        finally:
            scheme01_worker.CURRENT_APPEND.reset(token)

    return duplex_preprocess


def _prior_cache_unit_samples() -> int:
    """prior cache 的 unit 长度必须和训练侧 prior_audio_clips 完全一致。"""
    try:
        from vllm_omni.experimental.fullduplex.minicpmo50.policy import MiniCPMO50DuplexPolicy

        return int(MiniCPMO50DuplexPolicy.CHUNKED_UNIT_SAMPLES)
    except Exception:  # noqa: BLE001 - 旧版 vllm-omni 没有该常量时按 960ms 网格
        return 15360


def _engine_cache_prior_index(args, kwargs):
    prior_index = kwargs.get("prior_index")
    if prior_index is None and len(args) >= 2:
        prior_index = args[1]
    try:
        return int(prior_index)
    except (TypeError, ValueError):
        return None


def _write_engine_prior_unit_embedding(self, state, result, prior_index) -> None:
    """chunk context prefill：把每个 prior 960ms unit 的引擎 embedding 落盘。

    与 live unit 不同，prior clip 不属于 dataset 的 live waveform，key 用
    clip 自身的 float32 sha256；训练侧 ``prior_audio_clips`` 产出同一段
    字节，因此不需要额外的 turn/unit 编号。
    """
    from verl_omni_ext.models.qwen3_6_huanyu import engine_cache

    root = engine_cache.cache_dir()
    if not root or state is None or not isinstance(result, dict) or not result.get("success"):
        return
    plan = getattr(state, "prior_units_plan", None)
    if prior_index is None or not isinstance(plan, list) or not (0 <= prior_index < len(plan)):
        return
    descriptor = plan[prior_index]
    if descriptor.get("kind") != "unit":
        return
    turn_index = int(descriptor.get("turn_index", 0))
    waveform = state.prior_audio_cache.get(turn_index)
    if waveform is None or not len(waveform):
        return
    start, stop = descriptor.get("audio_slice") or (0, 0)
    import numpy as np

    unit_samples = _prior_cache_unit_samples()
    clip = np.asarray(waveform[max(0, int(start)):max(0, int(stop))], dtype=np.float32)
    if len(clip) < unit_samples:
        # 与训练 prior_audio_clips / stage0 注入同构：尾片补零到完整 unit。
        clip = np.concatenate([clip, np.zeros(unit_samples - len(clip), dtype=np.float32)])
    elif len(clip) > unit_samples:
        clip = clip[:unit_samples]
    clip_sha = engine_cache.waveform_sha256(clip)

    token_ids = list(result.get("input_token_ids") or [])
    embeds = result.get("inputs_embeds")
    if not token_ids or embeds is None:
        return
    try:
        placeholder = int(self._audio_embedding_placeholder_token_id())
    except Exception:  # noqa: BLE001
        return
    runs = _placeholder_runs(token_ids, placeholder)
    if len(runs) != 1:
        _report_engine_cache_once(
            "prior_count",
            f"[huanyu-engine-cache] prior position {prior_index} has {len(runs)} audio runs; "
            "skip caching this unit",
        )
        return
    begin, end = runs[0]
    try:
        key = engine_cache.prior_key(clip_sha)
        engine_cache.write_entry(root, key, embeds[begin:end])
        _report_engine_cache_once(
            "prior_written",
            f"[huanyu-engine-cache] prior entry written: position={prior_index} "
            f"turn={turn_index} samples={len(clip)} tokens={end - begin} "
            f"sha={clip_sha[:12]} key={key[:12]}",
        )
    except Exception as error:  # noqa: BLE001 - 缓存是加速项，不能中断 rollout
        _report_engine_cache_once(
            "prior_write",
            f"[huanyu-engine-cache] prior position {prior_index} write failed: "
            f"{type(error).__name__}: {error}",
        )


@idempotent_patch(
    name="vllm_omni_minicpmo50_engine_embed_cache_prior",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni-xy",
    expected_signature="_stage_prior_unit_append",
    probe_signature=True,
)
def _patch_50_engine_cache_prior(original, __patch_signature__=None):
    """chunk context prefill：prior 泵的每个 unit 也写 embed cache。"""
    del __patch_signature__

    def _stage_prior_unit_append(self, *args, **kwargs):
        state = _engine_cache_state(args, kwargs)
        prior_index = _engine_cache_prior_index(args, kwargs)
        result = original(self, *args, **kwargs)
        _write_engine_prior_unit_embedding(self, state, result, prior_index)
        return result

    return _stage_prior_unit_append


@idempotent_patch(
    name="vllm_omni_minicpmo50_engine_embed_cache_context",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni-xy",
    expected_signature="_prepare_session_context",
    probe_signature=True,
)
def _patch_50_engine_cache_context(original, __patch_signature__=None):
    """把 session 的 waveform/ref 内容哈希挂到 state 上，供缓存写入使用。"""
    del __patch_signature__

    def _prepare_session_context(self, *args, **kwargs):
        # 必须在 original 之前写入：ref audio 的 embedding 是在
        # ``_prepare_session_context`` 内部计算的，写在返回之后会看到空哈希。
        state = _engine_cache_state(args, kwargs)
        runtime_config = _engine_cache_runtime_config(args, kwargs)
        if state is not None and isinstance(runtime_config, dict):
            state._duplex_waveform_sha256 = runtime_config.get("duplex_waveform_sha256")
            state._duplex_ref_audio_sha256 = runtime_config.get("duplex_ref_audio_sha256")
            state._duplex_prior_audio_count = int(runtime_config.get("duplex_prior_audio_count") or 0)
        result = original(self, *args, **kwargs)
        scheme01_worker.set_context(self, state, runtime_config)
        return result

    return _prepare_session_context


@idempotent_patch(
    name="vllm_omni_minicpmo50_engine_embed_cache_units",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni-xy",
    expected_signature="_stage_prefill_embeddings_only",
    probe_signature=True,
)
def _patch_50_engine_cache_units(original, __patch_signature__=None):
    """每次 append 成功后，把每个 unit 的真实音频 embedding 落到共享缓存。"""
    del __patch_signature__

    def _stage_prefill_embeddings_only(self, *args, **kwargs):
        state = _engine_cache_state(args, kwargs)
        start_index = int(getattr(state, "audio_chunk_idx", 0)) if state is not None else 0
        append = scheme01_worker.CURRENT_APPEND.get()
        if append is not None:
            append.prepare(self, state)
        result = original(self, *args, **kwargs)
        if append is not None:
            append.finish(self, state, result)
        _write_engine_unit_embeddings(self, state, result, start_index)
        return result

    return _stage_prefill_embeddings_only


@idempotent_patch(
    name="vllm_omni_minicpmo50_b800_grid_audio",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni-xy",
    expected_signature="_stage_grid_audio_embeddings",
    probe_signature=True,
)
def _patch_50_b800_grid(original, __patch_signature__=None):
    del __patch_signature__

    def grid(self, state, unit_pcm, unit_lookahead, *, final):
        append = scheme01_worker.CURRENT_APPEND.get()
        if append is None:
            return original(self, state, unit_pcm, unit_lookahead, final=final)
        return append.encode(self, state, unit_pcm, unit_lookahead)

    return grid


@idempotent_patch(
    name="vllm_omni_minicpmo50_engine_embed_cache_ref",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni-xy",
    expected_signature="_stage_ref_audio_embeddings",
    probe_signature=True,
)
def _patch_50_engine_cache_ref(original, __patch_signature__=None):
    """把 ref audio 的非流式 embedding 也缓存起来（训练侧 ref span 要用）。"""
    del __patch_signature__

    def _stage_ref_audio_embeddings(self, *args, **kwargs):
        state = kwargs.get("state")
        if state is None and len(args) > 1:
            state = args[1]
        result = original(self, *args, **kwargs)
        _write_engine_ref_embedding(self, state, result)
        return result

    return _stage_ref_audio_embeddings


@idempotent_patch(
    name="vllm_omni_minicpmo45_rl_logprobs",
    target_module=_MODEL_MODULES["minicpmo45"],
    target_attr="MiniCPMO45OmniForConditionalGeneration",
    fingerprint="vllm_omni-xy",
    expected_signature="_sample_minicpmo45_native_duplex_stage0",
    probe_signature=True,
)
def _patch_45_sampler(original, __patch_signature__=None):
    del original, __patch_signature__
    return _sample_minicpmo45_native_duplex_stage0


@idempotent_patch(
    name="vllm_omni_minicpmo45_prepare_report_logits",
    target_module=_MODEL_MODULES["minicpmo45"],
    target_attr="MiniCPMO45OmniForConditionalGeneration",
    fingerprint="vllm_omni-xy",
    expected_signature="prepare_duplex_sampling",
    probe_signature=True,
)
def _patch_45_prepare(original, __patch_signature__=None):
    del __patch_signature__
    return _wrap_prepare_duplex_sampling(original, prefix="minicpmo45")


@idempotent_patch(
    name="vllm_omni_minicpmo45_preprocess_token_offset",
    target_module=_MODEL_MODULES["minicpmo45"],
    target_attr="MiniCPMO45OmniForConditionalGeneration",
    fingerprint="vllm_omni-xy",
    expected_signature="preprocess",
    probe_signature=True,
)
def _patch_45_preprocess(original, __patch_signature__=None):
    del __patch_signature__
    return _wrap_preprocess_45(original)


@idempotent_patch(
    name="vllm_omni_minicpmo45_forward_offsets_squeeze",
    target_module=_MODEL_MODULES["minicpmo45"],
    target_attr="MiniCPMO45OmniForConditionalGeneration",
    fingerprint="vllm_omni-xy",
    expected_signature="forward",
    probe_signature=True,
)
def _patch_45_forward(original, __patch_signature__=None):
    del __patch_signature__
    return _wrap_forward_45(original)


@idempotent_patch(
    name="vllm_omni_minicpmo50_rl_logprobs",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexStage0Mixin",
    fingerprint="vllm_omni-xy",
    expected_signature="_sample_minicpmo50_native_duplex_stage0",
    probe_signature=True,
)
def _patch_50_sampler(original, __patch_signature__=None):
    """5.0 stage-0 采样器 wrapper：RL logprob 挂在 upstream 采样之后。

    历史实现是整函数替换（``del original`` + 一个 64 行的复刻）。复刻与 upstream
    的采样面存在行为差：upstream 的行采样器（``_sample_minicpmo50_native_duplex_row``）
    内含 20-token/chunk 截断、chat_wrap 噪声 token mask、turn 收口后的 force-listen
    锁存与 ``im_end→turn_eos`` 收口映射——替换版把这些全丢了，2748 实测 smoke 侧
    每 turn 输出 ~9 token 就 `<|turn_eos|>` 收口，而 serving（upstream 采样器）
    正常说完整句。

    wrapper 只做两件事：调 upstream 拿真实采样结果，再在其上补 RL 需要的
    per-token logprob 报告；非 duplex 行（upstream 返回 None）原样透传。这样
    upstream 采样器的演进不再被 ext 的复刻 shadow 掉。
    """
    del __patch_signature__

    def _sample_minicpmo50_native_duplex_stage0(self, logits, sampling_metadata, *, duplex_rows=None):
        if self.model_stage != "llm" or logits.ndim != 2 or logits.shape[0] == 0:
            return None
        token_ids = self._minicpmo50_native_duplex_token_ids()
        unit_id = token_ids.get("unit_token_id", -1)
        if unit_id < 0:
            return None
        native_rows = self._minicpmo50_native_duplex_prompt_rows(
            sampling_metadata,
            unit_id,
            logits.shape[0],
            duplex_rows=duplex_rows,
        )
        if not native_rows or len(native_rows) != logits.shape[0]:
            if getattr(self, "_minicpmo50_active_duplex_rows", None):
                logger.warning(
                    "MiniCPM-o 5.0 duplex rows are batched with non-duplex rows; "
                    "falling back to the generic sampler for this step."
                )
            return None

        wants, num_logprobs, scored_token_ids, max_num_logprobs = _logprob_demand(sampling_metadata)
        if max_num_logprobs is not None and int(max_num_logprobs) >= logits.shape[-1]:
            logger.warning(
                "MiniCPM-o 5.0 duplex stage-0 sampler does not support full-vocabulary logprobs; "
                "reporting the sampled token only."
            )
            num_logprobs = 0

        sampled = original(
            self,
            logits,
            sampling_metadata,
            duplex_rows=duplex_rows,
        )
        if sampled is None:
            return None

        # decode-order 落盘：不受 logprob 需求门控，driver 的逐 token 重归属始终需要。
        row_request_seqs = getattr(self, "_verl_duplex_row_request_seqs", None) or {}
        if row_request_seqs:
            tp0 = getattr(self, "_minicpmo50_duplex_tp0", None)
            try:
                emit_order = tp0() if callable(tp0) else True
            except Exception:  # noqa: BLE001
                emit_order = True
            if emit_order:
                decode_records = []
                for row_idx, emitted in enumerate(
                    int(t) for t in sampled.sampled_token_ids.reshape(-1).tolist()
                ):
                    target = row_request_seqs.get(row_idx)
                    if target is not None:
                        decode_records.append((str(target[0]), int(target[1]), int(emitted)))
                _write_duplex_decode_order(decode_records)

        if not wants:
            return sampled

        from vllm.v1.outputs import SamplerOutput

        sampled_ids = [int(t) for t in sampled.sampled_token_ids.reshape(-1).tolist()]
        sampled_logprobs: list[tuple[float, torch.Tensor | None]] = []
        for row_idx, emitted in enumerate(sampled_ids):
            row_logits = logits[row_idx : row_idx + 1].clone()
            row_lprobs = _report_distribution(self, row_logits, sampling_metadata, row_idx, prefix="minicpmo50")
            _dump_duplex_row_distribution(self, row_idx, emitted, row_lprobs)
            logp_val = float(row_lprobs[emitted].item())
            sampled_logprobs.append((logp_val, row_lprobs))
        logprobs_tensors = _build_logprobs_tensors(
            sampled_ids=sampled_ids,
            sampled_logprobs=sampled_logprobs,
            num_logprobs=num_logprobs,
            scored_token_ids=scored_token_ids,
            device=logits.device,
        )
        return SamplerOutput(
            sampled_token_ids=sampled.sampled_token_ids,
            logprobs_tensors=logprobs_tensors,
        )

    return _sample_minicpmo50_native_duplex_stage0


@idempotent_patch(
    name="vllm_omni_minicpmo50_prepare_report_logits",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexStage0Mixin",
    fingerprint="vllm-omni-xy",
    expected_signature="prepare_duplex_sampling",
    probe_signature=True,
)
def _patch_50_prepare_report_logits(original, __patch_signature__=None):
    """50 侧 prepare 快照：对齐 45 的 force-listen report logits。

    50 的 ``prepare_duplex_sampling`` 会在 turn 结束后把该行 logits 就地抹成
    ``[row]=-inf; [row, listen]=0``（duplex_stage0.py:122-124）。随后 sampler
    在形态③ latch 步**绕过 gate 直返 ``<|chunk_eos|>``**，该 token 位置已被抹成
    ``-inf`` → RL logprob 重算得 ``-inf`` → 调度器 sampled-logprob 契约校验拒收
    → FINISHED_ERROR → KV 释放 → 下一 append 重建 prompt（跨轮上下文丢失）。

    wrapper 在 mask 前克隆原始 logits，``_report_distribution`` 对 force-listen
    行优先取 mask 前的分布，强制直返 token 因此拿到有限的「模型原生倾向」
    logprob。45 早已注册同款；50 此前遗漏。
    """
    del __patch_signature__
    return _wrap_prepare_duplex_sampling(original, prefix="minicpmo50")


_OMNI_WRAPPER_MODULE = "vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni"

_MROPE_DUMP_CALLS = 0


def _dump_mrope_positions(input_tokens, result) -> None:
    """VLLM_OMNI_MROPE_DUMP_DIR：落盘引擎每次调度实际使用的 mrope 位置。

    与训练侧 ROLLOUT_CORR_DUMP_DIR 的 position_ids 对齐 diff，定位双工流式
    decode 与全序列 forward 的位置记账差异。VLLM_OMNI_MROPE_DUMP_MAX_CALLS
    （默认 5000）防止 debug run 写爆磁盘。异常只打印，不打断推理。
    """
    global _MROPE_DUMP_CALLS
    dump_dir = os.environ.get("VLLM_OMNI_MROPE_DUMP_DIR", "").strip()
    if not dump_dir:
        return
    try:
        max_calls = int(os.environ.get("VLLM_OMNI_MROPE_DUMP_MAX_CALLS", "5000"))
        if _MROPE_DUMP_CALLS >= max_calls:
            return
        _MROPE_DUMP_CALLS += 1
        import json

        positions, delta = result
        os.makedirs(dump_dir, exist_ok=True)
        path = os.path.join(dump_dir, "mrope_%d.jsonl" % os.getpid())
        row = {
            "call": _MROPE_DUMP_CALLS,
            "n_tokens": len(input_tokens),
            "input_tokens": [int(t) for t in input_tokens],
            "positions": positions.detach().cpu().tolist(),
            "delta": int(delta),
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if _MROPE_DUMP_CALLS <= 3:
            print("[mrope_dump] call %d -> %s" % (_MROPE_DUMP_CALLS, path))
    except Exception as exc:  # 诊断 dump 永不打断推理
        print("[mrope_dump] failed: %r" % (exc,))


@idempotent_patch(
    name="vllm_omni_minicpmo50_mrope_position_dump",
    target_module=_OMNI_WRAPPER_MODULE,
    target_attr="MiniCPMO50OmniForConditionalGeneration",
    fingerprint="vllm-omni-xy",
    expected_signature="get_mrope_input_positions",
    probe_signature=True,
)
def _patch_50_mrope_position_dump(original, __patch_signature__=None):
    """VLLM_OMNI_MROPE_DUMP_DIR 非空时落盘引擎实际使用的 mrope 位置。

    引擎的 duplex 流式 decode 每次 follow-up 都经由 wrapper 的
    ``get_mrope_input_positions`` 重算全量位置（gpu_model_runner._calc_mrope_positions），
    在这里落盘即引擎侧位置的完整记录。
    """
    del __patch_signature__

    def get_mrope_input_positions(self, input_tokens, mm_features=None, **kwargs):
        result = original(self, input_tokens, mm_features, **kwargs)
        _dump_mrope_positions(input_tokens, result)
        return result

    return get_mrope_input_positions


def _wrap_attach_duplex_metadata_real_stream(original):
    """真实流发布段：把 _gather 补丁注入的引擎真实流按行发布到客户端。

    自 xy_rl_omni_hfy 移植（0.997 walker 的发布链；1a880ad0 重写 worker_patch 时
    丢失该段，walker（DUPLEX_STREAMING_EXACT_STREAM=1）fail-closed 拿不到
    ground truth 直接 raise）。``duplex_token_offset`` 不在此处理（本仓由
    _wrap_forward_45 负责）。
    """

    def _attach_duplex_metadata(multimodal_outputs, runtime_info, *, device):
        original(multimodal_outputs, runtime_info, device=device)
        if not isinstance(runtime_info, list) or not runtime_info:
            return
        # VLLM_OMNI_REAL_STREAM=1 时 _gather 补丁注入的引擎真实流
        # （req_state.prompt_token_ids 全量快照），行对齐 batch 顺序发布。
        # 与 duplex 子字典无关：decode 步 duplex payload 不在 runtime info
        # 行里也能发布——最后一个窗口的生成 token 不会整段丢失。
        real_rows = []
        prompt_rows = []
        offset_rows = []
        unit_rows = []
        unit_input_rows = []
        unit_idx_rows = []
        for req_info in runtime_info:
            stream = req_info.get("duplex_real_stream_token_ids") if isinstance(req_info, dict) else None
            real_rows.append([int(t) for t in stream] if isinstance(stream, list) and stream else None)
            duplex = req_info.get("duplex") if isinstance(req_info, dict) else None
            unit_input = req_info.get("input_token_ids") if isinstance(req_info, dict) else None
            if unit_input is None and isinstance(duplex, dict):
                unit_input = duplex.get("input_token_ids")
            unit_input_rows.append(
                [int(t) for t in unit_input] if isinstance(unit_input, (list, tuple)) and unit_input else None
            )
            unit_idx = req_info.get("unit_idx") if isinstance(req_info, dict) else None
            if unit_idx is None and isinstance(duplex, dict):
                unit_idx = duplex.get("unit_idx")
            try:
                unit_idx_rows.append(int(unit_idx) if unit_idx is not None else None)
            except (TypeError, ValueError):
                unit_idx_rows.append(None)
            unit = req_info.get("scheme01_unit") if isinstance(req_info, dict) else None
            if unit is None and isinstance(duplex, dict):
                unit = duplex.get("scheme01_unit")
            unit_rows.append(dict(unit) if isinstance(unit, dict) else None)
            content = req_info.get("duplex_prompt_token_ids") if isinstance(req_info, dict) else None
            if content is None and isinstance(duplex, dict):
                content = duplex.get("duplex_prompt_token_ids")
            prompt_rows.append([int(t) for t in content] if isinstance(content, (list, tuple)) and content else None)
            offset = req_info.get("duplex_token_offset") if isinstance(req_info, dict) else None
            if offset is None and isinstance(duplex, dict):
                offset = duplex.get("duplex_token_offset")
            try:
                offset_rows.append(int(offset) if offset is not None and int(offset) >= 0 else None)
            except (TypeError, ValueError):
                offset_rows.append(None)
        if any(row is not None for row in real_rows):
            multimodal_outputs["duplex_real_stream_token_ids"] = real_rows
        # B800/engine-unit 路径的 prompt 快照与偏移随同一条 data-plane
        # output 返回；driver 的 _ingest 直接消费，不依赖共享文件系统。
        if any(row is not None for row in prompt_rows):
            multimodal_outputs["duplex_prompt_token_ids"] = prompt_rows
        if any(row is not None for row in offset_rows):
            multimodal_outputs["duplex_token_offset"] = offset_rows
        if any(row is not None for row in unit_input_rows):
            multimodal_outputs["duplex_unit_input_ids"] = unit_input_rows
        if any(row is not None for row in unit_idx_rows):
            multimodal_outputs["duplex_unit_idx"] = unit_idx_rows
        if any(row is not None for row in unit_rows):
            multimodal_outputs["scheme01_unit"] = unit_rows

    return staticmethod(_attach_duplex_metadata)


@idempotent_patch(
    name="vllm_omni_minicpmo50_attach_real_stream",
    target_module=_MODEL_MODULES["minicpmo50_omni"],
    target_attr="MiniCPMO50OmniForConditionalGeneration",
    fingerprint="vllm_omni-xy",
    expected_signature="_attach_duplex_metadata",
    probe_signature=True,
)
def _patch_50_attach_real_stream(original, __patch_signature__=None):
    del __patch_signature__
    return _wrap_attach_duplex_metadata_real_stream(original)


@idempotent_patch(
    name="vllm_omni_omni_npu_real_stream_gather",
    target_module="vllm_omni.platforms.npu.worker.npu_model_runner",
    target_attr="OmniNPUModelRunner",
    fingerprint="vllm_omni-xy",
    expected_signature="_gather_runtime_additional_information",
    probe_signature=True,
)
def _patch_omni_npu_real_stream_gather(original, __patch_signature__=None):
    """VLLM_OMNI_REAL_STREAM=1：把每个在跑请求的全量 prompt 注入 runtime info 行。

    训推一致性的引擎侧 ground truth（自 xy_rl_omni_hfy 移植，0.997 walker 的
    发布链）：调度器 ``req_state.prompt_token_ids`` 是逐 token 累积的引擎真实流
    （unit 占位 run + 生成 token 交错）；协议快照 ``duplex_prompt_token_ids`` 是
    压缩形态（已算前缀压成占位符），训练侧无法从它重建真实流。这里在
    ``_gather_runtime_additional_information``（每步、逐请求）把
    ``req_state.prompt_token_ids`` 注入 runtime info 行，经
    ``_attach_duplex_metadata`` 包装发布为
    ``multimodal_outputs["duplex_real_stream_token_ids"]``，随输出元数据回到
    driver 的 ``DuplexSessionResult.stream_token_ids``。

    注意逐 forward 发布意味着流尾缺最后一个采样 token（它不再被 forward），
    由训练侧 walker 用 timeline 剩余 response token 补齐。
    """
    del __patch_signature__

    def _gather_runtime_additional_information(self):
        infos = original(self)
        if os.environ.get("VLLM_OMNI_REAL_STREAM", "0") != "1":
            return infos
        try:
            rows = []
            for req_id, info in zip(self.input_batch.req_ids, infos):
                if not isinstance(info, dict):
                    rows.append(info)
                    continue
                req_state = self.requests.get(req_id) if hasattr(self, "requests") else None
                prompt_token_ids = getattr(req_state, "prompt_token_ids", None) if req_state is not None else None
                # 不能因为 req_state 没有 prompt_token_ids 就跳过：B800 live
                # 的完整快照只存在于 _DUPLEX_PROMPT_SNAPSHOTS / duplex_info。
                # 该字段缺失只影响 real-stream 的最后兜底，不影响快照发布。
                row = dict(info)
                duplex_info = info.get("duplex")
                if not isinstance(duplex_info, dict):
                    duplex_info = {}
                content = duplex_info.get("duplex_prompt_token_ids")
                if isinstance(content, (list, tuple)) and content:
                    # 引擎 update_result 里的内容形态快照优先：它带完整
                    # audio_start/end marker，是 prior 40 段音频的唯一真值。
                    row["duplex_prompt_token_ids"] = [int(t) for t in content]
                    offset = duplex_info.get("duplex_token_offset")
                    if offset is not None:
                        row["duplex_token_offset"] = int(offset)
                else:
                    snapshot = _DUPLEX_PROMPT_SNAPSHOTS.get(req_id)
                    if snapshot is None:
                        session_key = duplex_info.get("session_id")
                        if isinstance(session_key, str):
                            snapshot = _DUPLEX_PROMPT_SNAPSHOTS.get(session_key)
                    if snapshot is None:
                        for key, candidate in list(_DUPLEX_PROMPT_SNAPSHOTS.items()):
                            if key != req_id and (key in req_id or key in str(duplex_info.get("session_id") or "")):
                                snapshot = candidate
                                break
                    if snapshot is not None:
                        row["duplex_prompt_token_ids"] = list(snapshot[0])
                        row["duplex_token_offset"] = snapshot[1]
                unit_input = info.get("input_token_ids")
                if unit_input is None:
                    unit_input = duplex_info.get("input_token_ids")
                if isinstance(unit_input, (list, tuple)) and unit_input:
                    row["duplex_unit_input_ids"] = [int(t) for t in unit_input]
                unit_snapshot = _SCHEME01_UNIT_SNAPSHOTS.get(req_id)
                if unit_snapshot is None:
                    for key, candidate in list(_SCHEME01_UNIT_SNAPSHOTS.items()):
                        if key != req_id and key in req_id:
                            unit_snapshot = candidate
                            break
                if unit_snapshot is not None:
                    row["scheme01_unit"] = dict(unit_snapshot)
                # 优先 duplex 子字典的内容形态快照（duplex_preprocess 的
                # full_input_token_ids）：新引擎 req_state.prompt_token_ids 是
                # [<unit>]*budget 占位预留（2026-11-29 dump 实证 2085 全 248080），
                # 只有 duplex_prompt_token_ids 是带结构的内容形态。
                content = duplex_info.get("duplex_prompt_token_ids")
                if isinstance(content, list) and content:
                    row["duplex_real_stream_token_ids"] = [int(t) for t in content]
                elif prompt_token_ids:
                    row["duplex_real_stream_token_ids"] = [int(t) for t in prompt_token_ids]
                rows.append(row)
            return rows
        except Exception as exc:  # 诊断链路永不打断推理
            print("[real_stream] gather failed: %r" % (exc,))
            return infos

    return _gather_runtime_additional_information


@idempotent_patch(
    name="vllm_omni_npu_text_multimodal_payload",
    target_module=_NPU_RUNNER_MODULE,
    target_attr="NPUARModelRunner",
    fingerprint="vllm-omni-xy",
    expected_signature="_build_multimodal_outputs",
    probe_signature=True,
)
def _patch_npu_text_multimodal_payload(original, __patch_signature__=None):
    """text-only stage 保留非 tensor payload。

    ``NPUARModelRunner._build_multimodal_outputs`` 原本在
    ``engine_output_type == "text"`` 时整块返回 None，导致
    ``duplex_prompt_token_ids`` / ``duplex_token_offset`` /
    ``input_token_ids`` 永远到不了客户端。duplex 的 prompt 快照不是音频
    tensor，必须随输出回传；这里只保留非 tensor 字段，不改变文本路径。

    注意：这是**最小兼容补丁**，不是最终形态。GPU runner 已经有
    ``omni_client_multimodal_output_keys`` opt-in：模型声明需要回传的
    client keys，text-stage 据此放行；NPU runner 目前没有这个开关。

    真正的解决办法（后续收敛）：
    1. 把 GPU runner 的 ``_client_multimodal_output_keys()`` 语义补到
       ``NPUARModelRunner``：

           if engine_output_type == "text":
               client_keys = getattr(self.model, "omni_client_multimodal_output_keys", ())
               if not client_keys:
                   return None

    2. 在 minicpmo 模型类声明：

           omni_client_multimodal_output_keys = (
               "duplex_prompt_token_ids",
               "duplex_token_offset",
               "duplex_unit_input_ids",
           )

    3. 删除这里的字段名探测，只按 opt-in 放行；普通 text-only 请求
       保持原来的 None 行为。

    在此之前，下面的 ``input_token_ids`` / ``duplex_*`` 判断只是引擎侧的
    临时契约，不依赖 dataset 字段名；不要把它扩散到 dataset 层。
    """
    del __patch_signature__

    def _build_multimodal_outputs(self, per_req_payloads):
        _wire_encoder = getattr(
            importlib.import_module(_NPU_RUNNER_MODULE),
            "_ensure_tensor_values",
            None,
        )
        if self.vllm_config.model_config.engine_output_type != "text":
            return original(self, per_req_payloads)
        if per_req_payloads is None:
            return None
        wire_payloads: list[dict[str, object] | None] = []
        for payload in per_req_payloads:
            if not isinstance(payload, dict) or not payload:
                wire_payloads.append(None)
                continue
            # 只放行 duplex runtime info；判据是引擎自己的字段
            # （duplex_* / input_token_ids），不依赖 dataset 字段名。
            if not any(
                key == "input_token_ids" or str(key).startswith("duplex")
                for key in payload
            ):
                wire_payloads.append(None)
                continue
            non_tensor = {
                key: value
                for key, value in payload.items()
                if not isinstance(value, torch.Tensor)
            }
            if _wire_encoder is not None:
                wire_payloads.append(_wire_encoder(payload))
            else:
                wire_payloads.append(non_tensor or None)
        if all(item is None for item in wire_payloads):
            return None
        return wire_payloads

    return _build_multimodal_outputs


def install_vllm_omni_worker_patches() -> bool:
    """安装 worker 侧全部补丁；目标缺失/签名漂移直接 raise。"""
    applied = {
        "minicpmo50_engine_embed_cache_units": _patch_50_engine_cache_units(),
        "minicpmo50_engine_embed_cache_prior": _patch_50_engine_cache_prior(),
        "minicpmo50_engine_embed_cache_ref": _patch_50_engine_cache_ref(),
        "minicpmo50_engine_embed_cache_context": _patch_50_engine_cache_context(),
        "minicpmo45_sampler": _patch_45_sampler(),
        "minicpmo45_prepare": _patch_45_prepare(),
        "minicpmo45_preprocess": _patch_45_preprocess(),
        "minicpmo45_forward": _patch_45_forward(),
        "minicpmo50_sampler": _patch_50_sampler(),
        "minicpmo50_prepare_report_logits": _patch_50_prepare_report_logits(),
        "minicpmo50_duplex_input_snapshot": _patch_50_duplex_input_snapshot(),
        "minicpmo50_attach_real_stream": _patch_50_attach_real_stream(),
        "omni_npu_real_stream_gather": _patch_omni_npu_real_stream_gather(),
        "omni_npu_text_multimodal_payload": _patch_npu_text_multimodal_payload(),
    }
    # Earlier deployments can still serve their original non-grid requests.
    runtime = importlib.import_module(_STAGE0_RUNTIME_MODULE).MiniCPMO50Stage0DuplexRuntime
    if hasattr(runtime, "_stage_grid_audio_embeddings"):
        applied["minicpmo50_b800_grid_audio"] = _patch_50_b800_grid()
    if os.environ.get("VLLM_OMNI_MROPE_DUMP_DIR", "").strip():
        # 诊断开关：引擎 mrope 位置落盘（与训练侧 ROLLOUT_CORR_DUMP_DIR 对齐 diff）。
        applied["minicpmo50_mrope_position_dump"] = _patch_50_mrope_position_dump()

    failed = [name for name, ok in applied.items() if not ok]
    if failed:
        raise RuntimeError(f"vllm_omni duplex worker patches not applied: {failed}")
    return True


__all__ = ["install_vllm_omni_worker_patches"]
