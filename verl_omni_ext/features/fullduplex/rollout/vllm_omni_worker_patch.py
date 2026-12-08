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
import os
from contextvars import ContextVar
from typing import Any

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from verl_omni_ext._patchkit import idempotent_patch
from .. import b800_worker_buffer, scheme01_worker
from .. import context_worker_buffer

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
_B800_LIVE_WINDOW = ContextVar("b800_live_window", default=False)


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


def _report_distribution(self, logits, sampling_metadata, row_idx: int, *, prefix: str):
    """采样时用的行为分布（全词表、惩罚 + 温度），返回 log_softmax 行。

    force-listen 行拿到的是 one-hot mask 后的 logits，必须换成 mask 前的快照
    （``prepare_duplex_sampling`` wrapper 保存），否则 logprob 恒为 0。

    ``HUANYU_RAW_ROLLOUT_LOGPROBS=1`` 时改为报告原始模型分布（无重复惩罚、无
    温度），与训练 actor 的 ``old_log_probs`` 语义一致。它只影响
    ``rollout_log_probs`` 诊断字段，不影响实际采样；用于把训推一致性指标与
    「行为分布变换」解耦。
    """
    report_logits_map = getattr(self, f"_verl_{prefix}_force_listen_report_logits", None) or {}
    report = report_logits_map.pop(row_idx, None)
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


def _b800_live_window(payload):
    return (isinstance(payload, dict) and payload.get("scheme01_context_prefill") is True
            and payload.get("force_listen") is False and payload.get("final") is False)


def _wrap_prepare_duplex_sampling(original, *, prefix: str):
    report_attr = f"_verl_{prefix}_force_listen_report_logits"

    def prepare_duplex_sampling(self, logits, sampling_metadata, rows):
        if prefix == "minicpmo50":
            # A mixed batch can contain multiple sessions at different append sequences.
            self._verl_context_sampling_rows = {
                row.row_idx: (owner, row.seq) for row in rows
                if (owner := context_worker_buffer.sampling_owner(
                    getattr(row, "request_id", None), getattr(row, "seq", None), getattr(row, "session_id", None))) is not None
            }
            self._verl_context_drawn = {}
        clones: dict[int, torch.Tensor] = {}
        silent_window_segments = {}
        if getattr(self, "model_stage", None) == "llm" and logits.ndim == 2:
            for row in rows:
                row_idx = row.row_idx
                if 0 <= row_idx < logits.shape[0]:
                    clones[row_idx] = logits[row_idx : row_idx + 1].clone()
                    payload = getattr(row, "payload", None)
                    if prefix == "minicpmo50" and _b800_live_window(payload) and payload.get("is_speech") is False:
                        key = (row.request_id, row.seq if row.seq is not None else -1)
                        if key not in (getattr(self, "_minicpmo50_force_listen_applied_segments", None) or ()):
                            silent_window_segments[row_idx] = key
        setattr(self, report_attr, {})
        original(self, logits, sampling_metadata, rows)
        if prefix == "minicpmo50":
            # Preserve pre-gate logits even for gates leaving multiple legal tokens.
            self._verl_context_logits = {
                i: clones[i] for i in self._verl_context_sampling_rows if i in clones
            }

        token_ids = getattr(self, f"_{prefix}_native_duplex_token_ids")()
        listen_id = int(token_ids.get("listen_token_id", -1))
        if listen_id < 0 or listen_id >= logits.shape[-1]:
            return
        report: dict[int, torch.Tensor] = {}
        applied_segments = getattr(self, "_minicpmo50_force_listen_applied_segments", None) or ()
        for row_idx, clone in clones.items():
            row = logits[row_idx]
            masked = int(torch.isneginf(row).sum().item()) == row.numel() - 1 and float(row[listen_id].item()) == 0.0
            if masked:
                if row_idx in silent_window_segments and silent_window_segments[row_idx] in applied_segments:
                    # vllm-omni just forced listen on idle silence. In the B800
                    # decision window the model must be able to answer after
                    # the user stops. Its native unit-head gate runs next.
                    row.copy_(clone[0])
                    if not getattr(self, "_verl_logged_b800_idle_listen", False):
                        logger.info("[b800-prefill] restored live silence sampling request=%s seq=%s",
                                    *silent_window_segments[row_idx])
                        self._verl_logged_b800_idle_listen = True
                    continue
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
# duplex 输入快照落盘子目录（与逐 unit embedding cache 同根、不同子目录，避免
# 与 sha256 内容寻址的 ``xx/xxxx.pt`` 分片混在一起）。
_DUPLEX_SNAPSHOT_SUBDIR = "duplex_input_snapshots"
_DUPLEX_SNAPSHOT_REPORTED: set[str] = set()
# 一次性诊断：dump 双工行原始分布 top-k（env 门控）。
_DUPLEX_LOGIT_DUMP_ENV = "HUANYU_DUPLEX_LOGIT_DUMP_DIR"
_DUPLEX_LOGIT_DUMP_MAX_ROWS = 2000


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
    runs: list[tuple[int, int]] = []
    index = 0
    while index < len(token_ids):
        if int(token_ids[index]) != placeholder:
            index += 1
            continue
        end = index
        while end < len(token_ids) and int(token_ids[end]) == placeholder:
            end += 1
        runs.append((index, end))
        index = end
    if len(runs) != built:
        _report_engine_cache_once(
            "count",
            f"[huanyu-engine-cache] unit observation mismatch built={built} runs={len(runs)}; "
            "skip caching this append",
        )
        return
    for offset, (begin, end) in enumerate(runs):
        unit_index = int(start_index) + offset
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


def _duplex_snapshot_dir() -> str:
    """快照落盘目录；空字符串表示 ``HUANYU_ENGINE_EMBED_CACHE_DIR`` 未开启。"""
    from verl_omni_ext.models.qwen3_6_huanyu import engine_cache

    root = engine_cache.cache_dir()
    if not root:
        return ""
    return os.path.join(root, _DUPLEX_SNAPSHOT_SUBDIR)


def _write_duplex_input_snapshot(self, kwargs: dict, result: Any) -> None:
    """把 ``duplex_preprocess`` 的全量输入快照按 ``(request_id, seq)`` 落盘。

    引擎侧唯一能看到内容形态全量输入的地方就是 ``duplex_preprocess`` 的返回
    （``update_result["duplex_prompt_token_ids"]`` = 该请求截至本 append 的
    ``full_input_token_ids``）。新引擎把 mm_output 通道关死后，客户端只剩
    ``output.prompt_token_ids`` 的 ``<unit>`` 占位预留，拿不到逐 unit 观测；
    这里走共享盘旁路（与 engine embed cache 同一模式：引擎 worker 写、verl
    driver 读）。

    每个 session 记录自己的动作。B800 的 driver 按 session 和 unit 定位快照；
    旧协议继续以 request_id 和 seq 定位。重复 preprocess 写入同一路径。
    """
    directory = _duplex_snapshot_dir()
    if not directory:
        return
    duplex_in = kwargs.get("duplex")
    if not isinstance(duplex_in, dict) or duplex_in.get("data_plane") is not True:
        return
    request_id = kwargs.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        return
    try:
        seq = int(duplex_in.get("seq"))
    except (TypeError, ValueError):
        return
    # TP 每个 rank 都会执行模型级钩子：只让 TP0 落盘（单进程/未初始化按 rank0）。
    tp0 = getattr(self, "_minicpmo50_duplex_tp0", None)
    if callable(tp0):
        try:
            if not tp0():
                return
        except Exception:  # noqa: BLE001 - 门控失败按 rank0 继续，不吞数据
            pass
    info = result[2] if isinstance(result, tuple) and len(result) == 3 else None
    duplex_out = info.get("duplex") if isinstance(info, dict) else None
    if not isinstance(duplex_out, dict):
        return
    token_ids = duplex_out.get("duplex_prompt_token_ids")
    if not isinstance(token_ids, (list, tuple)) or not token_ids:
        return
    epoch = duplex_in.get("epoch")
    try:
        epoch = int(epoch) if epoch is not None else None
    except (TypeError, ValueError):
        epoch = None
    payload = {
        "request_id": request_id,
        "seq": seq,
        "epoch": epoch,
        "session_id": duplex_in.get("session_id"),
        "token_ids": [int(token) for token in token_ids],
    }
    append = scheme01_worker.CURRENT_APPEND.get()
    if append is not None:
        from ..scheme01_audio import snapshot_path

        if append.observed is None or "input_ids" not in append.observed:
            return
        payload["scheme01_unit"] = append.observed
        path = snapshot_path(os.path.dirname(directory), duplex_in["session_id"], append.index)
    else:
        path = os.path.join(directory, f"{request_id}.{seq:08d}.json")
    if os.path.isfile(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
    _report_duplex_snapshot_once(
        "first_write",
        f"[duplex-snapshot] request={request_id} seq={seq} session={payload['session_id']} "
        f"epoch={epoch} tokens={len(payload['token_ids'])} dir={directory}",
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
            active = context_worker_buffer.active_native_sessions()
            stale = [key for key in sessions
                     if not isinstance(key, tuple) or not key or key[0] not in active][:len(sessions) - limit]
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
        duplex = kwargs.get("duplex")
        config = duplex.get("runtime_config") if isinstance(duplex, dict) and duplex.get("data_plane") else None
        if isinstance(config, dict) and config.get("scheme01_context_prefill") is True:
            helper = self._duplex_data_plane_helper()
            context_worker_buffer.track_native_session(duplex["session_id"], helper, int(duplex.get("incarnation") or 0))
            result = original(self, input_ids, input_embeds, **kwargs)
            if result is None:  # Runner decode uses normal token lookup.
                return result
            if not isinstance(result, tuple) or len(result) != 3:
                raise ValueError("unexpected vllm-omni duplex_preprocess result")
            info = result[2]["duplex"]
            if not info.get("prefill_success"):
                raise ValueError(f"vllm-omni context append failed: {info.get('reason')}")
            tp0 = getattr(self, "_minicpmo50_duplex_tp0", None)
            if not callable(tp0):
                from vllm.distributed import get_tensor_model_parallel_rank
                owner = get_tensor_model_parallel_rank() == 0
            else:
                owner = tp0()
            if owner:
                context_worker_buffer.record_slice(
                    duplex, kwargs.get("request_id") or duplex.get("request_id"),
                    kwargs.get("duplex_token_offset"), kwargs.get("duplex_prompt_len"),
                    result[0], result[1], info.get("duplex_prompt_token_ids"),
                    helper._audio_embedding_placeholder_token_id(),
                )
            return result
        append = scheme01_worker.Append.from_duplex(kwargs.get("duplex"))
        transfer = append is not None and append.config.get("scheme01_input_transport") == "tq"
        token = scheme01_worker.CURRENT_APPEND.set(append)
        try:
            result = original(self, input_ids, input_embeds, **kwargs)
            if isinstance(result, tuple) and len(result) == 3:
                if append is not None and append.observed is not None:
                    info = result[2]
                    content = info.get("duplex", {}).get("duplex_prompt_token_ids") if isinstance(info, dict) else None
                    ids = append.observed["input_ids"]
                    if not isinstance(content, (list, tuple)) or list(content[-len(ids):]) != ids:
                        raise ValueError(f"B800 worker prompt tail differs from prefill at unit {append.index}")
                    if append.config.get("scheme01_audit_inputs") is True:
                        offset = int(kwargs.get("duplex_token_offset", 0))
                        if not append.observe_scheduled_slice(content, offset, result[0], result[1]):
                            # Chunked prefill will re-enter with the same unit and its next slice.
                            return result
                    if transfer:
                        tp0 = getattr(self, "_minicpmo50_duplex_tp0", None)
                        if callable(tp0):
                            owner = tp0()
                        else:
                            from vllm.distributed import get_tensor_model_parallel_rank
                            owner = get_tensor_model_parallel_rank() == 0
                        if owner:
                            b800_worker_buffer.put_unit(append.identity[0], append.observed, append.transfer_rows)
                if transfer:
                    return result
                try:
                    _write_duplex_input_snapshot(self, kwargs, result)
                except Exception as exc:  # noqa: BLE001 - 观测旁路不能拖垮引擎
                    _report_duplex_snapshot_once(
                        "write_error", f"[duplex-snapshot] write failed: {type(exc).__name__}: {exc}",
                    )
            return result
        except Exception:
            if transfer:
                b800_worker_buffer.discard_session(append.identity[0])
            raise
        finally:
            scheme01_worker.CURRENT_APPEND.reset(token)

    return duplex_preprocess


@idempotent_patch(
    name="vllm_omni_minicpmo50_engine_embed_cache_context",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni",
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
            state._b800_tq_input_transport = runtime_config.get("scheme01_input_transport") == "tq"
        result = original(self, *args, **kwargs)
        scheme01_worker.set_context(self, state, runtime_config)
        return result

    return _prepare_session_context


@idempotent_patch(
    name="vllm_omni_minicpmo50_engine_embed_cache_units",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni",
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
            if append.config.get("scheme01_input_transport") == "tq":
                append.transfer_rows = result["inputs_embeds"][-13:-1]
                return result
        if not getattr(state, "_b800_tq_input_transport", False):
            _write_engine_unit_embeddings(self, state, result, start_index)
        return result

    return _stage_prefill_embeddings_only


@idempotent_patch(
    name="vllm_omni_minicpmo50_b800_grid_audio",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni",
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
    fingerprint="vllm-omni",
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
        if not getattr(state, "_b800_tq_input_transport", False):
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
        context_rows = getattr(self, "_verl_context_sampling_rows", {})
        if not wants and not context_rows:
            return sampled

        sampled_ids = [int(t) for t in sampled.sampled_token_ids.reshape(-1).tolist()]
        sampled_logprobs: list[tuple[float, torch.Tensor | None]] = []
        for row_idx, emitted in enumerate(sampled_ids):
            if row_idx in context_rows:
                (sid, actor_temperature), seq = context_rows[row_idx]
                raw = self._verl_context_logits.pop(row_idx)
                drawn = self._verl_context_drawn.pop(row_idx)
                forced = (row_idx in self._verl_minicpmo50_force_listen_report_logits or not drawn)
                row_lprobs = F.log_softmax(raw.float() / actor_temperature, dim=-1).squeeze(0)
                logp_val = float(row_lprobs[emitted].item())
                context_worker_buffer.record_sample(sid, seq, emitted, logp_val, forced)
            else:
                row_logits = logits[row_idx : row_idx + 1].clone()
                row_lprobs = _report_distribution(self, row_logits, sampling_metadata, row_idx, prefix="minicpmo50")
                logp_val = float(row_lprobs[emitted].item())
            _dump_duplex_row_distribution(self, row_idx, emitted, row_lprobs)
            sampled_logprobs.append((logp_val, row_lprobs))
        if not wants:
            return sampled
        from vllm.v1.outputs import SamplerOutput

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


class _NativePolicyDraw(TorchFunctionMode):
    """Observe native vocabulary draws in this row/thread without advancing its RNG."""

    def __init__(self, vocab_size, token_ids):
        super().__init__()
        self.vocab_size = vocab_size
        self.listen = token_ids.get("listen_token_id", -1)
        self.speak = token_ids.get("speak_token_id", -1)
        self.choice = None
        self.has_alternative = None
        self.open_gate = None
        self.draws = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if func in (torch.multinomial, torch.argmax) and args and args[0].numel() == self.vocab_size:
            if output.numel() == 1:
                self.draws += 1
                self.choice = output if func is torch.multinomial else None
                if self.choice is not None:
                    legal = args[0].reshape(-1) > 0
                    count = legal.sum()
                    self.has_alternative = count > 1
                    if (self.draws == 1 and self.listen != self.speak
                            and 0 <= self.listen < self.vocab_size and 0 <= self.speak < self.vocab_size):
                        # vllm-omni's first pass sees the protocol gate before top-p.
                        self.open_gate = (count == 2) & legal[self.listen] & legal[self.speak]
        return output

    def sampled_emission(self, emitted):
        if self.choice is None or int(self.choice.item()) != emitted:
            return False
        eligible = self.has_alternative
        if self.draws == 2 and self.open_gate is not None and emitted in (self.listen, self.speak):
            # A nucleus narrowed to one token is still a model decision when
            # the unit-head protocol allowed both listen and speak.
            eligible = eligible | self.open_gate
        return bool(eligible.item())


@idempotent_patch(
    name="vllm_omni_minicpmo50_context_policy_draw",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexStage0Mixin",
    fingerprint="vllm-omni-context-prefill",
    expected_signature="_sample_minicpmo50_native_duplex_row",
    probe_signature=True,
)
def _patch_context_policy_draw(original, __patch_signature__=None):
    def sample_row(self, logits, sampling_metadata, *, row_idx, token_ids):
        # vllm-omni's static unit_output_gate has no row argument. Bind the actual
        # sampling row on every TP rank, including ranks that do not own TQ receipts.
        payloads = getattr(self, "_minicpmo50_duplex_row_payloads", None) or {}
        token = _B800_LIVE_WINDOW.set(_b800_live_window(payloads.get(row_idx)))
        try:
            if row_idx not in getattr(self, "_verl_context_sampling_rows", {}):
                return original(self, logits, sampling_metadata, row_idx=row_idx, token_ids=token_ids)
            trace = _NativePolicyDraw(logits.shape[-1], token_ids)
            with trace:
                emitted = original(self, logits, sampling_metadata, row_idx=row_idx, token_ids=token_ids)
            self._verl_context_drawn[row_idx] = trace.sampled_emission(int(emitted))
            return emitted
        finally:
            _B800_LIVE_WINDOW.reset(token)

    return sample_row


@idempotent_patch(
    name="vllm_omni_minicpmo50_context_unit_gate",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexPolicy",
    fingerprint="vllm-omni-context-prefill",
    expected_signature="unit_output_gate",
    probe_signature=True,
)
def _patch_context_unit_gate(original, __patch_signature__=None):
    logged = False

    def unit_output_gate(token_ids, *, chunk_tokens, **kwargs):
        nonlocal logged
        if not chunk_tokens and kwargs.get("user_speaking") is True and _B800_LIVE_WINDOW.get():
            # Keep the audio and the native history intact. An energy-based
            # VAD vote is not a teacher action in a B800 reward window.
            kwargs["user_speaking"] = None
            if not logged:
                logger.info("[b800-prefill] opened listen/speak gate on a VAD-positive live decision")
                logged = True
        return original(token_ids, chunk_tokens=chunk_tokens, **kwargs)

    return staticmethod(unit_output_gate)


@idempotent_patch(
    name="vllm_omni_minicpmo50_context_speak_seed",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexStage0Mixin",
    fingerprint="vllm-omni-context-prefill",
    expected_signature="_finalize_minicpmo50_native_duplex_sample",
    probe_signature=True,
)
def _patch_context_speak_seed(original, __patch_signature__=None):
    def finalize(self, row_idx, sampled, token_ids):
        emitted = original(self, row_idx, sampled, token_ids)
        if sampled != emitted or emitted != token_ids.get("speak_token_id"):
            return emitted
        payload = self._minicpmo50_duplex_payload_for_row(row_idx)
        if (isinstance(payload, dict) and payload.get("scheme01_context_prefill") is True
                and payload.get("force_listen") is not True):
            state = self._minicpmo50_duplex_state_for_row(row_idx)
            if getattr(state, "pending_speak_seed_close", False):
                # vllm-omni closes this unit to inject a speak head into the next
                # append. B800 prefill disables that injection: the sampled
                # speak must condition the first body token in this unit.
                state.pending_speak_seed_close = False
        return emitted

    return finalize


@idempotent_patch(
    name="vllm_omni_minicpmo50_prepare_report_logits",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexStage0Mixin",
    fingerprint="vllm-omni",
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
    fingerprint="vllm-omni",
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
        for req_info in runtime_info:
            stream = req_info.get("duplex_real_stream_token_ids") if isinstance(req_info, dict) else None
            real_rows.append([int(t) for t in stream] if isinstance(stream, list) and stream else None)
        if any(row is not None for row in real_rows):
            multimodal_outputs["duplex_real_stream_token_ids"] = real_rows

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
                if not prompt_token_ids:
                    rows.append(info)
                    continue
                # 不改 model_intermediate_buffer 的原字典：buffer 内容跨 step
                # 复用，注入只进本次 forward 的 runtime info 行（copy-on-publish）。
                row = dict(info)
                # 优先 duplex 子字典的内容形态快照（duplex_preprocess 的
                # full_input_token_ids）：新引擎 req_state.prompt_token_ids 是
                # [<unit>]*budget 占位预留（2026-11-29 dump 实证 2085 全 248080），
                # 只有 duplex_prompt_token_ids 是带结构的内容形态。
                duplex_info = info.get("duplex") if isinstance(info.get("duplex"), dict) else {}
                content = duplex_info.get("duplex_prompt_token_ids")
                if isinstance(content, list) and content:
                    row["duplex_real_stream_token_ids"] = [int(t) for t in content]
                else:
                    row["duplex_real_stream_token_ids"] = [int(t) for t in prompt_token_ids]
                rows.append(row)
            return rows
        except Exception as exc:  # 诊断链路永不打断推理
            print("[real_stream] gather failed: %r" % (exc,))
            return infos

    return _gather_runtime_additional_information


def install_vllm_omni_worker_patches() -> bool:
    if os.environ.get("B800_INPUT_TRANSPORT") == "tq":
        npu_worker = importlib.import_module("vllm_omni.platforms.npu.worker.npu_ar_worker").NPUARWorker
        worker_cls = next((base for base in npu_worker.__mro__ if base.__name__ == "WorkerBase"), npu_worker)
        b800_worker_buffer.install_rpc(worker_cls)
    """安装 worker 侧全部补丁；目标缺失/签名漂移直接 raise。"""
    applied = {
        "minicpmo50_engine_embed_cache_units": _patch_50_engine_cache_units(),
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
    }
    if os.environ.get("B800_INPUT_TRANSPORT") == "tq":
        applied["minicpmo50_context_policy_draw"] = _patch_context_policy_draw()
        applied["minicpmo50_context_speak_seed"] = _patch_context_speak_seed()
        policy = getattr(importlib.import_module(_MODEL_MODULES["minicpmo50"]), "MiniCPMO50DuplexPolicy", None)
        if hasattr(policy, "unit_output_gate"):
            applied["minicpmo50_context_unit_gate"] = _patch_context_unit_gate()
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
