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
import logging
import os
from typing import Any

import torch
import torch.nn.functional as F

from verl_omni_ext._patchkit import idempotent_patch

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


def _wrap_prepare_duplex_sampling(original, *, prefix: str):
    report_attr = f"_verl_{prefix}_force_listen_report_logits"

    def prepare_duplex_sampling(self, logits, sampling_metadata, rows):
        clones: dict[int, torch.Tensor] = {}
        if getattr(self, "model_stage", None) == "llm" and logits.ndim == 2:
            for row in rows:
                row_idx = row.row_idx
                if 0 <= row_idx < logits.shape[0]:
                    clones[row_idx] = logits[row_idx : row_idx + 1].clone()
        setattr(self, report_attr, {})
        original(self, logits, sampling_metadata, rows)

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


def _sample_minicpmo50_native_duplex_stage0(self, logits, sampling_metadata, *, duplex_rows=None):
    """5.0 / Huanyu stage-0 采样器 + RL logprob。"""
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

    from vllm.v1.outputs import SamplerOutput

    sampled_ids: list[int] = []
    sampled_logprobs: list[tuple[float, torch.Tensor | None]] = []
    for row_idx in range(logits.shape[0]):
        row_logits = logits[row_idx : row_idx + 1].clone()
        emitted = self._sample_minicpmo50_native_duplex_row(
            row_logits,
            sampling_metadata,
            row_idx=row_idx,
            token_ids=token_ids,
        )
        self._record_minicpmo50_duplex_terminator(row_idx, emitted, token_ids)
        sampled_ids.append(int(emitted))
        if wants:
            row_lprobs = _report_distribution(self, row_logits, sampling_metadata, row_idx, prefix="minicpmo50")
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


def _wrap_duplex_preprocess(original):
    """补 ``duplex_token_offset``：快照里已算前缀的终点，客户端据此切 unit 输入。"""

    def duplex_preprocess(self, input_ids, input_embeds=None, **kwargs):
        from .mrope_positions import PREFILL_CONTEXT

        context = PREFILL_CONTEXT.set((kwargs.get("duplex") or {}, int(kwargs.get("duplex_token_offset", 0))))
        try:
            result = original(self, input_ids, input_embeds, **kwargs)
        finally:
            PREFILL_CONTEXT.reset(context)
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

    return duplex_preprocess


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


def _wrap_attach_duplex_metadata(original):
    """5.0 ``_attach_duplex_metadata``（staticmethod）补 offset 行。"""

    def _attach_duplex_metadata(multimodal_outputs, runtime_info, *, device):
        original(multimodal_outputs, runtime_info, device=device)
        if not isinstance(runtime_info, list) or not runtime_info:
            return
        offset_rows = []
        for req_info in runtime_info:
            duplex = req_info.get("duplex") if isinstance(req_info, dict) else None
            offset = duplex.get("duplex_token_offset") if isinstance(duplex, dict) else None
            offset_rows.append(int(offset) if isinstance(offset, int) and offset >= 0 else None)
        if any(row is not None for row in offset_rows):
            multimodal_outputs["duplex_token_offset"] = offset_rows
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


@idempotent_patch(
    name="vllm_omni_npu_text_stage_payload",
    target_module=_NPU_RUNNER_MODULE,
    target_attr="NPUARModelRunner",
    fingerprint="vllm_omni-xy",
    expected_signature="_build_multimodal_outputs",
    probe_signature=True,
)
def _patch_npu_text_payload(original, __patch_signature__=None):
    del original, __patch_signature__

    def _build_multimodal_outputs(self, per_req_payloads):
        module = importlib.import_module(_NPU_RUNNER_MODULE)
        if per_req_payloads is None:
            return None
        text_stage = self.vllm_config.model_config.engine_output_type == "text"
        wire_payloads = []
        for payload in per_req_payloads:
            if payload and text_stage:
                payload = {key: value for key, value in payload.items() if not isinstance(value, torch.Tensor)}
            if not payload:
                wire_payloads.append(None)
            else:
                wire_payloads.append(module._ensure_tensor_values(payload))
        if all(item is None for item in wire_payloads):
            return None
        return wire_payloads

    return _build_multimodal_outputs


_TEXT_STAGE0_SOFT_TOKENS = {"tts_pad_token_id"}


@idempotent_patch(
    name="vllm_omni_minicpmo50_stage0_require_special_tokens",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni-xy",
    expected_signature="_require_special_token_ids",
    probe_signature=True,
)
def _patch_50_stage0_require_tokens(original, __patch_signature__=None):
    """text-only Stage0 不要求 ``<|tts_pad|>``。

    ``<|tts_pad|>`` 只服务 Talker/音频分支；text-only 图里它要么没被用到，
    要么只是导出到段元数据。Huanyu 这类 checkpoint 的 tokenizer 没有这个
    token（其余 11 个都能解析），原生全量断言会让 worker 在 preprocess 阶段
    直接炸。其余 token 缺失仍然 raise，保持 fail-closed。
    """
    del original, __patch_signature__

    def _require_special_token_ids(self):
        module = importlib.import_module(_STAGE0_RUNTIME_MODULE)
        fields = module._MINICPMO50_SPECIAL_TOKEN_FIELDS
        missing = []
        soft_missing = []
        for field_name, token in fields.items():
            value = getattr(self, field_name, None)
            if isinstance(value, int) and value >= 0:
                continue
            (soft_missing if field_name in _TEXT_STAGE0_SOFT_TOKENS else missing).append(token)
        if soft_missing:
            logger.debug(
                "MiniCPM-o 5.0 text-only Stage0: tokenizer has no %s; treating as unused.",
                ", ".join(soft_missing),
            )
        if missing:
            raise ValueError(
                "MiniCPM-o 5.0 native duplex requires tokenizer-defined special "
                f"tokens, missing or unknown: {', '.join(missing)}"
            )

    return _require_special_token_ids


_HUANYU_PREPROCESSOR_FILE = "audio_preprocessor_config.json"


def _huanyu_streaming_features(runtime, audio_chunk):
    """无流式 processor 时按 huanyu 口径在线算 fbank（返回原生 batch_feature）。

    Huanyu checkpoint 的 ``AutoProcessor`` 是通用 ``Qwen3VLProcessor``，没有
    ``process_audio_streaming``，stage0 会退化成把原始波形塞进
    ``audio_features``；下游 ``_get_huanyu_audio_hidden_states`` 需要
    ``(feature_size, frames)`` 的 fbank，直接炸。这里用 fork 自己的
    ``HuanyuFbankFeatureExtractor``（与离线 40 维链路同源）补上。
    """
    import json

    import numpy as np

    extractor = getattr(runtime, "_verl_huanyu_fbank_extractor", None)
    if extractor is None:
        model_path = getattr(runtime, "model_path", None)
        if not model_path:
            raise RuntimeError(
                "huanyu streaming audio: stage0 runtime has no model_path; "
                "cannot locate audio_preprocessor_config.json"
            )
        with open(os.path.join(model_path, _HUANYU_PREPROCESSOR_FILE), encoding="utf-8") as handle:
            cfg = json.load(handle)
        from vllm_omni.model_executor.models.minicpmo_5_0.huanyu_audio import (
            HuanyuFbankFeatureExtractor,
        )

        extractor = HuanyuFbankFeatureExtractor(
            feature_size=int(cfg.get("feature_size", 40)),
            sampling_rate=int(cfg.get("sampling_rate", 16000)),
            n_fft=int(cfg.get("n_fft", 400)),
            hop_length=int(cfg.get("hop_length", 160)),
            num_mel_groups=int(cfg.get("num_mel_groups", 0)),
        )
        runtime._verl_huanyu_fbank_extractor = extractor

    waveform = audio_chunk.detach().float().cpu().numpy() if isinstance(audio_chunk, torch.Tensor) else audio_chunk
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    feat, frames = extractor.extract_fbank(waveform)
    down = 4
    info = getattr(runtime.thinker, "info", None)
    get_down = getattr(info, "_get_huanyu_encoder_downsample", None)
    if callable(get_down):
        try:
            down = int(get_down())
        except Exception:  # dummy/半载入时反推可能失败，退回 128 维口径
            down = 4
    keep = frames + (-frames % down)
    if keep > feat.shape[1]:
        feat = F.pad(feat, (0, keep - feat.shape[1]))
    else:
        feat = feat[:, :keep]
    # 原生契约：每个 audio 一条 tensor，内含逐 chunk 真实帧数。
    return {"audio_features": [feat], "audio_feature_lens": [torch.tensor([frames], dtype=torch.long)]}


@idempotent_patch(
    name="vllm_omni_minicpmo50_huanyu_streaming_fbank",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni-xy",
    expected_signature="_process_streaming_audio",
    probe_signature=True,
)
def _patch_50_streaming_audio_huanyu(original, __patch_signature__=None):
    """processor 没有流式 API 时（huanyu），用 fbank 在线提取代替原始波形。"""
    del __patch_signature__

    def _process_streaming_audio(self, audio_chunk, chunk_idx, *, processor=None):
        processor = processor or self.processor
        if callable(getattr(processor, "process_audio_streaming", None)):
            return original(self, audio_chunk, chunk_idx, processor=processor)
        return _huanyu_streaming_features(self, audio_chunk)

    return _process_streaming_audio


def _install_audio_framing_token_fields() -> bool:
    """把 ``<|audio_start|>`` / ``<|audio_end|>`` 注册进 5.0 policy 的可选 token 表。

    ``stage0._MINICPMO50_OPTIONAL_TOKEN_FIELDS`` 直接引用
    ``MiniCPMO50DuplexPolicy.OPTIONAL_TOKEN_FIELDS`` 这个 dict 对象，所以原地
    补两个字段后，runtime 构造时的 ``_init_token_ids`` 会自动解析出
    ``audio_start_token_id`` / ``audio_end_token_id``（huanyu 的 248070/248071）。
    上游若已带这两个字段，``setdefault`` 为空操作。
    """
    module = importlib.import_module("vllm_omni.experimental.fullduplex.minicpmo50.policy")
    policy = getattr(module, "MiniCPMO50DuplexPolicy", None)
    fields = getattr(policy, "OPTIONAL_TOKEN_FIELDS", None)
    if not isinstance(fields, dict):
        raise RuntimeError(
            "vllm_omni MiniCPMO50DuplexPolicy.OPTIONAL_TOKEN_FIELDS missing; "
            "the audio framing token registration cannot be applied."
        )
    fields.setdefault("audio_start_token_id", "<|audio_start|>")
    fields.setdefault("audio_end_token_id", "<|audio_end|>")
    return True


def _audio_framing_positions(
    token_ids: list[int],
    *,
    unit_token_id: int,
    audio_placeholder_token_id: int,
    audio_start_token_id: int,
    audio_end_token_id: int,
) -> list[tuple[str, int]]:
    """返回 unit 音频块两侧还需插入 framing token 的位置。

    huanyu 的每个 unit 必须是 ``<unit> <|audio_start|> <|audio|>×N <|audio_end|>``；
    stage0 只拼了 ``<unit>`` + 音频 embedding。规则只看 token id，因此幂等：
    已经带 framing 的序列（首包 system prompt 的 ref audio，或上游内联版本）
    返回空列表。只认 ``<|audio|>`` 连续段，ref audio 的 ``<unit>×N`` 不会误伤。
    """
    positions: list[tuple[str, int]] = []
    total = len(token_ids)
    index = 0
    while index < total:
        if token_ids[index] != audio_placeholder_token_id:
            index += 1
            continue
        end = index
        while end < total and token_ids[end] == audio_placeholder_token_id:
            end += 1
        # A camera frame separates <unit> from audio in video units. Check
        # the audio boundary, otherwise audio_start is missed after vision_end.
        if index == 0 or token_ids[index - 1] != audio_start_token_id:
            positions.append(("start", index))
        if end >= total or token_ids[end] != audio_end_token_id:
            positions.append(("end", end))
        index = end
    return positions


def _runtime_needs_audio_framing(runtime: Any) -> bool:
    """只有无流式 processor 的 checkpoint（huanyu）需要额外 unit framing。"""
    processor = getattr(runtime, "processor", None)
    return processor is not None and not callable(getattr(processor, "process_audio_streaming", None))


def _frame_huanyu_audio_units(runtime: Any, result: dict[str, Any]) -> dict[str, Any]:
    """在 stage0 返回的 span 里给每个 audio 块补上 framing token 及对应 embedding。

    scheduler 路径要求 ``inputs_embeds`` 与 ``input_token_ids`` 逐行对齐，所以
    两个 token 的 embedding 必须一起插入；预算由 huanyu runtime 扩展同步加 2/unit。
    """
    if result.get("success") is not True:
        return result
    embeds = result.get("inputs_embeds")
    token_ids = result.get("input_token_ids")
    if embeds is None or not token_ids:
        return result
    start = getattr(runtime, "audio_start_token_id", -1)
    end = getattr(runtime, "audio_end_token_id", -1)
    if not isinstance(start, int) or start < 0 or not isinstance(end, int) or end < 0:
        raise RuntimeError(
            "huanyu stage0 audio framing tokens are unresolved (audio_start_token_id / "
            "audio_end_token_id < 0); refusing to build an unframed unit."
        )
    positions = _audio_framing_positions(
        list(token_ids),
        unit_token_id=int(runtime.unit_token_id),
        audio_placeholder_token_id=int(runtime._audio_embedding_placeholder_token_id()),
        audio_start_token_id=start,
        audio_end_token_id=end,
    )
    if not positions:
        return result
    parts: list[Any] = []
    merged_ids: list[int] = []
    previous = 0
    for kind, index in positions:
        parts.append(embeds[previous:index])
        merged_ids.extend(token_ids[previous:index])
        token_id = start if kind == "start" else end
        parts.append(runtime._as_2d_tensor(runtime._embed_token(token_id)))
        merged_ids.append(token_id)
        previous = index
    parts.append(embeds[previous:])
    merged_ids.extend(token_ids[previous:])
    merged_embeds = torch.cat(parts, dim=0)
    result["inputs_embeds"] = merged_embeds
    result["input_token_ids"] = merged_ids
    result["num_input_tokens"] = int(merged_embeds.shape[0])
    return result


@idempotent_patch(
    name="vllm_omni_minicpmo50_huanyu_audio_framing",
    target_module=_STAGE0_RUNTIME_MODULE,
    target_attr="MiniCPMO50Stage0DuplexRuntime",
    fingerprint="vllm-omni-xy",
    expected_signature="_stage_prefill_embeddings_only",
    probe_signature=True,
)
def _patch_50_stage0_audio_framing(original, __patch_signature__=None):
    """给 huanyu 的每个 unit 音频补 ``<|audio_start|>`` / ``<|audio_end|>``。"""
    del __patch_signature__
    import inspect

    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        source = ""
    if "audio_start_token_id" in source:
        # 上游（或 fork 内联版）已经做了 unit framing，不重复包装。
        return original

    def _stage_prefill_embeddings_only(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if not _runtime_needs_audio_framing(self):
            return result
        return _frame_huanyu_audio_units(self, result)

    return _stage_prefill_embeddings_only


_ENGINE_CACHE_REPORTED: set[str] = set()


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
        return original(self, *args, **kwargs)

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
        result = original(self, *args, **kwargs)
        _write_engine_unit_embeddings(self, state, result, start_index)
        return result

    return _stage_prefill_embeddings_only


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
    del original, __patch_signature__
    return _sample_minicpmo50_native_duplex_stage0


@idempotent_patch(
    name="vllm_omni_minicpmo50_prepare_report_logits",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexStage0Mixin",
    fingerprint="vllm_omni-xy",
    expected_signature="prepare_duplex_sampling",
    probe_signature=True,
)
def _patch_50_prepare(original, __patch_signature__=None):
    del __patch_signature__
    return _wrap_prepare_duplex_sampling(original, prefix="minicpmo50")


@idempotent_patch(
    name="vllm_omni_minicpmo50_preprocess_token_offset",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexStage0Mixin",
    fingerprint="vllm_omni-xy",
    expected_signature="duplex_preprocess",
    probe_signature=True,
)
def _patch_50_preprocess(original, __patch_signature__=None):
    del __patch_signature__
    return _wrap_duplex_preprocess(original)


@idempotent_patch(
    name="vllm_omni_minicpmo50_canvas_positions",
    target_module=_MODEL_MODULES["minicpmo50"],
    target_attr="MiniCPMO50DuplexStage0Mixin",
    fingerprint="vllm_omni-xy",
    expected_signature="_duplex_canvas_mrope_positions",
    probe_signature=True,
)
def _patch_50_canvas_positions(original, __patch_signature__=None):
    del original, __patch_signature__
    from .mrope_positions import canvas_positions

    return canvas_positions


@idempotent_patch(
    name="vllm_omni_minicpmo50_attach_duplex_offsets",
    target_module=_MODEL_MODULES["minicpmo50_omni"],
    target_attr="MiniCPMO50OmniForConditionalGeneration",
    fingerprint="vllm_omni-xy",
    expected_signature="_attach_duplex_metadata",
    probe_signature=True,
)
def _patch_50_attach_metadata(original, __patch_signature__=None):
    del __patch_signature__
    return _wrap_attach_duplex_metadata(original)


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


@idempotent_patch(
    name="vllm_omni_huanyu_audio_rope_cpu_init",
    target_module="vllm_omni.model_executor.models.minicpmo_5_0.huanyu_audio",
    target_attr="HuanyuRoPEAttention",
    expected_signature="__init__",
    fingerprint="vllm-omni-xy",
    probe_signature=True,
)
def _patch_audio_rope_init(original, __patch_signature__=None):
    del __patch_signature__
    from .audio_rope import wrap_init
    return wrap_init(original)


@idempotent_patch(
    name="vllm_omni_huanyu_audio_rope_fp32",
    target_module="vllm_omni.model_executor.models.minicpmo_5_0.huanyu_audio",
    target_attr="HuanyuRoPEAttention",
    expected_signature="_rope_cos_sin",
    fingerprint="vllm-omni-xy",
    probe_signature=True,
)
def _patch_audio_rope_cos_sin(original, __patch_signature__=None):
    del __patch_signature__
    from .audio_rope import wrap_cos_sin
    return wrap_cos_sin(original)


@idempotent_patch(
    name="vllm_omni_omni_npu_real_stream_gather",
    target_module="vllm_omni.platforms.npu.worker.npu_model_runner",
    target_attr="OmniNPUModelRunner",
    fingerprint="vllm-omni-xy",
    expected_signature="_gather_runtime_additional_information",
    probe_signature=True,
)
def _patch_omni_npu_real_stream_gather(original, __patch_signature__=None):
    """VLLM_OMNI_REAL_STREAM=1：把每个在跑请求的全量 prompt 注入 runtime info 行。

    训推一致性的引擎侧 ground truth：调度器 ``req_state.prompt_token_ids`` 是逐
    token 累积的引擎真实流（unit 占位 run + 生成 token 交错；mrope dump 实测，
    ``gpu_model_runner._calc_mrope_positions`` 每步拿它算位置）。协议快照
    ``duplex_prompt_token_ids`` 是压缩形态（已算前缀压成占位符），训练侧无法从
    它重建真实流。这里在 ``_gather_runtime_additional_information``（每步、逐
    请求，NPUARModelRunner 经 MRO 继承到 OmniNPUModelRunner）把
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
                row["duplex_real_stream_token_ids"] = [int(t) for t in prompt_token_ids]
                rows.append(row)
            return rows
        except Exception as exc:  # 诊断链路永不打断推理
            print("[real_stream] gather failed: %r" % (exc,))
            return infos

    return _gather_runtime_additional_information


def install_vllm_omni_worker_patches() -> bool:
    """安装 worker 侧全部补丁；目标缺失/签名漂移直接 raise。"""
    applied = {
        "npu_text_payload": _patch_npu_text_payload(),
        "minicpmo50_stage0_require_tokens": _patch_50_stage0_require_tokens(),
        "minicpmo50_audio_framing_tokens": _install_audio_framing_token_fields(),
        "minicpmo50_huanyu_audio_framing": _patch_50_stage0_audio_framing(),
        # 必须排在 framing 之后：缓存写入读的是 framing 之后的 inputs_embeds/token_ids。
        "minicpmo50_engine_embed_cache_units": _patch_50_engine_cache_units(),
        "minicpmo50_engine_embed_cache_ref": _patch_50_engine_cache_ref(),
        "minicpmo50_engine_embed_cache_context": _patch_50_engine_cache_context(),
        "minicpmo50_huanyu_streaming_fbank": _patch_50_streaming_audio_huanyu(),
        "huanyu_audio_rope_cpu_init": _patch_audio_rope_init(),
        "huanyu_audio_rope_fp32": _patch_audio_rope_cos_sin(),
        "minicpmo45_sampler": _patch_45_sampler(),
        "minicpmo45_prepare": _patch_45_prepare(),
        "minicpmo45_preprocess": _patch_45_preprocess(),
        "minicpmo45_forward": _patch_45_forward(),
        "minicpmo50_sampler": _patch_50_sampler(),
        "minicpmo50_prepare": _patch_50_prepare(),
        "minicpmo50_preprocess": _patch_50_preprocess(),
        "minicpmo50_canvas_positions": _patch_50_canvas_positions(),
        "minicpmo50_attach_metadata": _patch_50_attach_metadata(),
        "omni_npu_real_stream_gather": _patch_omni_npu_real_stream_gather(),
    }
    if os.environ.get("VLLM_OMNI_MROPE_DUMP_DIR", "").strip():
        # 诊断开关：引擎 mrope 位置落盘（与训练侧 ROLLOUT_CORR_DUMP_DIR 对齐 diff）。
        applied["minicpmo50_mrope_position_dump"] = _patch_50_mrope_position_dump()

    failed = [name for name, ok in applied.items() if not ok]
    if failed:
        raise RuntimeError(f"vllm_omni duplex worker patches not applied: {failed}")
    return True


__all__ = ["install_vllm_omni_worker_patches"]
