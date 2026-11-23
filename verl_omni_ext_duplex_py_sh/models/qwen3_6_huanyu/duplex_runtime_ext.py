"""``pipeline_mode="duplex_thinker"`` 用的 Huanyu 1-stage duplex runtime 扩展。

Huanyu 的 rollout 拓扑是单 stage：stage 0 同时是终态。vLLM-Omni 原生
``MiniCPMO50DuplexRuntimeExtension`` 只在*非终态* stage 上做决策
（``stage_id >= final_stage_id`` → ``None``），直接跑会丢掉每个结束的 listen
段。这里按 5.0 的实现补「stage-0 即终态」分支——Huanyu 的模型 wrapper 是
``MiniCPMO50OmniForConditionalGeneration``，决策面必须跟 5.0 对齐（4.5 的扩展
读的是 4.5 的元数据 helper）。

本扩展由引擎按字符串路径**无参构造**，拿不到 model config/tokenizer，所以 listen
token id 优先从输出/段元数据取，取不到时用 verl 的 ``DuplexStrategy`` 在
``runtime_config["duplex_decision_token_ids"]`` 里下发的 id。缺这个字段只警告一次，
不读环境变量、也不在引擎里加载 checkpoint tokenizer。
"""

from __future__ import annotations

from base64 import b64decode
from typing import Any

from vllm.logger import init_logger
from vllm_omni.experimental.fullduplex.engine.duplex_runtime import (
    DuplexOutputAction,
    DuplexOutputDecision,
)
from vllm_omni.experimental.fullduplex.minicpmo50.runtime import (
    MiniCPMO50DuplexRuntimeExtension,
    _coerce_int,
    _completion_token_ids,
    _duplex_pcm_sample_count,
    _first_completion,
    _multimodal_output,
    _special_token_ids,
)

logger = init_logger(__name__)

# xy 的 scheduler token 预算按原生 5.0（1 s = 10 个 audio embedding）写死：
# `first_units * 12 - 1` 里的 12 就是 `2 + 16000//1600`。Huanyu 的 fbank 前端
# 1 s 出 98 帧，编码器 /4 再 projector /2 → 12 个 embedding，首帧实际
# `context + <unit> + 12` = 21，预算只有 19，尾部 2 个 embedding 被丢弃。
# 首帧还要算 ref audio：xy 的 `_context_reserve` 按原生 10 token/s 预估 ref，
# Huanyu 实际 12 token/s，长 ref 会低估（234 vs 192 就是这么来的）。只补首帧：
# 后续 unit 的 `units*(2+10)+1` = 13 与 Huanyu 的 `<unit>+12` 恰好相等，多补会
# 变成 pad embedding 写进 KV，按 policy 注释反而更糟。
# unit 的 `<|audio_start|>`/`<|audio_end|>` framing（每 unit +2）在干净上游
# 只算进 worker 构建、没算进 base 预算；`_framing_delta_per_unit()` 负责补差，
# 已经带 4-token framing 的上游（vllm-omni-xy）补 0，避免重复预留。
_NATIVE_AUDIO_TOKENS_PER_UNIT = 10
_NATIVE_SAMPLES_PER_AUDIO_TOKEN = 1600
_DUPLEX_CHUNK_SAMPLES = 16000
_HUANYU_N_FFT = 400
_HUANYU_HOP = 160


def _huanyu_audio_tokens(sample_count: int) -> int:
    """与 ``HuanyuProcessor._audio`` 同一算式：fbank 帧数 → embedding 数。"""
    frames = (int(sample_count) - _HUANYU_N_FFT) // _HUANYU_HOP + 1
    if frames < 1:
        return 0
    return ((frames + 3) // 4) // 2


def _framing_delta_per_unit() -> int:
    """每个 unit 的 ``<|audio_start|>`` / ``<|audio_end|>`` 还差几个 scheduler slot。

    上游（含 vllm-omni-xy 内联版）把单 unit framing 从 2 改成 4 时，base 预算
    已经包含了这两个 token，这里补 0；干净上游仍是 2，就要按 2/unit 补。
    """
    try:
        from vllm_omni.experimental.fullduplex.minicpmo50 import runtime as _runtime
    except Exception:  # 运行期理论上不可达；保守按未补算
        return 2
    framing = getattr(_runtime, "_DUPLEX_UNIT_FRAMING_TOKENS", 2)
    return 0 if isinstance(framing, int) and framing >= 4 else 2


def _ref_audio_sample_count(*configs: Any) -> int:
    """从 runtime/session config 里找参考音频的 PCM 样本数（pcm_f32le base64）。"""
    for config in configs:
        if not isinstance(config, dict):
            continue
        candidates = [config]
        extra = config.get("extra_body")
        if isinstance(extra, dict):
            candidates.append(extra)
        for candidate in candidates:
            sample_count = _duplex_pcm_sample_count(
                {
                    "format": candidate.get("ref_audio_format", "pcm_f32le"),
                    "audio": candidate.get("ref_audio_data"),
                }
            )
            if sample_count:
                return int(sample_count)
    return 0


def _ref_audio_budget_delta(runtime_config: Any, session_config: Any) -> int:
    """参考音频按 Huanyu 12 token/s 补足；runtime 已按原生 10 token/s 计过则只补差额。

    ``duplex_first_append_context_reserve`` 只认 ``ref_audio_data``（按
    ``samples//1600 + 8`` 预估）。Huanyu 每 1 s 出 12 个 embedding，ref 越长
    低估越多；若 ref 挂在 session_config/extra_body 上则 runtime 完全没算。
    """
    samples = _ref_audio_sample_count(runtime_config, session_config)
    if not samples:
        return 0
    # serving adapter 会把精确的 context token 数写进
    # ``duplex_first_append_context_tokens``，其中的 ref 部分按原生
    # ``samples // 1600`` 计（``MiniCPMO50DuplexPolicy.audio_token_count``）。
    # 只有 runtime 的 fallback reserve 才加那 8 个固定槽；这里必须按实际
    # 来源扣除，否则每条 ref 都少补 8 个 slot。
    exact_context = None
    if isinstance(runtime_config, dict):
        raw_exact = runtime_config.get("duplex_first_append_context_tokens")
        if isinstance(raw_exact, int) and not isinstance(raw_exact, bool) and raw_exact >= 0:
            exact_context = raw_exact
    if exact_context is not None:
        already = samples // _NATIVE_SAMPLES_PER_AUDIO_TOKEN
    else:
        # runtime 的 reserve 只读 runtime_config["ref_audio_data"]；ref 挂在
        # session_config/extra_body 上时它一分钱都没算，必须全额补。
        already = 0
        if isinstance(runtime_config, dict):
            raw = runtime_config.get("ref_audio_data")
            if isinstance(raw, str) and raw:
                try:
                    samples_in_config = len(b64decode(raw, validate=True)) // 4
                except Exception:
                    samples_in_config = 0
                if samples_in_config:
                    already = samples_in_config // _NATIVE_SAMPLES_PER_AUDIO_TOKEN + 8
    return max(0, _huanyu_audio_tokens(samples) - already)


class VerlQwen36HuanyuDuplexRuntimeExtension(MiniCPMO50DuplexRuntimeExtension):
    """补 1-stage 图用的「stage-0 即终态」决策分支（5.0 决策面）。"""

    _runtime_token_ids: dict[str, int] = {}
    _warned_missing_listen_id = False
    # context 上限与 stage-0 单次 decode 预算：由 DuplexStrategy 经 runtime_config
    # 下发（引擎无参构造，拿不到 stage config）。0/None 表示不限制扩量。
    _stage0_max_model_len: int | None = None
    _stage0_decode_budget: int = 0

    def configure_sampling_params(self, *, runtime_config, defaults):
        self._capture_runtime_token_ids(runtime_config)
        self._capture_stage0_capacity(runtime_config)
        return super().configure_sampling_params(runtime_config=runtime_config, defaults=defaults)

    def plan_append(self, **kwargs):
        self._capture_runtime_token_ids(kwargs.get("runtime_config"))
        self._capture_stage0_capacity(kwargs.get("runtime_config"))
        plan = super().plan_append(**kwargs)
        self._correct_append_budget(plan, kwargs)
        return plan

    def _capture_stage0_capacity(self, runtime_config: Any) -> None:
        """缓存 stage-0 ``max_model_len`` 与一次 decode 的 max_tokens。

        两者都随每个 session 的 runtime_config 下发；上限缺失时清成 None，让
        ``_clamp_delta`` 退回不限制（历史行为）。
        """
        if not isinstance(runtime_config, dict):
            return
        raw_limit = runtime_config.get("duplex_stage0_max_model_len")
        if isinstance(raw_limit, int) and not isinstance(raw_limit, bool) and raw_limit > 0:
            self._stage0_max_model_len = raw_limit
        else:
            self._stage0_max_model_len = None
        raw_tokens = runtime_config.get("duplex_stage_max_tokens")
        if isinstance(raw_tokens, dict):
            raw_tokens = raw_tokens.get("0", raw_tokens.get(0))
        try:
            self._stage0_decode_budget = max(1, int(raw_tokens))
        except (TypeError, ValueError):
            self._stage0_decode_budget = 0

    def _correct_append_budget(self, plan: Any, kwargs: dict[str, Any]) -> None:
        """按 Huanyu 的 12 audio embedding/unit（+ 4-token framing）补 scheduler slot。

        上游 base 预算按原生 5.0 的 10 embedding/unit 写死；huanyu fbank 前端
        1 s 出 12 个 embedding。首包还要算 ref audio（原生按 10 tok/s 预估，
        huanyu 12 tok/s）和 system prompt 的 framing 差额。
        """
        try:
            seq = int(kwargs.get("seq", 0))
        except (TypeError, ValueError):
            return
        per_unit_audio = _huanyu_audio_tokens(_DUPLEX_CHUNK_SAMPLES)
        audio_per_unit = per_unit_audio - _NATIVE_AUDIO_TOKENS_PER_UNIT
        framing_per_unit = _framing_delta_per_unit()
        sample_count = _duplex_pcm_sample_count(kwargs.get("payload"))
        exact = bool(sample_count) and sample_count % _DUPLEX_CHUNK_SAMPLES == 0
        units = sample_count // _DUPLEX_CHUNK_SAMPLES if exact else 0
        if seq > 1:
            # Native 13 slots already include the previous terminator and
            # </unit><unit>, around ten audio embeddings. Huanyu needs twelve
            # audio embeddings AND its audio boundary tokens. Under-reserving
            # by two drops the previous terminator/closure from the KV stream.
            if not exact:
                return
            delta = units * (audio_per_unit + framing_per_unit)
            if kwargs.get("final"):
                delta += framing_per_unit
            self._extend_prompt_budget(
                plan,
                delta,
                f"follow-up seq={seq} units={units}",
                detail=f"audio +{units * audio_per_unit}, framing +{delta - units * audio_per_unit}",
            )
            return
        # 首包：first_units 的公式与上游 `duplex_first_append_unit_count` 一致。
        first_units = max(1, units - 1) if exact else 0
        audio_delta = first_units * audio_per_unit
        framing_delta = first_units * framing_per_unit
        ref_delta = _ref_audio_budget_delta(kwargs.get("runtime_config"), kwargs.get("session_config"))
        delta = audio_delta + framing_delta + ref_delta
        self._extend_prompt_budget(
            plan,
            delta,
            f"first append units={first_units}",
            detail=f"unit audio +{audio_delta}, framing +{framing_delta}, ref audio +{ref_delta}",
        )

    def _extend_prompt_budget(self, plan: Any, delta: int, reason: str, *, detail: str = "") -> None:
        if delta <= 0:
            return
        prompt = getattr(plan, "prompt", None)
        if not isinstance(prompt, dict):
            return
        token_ids = list(prompt.get("prompt_token_ids") or [])
        if not token_ids:
            return
        # 引擎侧兜底：scheduler 占位符本身就是 vLLM ``InputBatch.token_ids_cpu`` 的
        # 行宽（max_model_len）。超了就是 ``could not broadcast input array from
        # shape (16398,) into shape (16384,)`` —— 引擎直接 EngineDeadError，整个
        # 副本报废、它的 in-flight 请求全部无轨迹丢失。这里先按上限收口：
        # 留出 stage0 一次 decode 的 max_tokens 槽位，超出的 delta 不补。
        capped_delta = self._clamp_delta(token_ids, delta)
        if capped_delta <= 0:
            logger.warning(
                "Huanyu %s budget extension dropped: %d slots already at/over cap (reason=%s)",
                reason,
                len(token_ids),
                detail or "",
            )
            return
        if capped_delta != delta:
            logger.warning(
                "Huanyu %s budget extension clamped %d -> %d (cap reached; reason=%s, %s)",
                reason,
                delta,
                capped_delta,
                detail or "",
            )
            detail = f"{detail}; clamped from +{delta}" if detail else f"clamped from +{delta}"
        fill = token_ids[-1]
        buffer = prompt.get("model_intermediate_buffer")
        duplex = buffer.get("duplex") if isinstance(buffer, dict) else None
        if isinstance(duplex, dict):
            fill = duplex.get("scheduler_token_id", fill)
        prompt["prompt_token_ids"] = token_ids + [fill] * capped_delta
        if isinstance(duplex, dict):
            duplex["scheduler_token_budget"] = len(prompt["prompt_token_ids"])
        logger.debug(
            "Huanyu %s budget %d -> %d (+%d%s)",
            reason,
            len(token_ids),
            len(prompt["prompt_token_ids"]),
            capped_delta,
            f": {detail}" if detail else "",
        )

    def _clamp_delta(self, token_ids: list[int], delta: int) -> int:
        """按 stage-0 ``max_model_len`` 收口预算扩量，0 表示不能再扩。

        上限真源由 ``DuplexStrategy`` 经 ``runtime_config["duplex_stage0_max_model_len"]``
        下发（deploy override → rollout ``max_model_len`` → prompt+response 合成）；
        引擎进程自己拿不到 stage config。上限缺失时不做限制，与历史行为一致——
        但这意味着部署 yaml 里没有 max_model_len 的链路仍会走引擎断言。
        """
        limit = self._stage0_max_model_len
        if not isinstance(limit, int) or limit <= 0:
            return delta
        # 留 stage0 一次 decode 的槽位，否则 prompt 占满 max_model_len 后第一个
        # 生成 token 就没有空间，请求会卡在 length cap 上而不是正常结束。
        reserve = max(1, self._stage0_decode_budget)
        cap = limit - reserve
        room = cap - len(token_ids)
        if room <= 0:
            return 0
        return min(delta, room)

    def _capture_runtime_token_ids(self, runtime_config: Any) -> None:
        if not isinstance(runtime_config, dict):
            return
        raw = runtime_config.get("duplex_decision_token_ids")
        if not isinstance(raw, dict):
            return
        captured = {
            name: int(value)
            for name, value in raw.items()
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        }
        if captured:
            self._runtime_token_ids = captured

    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, Any],
        output: object,
    ) -> DuplexOutputDecision | None:
        decision = super().decide_output(
            stage_id=stage_id,
            final_stage_id=final_stage_id,
            segment_finished=segment_finished,
            segment_token_ids=segment_token_ids,
            segment_output_metadata=segment_output_metadata,
            output=output,
        )
        if decision is not None:
            return decision
        if not segment_finished or stage_id != 0 or stage_id < final_stage_id:
            return None

        listen_id = self._resolve_listen_token_id(segment_output_metadata, output)
        if listen_id is None:
            return None
        completion = _first_completion(output)
        stop_reason = getattr(completion, "stop_reason", None) if completion is not None else None
        token_ids = _completion_token_ids(completion) if completion is not None else []
        if not token_ids:
            token_ids = list(segment_token_ids)
        if _coerce_int(stop_reason) != listen_id and (not token_ids or token_ids[-1] != listen_id):
            return None

        output_metadata = _multimodal_output(output, completion)
        special_token_ids = _special_token_ids(segment_output_metadata)
        special_token_ids.update(_special_token_ids(output_metadata))
        metadata = dict(output_metadata)
        for key, value in special_token_ids.items():
            metadata.setdefault(f"meta.{key}", value)
        metadata.update(
            {
                "meta.listen_token_id": listen_id,
                "duplex_direct_response": True,
                "duplex_native_decision": "listen",
                "model_listen": True,
                "listen_source": "model_listen",
            }
        )
        return DuplexOutputDecision(
            action=DuplexOutputAction.DIRECT_RESPONSE,
            metadata=metadata,
        )

    def _resolve_listen_token_id(
        self,
        segment_output_metadata: dict[str, Any] | None,
        output: object,
    ) -> int | None:
        special = _special_token_ids(segment_output_metadata or {})
        special.update(_special_token_ids(_multimodal_output(output, _first_completion(output))))
        listen_id = special.get("listen_token_id")
        if isinstance(listen_id, int) and listen_id >= 0:
            return listen_id
        runtime_listen_id = self._runtime_token_ids.get("listen")
        if isinstance(runtime_listen_id, int) and runtime_listen_id >= 0:
            return runtime_listen_id
        if not type(self)._warned_missing_listen_id:
            type(self)._warned_missing_listen_id = True
            logger.warning(
                "No listen token id in output metadata or runtime_config; stage-0 listen "
                "decisions cannot be resolved in the 1-stage duplex graph."
            )
        return None
