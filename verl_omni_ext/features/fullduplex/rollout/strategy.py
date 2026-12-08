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
"""全双工 rollout 策略（MiniCPM-o 4.5 原生 duplex）。

一次 :meth:`generate` 只驱动一个引擎侧 duplex session 跑完一条 RL 样本：

- 请求里的 ``audio_data`` 归一化成一条连续波形；
- :class:`DuplexSessionDriver` 跑一条不切段的流：整条波形按 unit 逐个 append，
  fence 从不动，同时持续抽干 stage-0 token 流和最终语音波形；
- 结果变成 ``TokenOutput``：``token_ids`` 是 stage-0 policy 流，
  ``extra_fields["final_audio"]`` 是最终语音波形（不属于 token 流）。

会话容量由 per-server 的 asyncio 信号量控制，容量取引擎读的同一处真源：adapter 的
``deploy_overrides()["duplex_session"]["max_sessions"]``。

logprobs（GSPO 的 ``old_log_probs``）不能走 per-request sampling params——duplex
runtime 在 ``plan_append`` 里会丢掉它们——所以在 caller 要求时
（``sampling_params["logprobs"]``）通过
``runtime_config["duplex_stage_sampling_params"]["0"]`` 在开会话时注入。

相对上游参考实现，差异只有两处：
- 决策策略类不再写死，走 :func:`resolve_duplex_policy`（阶段 2 换模型可复用）；
- import 指向 ext 内的 ``driver`` / ``config``。
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import logging
import os
import types
from collections.abc import Mapping
from contextlib import suppress
from typing import Any, Optional
from uuid import uuid4

import numpy as np
from verl.workers.rollout.replica import TokenOutput
from vllm_omni.lora.request import LoRARequest

from verl_omni.pipelines.rollout_request import OmniRolloutRequest
from verl_omni.workers.config import OmniModelConfig
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_ar_strategy import ARStrategy
from verl_omni_ext.features.fullduplex.rollout.config import (
    DuplexRolloutConfig,
    OmniRolloutConfig,
    coerce_omni_rollout_config,
)
from verl_omni_ext.features.fullduplex.rollout.driver import (
    DuplexSessionDriver,
    _unit_input_text,
    check_b800_worker_rpc,
)
from verl_omni_ext.features.fullduplex.rollout.policy import resolve_duplex_policy
from verl_omni_ext.features.fullduplex import scheme01_audio
from verl_omni_ext.features.fullduplex.rollout.prior_units import (
    attach_chunked_prior_units,
    coerce_prior_turns_payload,
    normalize_prior_turns,
)

logger = logging.getLogger(__name__)

_WARNED_ONCE: set[str] = set()


def _warn_once(tag: str, message: str, *args: Any) -> None:
    """每进程只报一次：sidecar 断链要能被 grep 到，又不能逐样本刷屏。"""
    if tag in _WARNED_ONCE:
        return
    _WARNED_ONCE.add(tag)
    logger.warning(message, *args)
    print(f"[verl-omni] WARNING {message % args}", flush=True)

_DEFAULT_INPUT_SAMPLE_RATE_HZ = 16000

# whole-clip 参考音频编码器的池化帧长（16 kHz 下 80 ms）。与 streaming 单元的
# 1600 不同：ref 走 ``get_audio_embedding`` 整段路径，实测 1280 samples/token
# （96000 → 75 embeddings）。serving adapter 按同一几何修剪，两侧对齐。
_REF_AUDIO_SAMPLES_PER_TOKEN = 1280


def _continuous_stop_distance(timeline: Any) -> Optional[int]:
    """用户开口到模型首次非 speak 决策之间的 unit 数。

    对齐 R_int 时基：onset 是第一个 ``is_speech`` unit，stop 是「模型已经说过话
    之后」第一个非 ``speak`` 决策 unit。句首的若干 ``listen`` 不算 stop——模型
    还没接话。``None`` 表示开口后一直没有让出话轮。
    """
    onset = next((row.unit_idx for row in timeline if row.is_speech), None)
    if onset is None:
        return None
    spoke = False
    for row in timeline:
        # onset 行本身要计入：模型可能在用户开口的同一个 unit 上让出话轮，
        # 跳过它会报出一个更晚的 stop。
        if row.unit_idx < onset:
            continue
        if row.decision == "speak":
            spoke = True
            continue
        if spoke and row.decision is not None:
            return row.unit_idx - onset
    return None


def _observed_until_seconds(timeline: Any, unit_seconds: float) -> float:
    """rollout 实际推进到的音频时刻（秒）：最后一个已消费 unit 的结束时间。

    与参考实现 ``current_chunk_end_t`` 同义——衡量「流走到了哪里」，而不是
    「用户说到哪里」。reward 用它过滤「开始时间在视线之外」的问题：只要那段
    音频真的被喂进模型，即使全是静默也算观察到。被 ``max_units`` /
    ``response_length`` 截断时，timeline 只到截断点，值自然缩短。
    """
    last_idx = -1
    for row in timeline:
        last_idx = max(last_idx, int(row.unit_idx))
    if last_idx < 0:
        return 0.0
    return (last_idx + 1) * unit_seconds


def _truncate_timeline(timeline: Any, limit: int) -> list[Any]:
    """把 timeline 截到累计 ``limit`` 个 token，供 ``response_length`` 保护用。

    单个 unit 生成的内容可能把总长顶过预算；最后一个越界 unit 保留其决策与用户
    语音标记，只裁掉超出预算的 token，让 timeline / mask / reply_meta 共用同一
    条截断后的 token 流。
    """
    kept: list[Any] = []
    used = 0
    for row in timeline:
        remaining = limit - used
        if remaining <= 0:
            break
        if len(row.token_ids) <= remaining:
            kept.append(row)
            used += len(row.token_ids)
            continue
        cut = copy.copy(row)
        cut.token_ids = list(row.token_ids[:remaining])
        cut.cumulative_token_count = used + remaining
        kept.append(cut)
        break
    return kept


from verl_omni_ext.features.fullduplex.rollout.reply_meta import get_reply_meta_builder  # noqa: E402


def _discard_task_result(task: "asyncio.Future[Any]") -> None:
    """取走后台任务的结果，避免事件循环关闭时报警。"""
    if not task.cancelled():
        task.exception()


def _convert_token_to_id(tokenizer: Any, token: str) -> int | None:
    """把一个特殊 token 字符串解析成 id（与 adapter 同语义）。"""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    value = None
    if callable(convert):
        value = convert(token)
        if isinstance(value, list):
            value = value[0] if len(value) == 1 else None
    if value is None:
        token_id = -1
    else:
        try:
            token_id = int(value)
        except (TypeError, ValueError):
            token_id = -1
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if token_id >= 0 and token_id != unk_token_id:
        return token_id
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        try:
            ids = list(encode(token, add_special_tokens=False))
        except TypeError:
            ids = list(encode(token))
        if len(ids) == 1:
            try:
                candidate = int(ids[0])
            except (TypeError, ValueError):
                candidate = -1
            if candidate >= 0 and candidate != unk_token_id:
                return candidate
    return None


def _stage0_stop_tokens(duplex: DuplexRolloutConfig, model_config: Any) -> list[str]:
    """stage-0 的 stop token 列表，按 checkpoint 是否为 TTS 部署取。

    thinker-only checkpoint（无 ``tts_config``）必须把 ``<|turn_eos|>`` 从 stop
    集里摘掉——这是引擎 serving adapter（``_native_stage0_stop_token_ids``）的
    同款判别：turn_eos 是合法 unit 形态③
    ``<|speak|>text<|turn_eos|><|chunk_eos|>`` 的倒数第二个 token，采样层
    latch（``pending_chunk_close``）还要一个续步才能直返 chunk_eos 收 unit。
    turn_eos 若进引擎 stop_token_ids，segment 在 turn_eos 就结束，chunk_eos 被
    推到下一段的 prefill，KV 里的 unit 序列与训练分布错位——demo 与 smoke
    逐 seq 对比实测：stop 集不一致时 seq7 起采样结果分叉（demo ``您``(3tok)
    vs smoke ``您想``(4tok)），且 listen unit 的 decode 步数不同（demo 每
    listen 采 2 次、smoke 1 次）。

    TTS 部署（有 ``tts_config``）保持原四件——它的 Stage0 token 流服务
    Talker 音频面，turn_eos 收 turn 是原语义。
    """
    tokens = list(duplex.stage0_stop_tokens)
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return tokens
    if getattr(hf_config, "tts_config", None) is not None:
        return tokens
    return [token for token in tokens if token != "<|turn_eos|>"]


def build_duplex_runtime_config(
    tokenizer: Any,
    duplex: DuplexRolloutConfig,
    sampling_params: Optional[dict[str, Any]] = None,
    model_config: Any = None,
) -> dict[str, Any]:
    """组装原生 duplex session 的 per-session ``runtime_config``。

    引擎 serving adapter 本该自己注入的默认值这里全都要显式给出：stage token
    预算、决策 stop token、scheduler token id。token 一律对引擎 tokenizer 解析，
    所以跟随 checkpoint，而不是写死词表。

    stage-0 采样：thinker-only 部署下 ``temperature`` / ``top_k`` / ``top_p`` 由
    引擎的 policy 常量驱动（两级采样），请求级值只决定 ``all_greedy``——温度 0.0
    即两轮全 argmax（greedy 精度对比口径）。因此这里仍透传：thinker-talker 部署
    读请求值。

    ``all_greedy`` 由引擎按请求温度=0 推出；采样温度本身不再从这份 dict 取，
    但仍随 ``duplex_stage_sampling_params["0"]`` 下发，供 thinker-talker 与非
    duplex 行使用。``logprobs`` 保留——RL 需要 per-token logprob。
    """
    sampling_params = dict(sampling_params or {})
    sampling_params.pop("repetition_penalty", None)
    stage0_params: dict[str, Any] = {
        "temperature": float(sampling_params.pop("temperature", 0.0)),
        "top_k": int(sampling_params.pop("top_k", 1)),
        "top_p": float(sampling_params.pop("top_p", 1.0)),
    }
    logprobs = sampling_params.pop("logprobs", None)
    if isinstance(logprobs, bool):
        logprobs = 0 if logprobs else None
    if isinstance(logprobs, int) and logprobs >= 0:
        stage0_params["logprobs"] = logprobs

    stop_token_ids: list[int] = []
    for token in _stage0_stop_tokens(duplex, model_config):
        token_id = _convert_token_to_id(tokenizer, token)
        if token_id is not None and token_id not in stop_token_ids:
            stop_token_ids.append(token_id)
    if not stop_token_ids:
        logger.warning("Could not resolve native stage-0 stop tokens; duplex turn termination is not guaranteed.")
    if stop_token_ids:
        stage0_params["stop_token_ids"] = stop_token_ids

    # 引擎侧逐 unit in/out 打印（TP0）：开关在 config（``print_unit_io``），
    # demo 侧是客户端 session extra_body 的 ``duplex_print_unit_io``。
    runtime_config: dict[str, Any] = {
        "duplex_stage_max_tokens": {
            "0": duplex.stage0_max_tokens,
            "1": duplex.stage1_max_tokens,
        },
        "duplex_stage_sampling_params": {
            "0": stage0_params,
            "1": {"min_tokens": duplex.stage1_min_tokens},
        },
    }
    if duplex.print_unit_io:
        runtime_config["duplex_print_unit_io"] = True
    for token in duplex.stage0_scheduler_tokens:
        scheduler_token_id = _convert_token_to_id(tokenizer, token)
        if scheduler_token_id is not None:
            runtime_config["duplex_scheduler_token_id"] = scheduler_token_id
            break

    # 引擎侧 runtime extension 由 ``load_duplex_runtime_extension(path)`` 无参
    # 构造，拿不到 model config，也就拿不到 tokenizer；但每个 session 都会收到
    # 这里构造的 ``runtime_config``（``configure_sampling_params`` /
    # ``plan_append``）。决策 token id 在这里解析后随 config 下发，引擎不必再靠
    # 环境变量去找 checkpoint。
    policy_cls = resolve_duplex_policy(model_config=model_config)
    special_tokens = policy_cls.SPECIAL_TOKEN_FIELDS
    decision_token_ids: dict[str, int] = {}
    for name in ("listen", "speak"):
        token = special_tokens.get(f"{name}_token_id")
        if not token:
            continue
        token_id = _convert_token_to_id(tokenizer, token)
        if token_id is not None:
            decision_token_ids[name] = token_id
    if decision_token_ids:
        runtime_config["duplex_decision_token_ids"] = decision_token_ids

    # 诊断：把下发给引擎的 stage-0 采样与 token 预算打出来。
    logger.info(
        "duplex runtime_config: stage0_max_tokens=%d "
        "stage0_sampling=%s stop_token_ids=%s",
        duplex.stage0_max_tokens,
        stage0_params,
        stage0_params.get("stop_token_ids"),
    )
    return runtime_config


def attach_first_append_context_tokens(
    runtime_config: dict[str, Any],
    tokenizer: Any,
    instructions: Optional[str],
    initial_user_text: Optional[str],
    model_config: Any = None,
) -> dict[str, Any]:
    """钉死引擎必须预留的 session context token 数。

    对齐 ``MiniCPMO50NativeDuplexServingAdapter._apply_first_append_context_tokens``。
    首次 data-plane append 在第一个 unit 之前携带 system 模板，scheduler 按这个数
    预留 prompt 槽位。数不准时引擎会退回悲观估计，多出来的部分变成真实 context
    前面的 pad embedding，把模型注意到的所有位置整体后移——它就会在第一个 unit
    上答复（垃圾），而不是输出 ``<|listen|>``。

    ref audio 不折算 token：训练分布首句是 ``prefix（止于 <|audio_start|>）`` +
    首 chunk 12 个 audio embedding + ``suffix``，而 context 只铺 prefix/suffix
    的文本 token，audio 由 unit 计价侧承担（``first_units * 17 - 2`` 已含首 unit
    的 12 个 audio 槽）。
    """
    if tokenizer is None:
        return runtime_config
    policy_cls = resolve_duplex_policy(model_config=model_config)

    ref_samples = 0
    ref_data = runtime_config.get("ref_audio_data")
    if isinstance(ref_data, str) and ref_data:
        with suppress(Exception):
            ref_samples = len(base64.b64decode(ref_data, validate=True)) // 4
    prefix, suffix = policy_cls.session_context_texts(
        instructions,
        ref_samples > 0,
        initial_user_text,
    )
    try:
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    except Exception as exc:
        raise RuntimeError(
            "Cannot tokenize the duplex session-context prefix/suffix; without the exact reserve the "
            f"engine prefills pad embeddings and misaligns every position: {exc}"
        ) from exc
    runtime_config["duplex_first_append_context_tokens"] = len(prefix_ids) + len(suffix_ids)
    return runtime_config


def attach_native_ref_audio(runtime_config: dict[str, Any], wav: Any) -> dict[str, Any]:
    """把参考音频 clip 嵌进 duplex session 的 ``runtime_config``。

    对齐 ``MiniCPMO50NativeDuplexServingAdapter``：参考音频解码成单声道
    16 kHz float32，裁到整数个 whole-clip 池化帧（1280 样本），以
    ``ref_audio_data``（base64 pcm_f32le）/ ``ref_audio_format`` /
    ``ref_audio_sample_rate_hz`` 交给引擎。

    引擎侧主要保留该 payload 做兼容（现行模板不再把 ref 嵌进 session
    context——训练分布首句的音频是客户端首 chunk，不是 ref）。
    """
    waveform, source_rate = DuplexStrategy._decode_audio(wav, None)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    waveform = np.ascontiguousarray(waveform.astype(np.float32), dtype=np.float32)
    if source_rate is not None and source_rate != _DEFAULT_INPUT_SAMPLE_RATE_HZ:
        waveform = DuplexStrategy._resample(waveform, source_rate, _DEFAULT_INPUT_SAMPLE_RATE_HZ)
    usable = (int(waveform.size) // _REF_AUDIO_SAMPLES_PER_TOKEN) * _REF_AUDIO_SAMPLES_PER_TOKEN
    if usable:
        waveform = waveform[:usable]
    runtime_config["ref_audio_data"] = base64.b64encode(waveform.tobytes()).decode("ascii")
    runtime_config["ref_audio_format"] = "pcm_f32le"
    runtime_config["ref_audio_sample_rate_hz"] = _DEFAULT_INPUT_SAMPLE_RATE_HZ
    return runtime_config


def _waveform_fingerprint(waveform: Any, sample_rate: int = _DEFAULT_INPUT_SAMPLE_RATE_HZ) -> dict[str, Any]:
    """与数据集侧同构的波形指纹（采样数 / 时长 / RMS / sha256）。

    两侧对同一份 16 kHz float32 单声道波形做相同的 canonicalize，sha256 可直接
    逐字节比对；rollout 用它证明拿到的就是数据集里的完整音频。
    """
    array = np.ascontiguousarray(waveform, dtype=np.float32).reshape(-1)
    if array.size:
        rms = float(np.sqrt(np.mean(np.square(array, dtype=np.float64))))
    else:
        rms = 0.0
    return {
        "samples": int(array.size),
        "seconds": round(float(array.size) / sample_rate, 6),
        "rms": round(rms, 6),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
    }


def _bucket_video_frames(frames: Any, unit_seconds: float) -> dict[int, list[str]]:
    """把 ``[{"t", "b64"}]`` 按 unit 分桶，每 unit 只留最后一帧。

    引擎每个 emit unit 至多挂 1 帧，多发会排队漂移；同 unit 内的更早帧直接
    丢弃（保留时间上最接近 unit 结束的那张）。
    """
    if not frames or unit_seconds <= 0:
        return {}
    by_unit: dict[int, str] = {}
    dropped = 0
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        encoded = frame.get("b64")
        if not isinstance(encoded, str) or not encoded:
            continue
        try:
            unit_idx = int(float(frame.get("t", 0.0)) // unit_seconds)
        except (TypeError, ValueError):
            continue
        if unit_idx < 0:
            continue
        if unit_idx in by_unit:
            dropped += 1
        by_unit[unit_idx] = encoded
    if dropped:
        logger.warning(
            "duplex video: dropped %d frame(s) sharing a unit (engine attaches at most 1 frame per emitted unit)",
            dropped,
        )
    return {idx: [b64] for idx, b64 in sorted(by_unit.items())}


class DuplexStrategy(ARStrategy):
    """全双工 session 策略（MiniCPM-o 4.5 原生 duplex）。"""

    rollout_config_cls = OmniRolloutConfig
    model_config_cls = OmniModelConfig

    def __init__(self, server: Any) -> None:
        super().__init__(server)
        self._pipeline_mode = "duplex"
        self._duplex_semaphore: Optional[asyncio.Semaphore] = None

    # ------------------------------------------------------------------
    # 引擎侧初始化
    # ------------------------------------------------------------------

    def init_config(self, config: Any) -> Any:
        # RolloutReplica 已经按 yaml 的 _target_ 实例化成 RolloutConfig，上游的
        # omega_conf_to_dataclass 见对象原样返回，duplex 字段就丢；这里补回来。
        normalized = coerce_omni_rollout_config(config)
        # 预热解析 reply_meta_builder：未知名启动即报，不等第一个样本。
        get_reply_meta_builder(normalized.duplex.reply_meta_builder)
        return normalized

    def preprocess_engine_kwargs(self, engine_kwargs: dict[str, Any]) -> None:
        # 在 ARStrategy 弹出它之前抓住 mode（ARStrategy 默认成 "thinker_only"）。
        self._pipeline_mode = engine_kwargs.get("pipeline_mode", "duplex")
        super().preprocess_engine_kwargs(engine_kwargs)

    def _decision_token_ids(self) -> Optional[dict[str, int]]:
        """driver 兜底路径用的 listen/speak id（对 tokenizer 解析）。

        引擎正常会在输出元数据里报决策；这里只给「元数据里两种都没有」的原始
        token 载荷兜底。解析不出来就不给（让 driver 走元数据路径），但绝不伪造
        一个 id —— 错的 id 会让每一行 timeline 的决策都反掉。
        """
        tokenizer = getattr(self.server.model_config, "tokenizer", None)
        if tokenizer is None:
            return None
        try:
            return resolve_duplex_policy(
                model_config=self.server.model_config
            ).token_ids_from_tokenizer(tokenizer)
        except Exception:  # noqa: BLE001 - 兜底路径失败不该拖垮整条样本
            logger.warning("Could not resolve duplex decision token ids from the tokenizer")
            return None

    def _duplex_unit_seconds(self) -> float:
        """一个 unit 的秒数；唯一真源是 ``rollout.duplex.unit_ms``。"""
        return self.server.config.duplex.unit_ms / 1000.0

    def _duplex_input_sample_rate_hz(self) -> int:
        """输入音频采样率；唯一真源是 ``rollout.duplex.input_sample_rate_hz``。"""
        return self.server.config.duplex.input_sample_rate_hz

    def _duplex_response_length(self) -> Optional[int]:
        """rollout 侧 response token 预算，与 agent loop 的 ``response_length`` 同源。

        连续流没有天然结束点，unit 数一多就会超出预算；agent loop 在
        ``response_length`` 上做切片，但 duplex 的 mask/timeline 是整段构建的，
        切片后会错位。这里提前读预算，让 driver 在预算处停喂并同步截断时间线。
        """
        value = getattr(self.server.config, "response_length", None)
        return int(value) if isinstance(value, int) and value > 0 else None

    def _duplex_max_sessions(self) -> int:
        """优先使用生成的引擎部署配置中的会话容量。"""
        deploy_max_sessions = getattr(self, "_deploy_duplex_max_sessions", None)
        if deploy_max_sessions is not None:
            return deploy_max_sessions
        if self._rollout_adapter is not None:
            try:
                overrides = self._rollout_adapter.deploy_overrides(pipeline_mode=self._pipeline_mode)
            except Exception:
                overrides = {}
            if isinstance(overrides, dict):
                if self._rollout_adapter.get_pipeline_id(self._pipeline_mode) == "qwen3_6_huanyu_duplex_thinker":
                    from ._server_patch import _limit_duplex_concurrency

                    _limit_duplex_concurrency(overrides, int(self.server.config.max_num_seqs))
                duplex_session = overrides.get("duplex_session")
                if isinstance(duplex_session, dict):
                    max_sessions = duplex_session.get("max_sessions")
                    if isinstance(max_sessions, int) and max_sessions > 0:
                        return max_sessions
        logger.warning("No adapter max_sessions found; defaulting duplex concurrency to 2.")
        return 2

    def _duplex_context_token_limit(self) -> Optional[int]:
        """引擎 stage-0 的 context token 硬上限，喂 unit 前预算检查的比对基准。

        优先级链（与引擎实际启动值逐层逼近，第一环命中即等于真值）：
        1. deploy override 的 stage-0 ``max_model_len``——引擎就是按它启动的
           （qwen3_6_huanyu_duplex_thinker.yaml 当前为 16384）；
        2. ``self.server.config.max_model_len``（rollout 配置）；
        3. ``prompt_length + response_length``（单工同款兜底合成）。

        都拿不到时返回 None：不检查，行为与历史版本一致（上限保护退化为引擎
        自己的 max_model_len 断言，超限即 EngineDeadError）。
        """
        if self._rollout_adapter is not None:
            try:
                overrides = self._rollout_adapter.deploy_overrides(pipeline_mode=self._pipeline_mode)
            except Exception:
                overrides = {}
            stages = overrides.get("stages") if isinstance(overrides, dict) else None
            for stage in stages or []:
                if isinstance(stage, dict) and stage.get("stage_id") == 0:
                    value = stage.get("max_model_len")
                    if isinstance(value, int) and value > 0:
                        return value
        value = getattr(self.server.config, "max_model_len", None)
        if isinstance(value, int) and value > 0:
            return value
        prompt_length = getattr(self.server.config, "prompt_length", None)
        response_length = getattr(self.server.config, "response_length", None)
        if isinstance(prompt_length, int) and prompt_length > 0 and isinstance(response_length, int) and response_length > 0:
            return prompt_length + response_length
        return None

    def _ensure_semaphore(self) -> asyncio.Semaphore:
        if self._duplex_semaphore is None:
            capacity = self._duplex_max_sessions()
            self._duplex_semaphore = asyncio.Semaphore(capacity)
            logger.info("DuplexStrategy session semaphore capacity: %d", capacity)
        return self._duplex_semaphore

    # ------------------------------------------------------------------
    # per-request 流程
    # ------------------------------------------------------------------

    def preprocess_input(
        self,
        request: OmniRolloutRequest,
        sampling_params: dict[str, Any],
        lora_request: Optional[LoRARequest],
    ) -> tuple[dict[str, Any], Any]:
        unsupported_fields = [
            name
            for name, value in (
                ("prompt_mask", request.prompt.mask),
                ("negative_prompt_ids", request.prompt.negative_token_ids),
                ("extra_prompt_ids", request.prompt.extra_token_ids),
                ("negative_extra_prompt_ids", request.prompt.negative_extra_token_ids),
            )
            if value is not None
        ]
        if unsupported_fields:
            raise ValueError(f"DuplexStrategy does not support request fields: {', '.join(unsupported_fields)}")

        audio_data = request.multi_modal_data().get("audio")
        if not audio_data:
            raise ValueError("DuplexStrategy requires audio_data with the sample's user audio stream.")

        # 一条样本一条连续波形。多个 audio block 直接拼接，而不是分别 unit 化：
        # 分别 unit 化会把每段尾部补零到整秒，凭空拼进对话里本来没有的静音。
        input_sample_rate_hz = self._duplex_input_sample_rate_hz()
        clips = [
            self._normalize_utterance(item, input_sample_rate_hz) for item in audio_data
        ]
        waveform = np.concatenate(clips) if len(clips) > 1 else clips[0]

        tokenizer = getattr(self.server.model_config, "tokenizer", None)
        duplex = self.server.config.duplex
        runtime_config = build_duplex_runtime_config(
            tokenizer,
            duplex,
            sampling_params,
            model_config=self.server.model_config,
        )

        # 逐样本 sidecar 由 dataset 放在 ``mm_processor_kwargs["duplex_meta"]``，
        # agent-loop patch 原样带到这里。复制一份再 pop，不改请求对象。
        request_meta = dict(request.prompt.mm_processor_kwargs or {})
        duplex_meta = request_meta.pop("duplex_meta", None)
        # 允许 OmegaConf DictConfig 等 Mapping（Ray/omega_conf 各层可能改包装类型）。
        if isinstance(duplex_meta, Mapping):
            duplex_meta = dict(duplex_meta)
        else:
            duplex_meta = {}
            _warn_once(
                "sidecar_missing",
                "duplex sidecar 'duplex_meta' absent from mm_processor_kwargs "
                "(keys=%s) — agent-loop patch inactive in this worker or dataset "
                "did not emit it; per-sample text/ref_audio/video/fingerprint disabled",
                sorted(request_meta),
            )
        instructions = duplex_meta.get("instructions") or duplex.instructions
        initial_user_text = duplex_meta.get("initial_user_text") or duplex.initial_user_text
        b800 = scheme01_audio.uses_share_audio(duplex_meta)
        context_prefill = duplex_meta.get("scheme01_context_prefill") is True
        if context_prefill:
            if b800 or scheme01_audio.input_transport() != "tq":
                raise ValueError("B800 context prefill requires the vllm-omni native frontend and TQ")
            if input_sample_rate_hz != scheme01_audio.SAMPLE_RATE or duplex.unit_ms != scheme01_audio.UNIT_MS:
                raise ValueError("B800 context prefill expects the native 16 kHz / 960 ms grid")
            if not duplex_meta.get("scheme01_cache_id"):
                raise ValueError("B800 context prefill request is missing its trajectory ID")
            if duplex_meta.get("ref_audio") is not None or duplex_meta.get("video_frames"):
                raise ValueError("B800 context prefill supports history and live audio only")
            stage0_sampling_enabled = runtime_config["duplex_stage_sampling_params"]["0"]["temperature"] > 0
            if not stage0_sampling_enabled:
                raise ValueError("B800 context b02 requires stochastic Stage 0 sampling")
            instructions = duplex_meta["instructions"]
            initial_user_text = None
            runtime_config.update(
                scheme01_context_prefill=True,
                scheme01_input_transport="tq",
                scheme01_actor_temperature=float(self.server.config.temperature),
                # b02 requires the speak action in the native sampled output.
                # In vllm-omni, a head injected into prefill is only an input.
                duplex_speak_head_inject=False,
            )
        if b800:
            if input_sample_rate_hz != scheme01_audio.SAMPLE_RATE or duplex.unit_ms != scheme01_audio.UNIT_MS:
                raise ValueError("B800 requires 16 kHz audio and 960 ms units")
            instructions = duplex_meta["instructions"]
            initial_user_text = None
            runtime_config["scheme01_input_schema"] = scheme01_audio.INPUT_SCHEMA
            runtime_config["scheme01_input_transport"] = scheme01_audio.input_transport()
            model_cfg = self.server.model_config
            checkpoint = getattr(model_cfg, "local_path", None) or getattr(model_cfg, "path", None)
            if not checkpoint:
                raise ValueError("B800 audio encoding requires the rollout model's checkpoint path")
            runtime_config["scheme01_checkpoint"] = os.path.abspath(os.path.expanduser(checkpoint))
            share_root = os.environ.get("B800_SHARE_ROOT") or "/opt/huawei/dataset/workspace_lyj_guiyang/0328/huanyu_rl_share_20261117"
            runtime_config["scheme01_share_root"] = os.path.abspath(os.path.expanduser(share_root))
            if tokenizer is None:
                raise ValueError("B800 input alignment requires the checkpoint tokenizer")
            context_fields = ("ref_audio", "prior_turns", "prior_text_chunks", "video_frames", "initial_user_text")
            if any(duplex_meta.get(k) is not None and len(duplex_meta[k]) for k in context_fields):
                raise ValueError("The B800 audio-only contract does not accept extra media or context")
            if not duplex_meta.get("scheme01_cache_id"):
                duplex_meta["scheme01_cache_id"] = uuid4().hex
            prefix = f"<|im_start|>system\n{instructions}<|im_end|>" if instructions is not None else ""
            runtime_config["scheme01_prefix_ids"] = list(tokenizer.encode(prefix, add_special_tokens=False))
            runtime_config["duplex_speak_head_inject"] = False
            runtime_config["scheme01_audit_inputs"] = os.environ.get("B800_ALIGNMENT_ENCODER_AUDIT") == "1"

        # 数据完整性校验：跨 dataloader → agent loop → server 三层序列化后，波形
        # 必须与数据集逐字节一致。不一致说明链路丢帧/改采样率/被 padding，模型看到的
        # 已经不是训练数据本身，必须显式失败而不是继续跑出「数字慢慢不对」。
        actual_audio = _waveform_fingerprint(waveform, input_sample_rate_hz)
        expected_audio = duplex_meta.get("audio_fingerprint")
        if isinstance(expected_audio, Mapping):
            logger.debug(
                "duplex audio sample %s: dataset %s, rollout %s",
                expected_audio.get("index"), expected_audio, actual_audio,
            )
            if (
                expected_audio.get("samples") != actual_audio["samples"]
                or expected_audio.get("sha256") != actual_audio["sha256"]
            ):
                raise RuntimeError(
                    "duplex audio mismatch between dataset and rollout: "
                    f"expected samples={expected_audio.get('samples')} sha256={expected_audio.get('sha256')}, "
                    f"got samples={actual_audio['samples']} sha256={actual_audio['sha256']} "
                    f"(dataset index {expected_audio.get('index')})"
                )
        else:
            _warn_once(
                "fingerprint_missing",
                "duplex sidecar has no 'audio_fingerprint' (duplex_meta keys=%s) — "
                "dataset copy predates the fingerprint contract; rollout waveform %s",
                sorted(duplex_meta),
                actual_audio,
            )

        # 引擎音频 embedding 缓存的内容 key：user audio 用 dataset 已校验的指纹
        # （engine 与训练两侧同一个值），ref audio 用 agent loop 对 trim 后波形的哈希。
        if isinstance(expected_audio, Mapping) and isinstance(expected_audio.get("sha256"), str):
            runtime_config["duplex_waveform_sha256"] = scheme01_audio.embedding_cache_identity(
                duplex_meta, expected_audio["sha256"]
            )
        ref_audio_sha = duplex_meta.get("ref_audio_sha256")
        if isinstance(ref_audio_sha, str) and ref_audio_sha:
            runtime_config["duplex_ref_audio_sha256"] = ref_audio_sha

        # 参考音色：只认数据里显式给出的（逐样本波形），不再默认回退模型目录
        # asset。默认注入 ref 的行为已被证实偏离官方 serving：thinker-only 链路
        # 的 adapter 会在无 ref 时丢掉客户端 ref（chat_wrap 部署），context 以
        # 未闭合的 ``<|im_start|>user\n<|audio_start|>`` 开头；而默认塞 asset 的
        # ref 会让 context 变成 ``<|audio_start|><unit>×N<|audio_end|><|im_end|>``
        # 的另一套模板（2748 A/B 实测 demo 无 ref / smoke 默认带 ref，首 append
        # 差 75 个 <unit>，两侧永远对不上）。真要 ref 的样本必须显式带波形
        # （duplex_meta.ref_audio），没有就是没有——与 demo 同口径。
        sample_ref_audio = duplex_meta.get("ref_audio")
        if sample_ref_audio is not None:
            attach_native_ref_audio(runtime_config, sample_ref_audio)

        # 输入语义：引擎的 session-context builder 从
        # ``session_config["instructions"]`` 读 system prompt，从
        # ``runtime_config["initial_user_text"]`` 读首句用户输入——正是官方 serving
        # adapter 从客户端 session config 推导的两个字段。verl 绕过了 OpenAI
        # session-format 层，必须自己显式传。
        session_config: dict[str, Any] = {}
        if instructions:
            session_config["instructions"] = instructions
        # 用户 utterance 期间强制 listen（对齐参考版 prefix 期间不生成的会话语义）：
        # 引擎 extra_body.force_listen_count（minicpmo50 runtime）按 turn 序生效。
        _scheme01_src = duplex_meta.get("scheme01_source") or {}
        _force_listen = _scheme01_src.get("shared_prefix_units")
        if not context_prefill and isinstance(_force_listen, int) and _force_listen > 0:
            # 实测错位：engine 的 turn_seq 1-based 且首个 context append 占号，
            # force_listen_count=6 实际只覆盖 unit 0-3（覆盖 unit 数 = count-2）。
            # 补偿 +2 使覆盖恢复到 unit 0..prefix-1（用户 utterance 全程）。
            session_config["extra_body"] = dict(session_config.get("extra_body") or {})
            session_config["extra_body"]["force_listen_count"] = _force_listen + 2
        if initial_user_text:
            runtime_config["initial_user_text"] = initial_user_text
        # chunk context prefill：数据集可携带上一轮上下文，两种形态互斥——
        #   * ``duplex_meta["prior_turns"]``：穿插历史 turns（每 turn
        #     ``{role, audio?, text?}``）。audio 接受任意波形 item（np 数组 /
        #     dict{data|array|audio, sample_rate} / list），本层归一化 16k
        #     单声道 f32 + base64；assistant turn 可同时带音频与文本——
        #     chunked 计划把文本按 960 ms unit 分派，每个 append = 音频 embeds
        #     + 该 unit 的文本区（纯语音 unit 无文本区、纯文本 turn 单
        #     append），即官方的「纯语音 / 文本+语音 / 纯文本」三种 append
        #     形态；user turn 带音频时忽略 text（官方 wire 语义）。
        #   * ``duplex_meta["prior_text_chunks"]``：上一轮模型输出文本
        #     ``list[list]``（外层 = chunk 序列、内层 = 该 chunk 文本片段），
        #     归一成单条 assistant 文本 turn。
        # 归一化成 ``prior_turns_payload`` 后锁 prior-unit 预算并钉进
        # runtime_config，driver 开会话后在 live 流之前逐条 pump（见
        # ``attach_chunked_prior_units`` / ``driver.pump_prior_units``）。启用
        # chunked 时不再走一次性首 append context 预留。
        raw_prior_turns = duplex_meta.get("prior_turns")
        if raw_prior_turns:
            prior_turns_payload = normalize_prior_turns(
                raw_prior_turns,
                # 历史音频统一到 16 kHz。每个 prior unit 的长度由部署引擎的 policy 决定。
                lambda item: self._normalize_utterance(item, _DEFAULT_INPUT_SAMPLE_RATE_HZ),
            )
        else:
            prior_turns_payload = coerce_prior_turns_payload(duplex_meta.get("prior_text_chunks"))
        if b800:
            runtime_config["duplex_first_append_context_tokens"] = len(runtime_config["scheme01_prefix_ids"])
        elif prior_turns_payload:
            attach_chunked_prior_units(
                runtime_config,
                tokenizer,
                instructions,
                initial_user_text,
                prior_turns_payload,
                unit_state_wrap=duplex_meta.get("prior_unit_state_wrap") is True,
            )
        else:
            # 必须在参考音频和首句用户输入都挂好之后跑：预留量要等于 worker 实际
            # prefill 的 context。
            attach_first_append_context_tokens(
                runtime_config,
                tokenizer,
                instructions,
                initial_user_text,
                model_config=getattr(self.server, "model_config", None),
            )

        video_frames_by_unit = _bucket_video_frames(
            duplex_meta.get("video_frames"),
            self._duplex_unit_seconds(),
        )

        prompt = {
            "duplex": {
                "waveform": waveform,
                "sample_rate_hz": input_sample_rate_hz,
                "runtime_config": runtime_config or None,
                "session_config": session_config or None,
                "decision_token_ids": self._decision_token_ids(),
            }
        }
        if b800 or context_prefill:
            prompt["duplex"]["scheme01_source"] = duplex_meta["scheme01_source"]
        if video_frames_by_unit:
            prompt["duplex"]["video_frames_by_unit"] = video_frames_by_unit
        # params 是 preprocess -> process_output 的往返通道（strategy_base 原样
        # 透传）：reply_meta builder 需要 sidecar（default 的 qa / duplex_audio
        # 的 scheme01_source）。此前恒 None，builder 只能靠 mock 输入。
        params = types.SimpleNamespace(duplex_meta=dict(duplex_meta))
        if context_prefill:
            params.stage0_sampling_enabled = stage0_sampling_enabled
        return prompt, params

    async def run_generation(
        self,
        prompt: Any,
        params: Any,
        request_id: str,
        lora_request: Optional[LoRARequest],
        priority: int,
    ) -> DuplexSessionDriver:
        async with self._ensure_semaphore():
            driver = await self._drive_session(prompt, request_id)
        return driver

    async def _drive_session(self, prompt: Any, request_id: str) -> DuplexSessionDriver:
        spec = prompt["duplex"]
        waveform = spec["waveform"]
        sample_rate_hz = spec["sample_rate_hz"]
        runtime_config = spec["runtime_config"]
        session_config = spec.get("session_config")
        video_frames_by_unit = spec.get("video_frames_by_unit") or {}

        driver = DuplexSessionDriver(
            self.server.engine,
            session_id=request_id,
            runtime_config=runtime_config,
            session_config=session_config,
            input_sample_rate_hz=sample_rate_hz,
            # driver 这四个参数都没有默认值：唯一真源是 config.duplex。
            silence_rms=self.server.config.duplex.silence_rms,
            collect_poll_timeout_s=self.server.config.duplex.collect_poll_timeout_s,
            max_empty_polls=self.server.config.duplex.max_empty_polls,
            decision_token_ids=spec.get("decision_token_ids"),
            tokenizer=getattr(self.server.model_config, "tokenizer", None),
            # context 上限（引擎 stage-0 max_model_len）与单 unit decode 预算，
            # driver 喂下一个 unit 前按这两项做预算检查。
            context_token_limit=self._duplex_context_token_limit(),
            stage0_max_tokens=self.server.config.duplex.stage0_max_tokens,
        )
        max_units = self.server.config.duplex.max_units
        response_length = self._duplex_response_length()
        # 预算截断标志挂在 driver 上：喂流循环里停喂时可能刚好等于预算（没有溢出
        # token 可裁），process_output 单看长度差会漏报。
        driver.response_length_capped = False
        # Cap generation as well as training assembly. Otherwise the engine
        # consumes the entire recording even when only its first units train,
        # potentially overflowing the resumable request's context allocation.
        streaming_limit = int(os.environ.get("DUPLEX_STREAMING_MAX_UNITS", "0") or 0)
        if os.environ.get("DUPLEX_STREAMING_ASSEMBLY", "0") == "1" and streaming_limit > 0:
            max_units = min(max_units, streaming_limit) if max_units > 0 else streaming_limit
        try:
            if (runtime_config or {}).get("scheme01_input_transport") == "tq":
                server = self.server
                probe = getattr(server, "_b800_transport_probe", None)
                if probe is None:
                    probe = server._b800_transport_probe = asyncio.create_task(check_b800_worker_rpc(server.engine))
                try:
                    await asyncio.shield(probe)
                except Exception:
                    if server._b800_transport_probe is probe:
                        server._b800_transport_probe = None
                    raise
            await driver.open()
            # chunk context prefill：如果本样本带上一轮模型输出文本
            # （runtime_config 已锁 prior-unit 预算），open 后、live 流前先把
            # 历史上下文按计划逐条 pump 进同一个 resumable 请求。没有 prior
            # unit 时不碰 driver 的该通道（老 driver / 测试替身无需实现）。
            if runtime_config.get("duplex_prior_unit_count"):
                await driver.pump_prior_units()
            if "scheme01_source" in spec:
                await self._feed_scheme01_window(driver, spec, max_units, response_length)
                if runtime_config.get("scheme01_context_prefill"):
                    driver.context_inputs = await driver.collect_context_inputs()
                else:
                    await driver.collect_scheme01_inputs()
                return driver
            # 一条不切段的流：整段音频按 unit 逐个 append，与 demo 客户端一致——
            # 不推 fence、不按静音切 turn、不清洗前导/间隙静音。``feed_unit`` 每
            # 一个 unit（960 ms）出一个决策，fence 从不动，整个 rollout 共用一个 request、一份
            # KV context。模型逐 unit 自主 listen/speak，自己以 turn_eos 收口。
            #
            # final 只在流尾置一次：对应 demo 客户端在 stream 结束后的一次
            # ``input_audio_buffer.commit``（final=True，闭合整个 user turn，触发
            # 模型对最后一段的回答）。
            units = self._unitize_waveform(waveform, sample_rate_hz, self._duplex_unit_seconds())
            truncated = False
            for unit_idx, unit in enumerate(units):
                # 预算保护：agent loop 会在 ``response_length`` 处硬切片。duplex 的
                # mask / timeline / reply_meta 是按整段 token 流构建的，切片后必须
                # 同步对齐；提前在预算处停喂，让所有衍生字段一起停在同一点。
                if response_length is not None and len(driver.response_ids) >= response_length:
                    truncated = True
                    driver.response_length_capped = True
                    break
                record = await driver.feed_unit(
                    unit.tobytes(),
                    is_speech=None,
                    final=(unit_idx == len(units) - 1),
                    max_units=max_units,
                    video_frames=video_frames_by_unit.get(unit_idx),
                )
                if record is None:
                    truncated = True
                    break

            # 不补尾部静音：录音在哪结束流就在哪结束。最后一个 unit 本身带着
            # final=True，模型对该 unit 的决策/回答就是流尾的输出；再补静音会把
            # 对话里不存在的轮次塞进样本。
            if truncated:
                log_level = (
                    logging.WARNING if driver.response_length_capped or driver.context_truncated else logging.DEBUG
                )
                logger.log(
                    log_level,
                    "[%s] continuous stream truncated (units=%d, tokens=%d, max_units=%d, response_length=%s, "
                    "context_truncated=%s, context_token_limit=%s, prefill_context=%d)",
                    request_id,
                    len(driver.timeline),
                    len(driver.response_ids),
                    max_units,
                    response_length,
                    driver.context_truncated,
                    driver._context_token_limit,
                    len(driver._input_token_ids),
                )
            logger.debug(
                "[%s] continuous stream done: %d units, %d session tokens, waveform %d samples (%.3fs)",
                request_id,
                len(driver.timeline),
                len(driver.response_ids),
                int(waveform.size),
                float(waveform.size) / float(sample_rate_hz),
            )
            # 收集最后决策之后的 stage-2 尾音；预算已满时不能再追加 token。
            if not truncated:
                await driver.drain_remaining()
        except asyncio.CancelledError:
            raise
        except Exception:
            # 引擎级故障（副本崩溃 / EngineDeadError / RPC 断链）不把样本整个丢掉：
            # driver 里已累积的 response_ids / timeline / 音频就是「已生成部分」，
            # 与 context 预算截断同语义——按部分轨迹入组训练，reward 读
            # observed_until_t 时钟本就按实际推进位置计。
            # 标记 engine_failed 供 reward/trainer 区分；close 交给 finally。
            # open 阶段就失败（如打在死副本上）没有任何可抢救的数据——连第一个
            # unit 都没进模型，空轨迹交给 reward/trainer 只会产出 0 分噪声样本；
            # 这种情况保持异常上抛，由 _run_prompt 走组内重试/失败路径。
            if "scheme01_source" in spec:
                raise
            if not driver.timeline and not driver.response_ids:
                logger.exception(
                    "[%s] duplex session failed before any unit was processed; "
                    "nothing to salvage, propagating failure",
                    request_id,
                )
                raise
            logger.exception(
                "[%s] duplex session failed mid-stream; salvaging partial trajectory "
                "(units=%d, tokens=%d, audio=%s)",
                request_id,
                len(driver.timeline),
                len(driver.response_ids),
                driver.final_audio is not None,
            )
            driver.engine_failed = True
        finally:
            await self._close_driver(driver)
        return driver

    async def _feed_scheme01_window(self, driver, spec, max_units, response_length):
        """Feed only samples available at each B800 decision and end on its target turn."""
        from verl_omni_ext.reward.duplex_audio.scheme01_stop import EOS_STOP_REASONS, TurnStopController

        source = spec["scheme01_source"]
        stop = TurnStopController(
            source["last_user_end_ms"], source["shared_prefix_units"],
            allow_ended_before_input=source["kind"] == "u2o",
        )
        turn_eos_id = spec["decision_token_ids"]["turn_eos_token_id"]
        waveform = spec["waveform"]
        context_prefill = bool((spec.get("runtime_config") or {}).get("scheme01_context_prefill"))
        for unit in scheme01_audio.model_units(waveform):
            index = unit.index
            if response_length is not None and len(driver.response_ids) >= response_length:
                driver.response_length_capped = True
                return
            record = await driver.feed_unit(
                unit.pcm.tobytes(), scheme01_unit=unit, final=False, is_speech=None, max_units=max_units,
                **({"force_listen": True} if context_prefill and index < source["shared_prefix_units"] else {}),
            )
            if record is None:
                return  # The driver's existing unit or context limit was reached.
            kind = scheme01_audio.decision_kind(record.decision)
            reason = stop.update(index, scheme01_audio.event_clock_ms(index), turn_eos_id in record.token_ids, kind)
            if reason:
                if reason not in EOS_STOP_REASONS:
                    tail = unit.commit_lookahead()
                    if tail is not None:
                        await driver.feed_unit(
                            tail.pcm.tobytes(), scheme01_unit=tail, final=True, is_speech=False, max_units=max_units,
                        )
                return
        raise ValueError("B800 audio exhausted before a target turn EOS or tail-limit decision")

    @staticmethod
    async def _close_driver(driver: DuplexSessionDriver) -> None:
        """即使调用方任务被取消也要关掉 session。

        ``run_generation`` 占着一个 session 槽；泄漏一个引擎侧 session 会耗尽
        deploy 的 ``max_sessions``，把之后所有 rollout 卡死。shield 让 close 在
        取消之后继续跑，异常改在 done-callback 里取走。
        """
        close_task = asyncio.ensure_future(driver.close())
        try:
            await asyncio.shield(close_task)
        except asyncio.CancelledError:
            close_task.add_done_callback(_discard_task_result)
            raise
        except Exception:  # noqa: BLE001 - 拆会话不能掩盖真正的错误
            logger.exception("[%s] duplex session close failed", driver.session_id)

    def process_output(
        self,
        final_res: Any,
        params: Any,
        sampling_params: dict[str, Any],
    ) -> TokenOutput:
        if final_res is None or not hasattr(final_res, "result"):
            raise RuntimeError("Duplex mode: generation did not produce a session result.")
        session_result = final_res.result()

        # agent loop 会在 ``response_length`` 处硬切片；duplex 的 mask / timeline /
        # reply_meta 是按整段 token 流构建的，必须在同一处一起截断，否则切片后
        # 长度对不上（adapter 侧会抛错或静默不应用 mask）。driver 已在预算处停喂，
        # 但单个 unit 的输出仍可能把总长顶过预算，所以这里再兜一次底。
        response_length = self._duplex_response_length()
        response_ids = list(session_result.response_ids)
        log_probs = session_result.log_probs
        timeline = session_result.timeline
        truncated_by_length = bool(getattr(final_res, "response_length_capped", False))
        if response_length is not None and len(response_ids) > response_length:
            response_ids = response_ids[:response_length]
            if log_probs is not None:
                log_probs = log_probs[:response_length]
            timeline = _truncate_timeline(timeline, response_length)
            truncated_by_length = True

        extra_fields = {"global_steps": self.server.global_steps}
        context_inputs = getattr(final_res, "context_inputs", None)
        if context_inputs is not None:
            if truncated_by_length and len(response_ids) < len(session_result.response_ids):
                raise ValueError("context prefill response limit split a sampled unit; increase rollout.response_length")
            extra_fields["duplex_context_inputs"] = {
                **context_inputs, "request_key": params.duplex_meta["scheme01_cache_id"],
            }
        bundle = getattr(final_res, "scheme01_audio_bundle", None)
        if bundle is not None:
            kept = len(timeline)
            shape = [kept, *bundle["shape"][1:]]
            extra_fields["scheme01_audio_bundle"] = {
                "session_id": bundle["session_id"], "request_key": params.duplex_meta["scheme01_cache_id"],
                "shape": shape, "bf16": bundle["bf16"][:kept * shape[1] * shape[2] * 2],
            }
            if "b800_tq_transfer" not in _WARNED_ONCE:
                _WARNED_ONCE.add("b800_tq_transfer")
                logger.info("[b800-tq] first trajectory handed to AgentLoop: session=%s units=%d BF16 bytes=%d",
                            bundle["session_id"], kept, len(extra_fields["scheme01_audio_bundle"]["bf16"]))
        if session_result.final_audio is not None:
            extra_fields["final_audio"] = session_result.final_audio
            extra_fields["final_audio_sample_rate_hz"] = session_result.audio_sample_rate_hz
        extra_fields["duplex_text"] = session_result.text
        # 连续 rollout：reward 读 unit 时钟上的 per-unit timeline（用户语音 vs 模型
        # 语音），不读轮次记录。token id 在 ``token_ids`` 里；这些行携带计数，有
        # tokenizer 时再带上解码文本——reward 在另一个进程里跑，自己没法解码。
        tokenizer = getattr(self.server.model_config, "tokenizer", None)
        extra_fields["duplex_timeline"] = [
            {
                "unit_idx": row.unit_idx,
                "is_speech": row.is_speech,
                "decision": row.decision,
                "new_tokens": len(row.token_ids),
                # 逐 unit 拼接需要原始 token id：input_token_ids 是引擎该 unit
                # 新喂入的 observation（</unit><unit> + 音频占位符），token_ids
                # 是该 unit 生成的策略 token。两者分别对应 mask=0 / mask=1。
                "token_ids": list(row.token_ids),
                "input_token_ids": list(row.input_token_ids),
                "cumulative_token_count": row.cumulative_token_count,
                # 快照错位标记：决策先于快照到达的行没有可用观测，exact-stream
                # 装配用它从引擎真实流回填。
                "snapshot_pending": bool(getattr(row, "snapshot_pending", False)),
                **({"scheme01_unit": row.scheme01_unit} if getattr(row, "scheme01_unit", None) else {}),
                "in_text": _unit_input_text(tokenizer, row.input_token_ids),
                "out_text": tokenizer.decode(row.token_ids, skip_special_tokens=False) if tokenizer else None,
            }
            for row in timeline
        ]
        # reward 逐轮打分用的自然对话轮；构建器按
        # ``rollout.duplex.reply_meta_builder`` 选择，决策 id 与 response_mask
        # 共用同一份解析。``qa`` 来自样本 sidecar（mm_processor_kwargs），没有时
        # builder 用合成 question_id。
        unit_seconds = self._duplex_unit_seconds()
        decision_token_ids = self._decision_token_ids()
        duplex_meta = getattr(params, "duplex_meta", None) if params is not None else None
        qa = duplex_meta.get("qa") if isinstance(duplex_meta, Mapping) else None
        builder = get_reply_meta_builder(self.server.config.duplex.reply_meta_builder)
        # S1 探针：确认 sidecar 的 scheme01_source 是否完整到达 strategy。
        _probe = duplex_meta if isinstance(duplex_meta, Mapping) else {}
        logger.warning(
            "[reply_meta_probe] strategy received duplex_meta keys=%s scheme01_source=%s",
            sorted(_probe.keys()), 'scheme01_source' in _probe,
        )
        _src01 = _probe.get("scheme01_source") or {}
        group_size = int(getattr(self.server.config, "n", 0) or 0)
        policy_version = int(_probe.get("global_steps") or 0) - 1
        validation_step = _probe.get("scheme01_validation_step")
        if validation_step is not None:
            policy_version = int(validation_step)
            # Training-format smoke rows still require G >= 2 in the scorer.
            evaluation = _src01.get("evaluation") or {}
            if evaluation.get("schema") == "scheme01_validation_v1":
                group_size = int(self.server.config.val_kwargs.n)
        extra_fields["reply_meta"] = builder(
            timeline,
            tokenizer,
            decision_token_ids,
            unit_seconds,
            qa=qa,
            # duplex_audio 构建器需要 sidecar（scheme01_source）与请求侧 identity。
            duplex_meta=duplex_meta if isinstance(duplex_meta, Mapping) else None,
            request_meta={
                "sample_id": _src01.get("sample_id")
                or getattr(params, "sample_id", None),
                "member": _probe.get("member"),
                "group_size": group_size,
                "policy_version": policy_version,
                **({
                    "context_appends": [a for a in context_inputs["appends"] if a["kind"] == "live"],
                    "sampling_enabled": params.stage0_sampling_enabled,
                } if context_inputs is not None else {}),
            },
        )
        # rollout 实际推进到的音频时刻（最后一个已消费 unit 的结束时间），与参考
        # 实现的 ``current_chunk_end_t`` 同义。
        extra_fields["observed_until_t"] = _observed_until_seconds(timeline, unit_seconds)
        stop_distance = _continuous_stop_distance(timeline)
        if stop_distance is not None:
            extra_fields["duplex_stop_distance"] = stop_distance
        extra_fields["duplex_max_units_truncated"] = session_result.max_units_truncated
        extra_fields["duplex_response_length_truncated"] = truncated_by_length
        # context 预算截断：喂 unit 前的预算检查触发的停喂。reward/trainer 可据此
        # 区分「模型自己停」与「context 满被截」，截断样本仍按部分轨迹训练。
        extra_fields["duplex_context_truncated"] = bool(
            getattr(session_result, "context_truncated", False)
        )
        # 引擎故障抢救：中途崩溃后从 driver 抢回的已生成部分。与截断同语义入组，
        # 但 reward/trainer 可据此识别这类样本（例如按超参丢弃或给固定分）。
        engine_failed = bool(getattr(session_result, "engine_failed", False))
        extra_fields["duplex_engine_failed"] = engine_failed
        if engine_failed:
            # 引擎死掉时 log_probs 的对账不可信（中途断流，尾段可能缺失）；
            # 与 result() 的对齐丢弃逻辑同口径，宁缺毋错。
            if log_probs is not None and len(log_probs) != len(response_ids):
                log_probs = None
        # 引擎真实流（最后一次可续跑请求的完整 prompt 快照）。训练装配的
        # exact-stream 模式用它逐 token 重建引擎序；装配 dump 也带它做对拍。
        _stream_tokens = list(getattr(session_result, "stream_token_ids", None) or [])
        if _stream_tokens:
            extra_fields["duplex_stream_token_ids"] = _stream_tokens
        # GSPO 需要与 response_ids 对齐的 on-policy logprobs。只有 data plane 真的
        # 带了 per-token logprobs 时 driver 才填；None + 存在标志让 trainer 自己决定
        # 走 rollout 侧填充还是重新 forward。
        extra_fields["old_log_probs"] = log_probs
        extra_fields["has_old_log_probs"] = log_probs is not None

        # Construct duplex response_mask: mask out <|interrupt|> and <|tts_pad|>
        # tokens (external events / empty fillers, not model decisions).
        # All other tokens (including <|listen|> and <|speak|>) keep mask=1
        # because the model needs to learn when to listen vs speak.
        from verl_omni_ext.features.fullduplex.rollout.response_mask import build_duplex_response_mask

        # _decision_token_ids returns {"listen_token_id": x, "speak_token_id": y, ...}
        # but build_duplex_response_mask expects the raw dict from policy
        policy_token_ids = None
        try:
            policy_token_ids = (
                resolve_duplex_policy(
                    model_config=self.server.model_config
                ).token_ids_from_tokenizer(tokenizer)
                if tokenizer
                else None
            )
        except Exception:
            policy_token_ids = decision_token_ids

        extra_fields["duplex_response_mask"] = build_duplex_response_mask(
            response_ids,
            policy_token_ids,
        )

        return TokenOutput(
            token_ids=response_ids,
            log_probs=log_probs,
            # 对齐参考实现：正常结束与截断都报 "completed"（vLLM 的 stop/length
            # 都映射成它）。截断信号单独放 extra_fields，避免下游把截断样本当成
            # 另一种结束原因处理。
            stop_reason="completed",
            num_preempted=None,
            extra_fields=extra_fields,
        )

    # ------------------------------------------------------------------
    # 音频归一化
    # ------------------------------------------------------------------

    @classmethod
    def _unitize_waveform(
        cls, waveform: np.ndarray, sample_rate_hz: int, unit_seconds: float
    ) -> list[np.ndarray]:
        """把单声道波形按整 unit 切开交给引擎。

        尾部残段补零到整 unit：补零尾部携带 ``final=True``（官方 commit flush）；
        不补的话 session 永远到不了 speak 决策。
        """
        unit_samples = int(round(sample_rate_hz * unit_seconds))
        units: list[np.ndarray] = []
        total = int(waveform.size)
        for start in range(0, total, unit_samples):
            unit = waveform[start : start + unit_samples]
            if unit.size < unit_samples:
                unit = np.pad(unit, (0, unit_samples - unit.size))
            units.append(np.ascontiguousarray(unit, dtype=np.float32))
        return units

    @classmethod
    def _normalize_utterance(
        cls, item: Any, target_sample_rate_hz: int = _DEFAULT_INPUT_SAMPLE_RATE_HZ
    ) -> np.ndarray:
        """把一个用户音频 item 转成单声道 float32 波形（默认 16 kHz）。"""
        sample_rate = None
        array = None
        if isinstance(item, dict):
            for key in ("data", "array", "audio"):
                if key in item and item[key] is not None:
                    array = item[key]
                    break
            if array is None:
                raise ValueError(f"Cannot locate audio array in dict item: {sorted(item)}")
            for key in ("sample_rate", "sampling_rate"):
                if item.get(key):
                    sample_rate = int(item[key])
                    break
        elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], (int, float)):
            array, sample_rate = item
        else:
            array = getattr(item, "data", None) or item
            sample_rate = getattr(item, "sample_rate", None) or getattr(item, "sampling_rate", None)

        waveform, source_rate = cls._decode_audio(array, sample_rate)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        waveform = np.ascontiguousarray(waveform.astype(np.float32), dtype=np.float32)
        if source_rate is not None and source_rate != target_sample_rate_hz:
            waveform = cls._resample(waveform, source_rate, target_sample_rate_hz)
        return waveform

    @staticmethod
    def _decode_audio(array: Any, sample_rate: Optional[int]) -> tuple[np.ndarray, Optional[int]]:
        """解码音频 item（ndarray / torch tensor / bytes / str）成 float 单声道。"""
        if isinstance(array, np.ndarray):
            if array.dtype == np.int16:
                return array.astype(np.float32) / 32768.0, sample_rate
            return array.astype(np.float32), sample_rate
        try:
            import torch

            if isinstance(array, torch.Tensor):
                if array.dtype in (torch.int16, torch.int32, torch.int64):
                    array = array.float()
                return array.detach().to("cpu").float().numpy(), sample_rate
        except Exception:
            pass
        if isinstance(array, str):
            # data URI 或文件路径
            if array.startswith("data:"):
                try:
                    header, b64 = array.split(",", 1)
                    array = base64.b64decode(b64)
                except Exception as exc:
                    raise ValueError(f"Malformed audio data URI: {exc}") from exc
            else:
                with open(array, "rb") as file:
                    array = file.read()
        if isinstance(array, (bytes, bytearray)):
            return DuplexStrategy._decode_wav_bytes(bytes(array))
        try:
            arr = np.asarray(array, dtype=np.float32)
            if arr.size:
                return arr, sample_rate
        except Exception:
            pass
        raise ValueError(f"Unsupported user audio item type: {type(array).__name__}")

    @staticmethod
    def _decode_wav_bytes(blob: bytes) -> tuple[np.ndarray, int]:
        """把 WAV/PCM 字节解成 float32 单声道 + 采样率（先 soundfile，再 scipy）。

        返回采样率，调用方才能把例如 24 kHz 的 asset wav 重采样到引擎要的 16 kHz
        ——之前 path/bytes 输入返回 ``None``，会让
        :meth:`_normalize_utterance` 静默跳过重采样。
        """
        try:
            import io

            import soundfile as sf

            array, sample_rate = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
            return np.asarray(array, dtype=np.float32), int(sample_rate)
        except Exception:
            pass
        try:
            from io import BytesIO

            import scipy.io.wavfile as wavfile

            rate, data = wavfile.read(BytesIO(blob))
            if np.issubdtype(data.dtype, np.integer):
                data = data.astype(np.float32) / (32768.0 if data.dtype == np.int16 else 2147483648.0)
            return np.asarray(data, dtype=np.float32), int(rate)
        except Exception as exc:
            raise ValueError(f"Failed to decode audio bytes: {exc}") from exc

    @staticmethod
    def _resample(waveform: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        """重采样到 driver 的输入采样率（多相，再截到目标长度）。"""
        if source_rate == target_rate:
            return waveform
        try:
            from scipy.signal import resample_poly

            gcd = int(np.gcd(source_rate, target_rate))
            resampled = resample_poly(waveform, target_rate // gcd, source_rate // gcd)
            return resampled[: int(waveform.size * target_rate / source_rate)]
        except Exception as exc:
            raise RuntimeError(
                f"Failed to resample user audio {source_rate} -> {target_rate} Hz: {exc}"
            ) from exc
