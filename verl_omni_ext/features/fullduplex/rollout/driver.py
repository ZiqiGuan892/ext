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
"""单个 RL 样本的引擎级全双工会话驱动器。

一个 :class:`DuplexSessionDriver` 驱动一条不切分的双工流走完：开会话、按 1 s PCM
f32le unit 喂 :meth:`feed_unit`、持续抽 stage-0 token 流与最终语音波形，最后关会话
并把累积结果交给调用方。

流契约（连续，无用户轮切分）：

- fence 永不推进、epoch 永不变：一个引擎请求、一份 KV 上下文、不做 barge-in。
  barge-in 会重建请求（epoch +1）、丢 KV、抹掉 stop-latency 信号，RL rollout 不能用。
- 每次 append 都是完整 unit（960 ms）；``final=True`` 只在流末尾冲刷残余尾部时需要。
- ``expected_epoch`` 必须始终等于 ``fence.epoch``（引擎在 ``handle_append`` 校验）。
- duplex append 会丢弃 per-request sampling params（``plan_append``）；logprobs /
  采样覆盖必须在开会话时通过 ``runtime_config["duplex_stage_sampling_params"]["0"]``
  注入。

每个 unit 由 :meth:`feed_unit` 记成一条 :class:`DuplexUnitRecord` 时间线，reward 据此
在 unit 时钟上读用户语音与模型语音。

:meth:`_ingest` 处理的输出语义：

- ``CompletionOutput.token_ids`` 是唯一 token 来源。快照在多次 collect 间前缀重复，
  只有已累积长度之后的后缀是新的；累加后缀即可重建 stage-0 策略 token 流。
- stage-2 音频在 ``multimodal_output`` 的 ``audio`` / ``model_outputs`` / ``latent``。
  它按请求累积，后到的（更长的）优先；否则按 segment 拼接。
- 模型轮次边界是 ``DuplexOutputDecision`` metadata 里的原生 listen/speak 决策
  （``duplex_native_decision`` / ``model_listen``）。
"""

import asyncio
import inspect
import time
import base64
import logging
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from vllm_omni.experimental.fullduplex.engine.messages import DuplexFence
from vllm_omni.experimental.fullduplex.output import get_duplex_output_decision
from vllm_omni.outputs import OmniRequestOutput

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_AUDIO_MM_KEYS = ("audio", "model_outputs", "latent")
_SAMPLE_RATE_KEYS = ("sr", "sample_rate_hz", "sample_rate")
_DECISION_NAMES = ("listen", "speak")


async def _b800_worker_rpc(engine, method, **kwargs):
    """Collect Stage 0 worker replies. Some single-stage forks omit stage_ids."""
    rpc = getattr(engine, "collective_rpc", None)
    if not callable(rpc):
        raise RuntimeError("B800 TQ transport requires AsyncOmni.collective_rpc")
    params = inspect.signature(rpc).parameters
    options = {"kwargs": kwargs, "timeout": 60.0}
    if "stage_ids" in params:
        options["stage_ids"] = [0]
    elif getattr(engine, "num_stages", 1) != 1:
        raise RuntimeError("B800 TQ transport requires a Stage 0 targeted RPC on multistage engines")
    reply = await rpc(method, **options)
    def workers(item):
        if isinstance(item, (list, tuple)):
            for child in item:
                yield from workers(child)
        elif item is not None:
            if isinstance(item, dict) and (item.get("error") or item.get("todo") or item.get("supported") is False):
                raise RuntimeError(f"B800 Stage 0 rejected {method}: {str(item)[:300]}")
            yield item
    return list(workers(reply))


async def check_b800_worker_rpc(engine):
    replies = await _b800_worker_rpc(engine, "b800_input_transport_probe")
    if not replies or any(reply != b"B800\x00\xff" for reply in replies):
        raise RuntimeError("B800 TQ preflight: Stage 0 did not return the binary worker RPC probe")
    logger.info("[b800-tq] Stage 0 binary RPC verified on %d worker(s)", len(replies))


def _resolve_decision_token_ids(token_ids: Optional[Mapping[str, int]] = None) -> dict[int, str]:
    """把 stage-0 决策 token id 映射成决策名。

    用模型自身 tokenizer 的映射（``token_ids_from_tokenizer``，含
    ``listen_token_id`` / ``speak_token_id``）。没有映射时绝不从裸 id 猜——猜
    MiniCPM-o 特定 id 会在别的 checkpoint 上静默错标决策。
    """
    mapping: dict[int, str] = {}
    if isinstance(token_ids, Mapping):
        for name in _DECISION_NAMES:
            value = token_ids.get(f"{name}_token_id")
            if isinstance(value, int) and value >= 0:
                mapping[value] = name
    return mapping


def _vad_is_speech(pcm_f32le: bytes, *, silence_rms: float) -> bool:
    """镜像官方 realtime 输入路径的 RMS 能量 VAD。

    官方 ``_input_looks_like_speech``（realtime_input.py）：解码 pcm_f32le，
    ``rms = sqrt(mean(samples**2))``，返回 ``rms >= silence_rms``。
    事件里显式的 is_speech 优先于该启发式；:meth:`feed_unit` 负责这个优先级。
    """
    if not pcm_f32le:
        return False
    samples = np.frombuffer(pcm_f32le, dtype=np.float32)
    if samples.size == 0:
        return False
    rms = float(np.sqrt(np.mean(np.square(samples))))
    return rms >= max(0.0, silence_rms)


# 一个 unit（960 ms）的音频占位符数：15360 样本 @16 kHz、80 ms/token。
# 只用于上下文预算的保守估计，识别实际帧结构不依赖它（见
# ``_strip_reinjected_terminator``）。
_AUDIO_TOKENS_PER_UNIT = 12
# 一个增量 unit 的框架 token：``</unit>`` + ``<unit>`` + ``<|audio_start|>`` +
# ``<|audio_end|>``。首 unit 无 ``</unit>``/``<unit>``（由 context prefix 携带）。
_UNIT_FRAME_TOKENS = 4

# 弹队前的非阻塞探测 poll 超时（秒）：决策与流/快照/水位同 forward 批次发布，
# 弹队前消费一次在途输出，保证账本跟随消费节奏。空探测立即返回，正常路径每
# unit 至多 +50ms。
_PROBE_POLL_TIMEOUT_S = 0.05

# 引擎逐 unit 观测的 TQ 收口轮询（b800_take_inputs 等待 worker 发布 receipt）。
_TQ_WAIT_S = 2.0
_TQ_POLL_S = 0.2
_B800_RECEIPT_WAIT_S = 30.0


def _strip_reinjected_terminator(content: list[int]) -> list[int]:
    """去掉本 unit 前被重新注入的上一 unit stop token。

    重新注入的 token 是固定 unit 帧之外唯一多出来的东西，所以用帧算术识别它，
    不硬编码任何 MiniCPM-o token id。

    unit 帧 = ``</unit><unit><|audio_start|>`` + N×``<|audio_pad|>`` +
    ``<|audio_end|>``；音频占位符是帧内唯一的长连跑段，取最长的连续同 id 段
    作为占位符块（不假设末位就是占位符——1126 布局末位是 ``<|audio_end|>``）。
    """
    if not content:
        return content
    # 最长连续同 id 段 = 音频占位符块。
    audio_id = content[0]
    audio_count = 1
    run_id, run_len = content[0], 1
    for token in content[1:]:
        if token == run_id:
            run_len += 1
        else:
            run_id, run_len = token, 1
        if run_len > audio_count:
            audio_id, audio_count = run_id, run_len
    if audio_count == 0:
        return content
    # 完整 unit，加上 ``final=True`` 冲刷的残尾 unit（占位符少于一个 unit，但帧相同）。
    unit_count = -(-audio_count // _AUDIO_TOKENS_PER_UNIT)
    frame_tokens = _UNIT_FRAME_TOKENS * unit_count
    if len(content) == audio_count + frame_tokens + 1:
        return content[1:]
    return content


_DUPLEX_CAPABILITIES = {
    "input_modes": ["append_audio_chunk"],
    "implementation_level": "model_native_duplex",
}


@dataclass
class DuplexUnitRecord:
    """一个输入 unit 及模型消费它时发出的内容。

    流没有用户轮切分，所以这条 per-unit 事件行就是 reward 读的时间线：
    ``is_speech`` 标记该 unit 上到达的用户语音，``decision`` 是模型对该 unit 的
    listen/speak 决策，``token_ids`` 是自上一 unit 以来新生成的 token。
    ``input_token_ids`` 只含该 unit 引擎实际喂入的 id：``</unit><unit>`` 帧加
    ``<|audio_start|>`` + 12 个 ``<|audio_pad|>``（80 ms 一个）+ ``<|audio_end|>``；
    已计算位置的占位符前缀和上一 unit 重新注入的 stop token 都已排除。
    """

    unit_idx: int
    is_speech: bool
    decision: Optional[str] = None
    token_ids: list[int] = field(default_factory=list)
    cumulative_token_count: int = 0
    input_token_ids: list[int] = field(default_factory=list)
    # True = 记录本行时本 unit 的 prefill 快照尚未 ingest（高并发下决策先于快照
    # 到达的错位窗口）。``input_token_ids`` 此刻是上一 unit 的过期切片，不能当
    # 观测用；exact-stream 装配应改用 ``stream_token_ids``（引擎真实流）重建。
    snapshot_pending: bool = False
    scheme01_unit: Optional[dict] = None


@dataclass
class DuplexSessionResult:
    """驱动完一个双工会话的最终结果（一个 RL 样本）。"""

    session_id: str
    response_ids: list[int] = field(default_factory=list)
    text: str = ""
    log_probs: Optional[list[float]] = None
    final_audio: Optional[np.ndarray] = None
    audio_sample_rate_hz: Optional[int] = None
    timeline: list[DuplexUnitRecord] = field(default_factory=list)
    # 引擎可续跑请求最后一次的完整 prompt 快照 = 引擎真实 token 流（含 session
    # 前缀；音频区为 unit 占位形式）。训练装配用它逐 token 重建引擎序——timeline
    # 按决策事件时间窗归属生成 token，无法表达引擎流里语音块与 unit 音频的真实
    # 交错顺序（2026-11-17 训推不一致第二层根因）。
    stream_token_ids: list[int] = field(default_factory=list)
    max_units_truncated: bool = False
    context_truncated: bool = False
    engine_failed: bool = False
    epoch: int = 0


def _unit_input_text(tokenizer: Any, token_ids: list[int]) -> Optional[str]:
    """解码一个 unit 的输入 id，对重复 token 做 run-length 编码。

    一个 unit 的输入是框架 token 加上每 80 ms 音频一个占位符，同一 token 会
    重复很多次；把连续相同项折叠，每个 unit 的报告才读得下去，而不是刷出几百个
    一样的标记。
    """
    if tokenizer is None:
        return None
    parts: list[str] = []
    run_id: Any = None
    run_len = 0
    for token in list(token_ids) + [None]:
        if token == run_id:
            run_len += 1
            continue
        if run_id is not None:
            text = tokenizer.decode([run_id], skip_special_tokens=False)
            parts.append(text if run_len == 1 else f"{text}x{run_len}")
        run_id, run_len = token, 1
    return "".join(parts)


def _coerce_token_row(raw: Any) -> Optional[list[int]]:
    """把 ``duplex_prompt_token_ids`` 摊平成一个请求的 token 列表。

    线上形态随构建 payload 的 runner 变化：per-request 的行列表、2-D tensor，
    或平铺列表。
    """
    if raw is None:
        return None
    if hasattr(raw, "tolist"):
        try:
            raw = raw.tolist()
        except Exception:
            return None
    if not isinstance(raw, list) or not raw:
        return None
    if isinstance(raw[0], list):
        raw = raw[0]
    try:
        return [int(token) for token in raw]
    except (TypeError, ValueError):
        return None


def _coerce_last_int(raw: Any) -> Optional[int]:
    """读线上以单元素行承载的 per-request 标量。"""
    if hasattr(raw, "detach"):
        try:
            raw = raw.detach().cpu().reshape(-1).tolist()
        except Exception:
            return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, (list, tuple)) and raw:
        return _coerce_last_int(raw[-1])
    return None


def _coerce_audio_array(raw: Any) -> Optional[np.ndarray]:
    """把原始 mm 音频值（tensor / ndarray / bytes）统一成 float32。"""
    if raw is None:
        return None
    try:
        import torch

        if isinstance(raw, torch.Tensor):
            if raw.dtype == torch.int16:
                raw = raw.float() / 32768.0
            elif raw.dtype in (torch.int32, torch.int64):
                raw = raw.float()
            raw = raw.detach().to("cpu").to(torch.float32).reshape(-1).numpy()
            return raw
    except Exception:
        pass
    if isinstance(raw, np.ndarray):
        return raw.astype(np.float32).reshape(-1)
    if isinstance(raw, (bytes, bytearray)):
        return np.frombuffer(raw, dtype=np.float32).copy()
    try:
        arr = np.asarray(raw, dtype=np.float32).reshape(-1)
        return arr if arr.size else None
    except Exception:
        return None


class DuplexSessionDriver:
    """把一个引擎级双工会话驱动到结束。

    driver 有状态（持有 session fence、token/音频累加器），但不占引擎容量：
    并发上限在调用方 strategy 的 semaphore 上。
    """

    def __init__(
        self,
        engine: Any,
        *,
        session_id: Optional[str] = None,
        fence: Optional[DuplexFence] = None,
        runtime_config: Optional[dict[str, Any]] = None,
        session_config: Optional[dict[str, Any]] = None,
        capabilities: Optional[dict[str, Any]] = None,
        input_sample_rate_hz: int,
        silence_rms: float,
        collect_poll_timeout_s: float,
        max_empty_polls: int,
        decision_token_ids: Optional[Mapping[str, int]] = None,
        response_stage_id: int = 0,
        tokenizer: Any = None,
        context_token_limit: Optional[int] = None,
        stage0_max_tokens: int = 0,
    ) -> None:
        self._engine = engine
        import uuid

        self.session_id = session_id or f"duplex-{uuid.uuid4().hex[:12]}"
        self._fence = fence or DuplexFence(self.session_id)
        self._runtime_config = dict(runtime_config) if runtime_config else None
        self._context_prefill = (self._runtime_config or {}).get("scheme01_context_prefill") is True
        self._context_prompt_length = 0
        self._session_config = dict(session_config) if session_config else None
        self._capabilities = dict(capabilities) if capabilities else dict(_DUPLEX_CAPABILITIES)
        self._input_sample_rate_hz = input_sample_rate_hz
        # 会话 context token 硬上限（引擎 stage-0 ``max_model_len``）。None 表示不
        # 检查——与历史行为一致，上限由调用方（strategy）按引擎真值解析后传入。
        # 每次喂 unit 前用 ``len(input_snapshot) + len(response_ids)`` 精确对账：
        # 两本账都是引擎实际喂入/吐出的 id 列表，不需要任何估算。
        self._context_token_limit = (
            int(context_token_limit) if isinstance(context_token_limit, int) and context_token_limit > 0 else None
        )
        # 单 unit 一次 decode 的最大合法输出。真源是 ``config.duplex.stage0_max_tokens``
        # （经 ``runtime_config["duplex_stage_max_tokens"]["0"]`` 由引擎侧消费）；调用方
        # 直接把同一个值传进来，0/None 视为「上限检查退化为只比对已发生量」，不给假值。
        self._stage0_max_tokens = max(0, int(stage0_max_tokens or 0))
        # driver 侧 VAD 的 RMS 门限。真实录音底噪远高于官方 0.003 默认值，所以做成
        # 可调；显式传入的 ``is_speech`` 永远优先。
        self._silence_rms = silence_rms
        self._collect_poll_timeout_s = collect_poll_timeout_s
        self._max_empty_polls = max_empty_polls
        self._decision_token_ids = _resolve_decision_token_ids(decision_token_ids)
        # serving 镜像串记账（与 demo data_plane._accumulate_reinject 同构）：
        # 累积的 speak 串随 append payload 下发 ``duplex_reinject_tokens``，
        # 供 build prompt 侧的预算分支加槽位（commit-on-take）。
        self._reinject_pending: list[int] = []
        self._reinject_speak_open: bool = False
        self._reinject_cursor: int = 0
        self._reinject_token_ids: dict[str, int] = dict(decision_token_ids) if isinstance(decision_token_ids, Mapping) else {}
        # 只用于 timeline 日志解码；拿不到时日志里的文本字段为 None。
        self._tokenizer = tokenizer
        self._unit_terminal_token_ids = {
            value for key, value in (decision_token_ids or {}).items()
            if key in {"listen_token_id", "chunk_eos_token_id", "turn_eos_token_id", "chunk_tts_eos_token_id"}
            and isinstance(value, int) and value >= 0
        }
        self._b800_session = (self._runtime_config or {}).get("scheme01_input_schema") == "huanyu_scheme01_input_v1"
        # Thinker can emit turn_eos one decode step before chunk_eos.
        # The Stage 0 stop list determines when the *unit* is complete;
        # the broader token set is still used to recognise prior context.
        self._drain_stop_ids = self._unit_terminal_token_ids
        if self._b800_session or self._context_prefill:
            stage0 = self._runtime_config.get("duplex_stage_sampling_params", {}).get("0", {})
            if stage0.get("stop_token_ids") is not None:
                self._drain_stop_ids = set(stage0["stop_token_ids"])
        self._unit_boundary_count = 0
        # response_stage_id 0：从共享请求队列收集每个 stage 的输出，stage-0 token 流
        # 才可见（用最终 stage id 抽会把策略 token 丢掉）。
        self._response_stage_id = response_stage_id

        self._stage0_request_id: Optional[str] = None
        # 引擎输入快照磁盘 cache 的回填只做一次（``result()`` 可能被多次调用）。
        self._snapshot_backfilled: bool = False
        self.scheme01_audio_bundle = None

        # 会话级累加器。
        self._response_ids: list[int] = []
        # 会话文本，由 ``_ingest`` 拼接 per-segment delta。
        self._text: str = ""
        # 当前 thinker segment 最近一次原始 completion 文本。生产者发的是 segment
        # 文本（不是累积轮快照），新 segment 会重置字符串，只有 delta 是新输出。
        self._segment_text: str = ""
        # 当前 segment 的累积 token 列表；用来去重，而不是与会话历史比对（重启后
        # 历史不会前缀匹配）。
        self._segment_token_ids: list[int] = []
        # 引擎报告的活跃请求最新 prompt ids。duplex 每个 unit 重新调度一份 padded
        # budget，这是模型刚被喂入的输入。
        self._input_token_ids: list[int] = []
        # 引擎真实流（req_state.prompt_token_ids 全量；VLLM_OMNI_REAL_STREAM=1
        # 时 worker 逐 forward 发布，取最后一次）。压缩快照 _input_token_ids
        # 保留原职能：per-unit 输入切分。
        self._real_stream_token_ids: list[int] = []
        # worker 上报的 ``num_computed_tokens`` 边界：其下是已计算前缀，其余是本 unit
        # 的输入。
        self._input_token_offset: Optional[int] = None
        self._log_probs: list[float] = []
        self._has_log_probs: bool = False
        self._log_probs_ambiguous: bool = False
        self._audio_waveform: Optional[np.ndarray] = None
        self._audio_sample_rate_hz: int = 24000
        # 事件日志：每个输入 unit 一行。
        self._timeline: list[DuplexUnitRecord] = []
        self._max_units_truncated: bool = False
        self._last_decision: Optional[str] = None
        # 已看到的 listen/speak 决策计数；unit 节奏等它推进。
        self._decision_count: int = 0
        # 已作为 drain 返回值消费掉的边界数：与 ``_unit_boundary_count`` 对账，
        # # 差值非零说明边界推进了但决策事件队列为空（入队门控有漏）。
        self._last_drained_boundary: int = 0
        # 决策事件队列：ingest 到一个决策就 append，drain 从队列头弹（空才
        # poll）。决策与快照分通道到达、collect 又是单条 break，「快照等待期间
        # 预消费后续决策」因此是常态而非异常——队列把消费与等待解耦，预消费的
        # 决策自动落队，由下一个 drain 按序取走，消除「串决策 / 丢决策 /
        # 空等到 30s 超时」三种错位衍生。
        self._decision_events: deque[str] = deque()
        # ``open()`` 一发起就置 True（不是返回后）：失败的 open 可能已在引擎侧建了
        # 会话（响应丢失），``close()`` 仍必须尝试清理。
        self._opened = False
        self._closed = False
        # 快照账本号：每 ingest 到一份新的 ``duplex_prompt_token_ids`` 递增。
        # collect 的单条 break + 快照/listen 分通道意味着「决策到」与「快照到」
        # 可能跨 poll——高并发下（prefill 排队秒级）错位不再是小概率：unit i 的
        # record 会拿着 unit i-1 的快照切片，assembly 端以 invalid framing 暴露。
        # feed_unit 以「快照号 vs 记录号」判断本 unit 的观测是否已落账。
        self._snapshot_seq: int = 0
        # context 上限截断标志：与 ``_max_units_truncated`` 同级，喂下一个 unit 前
        # 预算检查不通过时置位。``result()`` 把它带给 strategy/reward。
        self._context_truncated = False
        # 引擎级故障标志：由 strategy 在捕获引擎异常后置位（driver 不感知异常类型）。
        # 置位后 ``result()`` 仍返回已累积的部分数据——策略层用它区分「模型自己停」
        # 与「引擎故障抢救出的部分轨迹」。
        self.engine_failed: bool = False

    # ------------------------------------------------------------------
    # fence / 会话生命周期
    # ------------------------------------------------------------------

    @property
    def epoch(self) -> int:
        return self._fence.epoch

    async def open(self, *, timeout: Optional[float] = 60.0) -> dict[str, Any]:
        """在引擎上打开双工会话。"""
        if self._opened:
            return {}
        self._opened = True
        return await self._engine.open_duplex_session_async(
            self.session_id,
            session_mode="duplex",
            capabilities=self._capabilities,
            session_config=self._session_config,
            runtime_config=self._runtime_config,
            fence=self._fence,
            timeout=timeout,
        )

    async def close(self, *, reason: str = "client_close", timeout: Optional[float] = 30.0) -> dict[str, Any]:
        """关闭会话并释放引擎侧会话状态。"""
        if self._closed or not self._opened:
            return {}
        try:
            result = await self._engine.close_duplex_session_async(
                self.session_id,
                reason=reason,
                fence=self._fence,
                timeout=timeout,
            )
            self._closed = True
            return result
        finally:
            if (self._runtime_config or {}).get("scheme01_input_transport") == "tq" and (
                    self._context_prefill or not self._snapshot_backfilled):
                await _b800_worker_rpc(self._engine, "b800_discard_inputs", session_id=self.session_id)

    # ------------------------------------------------------------------
    # chunk context prefill（prior units）
    # ------------------------------------------------------------------

    def _prior_unit_count(self) -> int:
        """会话 runtime_config 里预定注入的历史 prior unit 数（0 = 未启用）。"""
        raw = None
        if isinstance(self._runtime_config, dict):
            raw = self._runtime_config.get("duplex_prior_unit_count")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
        return 0

    async def pump_prior_units(self, *, timeout: Optional[float] = 60.0) -> int:
        """开会话后、live 流之前，把 chunk context prefill 的历史逐条 append。

        与 serving ``session_runner`` 的历史泵同构：按
        ``runtime_config["duplex_prior_unit_count"]`` 逐条发 ``prior_unit=True``
        的合成 append（无音频字节、``force_listen=True``——引擎 runtime 钳
        listen，模型不出正文），每条预算直取
        ``runtime_config["duplex_prior_unit_budgets"][j]``，worker stage-0 按
        同一 chunked plan 重建 unit。

        **逐条 await**：历史语义上先于 live 音频、不与 live 事件交错。全部
        泵完后把 forced-listen 输出抽干，live unit 时钟从干净的边界开始
        （worker 每个 prior unit emit 一个 listen 决策 → 推进一个 unit 边界）；
        残留输出会让首个 live unit 的 ``drain_until_decision`` 误拿 prior
        决策。pump 的输出不进 timeline——它们不是用户输入单位。

        ``final=False``（历史注入步不是 commit）、``expected_epoch`` 恒等于
        ``fence.epoch``。未启用（count = 0）时直接返回 0。
        """
        count = self._prior_unit_count()
        if count <= 0:
            return 0
        if not self._opened or self._closed:
            raise RuntimeError("pump_prior_units requires an open session")
        from vllm_omni.experimental.fullduplex.request_client import DuplexRequestClient

        logger.info("[%s] pumping %d chunked prior units before live stream", self.session_id, count)
        for prior_index in range(count):
            result = await self._engine.append_duplex_input_async(
                self.session_id,
                mode="append_audio_chunk",
                payload={
                    "type": "audio",
                    "prior_unit": True,
                    "prior_unit_index": prior_index,
                    "format": "pcm_f32le",
                    "sample_rate_hz": self._input_sample_rate_hz,
                    "force_listen": True,
                },
                final=False,
                expected_epoch=self._fence.epoch,
                fence=self._fence,
                timeout=timeout,
                collect_outputs=False,
            )
            request_id, _ = DuplexRequestClient.request_info(result)
            if request_id is not None:
                if self._stage0_request_id is None:
                    logger.warning(
                        "[%s][id_probe] stage0_request_id=%s (prior unit)", self.session_id, request_id
                    )
                if self._stage0_request_id is not None and request_id != self._stage0_request_id:
                    logger.warning(
                        "[%s] prior-unit append produced a new data-plane request (%s) "
                        "for the active drain target (%s)",
                        self.session_id,
                        request_id,
                        self._stage0_request_id,
                    )
                    # 新请求会重置 segment 文本、token 列表与音频；保留旧基线会
                    # 拼接/统计到过期历史上（与 ``append_audio`` 同口径）。
                    self._segment_text = ""
                    self._segment_token_ids = []
                    self._audio_waveform = None
                self._stage0_request_id = request_id
            if self._context_prefill:
                # An acknowledgement for history must never end the first live unit.
                decision = await self.drain_until_decision()
                if decision != "listen" or self._decision_events:
                    raise ValueError(f"vllm-omni {self.session_id}: missing/ambiguous prior boundary {prior_index}")
        if self._context_prefill:
            self._response_ids.clear()
            self._log_probs.clear()
            self._text = ""
        else:
            await self._drain_prior_outputs(count)
        return count

    async def _drain_prior_outputs(self, expected_boundaries: int) -> None:
        """抽干 prior unit 的 forced-listen 输出，把 live 时钟对齐到干净边界。

        worker 每个 prior unit emit 一个 listen 决策 → ``_ingest`` 推进一次
        ``_unit_boundary_count``。抽够 ``expected_boundaries`` 个边界即完成；
        空轮询达 ``max_empty_polls`` 兜底退出（模型没吐够时只能放弃，残留
        输出由后续 live drain 接过）。
        """
        if self._stage0_request_id is None or expected_boundaries <= 0:
            return
        empty_polls = 0
        while self._unit_boundary_count < expected_boundaries:
            outputs = await self._engine.collect_duplex_data_plane_outputs_async(
                self._stage0_request_id,
                response_stage_id=self._response_stage_id,
                timeout=self._collect_poll_timeout_s,
            )
            if not outputs:
                empty_polls += 1
                if empty_polls >= self._max_empty_polls:
                    logger.warning(
                        "[%s] prior-unit drain stalled: boundaries=%d/%d after %d empty polls",
                        self.session_id,
                        self._unit_boundary_count,
                        expected_boundaries,
                        empty_polls,
                    )
                    return
                continue
            empty_polls = 0
            for output in outputs:
                self._ingest(output)

    # ------------------------------------------------------------------
    # 用户输入
    # ------------------------------------------------------------------

    async def append_audio(
        self,
        pcm_f32le: bytes,
        *,
        final: bool = False,
        force_listen: bool = False,
        is_speech: bool,
        video_frames: Optional[list[str]] = None,
        scheme01_unit=None,
        timeout: Optional[float] = 60.0,
    ) -> Optional[str]:
        """追加用户音频（PCM f32le），每次调用一个引擎 unit。

        引擎把用户音频切成 unit（960 ms，``<unit>`` token），所以每次调用追加一个完整
        unit。把 unit 拆成 sub-unit append 会让引擎按 200 ms 帧出一个决策（7 s 片段
        出 35 个 listen 而不是 7 个），音频 unit 流与模型 listen 边界错位。

        ``is_speech`` 是调用方的事件标志，原样转发，符合官方「显式事件标志优先」；
        :meth:`feed_unit` 从 driver VAD 推导它。``is_speech`` **不**提升为
        ``force_listen``：官方 serve 对语音 unit 发
        ``force_listen=False, is_speech=True`` 让模型自己决定，而在语音 unit 上强制
        listen 会锁死模型的 turn-ended 状态，之后无法再对尾部静音说话。

        ``final=True`` 在流末尾冲刷并零填充 unit 尾部；它不是轮次边界。
        """
        if not self._opened or self._closed:
            raise RuntimeError("append_audio requires an open session")
        payload = {
            "type": "audio",
            "format": "pcm_f32le",
            "audio": base64.b64encode(pcm_f32le).decode("ascii"),
            "sample_rate_hz": self._input_sample_rate_hz,
            "force_listen": force_listen,
            "is_speech": is_speech,
            "final": final,
        }
        # 引擎按 base64 JPEG/PNG 接收逐 append 的视频帧，每 emit unit 至多挂 1 帧；
        # 空列表不下发，旧路径 payload 保持逐字节一致。
        if video_frames:
            payload["video_frames"] = list(video_frames)
        # 镜像串随 payload 下发（commit-on-take）；空串不下发。
        if self._reinject_pending:
            payload["duplex_reinject_tokens"] = self._reinject_pending
            self._reinject_pending = []
        if scheme01_unit is not None:
            if scheme01_unit.index != len(self._timeline):
                raise ValueError("B800 units must be submitted once and in order")
            payload.update(
                scheme01_unit_index=scheme01_unit.index,
                scheme01_valid_samples=int(scheme01_unit.valid_samples),
                scheme01_segment_end=scheme01_unit.segment_end,
                scheme01_encoder_final=scheme01_unit.eof,
                scheme01_eof=scheme01_unit.eof,
                lookahead=base64.b64encode(scheme01_unit.lookahead.tobytes()).decode("ascii"),
            )
            if self._context_prefill:
                payload["scheme01_context_prefill"] = True
            elif self._timeline:
                previous = self._timeline[-1]
                terminal = previous.token_ids[-1] if previous.token_ids else None
                if terminal is None and previous.decision == "listen":
                    terminal = self._reinject_token_ids.get("listen_token_id")
                if terminal is None:
                    raise ValueError("Missing the sampled terminal before the next B800 unit")
                payload["scheme01_previous_token_id"] = int(terminal)
        result = await self._engine.append_duplex_input_async(
            self.session_id,
            mode="append_audio_chunk",
            payload=payload,
            final=final,
            expected_epoch=self._fence.epoch,
            fence=self._fence,
            timeout=timeout,
            collect_outputs=False,
        )
        from vllm_omni.experimental.fullduplex.request_client import DuplexRequestClient

        request_id, _ = DuplexRequestClient.request_info(result)
        if request_id is not None:
            if self._stage0_request_id is None:
                logger.warning("[%s][id_probe] stage0_request_id=%s (append)", self.session_id, request_id)
            if self._stage0_request_id is not None and request_id != self._stage0_request_id:
                logger.warning(
                    "[%s] append produced a new data-plane request (%s) for the active drain target (%s)",
                    self.session_id,
                    request_id,
                    self._stage0_request_id,
                )
                # 新请求会重置 segment 文本、token 列表与音频；保留旧基线会拼接/统计
                # 到过期历史上。
                self._segment_text = ""
                self._segment_token_ids = []
                self._audio_waveform = None
            self._stage0_request_id = request_id
        return request_id

    async def feed_unit(
        self,
        pcm_f32le: bytes,
        *,
        is_speech: Optional[bool] = None,
        force_listen: bool = False,
        final: bool = False,
        max_units: Optional[int] = None,
        video_frames: Optional[list[str]] = None,
        scheme01_unit=None,
        timeout: Optional[float] = 60.0,
    ) -> Optional[DuplexUnitRecord]:
        """追加一个连续流 unit 并记录其时间线行。

        unit 时钟给流定节奏：引擎每出一个决策推进一个 unit（960 ms），所以每个 unit 确认
        后再喂下一个（与 ``append_audio`` + ``drain_until_decision`` 同节奏）。

        ``final=True`` 在流末尾冲刷残余尾部。``max_units`` 给样本设上限并置
        ``max_units_truncated``，reward 不会把截断 rollout 误当成模型永不停止。

        context 上限检查与 ``max_units`` 并列：``len(input_snapshot) +
        len(response_ids)`` 是引擎实际喂入/吐出的精确账本，加上下一个 unit 的
        预算（unit 帧 + 音频占位 + 一次 decode 的 stage0_max_tokens）再比对
        ``context_token_limit``（引擎 stage-0 ``max_model_len``）。超限返回 None，
        与 ``max_units`` 一样走 strategy 的截断出口——序列超限在客户端优雅收尾，
        而不是把引擎的 ``max_model_len`` 断言炸成 EngineDeadError。
        """
        if max_units is not None and len(self._timeline) >= max_units:
            self._max_units_truncated = True
            return None
        if self._context_would_overflow():
            self._context_truncated = True
            return None
        if is_speech is None:
            is_speech = _vad_is_speech(pcm_f32le, silence_rms=self._silence_rms)
        cursor = len(self._response_ids)
        snapshot_before = self._snapshot_seq
        await self.append_audio(
            pcm_f32le,
            final=final,
            is_speech=is_speech,
            video_frames=video_frames,
            **({"force_listen": True} if force_listen else {}),
            **({"scheme01_unit": scheme01_unit} if scheme01_unit is not None else {}),
            timeout=timeout,
        )
        decision = await self.drain_until_decision()
        if scheme01_unit is not None and decision is None:
            raise RuntimeError(f"B800 session {self.session_id} unit {scheme01_unit.index}: "
                               "no completed Stage 0 decision after append")
        if self._context_prefill:
            # Online turn_eos controls when b02 stops feeding audio. Poll boundaries
            # can carry repeated/truncated cumulative text, so use the sampler's
            # own per-append IDs before making that irreversible decision.
            replies = await _b800_worker_rpc(self._engine, "b800_context_live_tokens",
                                             session_id=self.session_id, unit_index=len(self._timeline))
            if len(replies) != 1 or not replies[0].get("sampled_ids"):
                raise ValueError(f"vllm-omni {self.session_id}: no TP0 samples for live unit {len(self._timeline)}")
            sampled = replies[0]["sampled_ids"]
            if self._decision_events or sampled[-1] not in self._drain_stop_ids:
                raise ValueError(f"vllm-omni {self.session_id}: ambiguous/incomplete live unit {len(self._timeline)}")
            self._response_ids[cursor:] = sampled
            decision = "listen" if sampled[-1] == self._reinject_token_ids.get("listen_token_id") else "speak"
            self._context_prompt_length = replies[0]["prompt_length"] + len(sampled) - 1
        # 快照与决策分通道到达（collect 单条 break + FIFO 不保证快照先行）。
        # 决策消费后快照未落账（_snapshot_seq 未增长）时本 unit 的观测切片会是
        # 上一 unit 的过期快照——错位一行的根源。这里先把队列里剩余的消息消费
        # 掉（快照消息本就在其中，再 poll 是零成本），等到账；等不到才退化为
        # pending 记录，由装配用引擎真实流兜底。
        len_before = len(self._input_token_ids) if self._timeline else 0
        # unit>0 且 offset=0：引擎会重复发布旧 prompt 快照（snapshot_seq 增长但
        # 长度不变），继续等待只会空耗 60×2s 的预算后才退化为 pending。直接按
        # pending 交给真实流回填，避免每个 unit 白等 120 秒。
        # scheme01/TQ 走 buffer 逐 unit 回执，装配不读引擎快照：等待纯属浪费，直接短路。
        if scheme01_unit is not None:
            snapshot_arrived = False
        elif len(self._timeline) > 0 and (self._input_token_offset or 0) == 0:
            snapshot_arrived = False
        else:
            snapshot_arrived = await self._await_snapshot(snapshot_before, len_before)
        offset = self._input_token_offset or 0
        if len(self._timeline) == 0:
            logger.warning(
                "[%s] unit0 offset probe: _input_token_offset=%r input_token_ids_len=%d "
                "snapshot_arrived=%s applied_offset=%d",
                self.session_id, self._input_token_offset, len(self._input_token_ids),
                snapshot_arrived, offset,
            )
        # 快照滞后：unit>0 时 duplex_token_offset 仍为 0，说明本 unit 的快照尚未发布
        # （内容还是上一个 unit 的完整 prompt）。按 pending 交给装配侧用引擎真实流回填。
        if len(self._timeline) > 0 and offset == 0 and snapshot_arrived:
            logger.warning(
                "[%s] unit=%d snapshot stale (offset=0, len=%d); deferring to stream backfill",
                self.session_id, len(self._timeline), len(self._input_token_ids),
            )
            snapshot_arrived = False
        if snapshot_arrived:
            unit_input_token_ids = _strip_reinjected_terminator(list(self._input_token_ids[offset:]))
            snapshot_pending = False
        else:
            # 不用过期快照切片：留空并打标，装配侧从引擎真实流回填观测。
            unit_input_token_ids = []
            snapshot_pending = True
            logger.warning(
                "[%s] unit=%d decision=%s arrived without its prompt snapshot "
                "(snapshot_seq=%d); marking observation as pending for exact-stream backfill",
                self.session_id,
                len(self._timeline),
                decision or "none",
                self._snapshot_seq,
            )
        record = DuplexUnitRecord(
            unit_idx=len(self._timeline),
            is_speech=bool(is_speech),
            decision=decision,
            token_ids=list(self._response_ids[cursor:]),
            cumulative_token_count=len(self._response_ids),
            input_token_ids=unit_input_token_ids,
            snapshot_pending=snapshot_pending,
        )
        self._timeline.append(record)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[%s] unit=%03d is_speech=%s decision=%-7s in_text=%r out_text=%r",
                self.session_id,
                record.unit_idx,
                record.is_speech,
                decision or "none",
                _unit_input_text(self._tokenizer, unit_input_token_ids),
                self._tokenizer.decode(record.token_ids, skip_special_tokens=False)
                if self._tokenizer is not None
                else None,
            )
        return record

    async def _await_snapshot(self, seq_before: int, min_len: int = 0) -> bool:
        """决策已消费但快照未到账时，继续消费队列直到快照落账。

        快照消息本就在请求队列里（collect 的单条 break 只是提前返回），再 poll
        是零成本消费。轮询预算与决策等待共用同一组参数
        （``collect_poll_timeout_s`` × ``max_empty_polls``）：预算内到账返回
        True；耗尽返回 False，调用方退化为 pending 记录。

        **遇到新的决策事件立即停止等待**：等待期间 ingest 到的输出可能已经是
        下一个 unit 的（引擎不发快照时，本 unit 的观测永远等不到，继续 poll 会
        把后续 unit 的决策与 token 全吞进当前行）。决策事件是 unit 边界最可靠
        的信号，见到它说明本 unit 的快照不会再来了，退回 pending 由装配从真实
        流回填——不静默错位。此前 ingest 到的 token 仍属于当前行（它们在本 unit
        的决策之后、下一 unit 的决策之前产生）。
        """
        if self._snapshot_seq > seq_before and len(self._input_token_ids) > min_len:
            return True
        decisions_before = len(self._decision_events)
        empty_polls = 0
        while empty_polls < self._max_empty_polls:
            outputs = await self._engine.collect_duplex_data_plane_outputs_async(
                self._stage0_request_id,
                response_stage_id=self._response_stage_id,
                timeout=self._collect_poll_timeout_s,
            )
            if not outputs:
                empty_polls += 1
                continue
            empty_polls = 0
            for output in outputs:
                self._ingest(output)
            if self._snapshot_seq > seq_before and len(self._input_token_ids) > min_len:
                return True
            # 引擎重发同一份旧快照（seq 增长但长度不变）：继续等只是空耗
            # 60×2s 的预算，立即放弃交给真实流回填。
            if self._snapshot_seq > seq_before and len(self._input_token_ids) <= min_len:
                return False
            if len(self._decision_events) > decisions_before:
                # 跨到下一个 unit 的决策：本 unit 没有快照，停止等待。
                break
        # 快照等待耗尽：这条链路的诊断锚点（决策到/快照未到 = 分通道错位窗口
        # 真实发生）。频率高说明引擎 prefill 发布严重滞后于决策。
        logger.warning(
            "[%s] snapshot wait exhausted (%d empty polls) after decision; "
            "snapshot_seq=%d units=%d — observation will be backfilled from real stream",
            self.session_id,
            self._max_empty_polls,
            self._snapshot_seq,
            len(self._timeline),
        )
        return False

    def _context_would_overflow(self) -> bool:
        """喂下一个 unit 前判断 context 是否会超引擎上限。

        账本只有一本：``len(_input_token_ids)``，即 ``duplex_preprocess`` 发布的
        **prefill 快照**（系统 context + 全部 unit 帧/音频占位，不含生成 token）。

        【已知局限，勿再换成 real-stream】``duplex_real_stream_token_ids``
        （``req_state.prompt_token_ids``）看起来像 scheduler 水位，实际是
        duplex synthetic prompt —— ``prompt_token_ids = [<unit>] × token_budget``
        的占位符数组，长度只有 1–3k，与 KV 上限差一个数量级，拿它当水位检查
        永远不会触发。生成 token 挤占 context 的真实水位目前**没有任何可信
        通道**。

        因此本检查只防「prefill 输入本身超限」（如超长 unit 流 + 大帧），
        对生成挤占是盲的——这是显式接受的局限，不是回归。
        预留量 = 本 unit decode（stage0_max_tokens）+ 下一个 unit 的输入
        （框架 4 + 音频占位 12 + 终止符/分隔符 + 5 裕量）。
        首包还没来时（快照为空）跳过检查——首包预算由
        ``duplex_first_append_context_tokens`` 精确控制。上限未配置恒 False。
        """
        if self._context_token_limit is None:
            return False
        if not self._input_token_ids and not self._context_prompt_length:
            return False
        context_used = max(self._context_prompt_length, len(self._input_token_ids))
        next_unit_reserve = _UNIT_FRAME_TOKENS + _AUDIO_TOKENS_PER_UNIT + 5 + self._stage0_max_tokens
        projected = context_used + next_unit_reserve
        if projected >= self._context_token_limit:
            logger.warning(
                "[%s] context budget exhausted: prefill=%d (+%d reserve) >= limit=%d; "
                "stopping feed, session will close truncated (units fed=%d)",
                self.session_id,
                context_used,
                next_unit_reserve,
                self._context_token_limit,
                len(self._timeline),
            )
            return True
        return False

    @property
    def context_truncated(self) -> bool:
        return self._context_truncated

    # ------------------------------------------------------------------
    # 输出抽取
    # ------------------------------------------------------------------

    async def drain_until_decision(self) -> Optional[str]:
        """等待刚 append 的 unit 的决策并返回。

        与官方 realtime 客户端同节奏：每个事件发一个 chunk，但引擎每出一个决策才
        推进一个 unit（960 ms），实际上每个 unit 确认后再发下一个。背靠背 append 全部 unit
        会让调度器一起 prefill，模型在第一 step 就看到整段话语，从而直接回答（乱码）
        而不是每 unit 吐 ``<|listen|>``。
        """
        if self._stage0_request_id is None:
            return None
        # 决策消费与等待解耦：队列里已有（含快照等待期间预消费的）决策就直接
        # 弹——第 i 个 unit 的 drain 拿到的永远是第 i 个决策事件，不再依赖
        # boundary 计数与快照到达的隐式对账。
        if self._decision_events:
            # 弹队前做一次非阻塞探测：决策与流/快照/水位同 forward 批次发布，
            # 旧实现「每 unit 至少 poll 一次才拿到决策」隐式保证了这些账本跟随
            # 消费节奏；队列化后若一直弹队不 poll，real-stream 水位与观测快照
            # 会冻结在最后一次 poll——context 预算检查与 exact-stream 对账全部
            # 失明。空探测立即返回，不重试、不计入 empty_polls。
            probe = await self._engine.collect_duplex_data_plane_outputs_async(
                self._stage0_request_id,
                response_stage_id=self._response_stage_id,
                timeout=_PROBE_POLL_TIMEOUT_S,
            )
            for output in probe:
                self._ingest(output)
            self._last_drained_boundary = self._unit_boundary_count
            return self._decision_events.popleft()
        # <speak> opens a unit's generated text; it does not finish the unit.
        # Appending the next audio there assigns the remaining text/logprobs
        # to the next observation and changes the training context.
        empty_polls = 0
        while True:
            outputs = await self._engine.collect_duplex_data_plane_outputs_async(
                self._stage0_request_id,
                response_stage_id=self._response_stage_id,
                timeout=self._collect_poll_timeout_s,
            )
            if not outputs:
                empty_polls += 1
                if empty_polls >= self._max_empty_polls:
                    logger.warning(
                        "[%s] no decision for the appended unit after %d empty polls",
                        self.session_id,
                        empty_polls,
                    )
                    return None
                continue
            empty_polls = 0
            for output in outputs:
                self._ingest(output)
            if self._decision_events:
                self._last_drained_boundary = self._unit_boundary_count
                return self._decision_events.popleft()
            # 不应到达：``_ingest`` 只要推进了 boundary 就同时入队一个事件，所以
            # boundary 前进 ⟹ 队列非空。真到这里说明入队门控漏了某个路径——只
            # 记诊断、不返回（返回 ``_last_decision`` 会拿过期决策去 append），
            # 继续 poll 到 empty_polls 超时。
            if self._unit_boundary_count > self._last_drained_boundary:
                logger.warning(
                    "[%s] unit boundary advanced without a queued decision event "
                    "(boundaries=%d drained=%d units=%d)",
                    self.session_id,
                    self._unit_boundary_count,
                    self._last_drained_boundary,
                    len(self._timeline),
                )
                self._last_drained_boundary = self._unit_boundary_count

    async def drain_remaining(self) -> None:
        """尽力抽出最终决策之后的尾随音频。

        从未产生音频的会话没有可抽的东西——thinker-only 图就是如此——在那里轮询
        纯属延迟。
        """
        if self._stage0_request_id is None or self._audio_waveform is None:
            return
        empty_polls = 0
        while empty_polls < self._max_empty_polls:
            outputs = await self._engine.collect_duplex_data_plane_outputs_async(
                self._stage0_request_id,
                response_stage_id=self._response_stage_id,
                timeout=self._collect_poll_timeout_s,
            )
            if not outputs:
                empty_polls += 1
                continue
            empty_polls = 0
            for output in outputs:
                self._ingest(output)

    # ------------------------------------------------------------------
    # 摄入
    # ------------------------------------------------------------------

    def _ingest(self, output: OmniRequestOutput) -> None:
        """把一条 collect 到的输出吸收进会话累加器。"""
        decision = get_duplex_output_decision(output)
        mm_output = getattr(output, "multimodal_output", None)
        if not isinstance(mm_output, Mapping):
            mm_output = {}
        # Direct listen responses carry the prefill snapshot in the decision
        # metadata rather than in CompletionOutput.multimodal_output.
        metadata = getattr(decision, "metadata", None) if decision is not None else None
        if isinstance(metadata, Mapping):
            mm_output = {**mm_output, **metadata}
        # 新引擎（vllm-omni）通道探针：thinker-only 下 duplex_prompt_token_ids
        # 的 mm_output 线路被引擎关死（单阶段请求 pooler 丢弃 + text 型短路，引擎
        # data_plane._request_prompt_token_ids docstring 实证），引擎改由 output
        # processor 把 request state（含逐 decode 追加的采样 token）填进标准
        # RequestOutput.prompt_token_ids。一次性打印实际到达客户端的通道。
        if not getattr(self, "_ingest_probe_done", False):
            self._ingest_probe_done = True
            _std = getattr(output, "prompt_token_ids", None)
            logger.warning(
                "[%s][ingest_probe] mm_keys=%s decision_meta_keys=%s std_prompt_len=%s std_head=%s",
                self.session_id,
                sorted(mm_output.keys()),
                sorted(metadata.keys()) if isinstance(metadata, dict) else None,
                len(_std) if isinstance(_std, (list, tuple)) else type(_std).__name__,
                list(_std[:8]) if isinstance(_std, (list, tuple)) else None,
            )
        completion = None
        completion_outputs = getattr(output, "outputs", None)
        if isinstance(completion_outputs, list) and completion_outputs:
            completion = completion_outputs[0]

        # --- 决策（metadata 路径；token 兜底需要 token）---
        decision_name = None
        metadata = getattr(decision, "metadata", None) if decision is not None else None
        if isinstance(metadata, dict):
            decision_name = metadata.get("duplex_native_decision") or (
                "listen" if metadata.get("model_listen") else None
            )
        if decision_name is None:
            decision_name = mm_output.get("duplex_native_decision")
        if decision_name is None and mm_output.get("model_listen") is True:
            decision_name = "listen"

        # --- token ---
        new_token_ids = []
        token_ids = self._completion_token_ids(completion)
        if token_ids:
            # 数据面每次 collect 报的是 per-position 累积 token 列表（观测：
            # [t0], [t0,t1], [t0,t1,t2], ...），per-position logprobs 对齐同一份
            # 累积列表，所以新后缀从已消费长度开始——不需要逐 token diff。不按该
            # offset 重发整段历史曾把 ~1.2k token 的轮次膨胀到 ~743k。
            #
            # 长度是唯一值得检查的信号：列表变短说明 segment 重启（append_audio 在
            # stage-0 请求 id 变化时重置基线，这里兜住其余情况）。用过期且更长的
            # offset 切片正是 barge-in bug，把 ~150 token 的回复膨胀到 12.7k。
            consumed = len(self._segment_token_ids)
            if self._context_prefill and token_ids[:consumed] != self._segment_token_ids:
                # vllm-omni can reuse the request ID but return a new cumulative list
                # for the next append, even one of precisely the old length.
                consumed = 0
            elif len(token_ids) < consumed:
                logger.warning(
                    "[%s] stage-0 token list shrank (%d -> %d); treating it as a segment restart",
                    self.session_id,
                    consumed,
                    len(token_ids),
                )
                consumed = 0
            new_token_ids = token_ids[consumed:]
            logprob_offset = consumed
            self._segment_token_ids = list(token_ids)
            self._response_ids.extend(new_token_ids)
            self._accumulate_reinject(token_ids)
            if new_token_ids:
                self._pair_log_probs(completion, new_token_ids, offset=logprob_offset)
                if decision_name is None:
                    # 最后兜底：tokenizer（或 env 覆盖）解析出的决策 id。只有本次
                    # poll 新到的 token 才能承载新决策——重发的历史会以已计数的
                    # token 结尾，再计一次会让下一个 unit 返回过期决策。
                    decision_name = self._decision_token_ids.get(new_token_ids[-1])

        # --- 输入 id ---
        # ``duplex_prompt_token_ids`` 是 worker 每次交接时对喂入的整个 prompt 的快照
        # （系统上下文 + 到目前为止每个 unit），所以 per-unit 输入是 offset 之后的后
        # 缀。请求级 ``prompt_token_ids`` 是调度器的占位符预留（[<unit>] * budget），
        # 不携带内容信息，故意不作为兜底。
        prompt_ids = _coerce_token_row(mm_output.get("duplex_prompt_token_ids"))
        if prompt_ids:
            self._input_token_ids = prompt_ids
            offset = _coerce_last_int(mm_output.get("duplex_token_offset"))
            # worker 两个 key 一起发；缺 offset 说明本快照边界未知——丢掉上一 unit
            # 的值，而不是用过期值切新快照。
            self._input_token_offset = (
                offset if offset is not None and 0 <= offset <= len(self._input_token_ids) else None
            )
            # 新快照到账：递增账本号。feed_unit 借此判断「决策消费时快照是否同步」，
            # 避免高并发下用上一 unit 的快照切本 unit 的观测（错位一行）。
            self._snapshot_seq += 1

        # --- 引擎真实流 ---
        real_stream = _coerce_token_row(mm_output.get("duplex_real_stream_token_ids"))
        if real_stream:
            # 真实流骨架 = ``[<unit>] * slots`` 与生成 token 交错（walker 契约）。
            # gather/attach 补丁在内容形态下可能把 duplex_prompt_token_ids（以
            # session context 开头）当流发布——那不是流，收下会让 exact-stream
            # 直接 fail。首 token 不是 <unit> 一律丢弃，观测走共享盘快照。
            unit_id = self._reinject_token_ids.get("unit_token_id")
            if isinstance(unit_id, int) and unit_id >= 0 and real_stream[0] != unit_id:
                if not getattr(self, "_real_stream_rejected", False):
                    self._real_stream_rejected = True
                    logger.warning(
                        "[%s] ignoring duplex_real_stream_token_ids that do not start with <unit> "
                        "(head=%s); it is a content snapshot, not the engine slot stream",
                        self.session_id,
                        real_stream[:6],
                    )
            else:
                # worker 每个 forward（含 decode 步）发布请求的真实流快照。
                # output.prompt_token_ids 是 [<unit>]*budget 占位预留（2026-11-29
                # dump 实证 2085 全 248080），不能作真实流兜底。
                self._real_stream_token_ids = real_stream

        # --- 文本 ---
        text = getattr(completion, "text", "") if completion is not None else ""
        delta_text = self._segment_text_delta(text)
        if delta_text:
            self._text += delta_text

        # --- 音频（按请求累积，后到/更长者优先）---
        raw_audio = next((mm_output[key] for key in _AUDIO_MM_KEYS if key in mm_output), None)
        if raw_audio is not None:
            waveform = _coerce_audio_array(raw_audio)
            if waveform is not None and waveform.size:
                if self._audio_waveform is None or waveform.size >= self._audio_waveform.size:
                    self._audio_waveform = waveform
                else:
                    # per-segment 发送：扩展运行中的波形。
                    self._audio_waveform = np.concatenate([self._audio_waveform, waveform])
                for key in _SAMPLE_RATE_KEYS:
                    value = mm_output.get(key)
                    if isinstance(value, (int, float)) and value > 0:
                        self._audio_sample_rate_hz = int(value)
                        break

        # --- 决策 ---
        stop_reason = getattr(completion, "stop_reason", None) if completion is not None else None
        terminal = bool(new_token_ids and new_token_ids[-1] in self._drain_stop_ids)
        terminal = terminal or bool(new_token_ids and stop_reason in self._drain_stop_ids)
        terminal = terminal or bool(new_token_ids and getattr(completion, "finish_reason", None))
        # Direct listen results may carry no completion token, but are final
        # model decisions. Speak metadata alone is only the opening marker.
        at_boundary = terminal or decision_name == "listen"
        if self._context_prefill and not self._decision_events and completion is not None:
            at_boundary |= bool(getattr(completion, "finish_reason", None))
        # B800 submits one append at a time. A repeated metadata-only listen
        # in this collect batch must not acknowledge the next, still unsent unit.
        if (self._b800_session or self._context_prefill) and not new_token_ids and decision_name == "listen" and self._decision_events:
            at_boundary = False
            decision_name = None
        if at_boundary:
            self._unit_boundary_count += 1
            if decision_name is None:
                decision_name = "speak"
        if decision_name in _DECISION_NAMES:
            self._last_decision = decision_name
            self._decision_count += 1
        # 决策**事件**只在 unit 边界入队。``<|speak|>`` 只是打开本 unit 的生成
        # 文本、不是边界：把它当边界入队会让 drain 在正文还没生成时提前返回，
        # 后续 token 被算进下一个 unit 的观测（训推静默错位）。
        if at_boundary and decision_name in _DECISION_NAMES:
            # 事件按到达顺序入队：drain 按序弹出，快照等待期间预消费的决策也落队，
            # 归属自然——第 i 个事件属于第 i 个 unit。
            self._decision_events.append(decision_name)

        if decision_name is not None:
            logger.debug(
                "[%s] native decision=%s epoch=%d tokens=%d audio=%s",
                self.session_id,
                decision_name,
                self._fence.epoch,
                len(self._response_ids),
                "yes" if self._audio_waveform is not None else "no",
            )

    def _segment_text_delta(self, text: str) -> str:
        """返回 segment 局部快照里的新文本，镜像 serving 行为。

        生产者发的是当前 thinker segment 的文本而不是累积轮快照（见 serving 侧
        ``segment_text_delta``），所以不扩展 ``_segment_text`` 的快照就是新 segment，
        整段都是新输出。跟踪 delta 而不是绝对 offset，能让 segment 重启后轮次文本
        仍然正确。
        """
        if not text:
            return ""
        previous = self._segment_text
        if not previous:
            delta = text
        elif text == previous:
            delta = ""
        elif text.startswith(previous):
            delta = text[len(previous) :]
        else:
            delta = text
        self._segment_text = text
        return delta

    def _accumulate_reinject(self, token_ids: list[int]) -> None:
        """serving 镜像串记账：speak 串按 cumulative 窗增量累积。

        串不参与注入（worker 单源回注负责），唯一消费者是 build prompt
        侧的预算分支。speak_open 时整段累积；无 open 时 speak 头起累积、
        噪声丢弃；turn_eos 尾不关 open，等下一窗 chunk_eos 一起收边界
        （形态③双尾）。
        """
        speak_id = self._reinject_token_ids.get("speak_token_id")
        if speak_id is None:
            return
        cursor = self._reinject_cursor
        if not (0 <= cursor <= len(token_ids)):
            cursor = 0
        increment = token_ids[cursor:]
        self._reinject_cursor = len(token_ids)
        if not increment:
            return
        tail = increment[-1]
        closers = {
            tid
            for name, tid in self._reinject_token_ids.items()
            if name in {
                "listen_token_id",
                "chunk_eos_token_id",
                "chunk_tts_eos_token_id",
                "turn_eos_token_id",
            }
            and isinstance(tid, int)
        }
        if self._reinject_speak_open:
            self._reinject_pending.extend(increment)
            self._reinject_speak_open = tail not in closers or tail == self._reinject_token_ids.get("turn_eos_token_id")
            return
        speak_pos = increment.index(speak_id) if speak_id in increment else -1
        chunk_eos_fallback = self._reinject_token_ids.get("chunk_eos_token_id")
        if speak_pos >= 0:
            self._reinject_pending.extend(increment[speak_pos:])
            self._reinject_speak_open = tail not in closers or tail == self._reinject_token_ids.get("turn_eos_token_id")
        elif chunk_eos_fallback is not None and tail == chunk_eos_fallback:
            self._reinject_pending.append(tail)

    @staticmethod
    def _completion_token_ids(completion: Any) -> list[int]:
        """数据面 completion 的累积 token 列表（不是 delta）。

        duplex 数据面每次 collect 报整个会话/历史 token 列表，调用方按已累积长度
        去重。

        ``token_ids`` 是唯一来源：duplex 数据面每个引擎 step 抽一条输出消息，生成
        stage（无 detokenizer）会把 ``cumulative_token_ids`` 设成同一份列表，旧兜底
        是冗余的。用显式 ``None`` 判断而不是 ``or``：空列表为假，多元素 tensor
        ``bool()`` 会抛。
        """
        if completion is None:
            return []
        token_ids = getattr(completion, "token_ids", None)
        if token_ids is None:
            return []
        if hasattr(token_ids, "detach"):
            token_ids = token_ids.detach().to("cpu").reshape(-1).tolist()
        return [int(value) for value in token_ids]

    def _pair_log_probs(self, completion: Any, token_ids: list[int], *, offset: int = 0) -> None:
        """数据面带 per-position logprobs 时与 *token_ids* 配对。

        *offset* 是已累积 token 数：数据面报累积 logprobs + 累积 token 列表时，
        token 从全局位置 ``offset`` 开始。
        """
        logprobs = getattr(completion, "logprobs", None)
        if not token_ids:
            # 没有新 token 可配（静默 poll 重发同一段历史）；保留之前的累积状态。
            return
        if not logprobs:
            # token 到了但 logprobs 没到：会话对齐已永久丢失。之后某个带 logprobs
            # 的 poll 会追加一份比 ``response_ids`` 短的列表，所以标记 ambiguous，
            # 不让它"自行恢复"。
            self._has_log_probs = False
            self._log_probs_ambiguous = True
            return
        paired: list[float] = []
        for index, token_id in enumerate(token_ids):
            if offset + index >= len(logprobs):
                break
            entry = logprobs[offset + index]
            if not isinstance(entry, dict) or token_id not in entry:
                continue
            item = entry[token_id]
            logprob = getattr(item, "logprob", None) if not isinstance(item, dict) else item.get("logprob")
            if logprob is None:
                continue
            paired.append(float(logprob))
        if paired:
            if len(paired) != len(token_ids):
                self._log_probs_ambiguous = True
            self._log_probs.extend(paired)
            self._has_log_probs = True
        else:
            self._has_log_probs = False

    @staticmethod
    def _set_scheme01_observation(row, unit):
        if not isinstance(unit, dict) or unit.get("unit_index") != row.unit_idx:
            raise ValueError(f"Wrong B800 worker receipt for unit {row.unit_idx}")
        ids = unit.get("input_ids")
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
            raise ValueError(f"B800 worker returned invalid input IDs for unit {row.unit_idx}")
        row.scheme01_unit = unit
        row.input_token_ids = list(ids)
        row.snapshot_pending = False

    async def collect_replay_inputs(self):
        """Fetch the negotiated worker receipt before closing this session."""
        if self._context_prefill:
            self.context_inputs = await self.collect_context_inputs()
        elif self._b800_session:
            await self.collect_scheme01_inputs()

    async def collect_scheme01_inputs(self):
        """Keep the native session open until its completed timeline has all worker receipts."""
        # B800 统一走 TQ 内存传输（b800_take_inputs RPC）；无 file 落盘模式。
        await self.take_scheme01_inputs(wait_s=_B800_RECEIPT_WAIT_S)

    async def collect_context_inputs(self):
        """Transfer vllm-omni's actual scheduled prefill and logprob records before closing its session."""
        prior = self._prior_unit_count()
        replies = await _b800_worker_rpc(self._engine, "b800_take_context_inputs", session_id=self.session_id,
                                         prior_count=prior, live_count=len(self._timeline))
        if len(replies) != 1 or replies[0].get("session_id") != self.session_id:
            raise ValueError(f"vllm-omni {self.session_id}: expected one matching TP0 context bundle")
        packet = replies[0]
        self._response_ids = []
        self._log_probs = []
        for row, receipt in zip(self._timeline, packet["appends"][prior:], strict=True):
            if row.token_ids != receipt["sampled_ids"]:
                raise ValueError(f"vllm-omni {self.session_id}: online and final decisions differ at unit {row.unit_idx}")
            row.input_token_ids = list(receipt["input_ids"])
            row.snapshot_pending = False
            self._response_ids.extend(row.token_ids)
            self._log_probs.extend(receipt["sampled_log_probs"])
            row.cumulative_token_count = len(self._response_ids)
        self._has_log_probs = True
        self._log_probs_ambiguous = False
        self._snapshot_backfilled = True
        return packet

    async def take_scheme01_inputs(self, *, wait_s=0):
        """Fetch the TP0 bundle while this native session is still alive."""
        count = len(self._timeline)
        if not count:
            raise ValueError(f"B800 session {self.session_id}: empty timeline")
        deadline = time.monotonic() + wait_s
        while True:
            replies = await _b800_worker_rpc(
                self._engine, "b800_take_inputs", session_id=self.session_id, unit_count=count, allow_pending=True,
            )
            if len(replies) > 1 or (replies and not isinstance(replies[0], dict)):
                raise RuntimeError(f"B800 session {self.session_id}: expected one TP0 bundle, received {len(replies)}")
            available = 0
            if replies:
                bundle = replies[0]
                if bundle.get("session_id") != self.session_id:
                    raise ValueError("B800 worker returned another session's inputs")
                if "pending_units" not in bundle:
                    break
                available = bundle["pending_units"]
                if type(available) is not int or not 0 <= available < count:
                    raise ValueError(f"B800 session {self.session_id}: invalid pending count {available!r}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError(f"Incomplete B800 transfer for {self.session_id}: "
                                 f"first missing unit={available}; got {available}, expected {count}")
            await asyncio.sleep(min(remaining, _TQ_POLL_S))
        units = bundle["units"]
        shape, data = bundle["shape"], bundle["bf16"]
        if (not isinstance(units, list) or not count or len(units) != count
                or not isinstance(shape, (list, tuple)) or len(shape) != 3 or list(shape[:2]) != [count, 12]
                or type(shape[2]) is not int or shape[2] < 1
                or not isinstance(data, bytes) or len(data) != count * 12 * shape[2] * 2):
            raise ValueError(f"B800 session {self.session_id}: invalid BF16 bundle for {count} units")
        for row, unit in zip(self._timeline, units, strict=True):
            self._set_scheme01_observation(row, unit)
        self.scheme01_audio_bundle = {"session_id": self.session_id, "shape": list(shape), "bf16": data}
        self._snapshot_backfilled = True


    # ------------------------------------------------------------------
    # 结果
    # ------------------------------------------------------------------

    def result(self) -> DuplexSessionResult:
        """返回累积的会话结果。"""
        if not self._closed:
            logger.warning("[%s] result() called before close()", self.session_id)
        # B800 normally collects while the native session is open（TQ: b800_take_inputs
        # 已把逐 unit receipt/embedding 拉进 _timeline/scheme01_audio_bundle）；NQNA 的
        # 观测已由 live 真实流（duplex_preprocess 的 duplex_prompt_token_ids）逐 unit
        # 落进 timeline，无盘回填。
        if (self._runtime_config or {}).get("scheme01_input_schema") == "huanyu_scheme01_input_v1":
            if not self._snapshot_backfilled:
                raise RuntimeError(
                    f"B800 session {self.session_id}: Stage 0 inputs were not collected before close"
                )
        # unit 节奏账本：``pending`` 是真实流未落账、退回装配侧流回填的行数；
        # ``obs_per_unit`` 是本会话每行观测长度。两者配合装配侧的
        # ``stream diagnosis`` 可区分对账失败成因（流滞后 / 输入预算 / 停调度）。
        obs_lens = [len(getattr(row, "input_token_ids", None) or []) for row in self._timeline]
        pending = sum(1 for row in self._timeline if getattr(row, "snapshot_pending", False))
        logger.info(
            "[%s] duplex session summary: units=%d decisions=%d boundaries=%d pending=%d "
            "obs_per_unit[min/mean/max]=%d/%.1f/%d real_stream_tokens=%d prefilled_context=%d",
            self.session_id,
            len(self._timeline),
            self._decision_count,
            self._unit_boundary_count,
            pending,
            min(obs_lens) if obs_lens else 0,
            (sum(obs_lens) / len(obs_lens)) if obs_lens else 0.0,
            max(obs_lens) if obs_lens else 0,
            len(self._real_stream_token_ids),
            len(self._input_token_ids),
        )
        log_probs = None
        if self._has_log_probs and not self._log_probs_ambiguous:
            if len(self._log_probs) == len(self._response_ids):
                log_probs = list(self._log_probs)
            else:
                # GSPO 会把这些 zip 到 token 流上并静默错位；丢掉让 trainer 重算。
                logger.warning(
                    "[%s] dropping %d logprobs that do not align with %d response tokens",
                    self.session_id,
                    len(self._log_probs),
                    len(self._response_ids),
                )
        return DuplexSessionResult(
            session_id=self.session_id,
            response_ids=list(self._response_ids),
            text=self._text,
            log_probs=log_probs,
            final_audio=self._audio_waveform,
            audio_sample_rate_hz=self._audio_sample_rate_hz,
            timeline=list(self._timeline),
            stream_token_ids=list(self._real_stream_token_ids),
            max_units_truncated=self._max_units_truncated,
            context_truncated=self._context_truncated,
            engine_failed=self.engine_failed,
            epoch=self._fence.epoch,
        )

    @property
    def response_ids(self) -> list[int]:
        return self._response_ids

    @property
    def timeline(self) -> list[DuplexUnitRecord]:
        return self._timeline

    @property
    def final_audio(self) -> Optional[np.ndarray]:
        return self._audio_waveform

    @property
    def audio_sample_rate_hz(self) -> int:
        return self._audio_sample_rate_hz
