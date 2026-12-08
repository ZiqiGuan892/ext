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
"""Smoke/probe for the full-duplex RL rollout (driver / strategy 双模式).

Boots one in-process ``vLLMOmniHttpServer`` (the same engine-construction path
the verl worker uses) and drives it through the RL-aligned scenarios:

``--mode driver``          (gate-2)
    Drives :class:`DuplexSessionDriver` directly against ``server.engine``
    (no strategy, no semaphore), per ``--scenario``:
    ``continuous`` one unsegmented stream driven unit by unit (the RL path);
    ``overlap`` probe user speech arriving while the model is still speaking.

``--mode strategy``        (gate-3)
    Full path: ``server.generate(prompt_ids=[], audio_data=[...])`` ->
    ``DuplexStrategy`` (semaphore + driver) -> ``TokenOutput`` with the
    stage-0 token stream and ``extra_fields["final_audio"]``.

``--probe-logprobs``       (probe decision point)
    Asks for per-token logprobs (via ``runtime_config``
    ``duplex_stage_sampling_params["0"]["logprobs"]``) and reports whether the
    data plane carried them position-aligned with ``response_ids``. The
    verdict feeds the rollout-side vs trainer-side ``old_log_probs`` decision.

``--debug-tokens``         (debug flag)
    Decode the collected stage-0 ``response_ids`` back to token strings with
    the model tokenizer (special tokens kept) and print, per scenario:
    a content snippet, the id range check against the engine vocab, the first
    10 ``(index, token_id, token_str, sampled_logprob)`` rows, and a
    logprob<->token 1:1 alignment verdict. Lets the output be judged by token
    *content* (``<unit>``/``<|chunk_eos|>``/``<|listen|>`` shape) rather than
    by raw count alone.

运行（先 source /mnt/data/w00521005/env.sh，并让 PYTHONPATH 指向本仓 + 干净
verl-omni + 阶段 1 的 vllm-omni；``VERL_USE_EXTERNAL_MODULES=verl_omni,verl_omni_ext``）：

    python -m verl_omni_ext.features.fullduplex.rollout.smoke_duplex_rollout \\
        --mode driver --scenario continuous --pipeline-mode duplex_thinker \\
        --devices 15 --probe-logprobs --user-wavs /path/to/user.wav

换模型（如 Huanyu）时用 ``--pipeline-name`` 选 adapter、``--model`` 指 checkpoint、
``--user-wavs`` 给用户音频；``--engine-vocab-size`` 给引擎输出词表大小（0 = MiniCPM-o
默认值）。决策策略类由 ``--model`` 的 config.json 自动判别（4.5 / 5.0 / Huanyu）。
Huanyu 的 fork 必须已在 PYTHONPATH：

    VLLM_OMNI_ROOT=/vllm-workspace/vllm-omni \\
    PYTHONPATH=$VLLM_OMNI_ROOT:$PWD:... \\
    python -m verl_omni_ext.features.fullduplex.rollout.smoke_duplex_rollout \\
        --pipeline-name qwen3_6_huanyu --pipeline-mode duplex_thinker \\
        --model <huanyu checkpoint> --tp 4 --devices 0,1,2,3 \\
        --engine-vocab-size <vocab> --user-wavs a.wav b.wav \\
        --mode driver --scenario continuous --probe-logprobs --debug-tokens
"""

import argparse
import asyncio
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

import numpy as np
from omegaconf import OmegaConf
from verl.workers.rollout.replica import RolloutMode

# 双工 worker 补丁走 ``vllm_omni.general_plugins`` 入口投递；worker_extension_cls
# 在 xy 里 AR/NPU worker 不消费，必须靠这个环境变量让插件在子进程里生效。
# 子进程继承本进程的 os.environ，所以必须在启动引擎之前设置。
os.environ.setdefault("VERL_OMNI_EXT_DUPLEX_WORKER_PATCHES", "1")

# 必须最先 import：它顶层的 openai_compat shim 要在任何 vllm 导入之前打上，
# 同时 activate() 装 server patch（deploy profile + duplex 策略分发）并注册 adapter
# ——显式激活也让入口点元数据过期（改了 pyproject.toml 但没重装）时依然可用。
import verl_omni_ext  # noqa: E402

verl_omni_ext.activate()
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniHttpServer
from verl_omni_ext.features.fullduplex.rollout.driver import DuplexSessionDriver, DuplexSessionResult
from verl_omni_ext.features.fullduplex.rollout.strategy import (
    DuplexStrategy,
    attach_first_append_context_tokens,
    attach_native_ref_audio,
    build_duplex_runtime_config,
)


# 官方 Realtime 客户端随模型打包、按 session 传入的参考音色（assets/HT_ref_audio.wav）。
_DUPLEX_REF_AUDIO_ASSET = "HT_ref_audio.wav"


def ref_audio_asset_path(model_path: Optional[str], override: Optional[str] = None) -> Optional[str]:
    """解析原生 duplex 的参考音色。

    ``override``（``--ref-audio``）优先；否则用 ``<model_path>/assets/HT_ref_audio.wav``
    （存在时），否则 None。
    """
    if override:
        return override
    if not model_path:
        return None
    candidate = Path(model_path) / "assets" / _DUPLEX_REF_AUDIO_ASSET
    return str(candidate) if candidate.is_file() else None


def _log(fmt: str, *args: Any) -> None:
    """Smoke diagnostic, written to stdout with an immediate flush.

    ``nohup ... > log`` buffers the asyncio.run shutdown path and drops
    ``logger.info`` output; ``print(..., flush=True)`` gets the diagnostics
    into the log no matter how the process exits.
    """
    print(fmt % args if args else fmt, flush=True)

_DEFAULT_MODEL = os.environ.get("MODEL", "/mnt/data/w00521005/models/MiniCPM-o-4_5")
# User utterances for the turn scenarios, from the MiniCPM-o asset bundle.
_USER_WAVS = ("bajie.wav", "nezha.wav", "sunwukong.wav")
# minicpmo_4_5 backbone logits dim (config.json vocab_size); the HF tokenizer
# reports a slightly smaller table for added tokens, so bound-check against the
# engine's true output dim, not the tokenizer table size. 其他模型用
# ``--engine-vocab-size`` 覆盖（0 = 退回 tokenizer 表长）。
_ENGINE_VOCAB_SIZE = 151_748

# pipeline_name -> 注册该 pipeline adapter 的模块。import 即触发注册。
_ADAPTER_MODULES = {
    "minicpmo_4_5": "verl_omni_ext.models.minicpmo_4_5.rollout_adapter",
    "qwen3_6_huanyu": "verl_omni_ext.models.qwen3_6_huanyu.rollout_adapter",
}


def _ensure_adapter_registered(pipeline_name: str) -> None:
    import importlib

    module_name = _ADAPTER_MODULES.get(pipeline_name)
    if module_name is None:
        raise ValueError(
            f"No smoke adapter mapping for pipeline {pipeline_name!r}; "
            f"known: {sorted(_ADAPTER_MODULES)}"
        )
    importlib.import_module(module_name)


def _build_configs(
    pipeline_name: str,
    pipeline_mode: str,
    output_mode: str,
    tp_size: int,
    model_path: str,
    max_model_len: int,
    duplex_instructions: Optional[str] = None,
    duplex_initial_user_text: Optional[str] = None,
    duplex_ref_audio: Optional[str] = None,
    print_unit_io: bool = False,
    enforce_eager: bool = False,
) -> tuple[Any, Any]:
    """Build verl RolloutConfig + OmniModelConfig the way the worker does."""
    vllm_omni_kwargs: dict[str, Any] = {
        "pipeline_name": pipeline_name,
        "pipeline_mode": pipeline_mode,
        "output_mode": output_mode,
    }
    try:
        from verl.utils.device import is_npu_available

        if is_npu_available:
            vllm_omni_kwargs["additional_config"] = {"weight_nz_mode": 0}
    except ImportError:
        pass
    rollout_cfg = OmegaConf.create(
        {
            "_target_": "verl_omni_ext.features.fullduplex.rollout.config.OmniRolloutConfig",
            "name": "vllm_omni",
            "mode": "async",
            "tensor_model_parallel_size": tp_size,
            "data_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "gpu_memory_utilization": 0.35,
            "max_num_batched_tokens": 8192,
            # 并发 session 调度上限；duplex 的 session 上限另由 deploy yaml
            # ``max_sessions`` / ``DUPLEX_MAX_SESSIONS`` 封顶，两边同调才生效。
            "max_num_seqs": 128,
            "max_model_len": max_model_len,
            "prompt_length": 1024,
            "response_length": 2048,
            "dtype": "bfloat16",
            # 只拿 config/tokenizer 调流程时用 dummy：vLLM 按 config 随机初始化
            # 参数，不读任何 safetensors（显存/权重量仍按真实 config 走）。
            "load_format": os.environ.get("VERL_OMNI_SMOKE_LOAD_FORMAT", "auto"),
            "enforce_eager": enforce_eager,
            "enable_chunked_prefill": False,
            "enable_prefix_caching": False,
            "disable_log_stats": True,
            "seed": 42,
            "engine_kwargs": {"vllm_omni": vllm_omni_kwargs},
            # Same duplex policy dataclass the trainer composes from YAML.
            "duplex": {
                "instructions": duplex_instructions,
                "initial_user_text": duplex_initial_user_text,
                "ref_audio": duplex_ref_audio,
                **({"print_unit_io": True} if print_unit_io else {}),
            },
        }
    )
    model_cfg = OmegaConf.create(
        {
            "_target_": "verl_omni.workers.config.omni.model.OmniModelConfig",
            "path": model_path,
            # No explicit tokenizer_path: OmniModelConfig auto-detects the
            # tokenizer/ subdir when present, else the model top-level (which
            # is where MiniCPM-o 4.5 keeps its tokenizer files).
            "trust_remote_code": True,
            "load_tokenizer": True,
        }
    )
    return rollout_cfg, model_cfg


async def make_server(
    *,
    mode: str,
    devices: str,
    tp_size: int,
    model_path: str,
    pipeline_name: str = "minicpmo_4_5",
    pipeline_mode: str = "duplex",
    duplex_instructions: Optional[str] = None,
    duplex_initial_user_text: Optional[str] = None,
    duplex_ref_audio: Optional[str] = None,
    print_unit_io: bool = False,
    enforce_eager: bool = False,
) -> vLLMOmniHttpServer:
    """Boot the engine in-process through the server's real launch path."""
    # The minicpmo_4_5 duplex deploy overlay is selected by pipeline_mode in
    # ARStrategy._write_deploy_config, which merges the adapter's override.
    # ``duplex_thinker`` runs the duplex flow against a thinker-only (stage-0)
    # engine: no final audio, but the full session/epoch/barge/decision stream.
    output_mode = "duplex"
    # Stage 0's duplex deploy override caps max_num_batched_tokens at 16384;
    # vLLM requires max_num_batched_tokens >= max_model_len, and the smoke
    # wavs are short, so hold max_model_len at that bound.
    _ensure_adapter_registered(pipeline_name)
    rollout_cfg, model_cfg = _build_configs(
        pipeline_name=pipeline_name,
        pipeline_mode=pipeline_mode,
        output_mode=output_mode,
        tp_size=tp_size,
        model_path=model_path,
        max_model_len=16384,
        duplex_instructions=duplex_instructions,
        duplex_initial_user_text=duplex_initial_user_text,
        duplex_ref_audio=duplex_ref_audio,
        print_unit_io=print_unit_io,
        enforce_eager=enforce_eager,
    )
    num_devices = len([d for d in devices.split(",") if d.strip()])
    server = vLLMOmniHttpServer(
        config=rollout_cfg,
        model_config=model_cfg,
        rollout_mode=RolloutMode.STANDALONE,
        workers=[],
        replica_rank=0,
        node_rank=0,
        gpus_per_node=num_devices,
        nnodes=1,
        cuda_visible_devices=devices,
    )
    await server.launch_server()
    return server


def _audio_paths(model_path: str) -> list[str]:
    assets = Path(model_path) / "assets"
    paths = []
    for name in _USER_WAVS:
        path = assets / name
        if path.is_file():
            paths.append(str(path))
        else:
            _log("missing user-audio asset %s; skipping", path)
    if not paths:
        raise FileNotFoundError(f"No user-audio assets under {assets}")
    return paths


def _unitized(
    audio_item: Any,
    sample_rate_hz: int = 16000,
    unit_seconds: float = 0.96,
) -> list[np.ndarray]:
    """Normalize one audio item and split into whole units (strategy-style).

    ``unit_seconds`` 默认对齐引擎 2748 训练网格（``policy.UNIT_SECONDS = 0.96``），
    与 smoke 的 warmup / 装配侧同一口径；unit 切分与引擎网格错位会让 unit 索引
    整体漂移。
    """
    waveform = DuplexStrategy._normalize_utterance(audio_item)
    return DuplexStrategy._unitize_waveform(waveform, sample_rate_hz, unit_seconds)


def _decoded_units(tokenizer: Any, ids: list[int]) -> str:
    """Decode ids, run-length encoding repeats.

    The duplex scheduler hands the model a padded placeholder budget, so the
    raw decode of a unit's input is hundreds of copies of one token.
    """
    parts: list[str] = []
    run_id: Optional[int] = None
    run_len = 0
    for token in list(ids) + [None]:
        if token == run_id:
            run_len += 1
            continue
        if run_id is not None:
            text = tokenizer.decode([run_id], skip_special_tokens=False)
            parts.append(text if run_len == 1 else f"{text}x{run_len}")
        run_id, run_len = token, 1
    return "".join(parts)


# ---------------------------------------------------------------------------
# Gate-2: DuplexSessionDriver scenarios straight against the engine
# ---------------------------------------------------------------------------


async def _make_driver(
    engine: Any,
    session_id: str,
    runtime_config: Optional[dict[str, Any]],
    session_config: Optional[dict[str, Any]] = None,
    decision_token_ids: Optional[dict[str, int]] = None,
    max_empty_polls: int = 40,
    tokenizer: Any = None,
) -> DuplexSessionDriver:
    driver = DuplexSessionDriver(
        engine,
        session_id=session_id,
        runtime_config=runtime_config,
        session_config=session_config,
        input_sample_rate_hz=16000,
        silence_rms=0.003,
        collect_poll_timeout_s=5.0,
        max_empty_polls=max_empty_polls,
        decision_token_ids=decision_token_ids,
        tokenizer=tokenizer,
    )
    await driver.open()
    return driver


def _report_session(
    label: str,
    result: DuplexSessionResult,
    wall: float,
    *,
    tokenizer: Any = None,
    vocab_size: int = _ENGINE_VOCAB_SIZE,
) -> None:
    audio = result.final_audio
    duration_s = audio.size / result.audio_sample_rate_hz if audio is not None else None
    log_probs = result.log_probs
    log_prob_desc = "absent" if log_probs is None else "per-token(%d)" % len(log_probs)
    _log(
        "[%-16s] epoch=%d units=%d tokens=%d audio_dur=%.2fs log_probs=%s wall=%.1fs",
        label,
        result.epoch,
        len(result.timeline),
        len(result.response_ids),
        duration_s or -1.0,
        log_prob_desc,
        wall,
    )
    if tokenizer is not None and result.response_ids:
        _debug_decode_tokens(label, tokenizer, result.response_ids, log_probs, vocab_size=vocab_size)


def _debug_decode_tokens(
    label: str,
    tokenizer: Any,
    response_ids: list[int],
    log_probs: Optional[list[float]] = None,
    *,
    vocab_size: int = _ENGINE_VOCAB_SIZE,
) -> None:
    """Decode driver-collected stage-0 token ids back to strings.

    Lets the sampler's output be judged by *content* (token shape, whether it
    is backslash-filler vs real text, terminator placement) and by id/logprob
    validity, not by the raw count alone.
    """
    ids = [int(t) for t in response_ids]
    oob = [i for i, tok in enumerate(ids) if not (0 <= tok < vocab_size)]
    # Tokenizer.decode raises on negative/over-large ids; decode only valid ones.
    valid_ids = [tok for tok in ids if 0 <= tok < vocab_size]
    if valid_ids:
        _log("[%-16s]   decoded = %r", label, tokenizer.decode(valid_ids, skip_special_tokens=False))
    if oob:
        _log("[%-16s]   oob-ids=%d/%d", label, len(oob), len(ids))
    if log_probs is not None:
        values = [float(v) for v in log_probs]
        _log(
            "[%-16s]   logprob/token alignment: %d logprobs vs %d tokens -> %s",
            label,
            len(values),
            len(ids),
            "OK" if len(values) == len(ids) else "MISMATCH",
        )
        if values:
            _log(
                "[%-16s]   logprob values: mean=%.4f min=%.4f max=%.4f zeros=%d head=%s",
                label,
                sum(values) / len(values),
                min(values),
                max(values),
                sum(1 for v in values if v == 0.0),
                ["%.3f" % v for v in values[:6]],
            )
            zero_rows = [(i, ids[i]) for i, v in enumerate(values) if v == 0.0 and i < len(ids)]
            if zero_rows:
                _log("[%-16s]   zero-logp (idx, token_id) = %s", label, zero_rows[:40])


async def run_driver_overlap(
    engine: Any,
    wavs: list[str],
    probe: Optional[dict[str, Any]],
    *,
    expect_audio: bool = True,
    tokenizer: Any = None,
    session_config: Optional[dict[str, Any]] = None,
    vocab_size: int = _ENGINE_VOCAB_SIZE,
) -> None:
    """Probe native overlap handling: user speech arrives while the model speaks.

    Nothing interrupts the model in this scenario. The question it answers
    is whether Stage-0 yields on its own (``<|listen|>``) once user speech units
    reach a session that is mid-reply, or talks through
    the overlap. Each unit prints its decision and the tokens it produced, so the
    transition point is read off directly instead of inferred from totals.
    """
    driver = await _make_driver(
        engine,
        "smoke-driver-overlap",
        probe or None,
        session_config=session_config,
        tokenizer=tokenizer,
    )
    started = time.monotonic()
    silence = np.zeros(driver._input_sample_rate_hz, dtype=np.float32)
    rows: list[tuple[int, str, Optional[str], int, int]] = []
    unit_index = 0

    async def feed(unit: np.ndarray, kind: str, *, is_speech: bool, final: bool = False) -> Optional[str]:
        nonlocal unit_index
        cursor = len(driver.response_ids)
        await driver.append_audio(unit.tobytes(), final=final, is_speech=is_speech)
        decision = await driver.drain_until_decision()
        rows.append((unit_index, kind, decision, len(driver.response_ids) - cursor, len(driver.response_ids)))
        unit_index += 1
        return decision

    # 0. First utterance opens the stream.
    for unit in _unitized(wavs[0], driver._input_sample_rate_hz):
        await feed(unit, "speech", is_speech=True)

    # 1. Silence clock until the model commits to speaking its answer.
    spoke = False
    for _ in range(30):
        if await feed(silence, "silence", is_speech=False) == "speak":
            spoke = True
            break
    if not spoke:
        _log("[%-16s] no speak decision within 30 units; overlap probe not reached", "overlap")
        await driver.close()
        _report_session(
            "overlap", driver.result(), time.monotonic() - started, tokenizer=tokenizer, vocab_size=vocab_size
        )
        return

    # 2. Let it speak a couple of units so the overlap is genuinely mid-turn.
    for _ in range(4):
        await feed(silence, "silence", is_speech=False)

    # 3. Feed the second user utterance while the model may still be speaking.
    speech_units = _unitized(wavs[1], driver._input_sample_rate_hz)
    for index, unit in enumerate(speech_units):
        await feed(unit, "speech", is_speech=True, final=index == len(speech_units) - 1)

    # 4. Keep the clock running so a yielded model can answer.
    for _ in range(40):
        decision = await feed(silence, "silence", is_speech=False)
        if decision == "listen" and any(kind == "speech" for _, kind, _, _, _ in rows):
            break

    await driver.drain_remaining()
    await driver.close()
    result = driver.result()
    wall = time.monotonic() - started

    for index, kind, decision, new_tokens, total in rows:
        _log(
            "[%-16s]   unit=%02d kind=%-7s decision=%-7s new_tokens=%2d total=%d",
            "overlap",
            index,
            kind,
            decision or "none",
            new_tokens,
            total,
        )
    speech_rows = [row for row in rows if row[1] == "speech"]
    yielded_at = next(
        (row[0] for row in speech_rows if row[2] == "listen"),
        None,
    )
    _log(
        "[%-16s] speech_units=%d speak_during_speech=%d listen_during_speech=%d yields=%s",
        "overlap",
        len(speech_rows),
        sum(1 for row in speech_rows if row[2] == "speak"),
        sum(1 for row in speech_rows if row[2] == "listen"),
        "yes" if yielded_at is not None else "no",
    )
    _report_session("overlap", result, wall, tokenizer=tokenizer, vocab_size=vocab_size)
    assert result.response_ids, "overlap scenario produced no stage-0 tokens"
    if expect_audio:
        assert result.final_audio is not None


def _pctl(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def _log_perf_stats(label: str, latencies: list[float], noun: str = "units") -> dict[str, float]:
    """延迟统计（ms）：mean/p50/p95；mean 是输入列表的均值，语义跟口径走
    （driver continuous 喂 per-unit 耗时 → ms/unit；strategy 喂每轮
    完整请求 wall → ms/请求）。"""
    if not latencies:
        _log("[%-16s] perf: no %s fed", label, noun)
        return {}
    stats = {
        "mean": sum(latencies) / len(latencies),
        "p50": _pctl(latencies, 0.50),
        "p95": _pctl(latencies, 0.95),
    }
    _log(
        "[%-16s] perf: %s=%d mean=%.1fms p50=%.1fms p95=%.1fms",
        label,
        noun,
        len(latencies),
        stats["mean"],
        stats["p50"],
        stats["p95"],
    )
    return stats


async def run_driver_continuous(
    engine: Any,
    wavs: list[str],
    probe: Optional[dict[str, Any]],
    *,
    expect_audio: bool = True,
    tokenizer: Any = None,
    session_config: Optional[dict[str, Any]] = None,
    max_units: int = 160,
    decision_token_ids: Optional[dict[str, int]] = None,
    vocab_size: int = _ENGINE_VOCAB_SIZE,
    max_empty_polls: int = 40,
    perf_rounds: int = 2,
    perf_warmup_rounds: int = 1,
    perf_concurrency: Optional[list[int]] = None,
) -> None:
    """Drive one unsegmented stream: no turn segmentation.

    One recording is fed unit by unit as a single continuous input -- the shape
    a rollout sample has, since the dialog's own pauses are already inside the
    waveform. ``final=True`` lands only on the closing unit. The output is the
    per-unit timeline, not turn records.

    ``is_speech`` is left to the driver's VAD so the flags come from the audio,
    matching ``DuplexStrategy``.
    """
    async def _session(level: int, round_index: int, session_index: int) -> list[float]:
        label = (
            "continuous"
            if level == 1 and perf_rounds == 1
            else "continuous-c%d-r%d-s%d" % (level, round_index + 1, session_index + 1)
        )
        driver = await _make_driver(
            engine,
            "smoke-driver-continuous-c%d-r%d-s%d" % (level, round_index + 1, session_index + 1),
            probe or None,
            session_config=session_config,
            decision_token_ids=decision_token_ids,
            max_empty_polls=max_empty_polls,
            tokenizer=tokenizer,
        )
        started = time.monotonic()
        silence = np.zeros(driver._input_sample_rate_hz, dtype=np.float32)
        rows: list[tuple[str, Any]] = []
        latencies: list[float] = []

        async def feed(unit: np.ndarray, kind: str, *, is_speech: Optional[bool]) -> Any:
            unit_started = time.monotonic()
            record = await driver.feed_unit(unit.tobytes(), is_speech=is_speech, max_units=max_units)
            if record is not None:
                rows.append((kind, record))
                latencies.append((time.monotonic() - unit_started) * 1000.0)
            return record

        for unit in _unitized(wavs[0], driver._input_sample_rate_hz):
            await feed(unit, "speech", is_speech=None)

        # Run the silence clock until the model yields, capped by max_units.
        spoke = any(row.decision == "speak" for _, row in rows)
        for _ in range(max_units):
            record = await feed(silence, "silence", is_speech=False)
            if record is None:
                break
            if spoke and record.decision == "listen":
                break
            spoke = spoke or record.decision == "speak"

        # Close the stream with the single commit of continuous mode.
        closing_started = time.monotonic()
        closing = await driver.feed_unit(
            silence.tobytes(), is_speech=False, final=True, max_units=max_units + 1
        )
        if closing is not None:
            rows.append(("final", closing))
            latencies.append((time.monotonic() - closing_started) * 1000.0)
        await driver.drain_remaining()
        await driver.close()
        result = driver.result()
        wall = time.monotonic() - started

        for kind, row in rows:
            _log(
                "[%-16s]   unit=%03d kind=%-7s decision=%-7s new_tokens=%2d total=%d",
                label,
                row.unit_idx,
                kind,
                row.decision or "none",
                len(row.token_ids),
                row.cumulative_token_count,
            )
            if tokenizer is not None:
                _log(
                    "[%-16s]     in_text=%r out_text=%r",
                    label,
                    _decoded_units(tokenizer, row.input_token_ids),
                    tokenizer.decode(row.token_ids, skip_special_tokens=False),
                )
        speech_rows = [row for _, row in rows if row.is_speech]
        onset = next((row.unit_idx for _, row in rows if row.is_speech), None)
        # Stop latency: first non-speak decision after the model has claimed the
        # floor following the user-speech onset.
        stop_distance = None
        spoke = False
        for _, row in rows:
            if onset is None or row.unit_idx <= onset:
                continue
            if row.decision == "speak":
                spoke = True
                continue
            if spoke and row.decision is not None:
                stop_distance = row.unit_idx - onset
                break
        _log(
            "[%-16s] units=%d speech_units=%d speak_during_speech=%d listen_during_speech=%d onset=%s stop_distance=%s truncated=%s",
            label,
            len(rows),
            len(speech_rows),
            sum(1 for row in speech_rows if row.decision == "speak"),
            sum(1 for row in speech_rows if row.decision == "listen"),
            onset,
            stop_distance,
            result.max_units_truncated,
        )
        _report_session(label, result, wall, tokenizer=tokenizer, vocab_size=vocab_size)
        assert rows, "continuous scenario fed no units"
        assert len(result.timeline) == len(rows), "timeline rows must match fed units"
        if expect_audio:
            assert result.final_audio is not None
        return latencies

    levels = perf_concurrency or [1]
    if perf_rounds <= perf_warmup_rounds:
        _log(
            "[%-16s] perf: --perf-rounds=%d <= --perf-warmup-rounds=%d; no stats rounds",
            "continuous",
            perf_rounds,
            perf_warmup_rounds,
        )
    for level in levels:
        level_round_means: list[float] = []
        for round_index in range(perf_rounds):
            # 并发 session 同 gather 起跑（batch 语义）。
            session_latencies = await asyncio.gather(
                *(_session(level, round_index, i) for i in range(level))
            )
            pooled = [v for lat in session_latencies for v in lat]
            round_label = (
                "continuous"
                if level == 1 and perf_rounds == 1
                else "continuous-c%d-r%d" % (level, round_index + 1)
            )
            if round_index < perf_warmup_rounds:
                # warmup 轮整轮丢掉（吸收 JIT/graph-capture 编译），不进统计。
                _log("[%-16s] perf: warmup round discarded (units=%d)", round_label, len(pooled))
                continue
            stats = _log_perf_stats(round_label, pooled)
            if stats:
                level_round_means.append(stats["mean"])
        if len(level_round_means) > 1:
            _log(
                "[%-16s] perf across %d stats rounds @c%d: mean-of-mean=%.1fms spread=%.1f-%.1fms",
                "continuous",
                len(level_round_means),
                level,
                sum(level_round_means) / len(level_round_means),
                min(level_round_means),
                max(level_round_means),
            )


# ---------------------------------------------------------------------------
# Gate-3: full-strategy path (semaphore + driver + TokenOutput assembly)
# ---------------------------------------------------------------------------


async def run_strategy_scenario(
    server: vLLMOmniHttpServer,
    wavs: list[str],
    scenario: str,
    probe: bool,
    *,
    expect_audio: bool = True,
    stage0_temperature: Optional[float] = None,
    ref_audio: Optional[str] = None,
    perf_rounds: int = 1,
) -> None:
    sampling_params: dict[str, Any] = {}
    if probe:
        # DuplexStrategy pops this and pushes it into the session runtime config.
        sampling_params["logprobs"] = 10
    if stage0_temperature is not None:
        sampling_params["temperature"] = stage0_temperature
    audio_data = wavs[:1]
    # DuplexStrategy 从 ``mm_processor_kwargs["duplex_meta"]`` 取 ref audio
    # （与真实 RL 的 dataset sidecar 同构）。smoke 没有 dataset，把
    # ``--ref-audio`` 包成 duplex_meta 传下去，否则真实 session 的 session
    # context 缺 ref audio 框架，与 demo 对不上。
    mm_processor_kwargs = None
    if ref_audio:
        mm_processor_kwargs = {"duplex_meta": {"ref_audio": ref_audio}}
    walls_ms: list[float] = []
    output: Any = None
    for round_index in range(perf_rounds):
        started = time.monotonic()
        output = await server.generate(
            prompt_ids=[],
            sampling_params=sampling_params,
            request_id="smoke-strategy-single-r%d" % (round_index + 1),
            audio_data=audio_data,
            mm_processor_kwargs=mm_processor_kwargs,
        )
        walls_ms.append((time.monotonic() - started) * 1000.0)
    elapsed = (sum(walls_ms) / len(walls_ms) / 1000.0) if walls_ms else 0.0
    fields = output.extra_fields
    audio = fields.get("final_audio")
    duration_s = audio.size / fields.get("final_audio_sample_rate_hz") if audio is not None else None
    token_ids = output.token_ids if output.token_ids is not None else []
    response_log_probs = output.log_probs if output.log_probs is not None else None
    aligned = (
        response_log_probs is not None and len(response_log_probs) == len(token_ids)
    )
    timeline = fields.get("duplex_timeline") or []
    speech_units = [row for row in timeline if row.get("is_speech")]
    _log(
        "[strategy-%-6s] units=%d speech_units=%d tokens=%d audio_dur=%s stop_distance=%s truncated=%s",
        scenario,
        len(timeline),
        len(speech_units),
        len(token_ids),
        f"{duration_s:.2f}s" if duration_s is not None else "n/a(thinker)",
        fields.get("duplex_stop_distance"),
        fields.get("duplex_max_units_truncated"),
    )
    _log(
        "[strategy-%-6s] text=%r wall=%.1fs",
        scenario,
        fields.get("duplex_text") or "",
        elapsed,
    )
    if probe:
        _log(
            "[strategy-%-6s] logprobs: response=%s aligned_with_tokens=%s old_log_probs_present=%s",
            scenario,
            "per-token" if aligned else "absent",
            aligned,
            fields.get("has_old_log_probs"),
        )
    _log_perf_stats("strategy-%s" % scenario, walls_ms, noun="requests")
    assert token_ids, f"strategy {scenario}: no stage-0 tokens in the TokenOutput"
    if expect_audio:
        assert audio is not None and audio.size > 0, f"strategy {scenario}: no final audio"
    assert timeline, "continuous strategy produced no timeline rows"
    assert len(speech_units) > 0, "continuous strategy recorded no user-speech units"
    return output


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


async def _warmup_engine(
    engine: Any,
    runtime_config: dict[str, Any],
    session_config: Optional[dict[str, Any]],
    *,
    unit_ms: int = 960,
) -> None:
    """开独立 warmup session 吸收 Stage0 冷启动（JIT import / 首 kernel）。

    对齐 0c1313f41 serving warmup 的动机：首个真实数据 unit 的 decode 会付
    冷启动代价（demo 观测 30-180s 级，可能超过 driver 的 60s append timeout）。
    RL driver 没有静音自动 commit 不会被打断，但首 unit 超时会作废首条样本。
    用独立 session 喂 2 个静音 unit（静音不触发 wrap closer，不产生正文），
    吸收后关掉，正式 session 干净起步。
    """
    import uuid

    warm = DuplexSessionDriver(
        engine,
        session_id=f"smoke-warmup-{uuid.uuid4().hex[:8]}",
        runtime_config=runtime_config,
        session_config=session_config,
        input_sample_rate_hz=16000,
        silence_rms=0.003,
        collect_poll_timeout_s=30.0,
        max_empty_polls=4,
    )
    await warm.open()
    try:
        # 一个 unit 的静音（960 ms @16 kHz，float32）。与引擎网格同长，
        # 否则 warmup 的 chunk 边界与实际 unit 切分不一致。
        silence = b"\x00" * (16000 * 4 * int(unit_ms) // 1000)
        for _ in range(2):
            try:
                await warm.feed_unit(silence, is_speech=False, timeout=180.0)
            except Exception as exc:  # noqa: BLE001 - warmup 不让对比测试挂掉
                _log("warmup unit failed (non-fatal): %s", exc)
                break
        _log(
            "engine warmup done: units=%d tokens=%d",
            len(warm.timeline),
            len(warm.response_ids),
        )
    finally:
        await warm.close()


async def _run(
    mode: str,
    scenario: str,
    model_path: str,
    devices: str,
    tp: int,
    probe: bool,
    pipeline_mode: str,
    debug_tokens: bool,
    pipeline_name: str = "minicpmo_4_5",
    engine_vocab_size: int = 0,
    instructions: Optional[str] = None,
    initial_user_text: Optional[str] = None,
    user_wavs: Optional[list[str]] = None,
    stage0_sampling: Optional[dict[str, Any]] = None,
    ref_audio: Optional[str] = None,
    max_units: int = 160,
    max_empty_polls: int = 40,
    print_unit_io: bool = False,
    enforce_eager: bool = False,
    perf_rounds: int = 2,
    perf_warmup_rounds: int = 1,
    perf_concurrency: str = "1",
) -> None:
    if enforce_eager:
        # --enforce-eager：rollout 的 enforce_eager=True 要投影进 deploy stage
        # 得过 _server_patch 的钥匙（只认 HUANYU_GRAPH_MODE）；缺省 graph 口径
        # 下不投影，deploy yaml 的 cudagraph 配置说了算。
        os.environ["HUANYU_GRAPH_MODE"] = "1"
    server = await make_server(
        mode=mode,
        devices=devices,
        tp_size=tp,
        model_path=model_path,
        pipeline_name=pipeline_name,
        pipeline_mode=pipeline_mode,
        duplex_instructions=instructions,
        duplex_initial_user_text=initial_user_text,
        duplex_ref_audio=ref_audio,
        print_unit_io=print_unit_io,
        enforce_eager=enforce_eager,
    )
    _log(
        "engine booted: strategy=%s pipeline_name=%s pipeline_mode=%s",
        type(server._generate_strategy).__name__,
        pipeline_name,
        pipeline_mode,
    )
    expect_audio = pipeline_mode != "duplex_thinker"
    vocab_size = engine_vocab_size if engine_vocab_size > 0 else _ENGINE_VOCAB_SIZE
    try:
        wavs = list(user_wavs) if user_wavs else _audio_paths(model_path)
        # session runtime_config/session_config 提前到函数级构建：driver 分支与
        # warmup 共用（DuplexStrategy 模式内部自建一份，口径相同）。
        tokenizer = getattr(server.model_config, "tokenizer", None)
        duplex = server.config.duplex
        rollout_sampling: dict[str, Any] = {}
        if probe:
            rollout_sampling["logprobs"] = 10
        rollout_sampling.update(stage0_sampling or {})
        runtime_config = build_duplex_runtime_config(
            tokenizer,
            duplex,
            rollout_sampling,
            model_config=getattr(server, "model_config", None),
        )
        # 参考音色与 DuplexStrategy 同口径：只认显式配置（duplex.ref_audio /
        # --ref-audio），不再默认回退模型目录 asset。默认塞 asset 会让 session
        # context 变成 ``<|audio_start|><unit>×N<|audio_end|>`` 的 ref 模板，
        # 与官方 serving 的无 ref chat_wrap 模板（user live opener）永不一致
        # （2748 A/B 实测首 append 差 75 个 <unit>）。要 ref 就显式传。
        ref_audio_path = ref_audio_asset_path(model_path, duplex.ref_audio) if duplex.ref_audio else None
        if ref_audio_path is not None:
            attach_native_ref_audio(runtime_config, ref_audio_path)
        # Duplex input semantics (mirrors DuplexStrategy + the official
        # serving adapter): system prompt rides session_config["instructions"],
        # the first user utterance rides runtime_config["initial_user_text"].
        session_config: dict[str, Any] = {}
        if duplex.instructions:
            session_config["instructions"] = duplex.instructions
        if duplex.initial_user_text:
            runtime_config["initial_user_text"] = duplex.initial_user_text
        attach_first_append_context_tokens(
            runtime_config,
            tokenizer,
            duplex.instructions,
            duplex.initial_user_text,
            model_config=getattr(server, "model_config", None),
        )
        # 冷启动预热：吸收 Stage0 JIT import / 首 kernel（demo 观测 30-180s，
        # 会顶爆 driver 60s 的首 append timeout 作废首条样本）。独立 session，
        # 不污染正式样本 context。
        await _warmup_engine(
            server.engine,
            runtime_config,
            session_config or None,
            unit_ms=int(getattr(duplex, "unit_ms", 960) or 960),
        )
        if mode == "driver":
            engine = server.engine
            scenarios = {
                "overlap": run_driver_overlap,
                "continuous": run_driver_continuous,
            }
            # The engine's stage-0 segments carry no decision metadata on the
            # thinker-only pipeline, so the driver's token fallback is the only
            # thing that labels <|listen|>/<|speak|> -- same mapping
            # ``DuplexStrategy`` hands it.
            decision_token_ids = None
            if tokenizer is not None:
                from verl_omni_ext.features.fullduplex.rollout.policy import resolve_duplex_policy

                decision_token_ids = resolve_duplex_policy(
                    model_config=getattr(server, "model_config", None)
                ).token_ids_from_tokenizer(tokenizer)
            chosen = list(scenarios) if scenario == "all" else [scenario]
            for name in chosen:
                await scenarios[name](
                    engine,
                    wavs,
                    runtime_config,
                    expect_audio=expect_audio,
                    tokenizer=tokenizer if debug_tokens else None,
                    session_config=session_config or None,
                    vocab_size=vocab_size,
                    **(
                        {
                            "decision_token_ids": decision_token_ids,
                            "max_units": max_units,
                            "max_empty_polls": max_empty_polls,
                            "perf_rounds": perf_rounds,
                            "perf_warmup_rounds": perf_warmup_rounds,
                            "perf_concurrency": [
                                int(x) for x in str(perf_concurrency).split(",") if x.strip()
                            ],
                        }
                        if name == "continuous"
                        else {}
                    ),
                )
            return

        if scenario in {"overlap", "continuous"}:
            _log("%s drives the engine directly; not available in strategy mode", scenario)
            return

        # strategy：与 RL 同一条完整链路（DuplexStrategy + TokenOutput），单样本
        # 单 session（multi 与 RL 语义不一致，已删）。
        await run_strategy_scenario(
            server,
            wavs,
            scenario,
            probe,
            expect_audio=expect_audio,
            stage0_temperature=(stage0_sampling or {}).get("temperature"),
            ref_audio=ref_audio,
            perf_rounds=perf_rounds,
        )
    finally:
        # Engine worker threads keep the interpreter alive and the NPU memory
        # allocated; a following smoke run then dies on "Free memory ... less
        # than desired GPU memory utilization". Leave hard, preserving status.
        failed = sys.exc_info()[0] is not None
        if failed:
            # ``os._exit`` skips the traceback asyncio.run would print, so log it
            # here or a failed scenario exits silently.
            traceback.print_exc()
        _log("smoke finished; exiting without graceful engine teardown")
        os._exit(1 if failed else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniCPM-o 4.5 full-duplex rollout smoke/probe")
    parser.add_argument("--mode", choices=["driver", "strategy"], required=True)
    parser.add_argument(
        "--scenario",
        choices=["single", "overlap", "continuous", "all"],
        default="all",
    )
    parser.add_argument("--probe-logprobs", action="store_true", help="request per-token logprobs and report them")
    parser.add_argument(
        "--debug-tokens",
        action="store_true",
        help="decode stage-0 response_ids back to token strings (content, id range, "
        "first-10 token/logprob rows, 1:1 alignment verdict)",
    )
    parser.add_argument("--model", default=_DEFAULT_MODEL)
    parser.add_argument("--devices", default=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0"))
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument(
        "--pipeline-name",
        choices=sorted(_ADAPTER_MODULES),
        default="minicpmo_4_5",
        help="pipeline adapter registry key; selects which model adapter module is imported "
        "and is passed to the engine as pipeline_name",
    )
    parser.add_argument(
        "--engine-vocab-size",
        type=int,
        default=0,
        help="bound-check stage-0 token ids against this engine output dim "
        "(0 = MiniCPM-o default %d; Huanyu 需显式传)" % _ENGINE_VOCAB_SIZE,
    )
    parser.add_argument(
        "--pipeline-mode",
        choices=["duplex", "duplex_thinker", "thinker_only"],
        default="duplex",
        help="duplex: native 3-stage engine (final audio required); "
        "duplex_thinker: duplex flow on a thinker-only stage-0 engine (no final audio); "
        "thinker_only: 普通单工 stage-0（非 RL 拓扑，保留作部署对照）",
    )
    parser.add_argument(
        "--instructions",
        default=None,
        help="duplex session system prompt (the engine falls back to the official "
        "'Streaming Omni Conversation.' persona when unset)",
    )
    parser.add_argument(
        "--initial-user-text",
        default=None,
        help="transcript text of the first user utterance, injected by the engine as "
        "the leading <|im_start|>user turn alongside the audio",
    )
    parser.add_argument(
        "--ref-audio",
        default=None,
        help="override the session reference voice (default: <model>/assets/HT_ref_audio.wav)",
    )
    parser.add_argument(
        "--user-wavs",
        nargs="*",
        default=None,
        help="override the model-assets user wavs with explicit paths (any sample "
        "rate; each is normalized to 16k before unitizing)",
    )
    parser.add_argument(
        "--stage0-temperature",
        type=float,
        default=None,
        help="override the stage-0 duplex sampling temperature (native default 0.7); "
        "0 makes decoding greedy for A/B against the official demo",
    )
    parser.add_argument(
        "--stage0-top-p",
        type=float,
        default=None,
        help="override the stage-0 top_p (engine native default 0.8)",
    )
    parser.add_argument(
        "--max-units",
        type=int,
        default=160,
        help="driver continuous 最多推进多少 unit（A/B 短跑用；会截断长音频）",
    )
    parser.add_argument(
        "--max-empty-polls",
        type=int,
        default=40,
        help="每次决策前最多空轮询次数（每次 5s）；调小可直接缩短无决策 unit 的等待",
    )
    parser.add_argument(
        "--stage0-top-k",
        type=int,
        default=None,
        help="override the stage-0 top_k (engine native default 20)",
    )
    parser.add_argument(
        "--print-unit-io",
        action="store_true",
        help="引擎侧逐 unit in/out 打印（TP0），grep '[duplex unit-io'",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="eager 口径（自动置 HUANYU_GRAPH_MODE=1 走投影链）；缺省 = deploy yaml 的 "
        "cudagraph 配置说了算（graph 口径）",
    )
    parser.add_argument(
        "--perf-rounds",
        type=int,
        default=2,
        help="完整推理（一次完整请求 = 一轮）跑几轮；逐轮 mean/p50/p95 + 跨轮均值",
    )
    parser.add_argument(
        "--perf-warmup-rounds",
        type=int,
        default=1,
        help="前 M 轮整轮丢掉（warmup，吸收 JIT/graph-capture 编译）；统计轮 = "
        "rounds - warmup_rounds，其全部 unit 入统计",
    )
    parser.add_argument(
        "--perf-concurrency",
        type=str,
        default="1",
        help="并发 session 数列表（逗号分隔，如 1,2,4,8）；每级跑 --perf-rounds 轮。"
        "引擎 max_num_seqs 封顶，超出的 session 排队",
    )
    args = parser.parse_args()

    stage0_sampling: dict[str, Any] = {}
    if args.stage0_temperature is not None:
        stage0_sampling["temperature"] = float(args.stage0_temperature)
    if args.stage0_top_p is not None:
        stage0_sampling["top_p"] = float(args.stage0_top_p)
    if args.stage0_top_k is not None:
        stage0_sampling["top_k"] = int(args.stage0_top_k)

    asyncio.run(
        _run(
            args.mode,
            args.scenario,
            args.model,
            args.devices,
            args.tp,
            args.probe_logprobs,
            args.pipeline_mode,
            args.debug_tokens,
            args.pipeline_name,
            args.engine_vocab_size,
            args.instructions,
            args.initial_user_text,
            args.user_wavs,
            stage0_sampling,
            args.ref_audio,
            args.max_units,
            args.max_empty_polls,
            args.print_unit_io,
            args.enforce_eager,
            args.perf_rounds,
            args.perf_warmup_rounds,
            args.perf_concurrency,
        )
    )


if __name__ == "__main__":
    main()
