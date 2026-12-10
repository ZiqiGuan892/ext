"""Exercise the live append loop and both input boundaries without an installed engine."""

import asyncio
import importlib
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest


EXT = Path(__file__).resolve().parents[2] / "verl_omni_ext"


@pytest.fixture
def strategy(monkeypatch):
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "verl_omni_ext" or name.startswith("verl_omni_ext."):
                del sys.modules[name]
        for part in ("", "features", "features.fullduplex", "features.fullduplex.rollout", "reward", "reward.duplex_audio"):
            name = "verl_omni_ext" + ("." + part if part else "")
            package = sys.modules[name] = ModuleType(name)
            package.__path__ = [str(EXT.joinpath(*part.split(".")))]
        for name, symbols in {
            "vllm_omni.experimental.fullduplex.engine.messages": ["DuplexFence"],
            "vllm_omni.experimental.fullduplex.output": ["get_duplex_output_decision"],
            "vllm_omni.outputs": ["OmniRequestOutput"],
            "verl.workers.rollout.replica": ["TokenOutput"],
            "vllm_omni.lora.request": ["LoRARequest"],
            "verl_omni.pipelines.rollout_request": ["OmniRolloutRequest"],
            "verl_omni.workers.config": ["OmniModelConfig"],
            "verl_omni.workers.rollout.vllm_rollout.vllm_omni_ar_strategy": ["ARStrategy"],
            "verl_omni_ext.features.fullduplex.rollout.config": [
                "DuplexRolloutConfig", "OmniRolloutConfig", "coerce_omni_rollout_config"],
        }.items():
            stub = sys.modules[name] = ModuleType(name)
            stub.__dict__.update(dict.fromkeys(symbols, object))
        mod = importlib.import_module("verl_omni_ext.features.fullduplex.rollout.strategy")
        strategy = object.__new__(mod.DuplexStrategy)
        strategy.server = NS(model_config=NS(path=str(EXT), tokenizer=NS(encode=lambda *a, **kw: [10, 20])),
                             config=NS(temperature=.7, duplex=NS(input_sample_rate_hz=16000, unit_ms=960,
                                       instructions="default", initial_user_text="intro")))
        monkeypatch.setattr(mod, "build_duplex_runtime_config",
                            lambda *args, **kw: {"duplex_stage_sampling_params": {"0": {"temperature": .7}}})
        monkeypatch.setattr(mod, "attach_first_append_context_tokens", Mock())
        monkeypatch.setattr(strategy, "_decision_token_ids", lambda: {"turn_eos_token_id": 99})
        yield strategy, mod


def prepare(strategy, mode, waveform, wire=False):
    strat, mod = strategy
    sidecar = {"instructions": "system"}
    if mode != "continuous":
        sidecar["scheme01_source"] = {"last_user_end_ms": 1000, "shared_prefix_units": 1, "kind": "wait"}
        sidecar["scheme01_cache_id"] = "rollout-id"
        if mode == "b800":
            sidecar["scheme01_input_schema"] = mod.scheme01_audio.INPUT_SCHEMA
        else:
            sidecar["scheme01_context_prefill"] = True
    mm = {"duplex_meta": sidecar}
    if wire:
        stream = mod.DuplexRolloutInput.from_sidecar(sidecar, strat.server.config.duplex)
        mm["duplex_stream"] = asdict(stream)
        if wire == "legacy":
            mm["duplex_stream"]["replay"] = "audio_rows"
    request = NS(prompt=NS(mm_processor_kwargs=mm, mask=None, negative_token_ids=None,
                           extra_token_ids=None, negative_extra_token_ids=None),
                 multi_modal_data=lambda: {"audio": [waveform]})
    prompt, params = strat.preprocess_input(request, {}, None)
    return prompt["duplex"], params


def test_old_b800_wire_uses_same_live_protocol(strategy):
    pcm = np.zeros(32000, dtype=np.float32)
    legacy, _ = prepare(strategy, "b800", pcm, wire="legacy")
    current, _ = prepare(strategy, "b800", pcm, wire=True)
    assert legacy["stream"] == current["stream"]
    assert legacy["runtime_config"] == current["runtime_config"]


@pytest.mark.parametrize("mode", ["continuous", "b800", "prefill"])
@pytest.mark.parametrize("wire", [True, False])
def test_unit_stream(strategy, mode, wire):
    strat, mod = strategy
    stride = mod.scheme01_audio.UNIT_SAMPLES
    pcm = np.arange(2 * stride + 1280, dtype=np.float32)
    spec, params = prepare(strategy, mode, pcm, wire)
    runtime = spec["runtime_config"]
    assert params.request_key == (None if mode == "continuous" else "rollout-id")
    assert "extra_body" not in spec["session_config"]
    if mode != "continuous":
        assert spec["stream"].replay == "scheduled_appends"
        assert runtime["scheme01_context_prefill"] and runtime["scheme01_actor_temperature"] == .7
        assert runtime["scheme01_input_transport"] == "tq" and runtime["duplex_speak_head_inject"] is False
        assert "scheme01_input_schema" not in runtime and "scheme01_prefix_ids" not in runtime
    else:
        spec["video_frames_by_unit"] = {1: ["frame"]}
        assert runtime["initial_user_text"] == "intro" and "scheme01_input_transport" not in runtime
    driver = NS(response_ids=[], feed_unit=AsyncMock(return_value=NS(decision="speak", token_ids=[99])),
                drain_remaining=AsyncMock())
    asyncio.run(strat._feed_live_units(driver, spec, None, None))
    calls = driver.feed_unit.await_args_list
    np.testing.assert_array_equal(np.frombuffer(calls[0].args[0], np.float32), pcm[:stride])
    assert calls[1].args[0] == pcm[stride:2 * stride].tobytes()
    if mode == "continuous":
        assert [c.kwargs["final"] for c in calls] == [False, False, True]
        tail = np.frombuffer(calls[2].args[0], np.float32)
        assert np.array_equal(tail[:1280], pcm[-1280:]) and np.all(tail[1280:] == 0)
        assert calls[1].kwargs["video_frames"] == ["frame"]
        driver.drain_remaining.assert_awaited_once()
    else:
        assert len(calls) == 2 and not any(c.kwargs["final"] for c in calls)
        assert calls[0].kwargs["force_listen"] is True
        assert not calls[1].kwargs["force_listen"]
        lookahead = calls[0].kwargs["scheme01_unit"].lookahead
        np.testing.assert_array_equal(lookahead, pcm[stride:stride+1280])
        driver.drain_remaining.assert_not_awaited()


def test_tail_budget_and_exhaustion(strategy):
    strat, mod = strategy
    stride = mod.scheme01_audio.UNIT_SAMPLES
    pcm = np.arange(70 * stride, dtype=np.float32)
    spec, _ = prepare(strategy, "prefill", pcm)
    driver = NS(response_ids=[], feed_unit=AsyncMock(return_value=NS(decision="listen", token_ids=[])),
                drain_remaining=AsyncMock())
    asyncio.run(strat._feed_live_units(driver, spec, None, None))
    calls = driver.feed_unit.await_args_list
    last, flush = calls[-2:]
    assert sum(c.kwargs["final"] for c in calls) == 1
    assert flush.kwargs["final"] and flush.kwargs["is_speech"] is False
    actual = flush.kwargs["scheme01_unit"]
    assert actual.valid_samples == 1280 and actual.index == last.kwargs["scheme01_unit"].index + 1
    np.testing.assert_array_equal(actual.pcm[:1280], last.kwargs["scheme01_unit"].lookahead)
    driver.drain_remaining.assert_not_awaited()
    spec["waveform"] = pcm[:stride + 1280]
    with pytest.raises(ValueError, match="exhausted"):
        asyncio.run(strat._feed_live_units(driver, spec, None, None))


@pytest.mark.parametrize("mode", ["continuous", "b800", "prefill"])
def test_no_append_or_drain_past_budget(strategy, mode):
    strat, _ = strategy
    spec, _ = prepare(strategy, mode, np.zeros(48000, dtype=np.float32))
    driver = NS(response_ids=[10], feed_unit=AsyncMock(), drain_remaining=AsyncMock())
    asyncio.run(strat._feed_live_units(driver, spec, None, 1))
    assert driver.response_length_capped
    driver.feed_unit.assert_not_awaited()
    driver.drain_remaining.assert_not_awaited()


@pytest.mark.parametrize("mode", ["continuous", "b800", "prefill"])
def test_session_lifecycle(strategy, monkeypatch, mode):
    strat, mod = strategy
    unit_samples = mod.scheme01_audio.UNIT_SAMPLES
    spec, _ = prepare(strategy, mode, np.zeros(unit_samples * 2 + 1280, dtype=np.float32))
    cfg = strat.server.config.duplex
    cfg.silence_rms, cfg.collect_poll_timeout_s, cfg.max_empty_polls = .003, .1, 1
    cfg.stage0_max_tokens, cfg.max_units = 20, 0
    strat.server.engine = object()
    monkeypatch.setattr(strat, "_duplex_context_token_limit", lambda: None)
    events = []
    native = mod.DuplexSessionDriver
    driver = object.__new__(native)
    driver._b800_session = False
    driver._context_prefill = spec["runtime_config"].get("scheme01_context_prefill") is True
    driver._response_ids, driver._context_truncated = [], False
    if mode == "prefill":
        spec["runtime_config"]["duplex_prior_unit_count"] = 2

    async def feed(*args, **kw):
        events.append("unit")
        return NS(decision="speak", token_ids=[99])

    for name in ("open", "pump_prior_units", "collect_scheme01_inputs", "collect_context_inputs",
                 "drain_remaining", "close"):
        setattr(driver, name, AsyncMock(side_effect=lambda label=name: events.append(label)))
    driver.feed_unit = feed
    monkeypatch.setattr(mod, "DuplexSessionDriver", lambda *a, **kw: driver)
    monkeypatch.setattr(mod, "check_b800_worker_rpc", AsyncMock(side_effect=lambda _: events.append("probe")))
    assert asyncio.run(strat._drive_session({"duplex": spec}, "req")) is driver
    assert events == {
        "continuous": ["open", "unit", "unit", "unit", "drain_remaining", "close"],
        "b800": ["probe", "open", "unit", "unit", "collect_context_inputs", "close"],
        "prefill": ["probe", "open", "pump_prior_units", "unit", "unit", "collect_context_inputs", "close"],
    }[mode]


def test_validation_reward_identity(strategy):
    _, mod = strategy
    config = NS(n=8, val_kwargs=NS(n=1))
    meta = dict(member=3, global_steps=10, scheme01_source={"sample_id": "sample"})
    expected = dict(sample_id="sample", member=3, group_size=8, policy_version=9)
    assert mod.reward_request_meta(meta, config) == expected
    meta["scheme01_validation_step"] = 10
    assert mod.reward_request_meta(meta, config) == dict(expected, policy_version=10)
    meta["scheme01_source"]["evaluation"] = {"schema": "scheme01_validation_v1"}
    assert mod.reward_request_meta(meta, config) == dict(expected, policy_version=10, group_size=1)
