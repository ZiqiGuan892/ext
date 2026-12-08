import asyncio
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "verl_omni_ext_duplex_py_sh"
if not EXT.is_dir():
    EXT = ROOT / "verl_omni_ext"


@pytest.fixture
def modules():
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "verl_omni_ext" or name.startswith("verl_omni_ext."):
                del sys.modules[name]
        for part in ("", "plugins", "plugins.scheme01", "features", "features.fullduplex",
                     "features.fullduplex.rollout", "data"):
            name = "verl_omni_ext" + ("." + part if part else "")
            package = sys.modules[name] = ModuleType(name)
            package.__path__ = [str(EXT.joinpath(*part.split(".")))]
        yield importlib.import_module("verl_omni_ext.plugins.scheme01.b800_context_dataset")


def test_dataset_preserves_prior_reply_text(modules):
    ds = modules
    spans = [
        dict(role="assistant", start_time=0, end_time=.96, text="好。"),
        dict(role="user", start_time=1.2, end_time=2., text="用户"),
        dict(role="assistant", start_time=2.4, end_time=3.36, text="ABCD"),
        dict(role="assistant", start_time=2.88, end_time=3.2, text="未来"),
    ]
    # The live origin is 2880 ms; the original causal prefix is four units.
    event = {"id": "sample", "gt": {"opportunities": [{"start_ms": 4000, "end_ms": 4600}]},
             "scheme01_input": {"case": {"prior_turn_spans": spans}}}
    base_row = {"event": event, "raw_prompt": [{"content": [{"audio": np.zeros(80000, dtype=np.float32)}]}],
                "duplex_meta": {"scheme01_input_schema": "native", "scheme01_source": {
                    "sample_id": "sample", "unit_audio_sha256": ["hash"] * 6}}}
    context = object.__new__(ds.Scheme01B800ContextDataset)
    context._system_prompt = "system"
    with patch.object(ds.Scheme01B800Dataset, "__getitem__", return_value=base_row):
        meta = context[0]["duplex_meta"]
    assert [row["text"] for row in meta["prior_turns"] if "text" in row] == ["好。"]
    assert ds.prior_reply_units(spans, 0) == []
    assert meta["scheme01_source"]["episode_offset_ms"] == 2880
    history = meta["prior_reply_units"]
    assert "".join(row["out_text"] for row in history) == "好。"
    assert "".join(row.get("annotated_out_text", row["out_text"]) for row in history) == "好。AB"

def test_minimal_prefill_manifest_history(modules):
    ds = modules
    manifest = EXT / "prior_episode_minimal_x16.jsonl"
    if not manifest.is_file():
        manifest = ROOT / "verl_omni_ext_duplex_py_sh_prefill/prior_episode_minimal_x16.jsonl"
    with manifest.open(encoding="utf-8") as stream:
        sample = json.loads(next(stream))
    cut_ms, prefix = ds.live_window(sample["gt"]["opportunities"][0])
    spans = sample["scheme01_input"]["case"]["prior_turn_spans"]
    units = ds.prior_reply_units(spans, cut_ms)
    assert (cut_ms, prefix, len(units)) == (91200, 1, 95)
    expected = "".join(s["text"].strip() for s in spans if s["role"] == "assistant" and s["end_time"] <= 91.2)
    assert "".join(u["out_text"] for u in units).replace("<tts_pad>", "") == expected
    assert any(u.get("annotated_out_text") for u in units)


def test_agent_passes_history_to_reward(modules, monkeypatch):
    stub = ModuleType("verl.experimental.agent_loop.agent_loop")
    stub.AgentLoopBase = object
    stub.AgentLoopOutput = SimpleNamespace
    stub.register = lambda name: lambda cls: cls
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    loop = importlib.import_module("verl_omni_ext.features.fullduplex.streaming_agent_loop")
    monkeypatch.setattr(loop.DuplexTokenIds, "resolve", lambda *args: None)
    monkeypatch.setattr(loop, "build_system_prompt_ids", lambda *args, **kwargs: ([10], None, None))
    monkeypatch.setattr(loop, "_streaming_images", lambda *args: [])
    agent = loop.DuplexStreamingAgentLoop()
    agent.rollout_config = SimpleNamespace(prompt_length=32, response_length=32)
    agent.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(model=None))
    agent.mm_processor_kwargs = {"duplex_meta": {
        "instructions": "system", "scheme01_context_prefill": True, "prior_turns": [], "prior_reply_units": [],
        "scheme01_source": {"episode_offset_ms": 0, "shared_prefix_units": 1, "sample_id": "zero-cut",
                            "last_user_end_ms": 1500, "kind": "wait"},
    }}
    agent.process_multi_modal_info = AsyncMock(return_value={"audios": [np.ones(32, dtype=np.float32)]})
    agent._get_mm_processor_kwargs = lambda _image: agent.mm_processor_kwargs
    agent.processor = agent.tokenizer = None
    live_rows = [dict(unit_idx=i, token_ids=[20+i], out_text="答" if i else "", decision="speak" if i else "listen")
                 for i in range(2)]

    async def generate(request_id, mm_processor_kwargs, **kwargs):
        stream = mm_processor_kwargs["duplex_stream"]
        assert stream["replay"] == "scheduled_appends" and stream["request_key"] == request_id
        assert stream["prefix_units"] == 1 and stream["last_user_end_ms"] == 1500
        assert "prior_reply_units" not in mm_processor_kwargs["duplex_meta"]
        appends = [dict(kind="live", seq=i + 1, offset=2*i, prompt_length=2*i + 1, input_ids=[10],
                        audio_spans=[], prefill_lengths=[1], sampled_ids=[20+i], sampled_trainable=[bool(i)],
                        sampled_log_probs=[-.4]) for i in range(2)]
        return SimpleNamespace(extra_fields={
            "duplex_timeline": live_rows, "duplex_context_inputs": dict(
                session_id="s", request_key=request_id, appends=appends, shape=[0, 2], bf16=b""),
            "reply_meta": [{"scheme01": {"shared_prefix_units": 1, "stop_unit": 1}}],
        })

    agent.server_manager = SimpleNamespace(generate=generate)
    out = asyncio.run(agent.run({}, raw_prompt=[]))
    assert out.response_logprobs[-1] == -.4 and out.response_mask[-1] == 1
    assert out.extra_fields["duplex_timeline"] == live_rows
    assert agent.mm_processor_kwargs["duplex_meta"]["prior_reply_units"] == []
    assert out.extra_fields["reply_meta"][0]["prior_reply_units"] == []
