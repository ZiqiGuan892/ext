import asyncio
import hashlib
import importlib
import json
import sys
import wave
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
                     "features.fullduplex.rollout", "data", "reward", "reward.duplex_audio"):
            name = "verl_omni_ext" + ("." + part if part else "")
            package = sys.modules[name] = ModuleType(name)
            package.__path__ = [str(EXT.joinpath(*part.split(".")))]
        yield importlib.import_module("verl_omni_ext.plugins.scheme01.b800_context_dataset")


def test_mixed_manifest_selects_prefill_per_row(modules, tmp_path):
    ds = modules
    spans = [
        dict(role="assistant", start_time=0, end_time=.96, text="好。"),
        dict(role="user", start_time=1.2, end_time=2., text="用户"),
        dict(role="assistant", start_time=2.4, end_time=3.36, text="ABCD"),
        dict(role="assistant", start_time=2.88, end_time=3.2, text="未来"),
    ]
    # The live origin is 2880 ms; the original causal prefix is four units.
    with (EXT / "prior_episode_minimal_x16.jsonl").open(encoding="utf-8") as f:
        event = json.loads(next(f))
    pcm = np.arange(80000, dtype="<i2").tobytes()
    with wave.open(str(tmp_path / "episode.wav"), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    case = event["scheme01_input"]["case"]
    case.update(audio="episode.wav", pcm_sha256=hashlib.sha256(pcm).hexdigest(), last_user_end_ms=4600, resume_unit=4)
    event["gt"]["opportunities"][0].update(start_ms=4000, end_ms=4600, event_annotation={})
    path = tmp_path / "mixed.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for i, fields in enumerate(({}, {"prior_turn_spans": spans}, {"prior_turn_spans": []}, {"prior_turn_spans": None})):
            case.pop("prior_turn_spans", None)
            case.update(fields)
            event["id"] = case["id"] = f"sample-{i}"
            f.write(json.dumps(event) + "\n")
    assert ds.Scheme01B800ContextDataset is ds.Scheme01B800Dataset
    dataset = ds.Scheme01B800Dataset(path)
    from torch.utils.data import DataLoader, Subset
    plain, context, empty = next(iter(DataLoader(Subset(dataset, range(3)), batch_size=3, collate_fn=list)))
    with pytest.raises(ValueError, match="sample-3: prior_turn_spans must be a list"):
        dataset[3]
    from verl_omni_ext.features.fullduplex.rollout_input import DuplexRolloutInput
    from verl_omni_ext.features.fullduplex.rollout.reply_meta import get_reply_meta_builder
    from verl_omni_ext.reward.duplex_audio.scheme01_b02 import validated_timing
    assert [DuplexRolloutInput.from_sidecar(r["duplex_meta"], SimpleNamespace(), request_id="test").replay
            for r in (plain, context, empty)] == ["scheduled_appends"] * 3
    plain_meta, meta = plain["duplex_meta"], context["duplex_meta"]
    builder = get_reply_meta_builder("duplex_audio")
    assert builder is get_reply_meta_builder("duplex_audio_prefill")
    with pytest.raises(ValueError, match="requires sampled rollout actions"):
        builder([], None, {}, .96, duplex_meta=meta)
    assert "prior_turns" not in plain_meta and empty["duplex_meta"]["prior_turns"] == []
    full_audio = plain["raw_prompt"][-1]["content"][0]["audio"]
    assert len(full_audio) == 80000
    np.testing.assert_array_equal(context["raw_prompt"][-1]["content"][0]["audio"], full_audio[46080:])
    assert plain_meta["scheme01_source"]["shared_prefix_units"] == 4
    assert meta["scheme01_source"]["shared_prefix_units"] == 1
    assert [row["text"] for row in meta["prior_turns"] if "text" in row] == ["好。"]
    assert ds.prior_reply_units(spans, 0) == []
    assert meta["scheme01_source"]["episode_offset_ms"] == 2880
    history = meta["prior_reply_units"]
    assert "".join(row["out_text"] for row in history) == "好。"
    assert "".join(row.get("annotated_out_text", row["out_text"]) for row in history) == "好。AB"

    for sidecar in (plain_meta, meta):
        prefix = sidecar["scheme01_source"]["shared_prefix_units"]
        sample_id = sidecar["scheme01_source"]["sample_id"]
        timeline = [dict(unit_idx=i, token_ids=[248088], decision="listen", out_text="") for i in range(prefix)]
        timeline.append(dict(unit_idx=prefix, token_ids=[248088], decision="listen", out_text=""))
        timeline.append(dict(unit_idx=prefix+1, token_ids=[248089, 123, 99, 248091], decision="speak", out_text="答"))
        req = dict(sample_id=sample_id, member=0, group_size=8, policy_version=0, sampling_enabled=True)
        with pytest.raises(ValueError, match="missing B800 live worker receipts"):
            builder(timeline, None, {}, .96, duplex_meta=sidecar, request_meta=req)
        req["context_appends"] = [
            dict(kind="live", force_listen=i < prefix, input_ids=[10+i], audio_spans=[], prompt_length=6*(i+1),
                 sampled_ids=row["token_ids"], sampled_log_probs=[-.25]*len(row["token_ids"]),
                 sampled_trainable=[i >= prefix and token != 248091 for token in row["token_ids"]])
            for i, row in enumerate(timeline)
        ]
        result, = builder(timeline, None, {"turn_eos_token_id": 99, "speak_token_id": 248089}, .96,
                          duplex_meta=sidecar, request_meta=req)
        assert result["scheme01"]["stop_unit"] == prefix + 1
        assert result["scheme01"]["ground_truth"] == sidecar["scheme01_source"]["ground_truth"]
        assert result["episode_offset_ms"] == (2880 if sidecar is meta else 0)
        assert [a["token_id"] for a in result["actions"] if a["loss_mask"]] == [248088, 248089, 123, 99]
        assert result["actions"][-1]["token_id"] == 248091 and not result["actions"][-1]["sampled"]
        assert all(a["logprob"] == -.25 for a in result["actions"])
        assert [e["audit"]["input_token_ids"] for e in result["events"]] == [[10+i] for i in range(len(timeline))]
        sample = SimpleNamespace(**result["scheme01"]["identity"], context={"scheme01": result["scheme01"]},
                                 events=result["events"], actions=result["actions"])
        timing = validated_timing(sample)
        assert (timing["status"], timing["extra_wait_units"], timing["score"]) == ("scored", 1, .5)
        req["context_appends"][prefix]["sampled_ids"] = [248089]
        with pytest.raises(ValueError, match="ownership mismatch"):
            builder(timeline, None, {"turn_eos_token_id": 99}, .96, duplex_meta=sidecar, request_meta=req)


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


@pytest.mark.parametrize("with_history", [False, True])
def test_agent_passes_receipts_and_optional_history_to_reward(modules, monkeypatch, with_history):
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
        "instructions": "system",
        "scheme01_source": {"episode_offset_ms": 0, "shared_prefix_units": 1, "sample_id": "zero-cut",
                            "last_user_end_ms": 1500, "kind": "wait"},
    }}
    sidecar = agent.mm_processor_kwargs["duplex_meta"]
    if with_history:
        sidecar.update(scheme01_context_prefill=True, prior_turns=[], prior_reply_units=[])
    else:
        sidecar["scheme01_input_schema"] = "huanyu_scheme01_input_v1"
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
    assert out.extra_fields["duplex_streaming_assembly"]["observation_source"] == "vllm_omni_native_receipt"
    assert out.multi_modal_data["duplex_context_audio"]["bf16"] == b""
    assert sidecar.get("prior_reply_units") == ([] if with_history else None)
    assert out.extra_fields["reply_meta"][0].get("prior_reply_units") == sidecar.get("prior_reply_units")
