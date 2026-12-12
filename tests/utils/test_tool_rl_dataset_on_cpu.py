"""Tool events, supervision and audio offsets share the 320 ms recording clock."""

import json
import sys
import types
import wave
from pathlib import Path

import pytest


@pytest.fixture
def tool_data(monkeypatch):
    # Load the data package independently of the deployment's OpenAI/vLLM bootstrap.
    root = Path(__file__).resolve().parents[2]
    ext = root / "verl_omni_ext_duplex_py_sh_prefill"
    package = types.ModuleType("_tool_rl_ext")
    package.__path__ = [str(ext if ext.is_dir() else root / "verl_omni_ext")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    from _tool_rl_ext.data import tool_rl_dataset

    return tool_rl_dataset


def write_split(root):
    audio = root / "user_audios" / "shared.wav"
    audio.parent.mkdir()
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\x01\x00" * (4 * 5120 + 1))
    segments = [
        {"start_time": 0.321, "end_time": 0.321, "text": "", "is_tool_event": True,
         "behavior": "tool_call", "payload": '{"name":"search"}'},
        {"start_time": 0.64, "end_time": 0.64, "text": "", "is_tool_event": True,
         "behavior": "tool_result", "payload": '{"result":"answer"}', "injection": {"announce_at": "immediate"}},
        {"start_time": 0.64, "end_time": 0.8, "text": "TARGET"},
    ]
    split = root / "train"
    split.mkdir()
    for unit in (1, 2, 3):
        row = {"hashid": f"session_c{unit}", "audios": ["user_audios/shared.wav"],
               "cut": {"t": unit * 0.32, "unit": unit}, "rm_context": {"reference": "SECRET"},
               "messages": [{"from": "sys", "value": "allowed tools"}, {"from": "asst", "segments": segments}],
               "checklist": {"rule": {"expected": {"name": None}}}}
        (split / f"case{unit}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
    return split


def test_shared_recording_and_cut_boundary(tmp_path, tool_data):
    ds = tool_data.ToolRLDataset(write_split(tmp_path))
    first, second, third = next(iter(tool_data.make_tool_rl_dataloader(ds, batch_size=3)))
    assert [row["extra_info"]["sample_id"] for row in (first, second, third)] == [
        "session_c1", "session_c2", "session_c3",
    ]
    assert first["raw_prompt"][0]["content"] == "allowed tools"
    assert len(first["raw_prompt"][1]["content"][0]["audio"]) == 3 * 5120 + 1
    assert first["duplex_meta"]["n_units"] == 5
    assert first["duplex_meta"]["prior_reply_units"] == [{"out_text": ""}]
    pre = second["duplex_meta"]
    assert "context_prefill" not in pre
    assert pre["cut_unit"] == 2
    assert pre["audio_fingerprint"]["samples"] == 2 * 5120 + 1
    assert pre["prior_reply_units"][1]["tool_events"][0]["behavior"] == "tool_call"
    assert "TARGET" not in str(pre)
    assert [(e["unit_index"], e["live_unit_index"]) for e in pre["live_tool_results"]] == [(2, 0)]
    assert third["duplex_meta"]["prior_reply_units"][2]["tool_events"][0]["behavior"] == "tool_result"
    assert third["duplex_meta"]["live_tool_results"] == []
    assert "SECRET" not in str(second["duplex_meta"])
    assert second["reward_model"]["ground_truth"]["rm_context"]["reference"] == "SECRET"


def test_s2_whole_reply_and_tool_events(tool_data):
    import numpy as np

    pcm = np.arange(20 * 5120, dtype=np.float32)
    messages = [
        {"from": "user", "segments": [{"start_time": 0, "end_time": 3.6}]},
        {"from": "asst", "segments": [
            {"start_time": 3.7, "end_time": 5.22, "text": "好，我查下年份。"},
            {"start_time": 5.441, "end_time": 5.491, "is_tool_event": True, "behavior": "tool_call"},
            {"start_time": 5.761, "end_time": 5.761, "is_tool_event": True, "behavior": "tool_result"},
            {"start_time": 6.12, "end_time": 17.58, "text": "FUTURE"},
        ]},
    ]
    turns, replies, live = tool_data._history_and_results(messages, pcm, 19, 20)
    turn, = turns
    assert turn["role"] == "assistant"
    np.testing.assert_array_equal(turn["audio"], pcm[:57600])
    assert turn["text"] == "好，我查下年份。"
    assert turn["text_unit_index"] == 16
    assert [(i, u["out_text"]) for i, u in enumerate(replies) if u["out_text"]] == [(16, turn["text"])]
    assert [(e["unit_index"], e["behavior"]) for e in turn["tool_events"]] == [
        (17, "tool_call"), (18, "tool_result"),
    ]
    assert live == []


def test_exclusive_end_and_crossing_cut(tool_data):
    import numpy as np

    pcm = np.arange(5 * 5120, dtype=np.float32)
    messages = [
        {"from": "asst", "segments": [
            {"start_time": 0.02, "end_time": 0.64, "text": "完整的一句"},
            {"start_time": 0.64, "end_time": 0.7, "text": "第一段"},
            {"start_time": 0.7, "end_time": 0.96, "text": "第二段"},
            {"start_time": 0.9, "end_time": 1.1, "text": "未讲完"},
        ]},
        {"from": "user", "segments": [{"start_time": 0.95, "end_time": 1.2}]},
    ]
    turns, replies, _ = tool_data._history_and_results(messages, pcm, 3, 5)
    assert [u["out_text"] for u in replies] == ["", "完整的一句", "第一段第二段"]
    assert [t["text"] for t in turns if "text" in t] == ["完整的一句", "第一段", "第二段"]
    np.testing.assert_array_equal(turns[-1]["audio"], pcm[15200:15360])
    assert turns[-1]["role"] == "user"


def test_reject_inconsistent_cut_with_source_location(tmp_path, tool_data):
    split = write_split(tmp_path)
    manifest = split / "case1.jsonl"
    row = json.loads(manifest.read_text())
    row["cut"]["unit"] = 2
    manifest.write_text(json.dumps(row))
    with pytest.raises(ValueError, match=r"case1\.jsonl:1: inconsistent 320 ms cut"):
        tool_data.ToolRLDataset(split)[0]
