"""Regression tests for the seven checklist views, without Ray or model weights."""

import copy
import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest


EXT = Path(__file__).resolve().parents[2] / "verl_omni_ext_duplex_py_sh_prefill"
if not EXT.is_dir():
    EXT = EXT.with_name("verl_omni_ext")
ALL_VIEWS = ("text", "audio", "video", "audio_text", "video_text", "video_audio", "video_audio_text")
CLOCK_KEYS = {"index", "start_ms", "end_ms"}


def source_row():
    def segment(speaker, start, end, text):
        return {"speaker": speaker, "start_time": start, "end_time": end, "text": text}

    return {
        "hashid": "clock-example",
        "batch": "pilot",
        "audios": ["track.wav"],
        "videos": ["track.mp4"],
        "asst_audios": [],
        "messages": [
            {"from": "sys", "value": "Streaming Omni Conversation."},
            {"from": "user", "segments": [
                segment("user", 0.3, 0.96, "boundary"),
                segment("peer", 19.5, 20.1, "all three"),
                segment("user", 29.7, 30.1, "crosses text cutoff"),
            ]},
            {"from": "asst", "segments": [segment("asst", 31, 32, "reference answer")]},
        ],
        "cut": {"t": 20.5, "expected_action": "stop_steer"},
        "checklist": {"timing": [{"params": {"s": 20.5, "e": 50}}], "llm": {"essential": []}},
    }


@pytest.fixture
def convert(monkeypatch):
    monkeypatch.syspath_prepend(str(EXT))
    from data.checklist_schema import convert_row

    return convert_row


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_clock_intersections_and_causal_transcripts(convert):
    row = source_row()
    original = copy.deepcopy(row)
    data = convert(
        row, availability={"text": [[0, 30000]], "audio": [[10000, 40000]], "video": [[20000, 50000]]}
    )
    assert row == original
    assert data["messages"][:-1] == original["messages"]
    timeline = data["messages"][-1]
    assert timeline["from"] == "omni_units"
    units = timeline["units"]
    assert (len(units), units[-1]["end_ms"]) == (53, 50000)
    # One transcript released at 960 ms, the other at 20.1 s. No earlier copies.
    assert [(u["index"], t["speaker"], t["text"]) for u in units for t in u["inputs"].get("text", [])] == [
        (0, "user", "boundary"), (20, "peer", "all three")
    ]
    assert units[10]["inputs"]["audio"] == [{"path": "track.wav", "start_ms": 10000, "end_ms": 10560}]
    assert units[20]["inputs"]["video"] == [{"path": "track.mp4", "start_ms": 20000, "end_ms": 20160}]
    assert units[20]["views"]["video_audio_text"] == ["video", "audio", "text"]
    assert units[20]["views"]["audio_text"] == ["audio", "text"]
    assert units[-1]["views"]["audio_text"] == []
    for u in units:
        assert set(u["views"]) == set(ALL_VIEWS)
        for view in ALL_VIEWS:
            assert u["views"][view] == [m for m in view.split("_") if m in u["inputs"]]


def test_disjoint_slices_keep_gaps_and_extend_past_scoring_window(convert):
    row = source_row()
    timeline = convert(row, availability={
        "video": [], "text": [], "audio": [[10, 30], [920, 1000], [52000, 52500]]
    })["messages"][-1]
    units = timeline["units"]
    assert timeline["end_ms"] == 52500
    assert [(s["start_ms"], s["end_ms"]) for s in units[0]["inputs"]["audio"]] == [(10, 30), (920, 960)]
    assert units[1]["inputs"]["audio"][0]["end_ms"] == 1000
    assert units[2]["views"]["video_audio_text"] == []
    assert all("text" not in u["inputs"] and "video" not in u["inputs"] for u in units)


def test_convert_pilots_via_cli(tmp_path):
    sources = sorted(EXT.glob("checklist_pilot_*_10.jsonl"))
    published = EXT / "checklist_views_30.jsonl"
    if not sources:
        # The release keeps the original messages in the converted manifest.
        # Exercise the same conversion in a checkout containing only this file.
        rows = [json.loads(line) for line in published.read_bytes().splitlines()]
        source = tmp_path / "pilots.jsonl"
        for row in rows:
            assert row["messages"].pop()["from"] == "omni_units"
        write_rows(source, rows)
        sources = [source]
    destination = tmp_path / "views.jsonl"
    command = [sys.executable, str(EXT / "tools/convert_checklist_views.py"),
               "--input", *map(str, sources), "--output", str(destination)]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    if published.is_file():
        assert destination.read_bytes().splitlines() == published.read_bytes().splitlines()
    rows = [json.loads(line) for line in destination.read_bytes().splitlines()]
    assert len({r["hashid"] for r in rows}) == len(rows) == 30
    for row in rows:
        timeline = row["messages"][-1]
        units = timeline["units"]
        assert units[0]["start_ms"] == 0 and units[-1]["end_ms"] >= 1000 * row["cut"]["t"]
        expected = [g["text"] for m in row["messages"][:-1] if m["from"] == "user" for g in m["segments"]]
        assert sorted(t["text"] for u in units for t in u["inputs"].get("text", [])) == sorted(expected)


def test_loader_isolates_views_and_batches_ragged_episodes(convert, tmp_path):
    pytest.importorskip("torch")
    from data.checklist_dataset import ChecklistOmniDataset, make_checklist_dataloader

    long = source_row()
    short = {**long, "hashid": "short", "messages": [], "cut": {"t": 0},
             "checklist": {"timing": [{"params": {"s": 0, "e": .2}}]}}
    path = tmp_path / "ragged.jsonl"
    write_rows(path, [convert(long), convert(short)])
    dataset = ChecklistOmniDataset(path)
    assert len(dataset) == 14
    for i, view in enumerate(ALL_VIEWS):
        sample = dataset[i]
        assert (sample["hashid"], sample["view"]) == (long["hashid"], view)
        assert sample["target"] == {"cut": long["cut"], "checklist": long["checklist"]}
        for unit in sample["units"]:
            assert set(unit) - CLOCK_KEYS <= set(view.split("_"))
    text = ChecklistOmniDataset(path, view="text")
    batch, = make_checklist_dataloader(text, batch_size=2, shuffle=False)
    assert [s["hashid"] for s in batch] == ["clock-example", "short"]
    assert [len(s["units"]) for s in batch] == [53, 1]
    assert set(batch[1]["units"][0]) == CLOCK_KEYS
    assert "reference answer" not in json.dumps(batch[0]["units"])


def test_decode_audio_view_never_opens_missing_video(convert, tmp_path):
    pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from data.checklist_dataset import ChecklistOmniDataset

    samples = np.arange(2000, dtype="<i2")
    with wave.open(str(tmp_path / "track.wav"), "wb") as wav:
        wav.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())
    path = tmp_path / "decode.jsonl"
    write_rows(path, [convert(source_row(), availability={"audio": [[950, 975]], "video": [[0, 2000]]})])
    units = ChecklistOmniDataset(path, view="audio", media_root=tmp_path, decode_media=True)[0]["units"]
    assert set(units[2]) == CLOCK_KEYS
    slices = [s for u in units for s in u.get("audio", [])]
    assert [s["sample_rate"] for s in slices] == [1000, 1000]
    assert [s["first_sample"] for s in slices] == [950, 960]
    np.testing.assert_allclose(np.concatenate([s["pcm"] for s in slices]), samples[950:975] / 32768)
