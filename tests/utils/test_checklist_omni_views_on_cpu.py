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


def test_clock_intersections_and_character_availability(convert):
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
    assert timeline["text_alignment"] == "segment_end"
    # At the text cutoff retain only complete characters inside the available interval.
    assert [(u["index"], t["speaker"], t["text"]) for u in units for t in u["inputs"].get("text", [])] == [
        (0, "user", "boundary"), (20, "peer", "all three"),
        (31, "user", "crosses text c"),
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


def test_whole_segment_arrives_in_its_last_overlapping_unit(convert):
    row = source_row()
    row["messages"][1]["segments"] = [
        dict(speaker="user", start_time=47.5, end_time=49.0, text="停，不用念了，"),
        dict(speaker="peer", start_time=48.0, end_time=48.96, text="A1"),
    ]
    units = convert(row)["messages"][-1]["units"]
    assert [[(t["speaker"], t["text"]) for t in u["inputs"].get("text", [])] for u in units[49:52]] == [
        [], [("peer", "A1")], [("user", "停，不用念了，")],
    ]
    assert units[51]["inputs"]["text"][0]["start_ms"] == 47500
    assert units[51]["inputs"]["text"][0]["end_ms"] == 49000


def test_gap_inside_one_unit_does_not_join_separate_fragments(convert):
    row = source_row()
    row["messages"][1]["segments"] = [dict(speaker="peer", start_time=0, end_time=.8, text="abcd")]
    unit = convert(row, availability={"text": [[0, 300], [400, 800]]})["messages"][-1]["units"][0]
    assert [(p["text"], p["start_ms"], p["end_ms"]) for p in unit["inputs"]["text"]] == [
        ("a", 0, 200), ("cd", 400, 800),
    ]


@pytest.mark.parametrize(("horizon", "last"), [(2.24, 6), (2.56, 7), (2.88, 8)])
def test_320ms_dataset_delivers_completed_segments_and_visual_windows(convert, tmp_path, horizon, last):
    from data.checklist_dataset import ChecklistOmniDataset, make_checklist_dataloader
    from data.checklist_schema import iter_view_rows

    row = source_row()
    row["messages"][1]["segments"] = [
        dict(speaker="user", start_time=.12, end_time=.96, text="第一句"),
        dict(speaker="peer", start_time=.95, end_time=1.55, text="第二句"),
        dict(speaker="user", start_time=1.3, end_time=1.6, text="第三句"),
    ]
    row["messages"][2]["segments"] = [dict(start_time=.1, end_time=.64, text="历史回复")]
    row["cut"]["t"] = 2.1
    row["checklist"]["timing"][0]["params"] = {"s": 2.1, "e": horizon}
    path = tmp_path / "views.jsonl"
    write_rows(path, iter_view_rows(row))
    # Both windows have observations earlier than the 320 ms slot that emits them.
    available = {"clock-example": {"video": [[10, 80], [400, 570], [980, 1050], [2000, 2100]]}}
    small = ChecklistOmniDataset(path, unit_ms=320, availability=available)
    large = ChecklistOmniDataset(path, unit_ms=960, availability=available)
    samples, = make_checklist_dataloader(small, batch_size=7)
    for index, sample in enumerate(samples):
        view = sample["view"].split("_")
        units = sample["units"]
        assert [u["start_ms"] for u in units] == list(range(0, round(horizon * 1000), 320))
        assert all(set(u) - CLOCK_KEYS <= set(view) for u in units)
        assert [key for key in units[2] if key not in CLOCK_KEYS] == [
            key for key in ("audio", "video", "text") if key in view
        ]
        if "audio" in view:
            assert all([(s["start_ms"], s["end_ms"]) for s in u["audio"]] ==
                       [(u["start_ms"], u["end_ms"])] for u in units)
        if "video" in view:
            assert [u["index"] for u in units if "video" in u] == [2, 5, last]
            assert [u["video"] for u in units if "video" in u] == [
                u["video"] for u in large[index]["units"] if "video" in u
            ]
        if "text" in view:
            assert [(u["index"], t["text"]) for u in units for t in u.get("text", [])] == [
                (2, "第一句"), (4, "第二句"), (4, "第三句"),
            ]
        prior = sample["context_prefill"]["prior_units"]
        live = sample["context_prefill"]["live_units"]
        assert [u["index"] for u in prior + live] == list(range(len(units)))
        assert [(u["index"], u["out_text"]) for u in prior if u["out_text"]] == (
            [(1, "历史回复")] if "text" in view else []
        )


def test_prefill_uses_only_spoken_history_and_keeps_the_target_utterance(convert, tmp_path):
    pytest.importorskip("torch")
    from data.checklist_dataset import ChecklistOmniDataset, make_checklist_dataloader

    row = source_row()
    row["cut"]["t"] = 5.9
    row["messages"][1]["segments"] = [
        dict(speaker="peer", start_time=0.0, end_time=0.7, text="peer"),
        dict(speaker="user", start_time=2.2, end_time=6.4, text="target utterance"),
    ]
    # The target starts mid-utterance. B800 keeps the whole utterance live, moving
    # the boundary to 1.920 s and leaving four causal live units before 5.9 s.
    row["messages"][2]["segments"] = [
        dict(speaker="asst", start_time=0.0, end_time=0.4, text="甲"),
        dict(speaker="asst", start_time=1.0, end_time=3.0, text="乙丙丁未播",
             chars=[dict(c="乙", start=1.0, end=1.92), dict(c="丙", start=1.92, end=2.3)]),
        dict(speaker="asst", start_time=1.8, end_time=2.1, text="无逐字时间"),
        dict(speaker="asst", start_time=6.0, end_time=6.3, text="将来"),
    ]
    data = convert(row)
    clock = data["messages"][-1]["context_prefill"]
    assert (clock["episode_offset_ms"], clock["shared_prefix_units"], clock["target_live_ms"]) == (1920, 4, 3980)
    assert clock["prior_turn_spans"] == [
        dict(role="user", speaker="peer", start_time=0.0, end_time=0.7),
        dict(role="assistant", start_time=0.0, end_time=0.4, text="甲"),
        dict(role="assistant", start_time=1.0, end_time=1.92, text="乙"),
    ]
    path = tmp_path / "prefill.jsonl"
    write_rows(path, [data])
    samples, = make_checklist_dataloader(ChecklistOmniDataset(path), batch_size=7)
    for sample in samples:
        p = sample["context_prefill"]
        past, live = p["prior_units"], p["live_units"]
        assert [u["index"] for u in past + live] == [u["index"] for u in sample["units"]]
        assert "".join(u["out_text"] for u in past) == "甲乙"
        assert all("out_text" not in u for u in live)
        assert (past[-1]["end_ms"], live[0]["start_ms"], live[0]["live_start_ms"]) == (1920, 1920, 0)
        assert live[4]["live_end_ms"] >= p["target_live_ms"]
        for u in past + live:
            assert {m for m in ("audio", "video", "text") if m in u} <= set(sample["view"].split("_"))
        assert "未播" not in json.dumps(p, ensure_ascii=False)

    del data["messages"][-1]["context_prefill"]
    write_rows(path, [data])
    assert ChecklistOmniDataset(path)[0]["context_prefill"] == samples[0]["context_prefill"]


@pytest.mark.parametrize(("onset_ms", "offset_ms", "prefix"), [
    (0, 0, 0), (1039, 0, 0), (1040, 0, 1), (2959, 960, 1), (2960, 1920, 1),
])
def test_prefill_at_lookahead_boundary(convert, onset_ms, offset_ms, prefix):
    row = source_row()
    row["messages"] = []
    row["cut"]["t"] = onset_ms / 1000
    p = convert(row)["messages"][-1]["context_prefill"]
    assert (p["episode_offset_ms"], p["shared_prefix_units"]) == (offset_ms, prefix)
    assert len(p["prior_reply_units"]) * 960 == offset_ms


def test_legacy_grouped_dataset_recovers_missing_prefill(convert, tmp_path):
    from data.checklist_dataset import ChecklistOmniDataset

    row = source_row()
    # The second character finishes 0.2 ms past the 19 s live boundary.
    row["messages"][2]["segments"] = [
        dict(speaker="asst", start_time=18.1, end_time=19.5, text="甲乙",
             chars=[dict(c="甲", start=18.1, end=18.5), dict(c="乙", start=18.5, end=19.0002)]),
    ]
    raw = convert(row, unit_ms=1000, availability={"video": [], "audio": [[100, 900], [1700, 2800]]})
    assert raw["messages"][-1]["context_prefill"]["prior_turn_spans"][-1]["text"] == "甲"
    old = copy.deepcopy(raw)
    del old["messages"][-1]["context_prefill"]
    src = tmp_path / "old.jsonl"
    write_rows(src, [old])
    sample = ChecklistOmniDataset(src, view="audio")[0]
    expected = raw["messages"][-1]["context_prefill"]["prior_reply_units"]
    assert [u["out_text"] for u in sample["context_prefill"]["prior_units"]] == [u["out_text"] for u in expected]
    assert sample["units"][0]["audio"][0]["start_ms"] == 100
    with pytest.raises(ValueError, match="stored clock is 1000 ms"):
        ChecklistOmniDataset(src, unit_ms=320)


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


def test_convert_pilots_via_cli(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXT))

    sources = sorted(EXT.glob("checklist_pilot_*_10.jsonl"))
    published = EXT / "checklist_views_30.jsonl"
    if published.is_file():
        # Some checkouts include only a subset of the original pilots. Use those
        # raw rows when available and recover the others from the release.
        original = {}
        for source in sources:
            for line in source.read_bytes().splitlines():
                row = json.loads(line)
                assert row["hashid"] not in original
                original[row["hashid"]] = row
        rows = []
        for line in published.read_bytes().splitlines():
            row = json.loads(line)
            assert row["messages"].pop()["from"] == "omni_units"
            rows.append(original.pop(row["hashid"], row))
        assert not original
        source = tmp_path / "pilots.jsonl"
        write_rows(source, rows)
        sources = [source]
    destination = tmp_path / "views.jsonl"
    command = [sys.executable, str(EXT / "tools/convert_checklist_views.py"),
               "--input", *map(str, sources), "--output", str(destination)]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    if published.is_file():
        assert destination.read_bytes().splitlines() == (EXT / "checklist_views_210.jsonl").read_bytes().splitlines()
    rows = [json.loads(line) for line in destination.read_bytes().splitlines()]
    assert len({r["sample_id"] for r in rows}) == len(rows) == 210
    from data.checklist_schema import convert_row
    for row in rows:
        if row["view"] != "video_audio_text":
            continue
        timeline = convert_row(row)["messages"][-1]
        units = timeline["units"]
        p = timeline["context_prefill"]
        assert len(p["prior_reply_units"]) * 960 == p["episode_offset_ms"]
        assert p["shared_prefix_units"] == 1
        assert 1040 <= p["target_live_ms"] < 2000
        assert all(s["end_time"] * 1000 <= p["episode_offset_ms"] + 1e-6 for s in p["prior_turn_spans"])
        if row["hashid"] == "turn_taking_v2_b088_p02_19":
            assert p["episode_offset_ms"] == 46080 and p["target_live_ms"] == 1420
            assert p["prior_turn_spans"][-1]["text"] == "底部有红"
        assert units[0]["start_ms"] == 0 and units[-1]["end_ms"] >= 1000 * row["cut"]["t"]
        by_segment = {}
        for u in units:
            for t in u["inputs"].get("text", []):
                key = (t["message_index"], t["segment_index"])
                by_segment.setdefault(key, []).append((u["index"], t["speaker"], t["text"]))
        for mi, msg in enumerate(row["messages"]):
            if msg["from"] != "user":
                continue
            for si, segment in enumerate(msg["segments"]):
                actual = by_segment.pop((mi, si), [])
                last_unit = (round(segment["end_time"] * 1000) - 1) // timeline["unit_ms"]
                expected = [(last_unit, segment["speaker"], segment["text"])] if segment["text"].strip() else []
                assert actual == expected
        assert not by_segment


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


def test_materialized_release_matches_all_online_views(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(EXT))
    from data.checklist_dataset import ChecklistOmniDataset, make_checklist_dataloader
    from tools.convert_checklist_views import convert_files

    source = EXT / "checklist_views_30.jsonl"
    release = EXT / "checklist_views_210.jsonl"
    rebuilt = tmp_path / "offline.jsonl"
    assert convert_files([source], rebuilt) == (30, 210)
    assert rebuilt.read_bytes().splitlines() == release.read_bytes().splitlines()

    # Rebuild the grouped reference from source. The published v1 timeline
    # otherwise retains its historical character-onset allocation on read.
    from data.checklist_schema import convert_row
    grouped = tmp_path / "grouped.jsonl"
    sources = [json.loads(line) for line in source.read_bytes().splitlines()]
    for row in sources:
        row["messages"].pop()
    write_rows(grouped, [convert_row(row) for row in sources])
    old = ChecklistOmniDataset(grouped)
    offline = ChecklistOmniDataset(release)
    assert len(old) == len(offline) == 210
    rows = [json.loads(line) for line in release.read_bytes().splitlines()]
    samples = [s for batch in make_checklist_dataloader(offline, batch_size=16) for s in batch]
    assert len(rows) == len(samples) == len({row["sample_id"] for row in rows}) == 210
    for index, (row, sample) in enumerate(zip(rows, samples, strict=True)):
        reference = old[index]
        modalities = set(row["view"].split("_"))
        disallowed = set()
        if "audio" not in modalities:
            disallowed.update(("audio", "audios", "asst_audios"))
        if "video" not in modalities:
            disallowed.update(("video", "videos"))
        if "text" not in modalities:
            disallowed.update(("text", "chars"))
            for unit in reference["context_prefill"]["prior_units"]:
                unit["out_text"] = ""
        assert sample == reference
        assert (row["sample_id"], row["view"]) == (sample["sample_id"], sample["view"])
        assert disallowed.isdisjoint(row)
        assert all(msg["from"] in ("sys", "user", "asst") for msg in row["messages"])
        assert not ({"units", "context_prefill", "prior_units", "live_units"} & row.keys())
        for msg in row["messages"]:
            assert disallowed.isdisjoint(msg)
            for segment in msg.get("segments", ()):
                assert disallowed.isdisjoint(segment)
        assert all(set(u) - CLOCK_KEYS <= set(sample["view"].split("_")) for u in sample["units"])
    for view in ALL_VIEWS:
        selected = ChecklistOmniDataset(release, view=view)
        assert len(selected) == 30
        assert [s["sample_id"] for s in selected] == [s["sample_id"] for s in samples if s["view"] == view]
