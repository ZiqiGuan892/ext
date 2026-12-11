"""Exercise view selection using actual PCM sample offsets and video presentation times."""

import json
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("per_view", [False, True])
def test_decode_masked_checklist_media(tmp_path, monkeypatch, per_view):
    av = pytest.importorskip("av")
    pytest.importorskip("torch")
    ext = Path(__file__).resolve().parents[2] / "verl_omni_ext_duplex_py_sh_prefill"
    if not ext.is_dir():
        ext = ext.with_name("verl_omni_ext")
    monkeypatch.syspath_prepend(str(ext))
    from data.checklist_dataset import ChecklistOmniDataset, make_checklist_dataloader
    from tools.convert_checklist_views import convert_files
    from data.checklist_schema import convert_row

    rate = 11025
    pcm = np.arange(2 * rate, dtype="<i2")
    with wave.open(str(tmp_path / "track.wav"), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(pcm.tobytes())
    with av.open(str(tmp_path / "track.mp4"), "w") as mp4:
        stream = mp4.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 32, 16, "yuv420p"
        for tick in [4, 8, 12, 14, 16, 19, 20]:
            frame = av.VideoFrame.from_ndarray(np.full((16, 32, 3), tick * 10, dtype=np.uint8), format="rgb24")
            frame.pts, frame.time_base = tick, Fraction(1, 10)
            for packet in stream.encode(frame):
                mp4.mux(packet)
        for packet in stream.encode():
            mp4.mux(packet)

    raw, converted = tmp_path / "source.jsonl", tmp_path / "views.jsonl"
    row = {"hashid": "demo", "batch": "test", "audios": ["track.wav"], "videos": ["track.mp4"],
           "messages": [], "cut": {"t": 0.1}, "checklist": {"timing": [{"params": {"e": 2.3}}]}}
    probed = convert_row(row, media_root=tmp_path, unit_ms=600)["messages"][-1]
    assert probed["units"][0]["inputs"]["video"][0]["start_ms"] == 400
    raw.write_text(json.dumps(row), encoding="utf-8")
    availability = {"demo": {"audio": [[500, 1100], [1350, 1600]], "video": [[500, 1240], [1500, 1950]]}}
    if per_view:
        convert_files([raw], converted)
    else:
        grouped = convert_row(row, media_root=tmp_path, availability=availability["demo"], unit_ms=600)
        converted.write_text(json.dumps(grouped), encoding="utf-8")
    ds = ChecklistOmniDataset(converted, view="video_audio", decode_media=True, media_root=tmp_path,
                              availability=availability, unit_ms=600)
    units = next(iter(make_checklist_dataloader(ds)))[0]["units"]
    assert [(u["start_ms"], u["end_ms"]) for u in units] == [(0, 600), (600, 1200), (1200, 1800), (1800, 2300)]
    assert [u["video"][0]["timestamp_ms"] if "video" in u else None for u in units] == [None, 800, 1600, 1900]
    assert units[1]["video"][0]["rgb"].shape == (16, 32, 3)
    pieces = [p for u in units for p in u.get("audio", [])]
    assert [(p["start_ms"], p["end_ms"]) for p in pieces] == [(500, 600), (600, 1100), (1350, 1600)]
    for piece in pieces:
        begin = (piece["start_ms"] * rate + 999) // 1000
        end = (piece["end_ms"] * rate + 999) // 1000
        assert piece["first_sample"] == begin and piece["sample_rate"] == rate
        np.testing.assert_array_equal(piece["pcm"], pcm[begin:end].astype(np.float32) / 32768)

    if per_view:
        windows = {"demo": {"video": [[400, 590], [1100, 1240], [1970, 2050]]}}
        fine = ChecklistOmniDataset(converted, view="video_audio", unit_ms=320, media_root=tmp_path,
                                    availability=windows, decode_media=True)
        sample, = next(iter(make_checklist_dataloader(fine)))
        vision = [(u["index"], u["video"][0]["timestamp_ms"]) for u in sample["units"] if "video" in u]
        assert vision == [(2, 400), (5, 1200), (7, 2000)]
        audio = [p["pcm"] for u in sample["units"] for p in u.get("audio", [])]
        np.testing.assert_array_equal(np.concatenate(audio), pcm.astype(np.float32) / 32768)

    (tmp_path / "track.mp4").unlink()
    audio_view = ChecklistOmniDataset(converted, view="audio_text", decode_media=True, media_root=tmp_path,
                              availability=availability, unit_ms=600)
    assert all("video" not in u for u in audio_view[0]["units"])
