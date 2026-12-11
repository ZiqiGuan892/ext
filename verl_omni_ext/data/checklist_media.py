"""Read selected checklist media intervals on the original recording clock (milliseconds)."""

from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction
from math import ceil, floor
from pathlib import Path
import wave


def _open_video(path):
    try:
        import av
    except ImportError as exc:
        raise ImportError("Reading checklist video requires PyAV (pip install av)") from exc
    return av.open(str(path))


def _video_track(container, path):
    if not container.streams.video:
        raise ValueError(f"No video track in {path}")
    return container.streams.video[0]


def media_bounds_ms(path: Path) -> tuple[int, int]:
    """Outer track bounds on the presentation clock; retain late starts and round outwards."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wav:
            return 0, ceil(Fraction(wav.getnframes() * 1000, wav.getframerate()))
    with _open_video(path) as container:
        track = _video_track(container, path)
        if track.duration is None or track.time_base is None:
            raise ValueError(f"No video track duration in {path}; convert using explicit intervals without probing")
        start = track.start_time or 0
        scale = track.time_base * 1000
        return max(0, floor(start * scale)), max(0, ceil((start + track.duration) * scale))


def _pcm_mono(raw, sample_width, channels):
    import numpy as np

    if sample_width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        words = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        signed = (words ^ 0x800000) - 0x800000
    elif sample_width == 1:
        signed = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128
    else:
        signed = np.frombuffer(raw, dtype={2: "<i2", 4: "<i4"}[sample_width])
    samples = signed.astype(np.float32) / np.float32(1 << (8 * sample_width - 1))
    return samples if channels == 1 else samples.reshape(-1, channels).mean(axis=1)


def _read_audio(path, requests, result):
    with wave.open(str(path), "rb") as wav:
        rate, channels = wav.getframerate(), wav.getnchannels()
        width, length = wav.getsampwidth(), wav.getnframes()
        if wav.getcomptype() != "NONE" or width not in (1, 2, 3, 4):
            raise ValueError(f"Expected uncompressed PCM WAV in {path}")
        for index, ref in requests:
            # Sample j belongs to [start, end) iff start <= j/rate < end.
            begin = (ref["start_ms"] * rate + 999) // 1000
            end = min(length, (ref["end_ms"] * rate + 999) // 1000)
            if begin >= end:
                continue
            wav.setpos(begin)
            raw = wav.readframes(end - begin)
            if len(raw) != (end - begin) * width * channels:
                raise ValueError(f"Truncated PCM WAV in {path} at sample {begin}")
            piece = dict(ref, first_sample=begin, sample_rate=rate, pcm=_pcm_mono(raw, width, channels))
            result[index].setdefault("audio", []).append(piece)


def _video_frames(path, requests):
    """Yield the last presented frame in the allowed intervals of each unit."""
    ordered = sorted(requests, key=lambda item: item[1]["start_ms"])
    starts = [ref["start_ms"] for _, ref in ordered]
    end = ordered[-1][1]["end_ms"]
    candidate = None
    with _open_video(path) as container:
        for frame in container.decode(_video_track(container, path)):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Video frame lacks a presentation time in {path}")
            stamp = frame.pts * frame.time_base * 1000
            if stamp >= end:
                break
            pos = bisect_right(starts, stamp) - 1
            if pos < 0:
                continue
            index, ref = ordered[pos]
            if stamp >= ref["end_ms"]:
                continue
            if candidate is not None and index != candidate[0]:
                yield candidate
            candidate = index, ref, stamp, frame
        if candidate is not None:
            yield candidate


def decode_units(units, media_root: Path, *, video_unit_ms=None):
    """Return selected units with PCM samples and at most one timestamped RGB frame each.

    A video reference can cover earlier audio units in the same visual window.
    Deliver its last frame on the unit that closes the window. Absence of
    a selected sample/frame leaves the modality absent. WAV clips retain their
    source sample rate. Each distinct requested file is opened once per call.
    """
    result = []
    files = {"audio": defaultdict(list), "video": defaultdict(list)}
    for index, unit in enumerate(units):
        result.append({key: [] if key in files else value for key, value in unit.items()})
        for modality, tracks in files.items():
            for ref in unit.get(modality, ()):
                start = unit["start_ms"]
                if modality == "video" and video_unit_ms is not None:
                    start = start // video_unit_ms * video_unit_ms
                    if unit["end_ms"] != min(start + video_unit_ms, units[-1]["end_ms"]):
                        raise ValueError(f"video assigned before its window closes at unit {unit['index']}")
                if not start <= ref["start_ms"] < ref["end_ms"] <= unit["end_ms"]:
                    raise ValueError(f"{modality} interval outside unit {unit['index']}: {ref}")
                tracks[Path(media_root) / ref["path"]].append((index, ref))
    for path, requests in files["audio"].items():
        _read_audio(path, requests, result)
    for path, requests in files["video"].items():
        for index, ref, stamp, frame in _video_frames(path, requests):
            current = result[index].get("video")
            if not current or float(stamp) > current[0]["timestamp_ms"]:
                result[index]["video"] = [dict(ref, timestamp_ms=float(stamp), rgb=frame.to_ndarray(format="rgb24"))]
    # Retain the selected view's vision/audio/text ordering even though each
    # source is decoded in its own pass. Empty media intervals stay absent.
    return [{key: value for key, value in unit.items() if key not in files or value} for unit in result]
