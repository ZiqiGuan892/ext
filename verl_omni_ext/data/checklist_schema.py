"""Build seven modality views on the checklist's original recording clock (milliseconds)."""

import math
from pathlib import Path


SCHEMA = "checklist_omni_views_v1"
VIEWS = {
    "text": ("text",),
    "audio": ("audio",),
    "video": ("video",),
    "audio_text": ("audio", "text"),
    "video_text": ("video", "text"),
    "video_audio": ("video", "audio"),
    "video_audio_text": ("video", "audio", "text"),
}


def _ms(seconds):
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"invalid checklist time in seconds: {seconds!r}")
    return round(seconds * 1000)


def _intervals(raw):
    """Validate original-clock intervals, merging overlapping or adjacent availability."""
    if not isinstance(raw, list):
        raise ValueError("availability must be a list of [start_ms, end_ms] intervals")
    intervals = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"invalid availability interval: {item!r}")
        start, end = item
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError(f"expected integer milliseconds with 0 <= start < end: {item!r}")
        intervals.append((start, end))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _annotations(row):
    messages = row["messages"]
    if not isinstance(messages, list):
        raise ValueError("expected a checklist messages list")
    horizon = _ms(row["cut"]["t"])
    for rule in row["checklist"]["timing"]:
        horizon = max(horizon, _ms(rule["params"]["e"]))
    events = []
    for msg in messages:
        role = msg["from"]
        if role == "sys":
            continue
        if role not in ("user", "asst"):
            raise ValueError(f"unexpected source message role {role!r}; expected an unconverted checklist")
        for segment in msg["segments"]:
            start, end = _ms(segment["start_time"]), _ms(segment["end_time"])
            if end <= start:
                raise ValueError(f"invalid {role} segment [{start}, {end}) ms")
            horizon = max(horizon, end)
            if role == "user":
                speaker, text = segment["speaker"], segment["text"]
                if speaker not in ("user", "peer") or not isinstance(text, str):
                    raise ValueError("expected a user-side transcript with speaker=user or peer")
                if text.strip():
                    events.append(dict(start_ms=start, end_ms=end, speaker=speaker, text=text))
    return horizon, sorted(events, key=lambda event: event["end_ms"])


def _media_tracks(row, media_root):
    tracks = {}
    for modality, field in (("audio", "audios"), ("video", "videos")):
        paths = row[field]
        if not isinstance(paths, list) or len(paths) > 1:
            raise ValueError(f"{field} must contain at most one original-clock track; got {paths!r}")
        if paths:
            path = paths[0]
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"invalid {field} path: {path!r}")
            bounds = None
            if media_root is not None:
                from .checklist_media import media_bounds_ms

                bounds = media_bounds_ms(Path(media_root) / path)
            tracks[modality] = (path, bounds)
    return tracks


def convert_row(row, *, unit_ms=960, media_root=None, availability=None):
    """Append a derived message. All times refer to the source recording; gaps consume time.

    availability optionally maps modalities to lists of half-open intervals in ms.
    Explicit [] disables a track everywhere. Without media_root, media ranges without
    overrides use the annotated horizon and remain unverified manifest references.
    """
    if type(unit_ms) is not int or unit_ms <= 0:
        raise ValueError("unit_ms must be a positive integer")
    if not isinstance(row["hashid"], str) or not row["hashid"]:
        raise ValueError("expected a nonempty sample hashid")
    if "batch" not in row:
        raise ValueError("expected the checklist batch field")
    availability = {} if availability is None else availability
    if not isinstance(availability, dict) or set(availability) - {"text", "audio", "video"}:
        raise ValueError("availability keys must be text, audio, or video")
    ranges = {key: _intervals(value) for key, value in availability.items()}
    horizon, events = _annotations(row)
    tracks = _media_tracks(row, media_root)
    for key in ("audio", "video"):
        if key not in tracks and ranges.get(key):
            raise ValueError(f"{key} availability specified without a {key} path")
    for modality, (_, bounds) in tracks.items():
        if bounds is not None:
            if any(a < bounds[0] or b > bounds[1] for a, b in ranges.get(modality, ())):
                raise ValueError(f"{modality} availability outside measured track bounds {bounds} ms")
            horizon = max(horizon, bounds[1])
    for spans in ranges.values():
        if spans:
            horizon = max(horizon, spans[-1][1])
    if horizon <= 0:
        raise ValueError("cannot infer a positive recording horizon")

    units = [
        dict(index=i, start_ms=start, end_ms=min(start + unit_ms, horizon), inputs={})
        for i, start in enumerate(range(0, horizon, unit_ms))
    ]
    coverage_source = {}
    for modality, (path, bounds) in tracks.items():
        if modality in ranges:
            coverage_source[modality] = "explicit_intervals"
        else:
            coverage_source[modality] = "annotation_horizon" if bounds is None else "media_track_bounds"
        for begin, end in ranges.get(modality, [bounds if bounds is not None else (0, horizon)]):
            if begin == end:
                continue
            for i in range(begin // unit_ms, (end - 1) // unit_ms + 1):
                unit = units[i]
                part = dict(path=path, start_ms=max(unit["start_ms"], begin), end_ms=min(unit["end_ms"], end))
                unit["inputs"].setdefault(modality, []).append(part)

    for event in events:
        start, end = event["start_ms"], event["end_ms"]
        # The checklist supplies only a segment-level user/peer transcript.
        # Never release an entire sentence early or expose words hidden by a gap.
        if "text" in ranges and not any(a <= start and end <= b for a, b in ranges["text"]):
            continue
        units[(end - 1) // unit_ms]["inputs"].setdefault("text", []).append(event)

    for unit in units:
        unit["views"] = {
            name: [modality for modality in allowed if modality in unit["inputs"]]
            for name, allowed in VIEWS.items()
        }
    derived = dict(
        schema=SCHEMA, unit_ms=unit_ms, end_ms=horizon, media_coverage_source=coverage_source, units=units
    )
    return {**row, "messages": [*row["messages"], {"from": "omni_units", **derived}]}
