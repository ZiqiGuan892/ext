"""Build seven modality views on the checklist's original recording clock (milliseconds)."""

import math
from pathlib import Path

if "." in __package__:
    from ..transform import weighted_char_spans
else:  # Standalone checklist conversion with the ext directory on sys.path.
    from transform import weighted_char_spans

SCHEMA = "checklist_omni_views_v1"
VIEW_SCHEMA = "checklist_omni_view_v1"
RAW_VIEW_SCHEMA = "checklist_raw_view_v1"
VIEWS = {
    "text": ("text",),
    "audio": ("audio",),
    "video": ("video",),
    "audio_text": ("audio", "text"),
    "video_text": ("video", "text"),
    "video_audio": ("video", "audio"),
    "video_audio_text": ("video", "audio", "text"),
}


def _unit_modalities(view, unit_ms):
    if unit_ms == 320:
        return tuple(name for name in ("audio", "video", "text") if name in VIEWS[view])
    return VIEWS[view]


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


def _annotations(row, with_text):
    messages = row["messages"]
    if not isinstance(messages, list):
        raise ValueError("expected a checklist messages list")
    horizon = _ms(row["cut"]["t"])
    for rule in row["checklist"]["timing"]:
        horizon = max(horizon, _ms(rule["params"]["e"]))
    events = []
    for message_index, msg in enumerate(messages):
        role = msg["from"]
        if role == "sys":
            continue
        if role not in ("user", "asst"):
            raise ValueError(f"unexpected source message role {role!r}; expected an unconverted checklist")
        for segment_index, segment in enumerate(msg["segments"]):
            start, end = _ms(segment["start_time"]), _ms(segment["end_time"])
            if end <= start:
                raise ValueError(f"invalid {role} segment [{start}, {end}) ms")
            horizon = max(horizon, end)
            if role == "user" and with_text:
                speaker, text = segment["speaker"], segment["text"]
                if speaker not in ("user", "peer") or not isinstance(text, str):
                    raise ValueError("expected a user-side transcript with speaker=user or peer")
                if text.strip():
                    events.append(dict(
                        start_ms=start, end_ms=end, speaker=speaker, text=text,
                        message_index=message_index, segment_index=segment_index,
                    ))
    return horizon, events


def _add_unit_text(units, events, unit_ms, available):
    """Deliver a transcript at segment end. Optional masks still hide unavailable characters."""
    for event in events:
        inputs = units[(event["end_ms"] - 1) // unit_ms]["inputs"]
        if available is None:
            inputs.setdefault("text", []).append(event)
            continue
        fragment = None
        for ch, onset, end in weighted_char_spans(
            event["text"], event["start_ms"] / 1000, event["end_ms"] / 1000
        ):
            # Keep sub-ms precision for masking so a hidden character cannot round into view.
            left_ms, right_ms = round(onset * 1000, 9), round(end * 1000, 9)
            if not any(a <= left_ms and right_ms <= b for a, b in available):
                fragment = None
                continue
            if fragment is None:
                fragment = dict(
                    message_index=event["message_index"], segment_index=event["segment_index"],
                    speaker=event["speaker"], text="", start_ms=round(left_ms),
                )
                inputs.setdefault("text", []).append(fragment)
            fragment["text"] += ch
            fragment["end_ms"] = round(right_ms)
    for unit in units:
        if "text" in unit["inputs"]:
            unit["inputs"]["text"].sort(key=lambda part: part["start_ms"])


def _media_tracks(row, media_root, modalities):
    tracks = {}
    for modality, field in (("audio", "audios"), ("video", "videos")):
        if modality not in modalities:
            continue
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


def _prior_reply(segment, offset_ms):
    """Only include spoken assistant text. Interrupted segments may contain a planned suffix."""
    start = _ms(segment["start_time"])
    end = _ms(segment["end_time"])
    chars = segment.get("chars")
    if chars:
        pieces = []
        previous = start
        for char in chars:
            left, right = _ms(char["start"]), _ms(char["end"])
            if not previous <= left <= right <= end or not isinstance(char["c"], str):
                raise ValueError(f"invalid assistant character annotation: {char!r}")
            # Source timestamps can have sub-ms precision. Compare before rounding
            # to the manifest clock, allowing only binary-float noise at equality.
            if char["end"] > offset_ms / 1000 + 1e-12 or char["start"] >= offset_ms / 1000:
                break
            pieces.append(char["c"])
            previous = right
        text = "".join(pieces)
        end = previous
    elif segment["end_time"] <= offset_ms / 1000 + 1e-12:
        text = segment["text"]
    else:
        # The B800 live-window projection omits a crossing reply without character timing.
        return None
    if not isinstance(text, str):
        raise ValueError("expected text on a prior assistant segment")
    if text.strip() and end > start:
        return dict(role="assistant", start_time=start / 1000, end_time=end / 1000, text=text)
    return None


def checklist_prefill(row, unit_ms, *, with_text=True):
    """Project the checklist target onto B800's original-clock live window."""
    target_ms = _ms(row["cut"]["t"])
    utterance_ms = target_ms
    segments = []
    for msg in row["messages"]:
        if msg["from"] not in ("user", "asst"):
            continue
        for segment in msg["segments"]:
            start, end = _ms(segment["start_time"]), _ms(segment["end_time"])
            if msg["from"] == "user" and segment["speaker"] == "user" and start <= target_ms < end:
                utterance_ms = min(utterance_ms, start)
            segments.append((start, end, msg["from"], segment))

    # Match B800 live_window: keep the target utterance and at least one causal
    # unit in live. An event at recording start can have an empty prefix.
    lookahead_ms = 80
    causal_units = max(0, (target_ms - lookahead_ms) // unit_ms)
    first_live = min(utterance_ms // unit_ms, max(0, causal_units - 1))
    offset_ms = first_live * unit_ms
    spans = []
    for start, end, role, segment in sorted(segments, key=lambda s: s[0]):
        if start >= offset_ms:
            break
        if role == "user":
            spans.append(dict(role="user", speaker=segment["speaker"], start_time=start / 1000,
                              end_time=min(end, offset_ms) / 1000))
        elif with_text:
            reply = _prior_reply(segment, offset_ms)
            if reply is not None:
                spans.append(reply)
    history = [{"out_text": ""} for _ in range(first_live)]
    for span in spans:
        if span["role"] == "assistant":
            index = (_ms(span["end_time"]) - 1) // unit_ms
            history[index]["out_text"] += span["text"]
    return dict(target_onset_ms=target_ms, episode_offset_ms=offset_ms,
                target_live_ms=target_ms - offset_ms, shared_prefix_units=causal_units - first_live,
                lookahead_ms=lookahead_ms, prior_turn_spans=spans,
                prior_reply_units=history)


def build_timeline(row, *, unit_ms=960, media_root=None, availability=None, view=None):
    """Build a timeline on the source recording clock; gaps consume time.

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
    modalities = _unit_modalities(view or "video_audio_text", unit_ms)
    horizon, events = _annotations(row, "text" in modalities)
    tracks = _media_tracks(row, media_root, modalities)
    for key in ("audio", "video"):
        if key in modalities and key not in tracks and ranges.get(key):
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
    # 320 ms audio shares a single visual observation across a triplet.
    # Existing custom single-grid manifests retain their original video cadence.
    video_unit_ms = 960 if unit_ms == 320 else unit_ms
    for modality, (path, bounds) in tracks.items():
        window_ms = video_unit_ms if modality == "video" else unit_ms
        if modality in ranges:
            coverage_source[modality] = "explicit_intervals"
        else:
            coverage_source[modality] = "annotation_horizon" if bounds is None else "media_track_bounds"
        for begin, end in ranges.get(modality, [bounds if bounds is not None else (0, horizon)]):
            if begin == end:
                continue
            for start in range(begin // window_ms * window_ms, end, window_ms):
                stop = min(start + window_ms, horizon)
                unit = units[(stop - 1) // unit_ms]
                part = dict(path=path, start_ms=max(start, begin), end_ms=min(stop, end))
                unit["inputs"].setdefault(modality, []).append(part)

    _add_unit_text(units, events, unit_ms, ranges.get("text"))

    if view is None:
        for unit in units:
            unit["views"] = {
                name: [m for m in _unit_modalities(name, unit_ms) if m in unit["inputs"]]
                for name in VIEWS
            }
    else:
        for unit in units:
            inputs = unit.pop("inputs")
            unit.update((m, inputs[m]) for m in modalities if m in inputs)
    return dict(
        schema=SCHEMA if view is None else VIEW_SCHEMA, unit_ms=unit_ms, end_ms=horizon,
        media_coverage_source=coverage_source, text_alignment="segment_end", video_unit_ms=video_unit_ms,
        context_prefill=checklist_prefill(row, unit_ms, with_text="text" in modalities), units=units,
    )


def convert_row(row, *, unit_ms=960, media_root=None, availability=None):
    """Build the grouped recording manifest used by earlier checklist consumers."""
    timeline = build_timeline(row, unit_ms=unit_ms, media_root=media_root, availability=availability)
    return {**row, "messages": [*row["messages"], {"from": "omni_units", **timeline}]}


def select_view_units(message, view):
    units = message["units"]
    step = message["unit_ms"]
    end = message["end_ms"]
    if type(step) is not int or step <= 0 or type(end) is not int or end <= 0:
        raise ValueError("invalid checklist recording clock")
    if len(units) != (end + step - 1) // step:
        raise ValueError("incomplete checklist unit timeline")

    selected = []
    for index, unit in enumerate(units):
        start = index * step
        stop = min(start + step, end)
        if (unit["index"], unit["start_ms"], unit["end_ms"]) != (index, start, stop):
            raise ValueError(f"invalid time bounds at unit {index}")
        inputs = unit["inputs"]
        if inputs.keys() - VIEWS["video_audio_text"]:
            raise ValueError(f"unrecognized modality at unit {index}")
        # Old grouped manifests also accepted a 320 ms single clock, with
        # their original video-first field order saved in each view mask.
        order = _unit_modalities(view, step) if "video_unit_ms" in message else VIEWS[view]
        allowed = [name for name in order if name in inputs]
        if unit["views"].get(view) != allowed:
            raise ValueError(f"stored {view} mask disagrees with available inputs at unit {index}")
        item = {"index": index, "start_ms": start, "end_ms": stop}
        for name in allowed:
            if not isinstance(inputs[name], list) or not inputs[name]:
                raise ValueError(f"empty or invalid {name} payload at unit {index}")
            item[name] = inputs[name]
        selected.append(item)
    return selected


def iter_view_rows(row):
    """Project source messages into seven raw views without interpreting their clock."""
    if "view" in row:
        raise ValueError("input already contains a modality view; supply the source recording")
    messages = row["messages"]
    if messages and messages[-1].get("from") == "omni_units":
        timeline = messages[-1]
        if timeline.get("schema") != SCHEMA:
            raise ValueError("this manifest does not contain original checklist messages")
        messages = messages[:-1]
    fields = {"audio": {"audio", "audios", "asst_audios"}, "video": {"video", "videos"}, "text": {"text", "chars"}}
    for view, allowed in VIEWS.items():
        omitted = set().union(*(keys for modality, keys in fields.items() if modality not in allowed))
        record = {k: v for k, v in row.items() if k not in omitted and k != "messages"}
        projected = []
        for msg in messages:
            item = {k: v for k, v in msg.items() if k not in omitted}
            if "segments" in msg:
                item["segments"] = [
                    {k: v for k, v in segment.items() if k not in omitted} for segment in msg["segments"]
                ]
            projected.append(item)
        yield {**record, "schema": RAW_VIEW_SCHEMA, "sample_id": f"{row['hashid']}:{view}",
               "view": view, "messages": projected}
