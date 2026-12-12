"""Map 320 ms Tool-RL JSONL cuts to audio prompts, observed history and reward labels."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .duplex_rollout_dataset import DuplexRolloutDataset, prior_turns


UNIT_SECONDS = 0.32
SAMPLE_RATE = 16000
UNIT_SAMPLES = 5120


def _load_audio(reference, manifest, media_root):
    import soundfile as sf

    reference = Path(reference)
    roots = (media_root,) if media_root is not None else (manifest.parent, manifest.parent.parent)
    path = next((root / reference for root in roots if (root / reference).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"{reference} missing under {roots}")
    pcm, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(pcm):
        raise ValueError(f"empty audio: {path}")
    pcm = pcm.mean(axis=1)
    if rate != SAMPLE_RATE:
        import librosa

        pcm = librosa.resample(pcm, orig_sr=rate, target_sr=SAMPLE_RATE)
    return path, np.ascontiguousarray(pcm, dtype=np.float32)


def _history_and_results(messages, pcm, cut_unit, num_units):
    """Use B800 turns for prefill and keep the original 320 ms clock for the timeline."""
    stop_sample = cut_unit * UNIT_SAMPLES
    cut_time = stop_sample / SAMPLE_RATE
    spans = []
    replies = [{"out_text": ""} for _ in range(cut_unit)]
    live_results = []
    for message in messages:
        role = message.get("from")
        last_reply = None
        for seg in sorted(message.get("segments") or [], key=lambda s: float(s["start_time"])):
            start = float(seg["start_time"])
            end = float(seg["end_time"])
            if not 0 <= start <= end or not math.isfinite(end):
                raise ValueError(f"invalid segment interval ({start}, {end})")
            if seg.get("is_tool_event"):
                # Events are point observations/actions in the unit containing start_time.
                index = math.floor(start / UNIT_SECONDS + 1e-9)
                kind = seg["behavior"]
                if kind not in ("tool_call", "tool_result") or not 0 <= index < num_units:
                    raise ValueError(f"invalid tool event {kind!r} in unit {index}")
                event = {**seg, "unit_index": index}
                if index < cut_unit:
                    # Preserve events even when the assistant called a tool without speaking.
                    replies[index].setdefault("tool_events", []).append(event)
                    if last_reply is not None:
                        last_reply.setdefault("tool_events", []).append(event)
                elif kind == "tool_result":
                    event["live_unit_index"] = index - cut_unit
                    live_results.append(event)
                continue
            if start >= cut_time or end == start:
                continue
            if role == "user":
                spans.append({"role": "user", "start_time": start, "end_time": min(end, cut_time)})
            elif role == "asst" and end <= cut_time and (seg.get("text") or "").strip():
                # [start, end) finishes in the preceding unit when end is exactly a boundary.
                index = math.ceil(end / UNIT_SECONDS - 1e-9) - 1
                last_reply = {
                    "role": "assistant", "start_time": start, "end_time": end,
                    "text": seg["text"], "text_unit_index": index,
                }
                spans.append(last_reply)

    spans.sort(key=lambda span: span["start_time"])
    turns = prior_turns(spans, pcm, stop_sample)
    assistant_turns = (turn for turn in turns if turn["role"] == "assistant")
    assistant_spans = (span for span in spans if span["role"] == "assistant")
    for turn, span in zip(assistant_turns, assistant_spans, strict=True):
        index = span["text_unit_index"]
        turn["text_unit_index"] = index
        replies[index]["out_text"] += turn["text"]
        if "tool_events" in span:
            turn["tool_events"] = span["tool_events"]
    live_results.sort(key=lambda event: float(event["start_time"]))
    return turns, replies, live_results


class ToolRLDataset(DuplexRolloutDataset):
    """One source line is one scored cut, even when several cuts share a WAV.

    Accepts JSONL files or split directories. Relative audio paths resolve from
    the manifest or its parent dataset directory. Pass media_root for other layouts.
    raw_prompt starts at cut.unit. prior_turns carries the paired history, and
    prior_reply_units records entire completed replies on their final unit.
    Text and event indices are absolute. Live results also carry a live_unit_index
    relative to the cropped waveform. Reference actions remain in ground_truth.
    """

    def __init__(self, data_files, tokenizer=None, config=None, processor=None, max_samples=-1, *, media_root=None):
        if isinstance(data_files, (str, Path)):
            data_files = [data_files]
        if media_root is None and config is not None:
            media_root = config.get("media_root")
        self.media_root = Path(media_root) if media_root is not None else None
        self.entries = []
        for value in data_files:
            path = Path(value).resolve()
            files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
            if not files:
                raise ValueError(f"no JSONL files in {path}")
            for manifest in files:
                with manifest.open("rb") as stream:
                    offset = 0
                    for number, line in enumerate(stream, 1):
                        if line.strip():
                            self.entries.append((manifest, offset, number))
                            if max_samples > 0 and len(self.entries) >= max_samples:
                                return
                        offset += len(line)
        if not self.entries:
            raise ValueError("empty Tool-RL dataset")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        manifest, offset, number = self.entries[index]
        with manifest.open("rb") as stream:
            stream.seek(offset)
            line = stream.readline()
        try:
            row = json.loads(line)
            cut = row["cut"]
            cut_unit = cut["unit"]
            cut_t = float(cut["t"])
            if (type(cut_unit) is not int or cut_t < 0 or not math.isfinite(cut_t)
                    or cut_unit != math.ceil(cut_t / UNIT_SECONDS - 1e-9)):
                raise ValueError(f"inconsistent 320 ms cut: t={cut_t}, unit={cut_unit}")
            path, pcm = _load_audio(row["audios"][0], manifest, self.media_root)
            if cut_unit * UNIT_SAMPLES >= len(pcm):
                raise ValueError(f"cut unit {cut_unit} leaves no live audio in {path}")
            num_units = (len(pcm) + UNIT_SAMPLES - 1) // UNIT_SAMPLES
            messages = row["messages"]
            instructions = next((m.get("value") for m in messages if m.get("from") == "sys"), None)
            if not isinstance(instructions, str) or not instructions.strip():
                raise ValueError("missing tool system prompt")
            turns, replies, live_results = _history_and_results(messages, pcm, cut_unit, num_units)
            sample_id = row["hashid"]
            target = {key: row[key] for key in ("hashid", "cut", "checklist", "messages")}
            for key in ("batch", "scene_tag", "source", "rm_context"):
                if key in row:
                    target[key] = row[key]
        except (KeyError, IndexError, ValueError, TypeError, OSError) as exc:
            raise ValueError(f"{manifest}:{number}: {exc}") from exc
        sample = self._to_rollout_row({
            "index": index,
            "data_source": "duplex_tool_rl",
            "raw_prompt": [{"role": "system", "content": instructions}],
            "raw_audio_waveform": pcm[cut_unit * UNIT_SAMPLES:],
            "reward_model": {"ground_truth": target},
            "extra_info": {"index": index, "sample_id": sample_id, "source_manifest": manifest.name},
            "dummy_tensor": torch.zeros(1, dtype=torch.uint8),
        }, index)
        sample["duplex_meta"].update(
            sample_id=sample_id,
            unit_ms=320,
            n_units=num_units,
            cut_unit=cut_unit,
            prior_turns=turns,
            prior_reply_units=replies,
            live_tool_results=live_results,
        )
        return sample


def make_tool_rl_dataloader(dataset, *, batch_size=1, shuffle=False, num_workers=0):
    """Keep different waveform lengths and tool payloads intact within a batch."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=list)
