"""Read a converted omni checklist as (recording, modality view) training examples."""

import json
from pathlib import Path

from torch.utils.data import DataLoader, Dataset

from .checklist_schema import SCHEMA, VIEWS, checklist_prefill


def _select_units(message, view):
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
        allowed = [name for name in VIEWS[view] if name in inputs]
        if unit["views"].get(view) != allowed:
            raise ValueError(f"stored {view} mask disagrees with available inputs at unit {index}")
        item = {"index": index, "start_ms": start, "end_ms": stop}
        for name in allowed:
            if not isinstance(inputs[name], list) or not inputs[name]:
                raise ValueError(f"empty or invalid {name} payload at unit {index}")
            item[name] = inputs[name]
        selected.append(item)
    return selected


def _prefill_view(row, message, units):
    prefill = message.get("context_prefill")
    if prefill is None:
        # Earlier v1 manifests kept the source annotations and the original unit clock.
        prefill = checklist_prefill(row, message["unit_ms"])
    step = message["unit_ms"]
    offset = prefill["episode_offset_ms"]
    boundary, remainder = divmod(offset, step)
    replies = prefill["prior_reply_units"]
    target = prefill["target_onset_ms"]
    prefix = prefill["shared_prefix_units"]
    if (remainder or not 0 <= boundary <= len(units) or len(replies) != boundary
            or not offset <= target <= message["end_ms"]
            or prefill["target_live_ms"] != target - offset
            or not 0 <= prefix <= len(units) - boundary
            or (prefix and prefix * step + prefill["lookahead_ms"] > target - offset)):
        raise ValueError(f"inconsistent checklist context prefill for {row['hashid']}")
    return {
        "episode_offset_ms": offset,
        "target_onset_ms": target,
        "target_live_ms": target - offset,
        "shared_prefix_units": prefix,
        "lookahead_ms": prefill["lookahead_ms"],
        "prior_units": [
            {**u, "out_text": reply["out_text"]}
            for u, reply in zip(units[:boundary], replies, strict=True)
        ],
        "live_units": [
            {**u, "live_index": i, "live_start_ms": u["start_ms"] - offset, "live_end_ms": u["end_ms"] - offset}
            for i, u in enumerate(units[boundary:])
        ],
    }


class ChecklistOmniDataset(Dataset):
    """Index a converted JSONL by source row, then by selected view.

    With view="all" each recording contributes seven items. Units retain original
    timestamps even when the selected streams have no observations. `units` is the
    full observation timeline. For context prefill, replay `context_prefill.prior_units`
    with their recorded `out_text`, then generate on `context_prefill.live_units`.
    The two lists already have the same modality mask as `units`. Media offsets
    and `target` remain on the recording clock; live units also expose a local clock.
    """

    def __init__(self, path, *, view="all", decode_media=False, media_root=None):
        if view != "all" and view not in VIEWS:
            raise ValueError(f"unknown view {view!r}; choose 'all' or one of {tuple(VIEWS)}")
        self.views = tuple(VIEWS) if view == "all" else (view,)
        self.path = Path(path).resolve()
        self.media_root = self.path.parent if media_root is None else Path(media_root).resolve()
        self.decode_media = decode_media
        self.offsets = []
        # Record byte offsets only. Workers open their own file handle per item.
        with self.path.open("rb") as stream:
            offset = 0
            for line in stream:
                if line.strip():
                    self.offsets.append(offset)
                offset += len(line)

    def __len__(self):
        return len(self.offsets) * len(self.views)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        row_index, view_index = divmod(index, len(self.views))
        view = self.views[view_index]
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[row_index])
            row = json.loads(stream.readline())
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{self.path}, row {row_index + 1}: missing converted messages")
        message = messages[-1]
        if message.get("from") != "omni_units" or message.get("schema") != SCHEMA:
            raise ValueError(f"{self.path}, row {row_index + 1}: expected a converted {SCHEMA} message")
        units = _select_units(message, view)
        if self.decode_media:
            from .checklist_media import decode_units

            units = decode_units(units, self.media_root)
        return {
            "hashid": row["hashid"],
            "batch": row["batch"],
            "view": view,
            "units": units,
            "context_prefill": _prefill_view(row, message, units),
            "target": {"cut": row["cut"], "checklist": row["checklist"]},
        }


def _collate_checklists(samples):
    # Different recordings, units and modalities can all have different lengths.
    return samples


def make_checklist_dataloader(dataset, *, batch_size=1, shuffle=False, num_workers=0, **kwargs):
    """Yield lists of view-specific samples without padding or mixing their clocks."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_collate_checklists,
        **kwargs,
    )
