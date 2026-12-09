"""Read a converted omni checklist as (recording, modality view) training examples."""

import json
from pathlib import Path

from torch.utils.data import DataLoader, Dataset

from .checklist_schema import SCHEMA, VIEW_SCHEMA, VIEWS, checklist_prefill, select_view_units


def _prefill_view(row, message, units):
    prefill = message.get("context_prefill")
    if prefill is None:
        if message["schema"] == VIEW_SCHEMA:
            raise ValueError(f"missing offline context prefill for {row['hashid']}")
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
    """Load one stored modality view per row or expand an older recording manifest.

    With view="all" all stored views are returned in file order. Units retain original
    timestamps even when the selected streams have no observations. `units` is the
    full observation timeline. For context prefill, replay `context_prefill.prior_units`
    with their recorded `out_text`, then generate on `context_prefill.live_units`.
    The two lists already have the same modality mask as `units`. Media offsets
    and `target` remain on the recording clock; live units also expose a local clock.
    """

    def __init__(self, path, *, view="all", decode_media=False, media_root=None):
        if view != "all" and view not in VIEWS:
            raise ValueError(f"unknown view {view!r}; choose 'all' or one of {tuple(VIEWS)}")
        self.path = Path(path).resolve()
        self.media_root = self.path.parent if media_root is None else Path(media_root).resolve()
        self.decode_media = decode_media
        self.entries = []
        with self.path.open("rb") as stream:
            offset = 0
            for number, line in enumerate(stream, 1):
                if line.strip():
                    row = json.loads(line)
                    messages = row.get("messages")
                    timeline = messages[-1] if isinstance(messages, list) and messages else {}
                    schema = timeline.get("schema")
                    if timeline.get("from") != "omni_units" or schema not in (SCHEMA, VIEW_SCHEMA):
                        raise ValueError(f"{self.path}, row {number}: expected a converted checklist")
                    if schema == VIEW_SCHEMA:
                        stored_view = row.get("view")
                        if stored_view not in VIEWS:
                            raise ValueError(f"{self.path}, row {number}: invalid stored view {stored_view!r}")
                        views = (stored_view,)
                    else:
                        views = VIEWS
                    self.entries.extend((offset, name) for name in views if view in ("all", name))
                offset += len(line)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        offset, view = self.entries[index]
        with self.path.open("rb") as stream:
            stream.seek(offset)
            row = json.loads(stream.readline())
        message = row["messages"][-1]
        if message["schema"] == VIEW_SCHEMA:
            units = message["units"]
        else:
            units = select_view_units(message, view)
        if self.decode_media:
            from .checklist_media import decode_units

            units = decode_units(units, self.media_root)
        return {
            "hashid": row["hashid"],
            "sample_id": f"{row['hashid']}:{view}",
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
    """Batch the indexed examples as-is; the dataset owns modality-view selection."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_collate_checklists,
        **kwargs,
    )
