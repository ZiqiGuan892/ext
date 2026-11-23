"""Preserve per-sample modality slots when verl merges MiniCPM-O inputs."""

import torch
from tensordict.tensorclass import NonTensorData


def _has_data(value):
    if value is None:
        return False
    if isinstance(value, torch.Tensor):
        return value.numel() > 0
    if isinstance(value, (list, tuple)):
        return any(_has_data(v) for v in value)
    return True


def align_multimodal_rows(batch_data, indices=None):
    selected = batch_data if indices is None else [batch_data[i] for i in indices if i < len(batch_data)]
    rows = [x.data if isinstance(x, NonTensorData) else x for x in selected]
    rows = [dict(x) if x is not None else {} for x in rows]
    has_image = any(_has_data(row.get("pixel_values")) for row in rows)
    has_audio = any(_has_data(row.get("audio_features")) for row in rows)
    if not has_image and not has_audio:
        return None
    for row in rows:
        defaults = {
            "image_bound": torch.empty((0, 2), dtype=torch.long),
            "pixel_values": [],
            "tgt_sizes": torch.empty((0, 2), dtype=torch.long),
            "audio_bounds": torch.empty((0, 2), dtype=torch.long),
        }
        if has_audio:
            defaults.update(audio_features=[], audio_feature_lens=torch.empty(0, dtype=torch.long))
        for key, default in defaults.items():
            if row.get(key) is None:
                row[key] = default
    return rows


def install_aligned_multimodal_rows():
    import verl.workers.engine.fsdp.transformer_impl as fsdp_impl

    original = fsdp_impl.extract_multi_modal_inputs
    if getattr(original, "_minicpmo_aligned_rows", False):
        return False

    def extract(batch_data, indices=None):
        rows = align_multimodal_rows(batch_data, indices)
        if rows is None:
            return original(batch_data, indices)
        return original(rows)

    extract._minicpmo_aligned_rows = True
    fsdp_impl.extract_multi_modal_inputs = extract
    return True
