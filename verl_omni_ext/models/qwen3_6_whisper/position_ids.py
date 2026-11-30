"""Qwen3.5 grid M-RoPE shared by training and rollout validation.

Audio remains a text run. Images (including sampled video frames) use T/H/W
coordinates; subsequent text starts after max(H, W), not after H*W tokens.
"""
import types
import sys

import torch

from .geometry import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, Q36_SPATIAL_MERGE_SIZE


def get_rope_index(self, input_ids, attention_mask=None, image_grid_thw=None,
                   video_grid_thw=None, **kwargs):
    grids = {
        IMAGE_TOKEN_ID: iter([] if image_grid_thw is None else image_grid_thw.reshape(-1, 3).tolist()),
        VIDEO_TOKEN_ID: iter([] if video_grid_thw is None else video_grid_thw.reshape(-1, 3).tolist()),
    }
    positions = torch.zeros((3, *input_ids.shape), dtype=torch.long, device=input_ids.device)
    deltas = []
    for batch, row in enumerate(input_ids):
        mask = (torch.ones_like(row, dtype=torch.bool) if attention_mask is None
                else attention_mask[batch].bool())
        ids = row[mask].tolist()
        chunks, start, current = [], 0, 0
        while start < len(ids):
            modality = ids[start]
            end = start + 1
            if modality not in grids:
                while end < len(ids) and ids[end] not in grids:
                    end += 1
                chunks.append(torch.arange(end - start, device=row.device).expand(3, -1) + current)
                current += end - start
            else:
                try:
                    t, h, w = next(grids[modality])
                except StopIteration as exc:
                    raise ValueError("Vision pad span has no matching grid_thw") from exc
                h, w = h // Q36_SPATIAL_MERGE_SIZE, w // Q36_SPATIAL_MERGE_SIZE
                end = start + t * h * w
                if end > len(ids) or any(token != modality for token in ids[start:end]):
                    raise ValueError(f"Vision span is shorter than grid requires {t*h*w}")
                # The rollout video format is consecutive frame grids. Each
                # logical frame starts after the preceding frame's max axis.
                for _ in range(t):
                    axes = torch.meshgrid(torch.arange(1, device=row.device),
                                          torch.arange(h, device=row.device),
                                          torch.arange(w, device=row.device), indexing="ij")
                    chunks.append(torch.stack(axes).reshape(3, -1) + current)
                    current += max(h, w)
            start = end
        if chunks:
            positions[:, batch, mask] = torch.cat(chunks, dim=1)
        deltas.append(current - len(ids))
    return positions, torch.tensor(deltas, device=input_ids.device).unsqueeze(1)


def bind_qwen36_rope(processor):
    """Enable verl's four-channel [text,T,H,W] position builder for Qwen3.6."""
    install_tq_position_ids_patch()
    processor.get_rope_index = types.MethodType(get_rope_index, processor)
    return processor


def normalize_position_ids_nested(position_ids):
    """Rebuild TQ's nested positions with sequence offsets and jagged_dim=2.

    TQ packs a single [4,S] item as [B,jagged_channels,S], with offsets [0,4].
    verl then changes _ragged_idx to 2 without changing those offsets, so unbind
    tries to split S tokens using lengths [4]. Reconstruct the actual samples
    before setting the ragged dimension; changing the flag alone is invalid.
    """
    if not (isinstance(position_ids, torch.Tensor) and position_ids.is_nested
            and position_ids.dim() == 3):
        return position_ids
    if position_ids.layout == torch.strided:
        samples = list(position_ids.unbind())
    else:
        values, offsets = position_ids.values(), position_ids.offsets()
        end = int(offsets[-1])
        if end == values.shape[1] and values.shape[0] == 4:
            # Correctly concatenated along the sequence dimension. Rebuild to
            # restore both ragged metadata and symbolic sizes after transport.
            return torch.nested.nested_tensor_from_jagged(
                values=values, offsets=offsets, lengths=position_ids.lengths(), jagged_dim=2
            )
        if end != values.shape[0]:
            raise ValueError(f"Invalid TQ position_ids: values={values.shape}, offsets={offsets}")
        lengths = offsets.diff().cpu().tolist()
        samples = list(values.split(lengths, dim=0))
    if any(sample.dim() != 2 or sample.shape[0] != 4 for sample in samples):
        raise ValueError("Qwen3.6 position_ids must have four channels per sample")
    values = torch.cat(samples, dim=1)
    lengths = torch.tensor([sample.shape[1] for sample in samples], device=values.device)
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    return torch.nested.nested_tensor_from_jagged(values=values, offsets=offsets, jagged_dim=2)


def install_tq_position_ids_patch():
    """Fix the existing verl restore hook, including already imported aliases."""
    from verl.utils import tensordict_utils as tu

    original = tu.maybe_fix_3d_position_ids
    if getattr(original, "_q36_sequence_offsets", False):
        return

    def fix(data):
        position_ids = data.get("position_ids")
        if (isinstance(position_ids, torch.Tensor) and position_ids.is_nested
                and position_ids.dim() == 3):
            data["position_ids"] = normalize_position_ids_nested(position_ids)
        else:
            original(data)

    fix._q36_sequence_offsets = True
    for name, module in list(sys.modules.items()):
        # verl_omni/engine_workers imports the hook by name and calls its own
        # alias from train_mini_batch, so "verl." alone misses the actor path.
        if name.startswith("verl") and getattr(module, "maybe_fix_3d_position_ids", None) is original:
            module.maybe_fix_3d_position_ids = fix
    tu.maybe_fix_3d_position_ids = fix
    print("[qwen36-mrope] TQ position_ids restore uses sequence offsets and jagged_dim=2", flush=True)
