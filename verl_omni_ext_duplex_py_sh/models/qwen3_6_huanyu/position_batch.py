"""Preserve four-axis positions when TransferQueue packs equal-length rows."""

from functools import wraps
import inspect

import torch


_REPORTED = False


def normalize_huanyu_position_batch(data):
    """Rebuild jagged storage, rather than just overwriting its ragged index.

    TQ's as_nested_tensor infers axis 1 when all [4, S] rows have equal S.
    verl's maybe_fix_3d_position_ids then sets _ragged_idx=2 without changing
    the [4*B, S] values or the [0, 4, ...] offsets. Repair both layouts before
    that helper runs, including batches whose index was already overwritten.
    No position values, lengths, padding or sequence boundaries are changed.
    """
    global _REPORTED
    positions = data.get("position_ids")
    if not isinstance(positions, torch.Tensor) or not positions.is_nested or positions.dim() != 3:
        return
    if positions.layout != torch.jagged:
        return
    values, offsets = positions.values(), positions.offsets()
    end = int(offsets[-1])
    if values.shape[0] == 4 and values.shape[1] == end:
        if positions._ragged_idx == 2:
            return
        fixed = torch.nested.nested_tensor_from_jagged(values, offsets, jagged_dim=2)
    elif values.shape[0] == end:
        lengths = offsets.diff().tolist()
        if not all(length == 4 for length in lengths):
            return
        rows = values.split(lengths, dim=0)
        seq_len = values.shape[1]
        new_offsets = torch.arange(len(rows) + 1, device=values.device, dtype=offsets.dtype) * seq_len
        fixed = torch.nested.nested_tensor_from_jagged(torch.cat(rows, dim=1), new_offsets, jagged_dim=2)
    else:
        return
    data["position_ids"] = fixed
    if not _REPORTED:
        _REPORTED = True
        print("[huanyu-position-batch] repaired four-axis jagged positions; values and lengths preserved", flush=True)


def install_huanyu_position_batch_fix():
    """Install in Huanyu training processes, including imported helper aliases."""
    from verl_omni_ext._patchkit import idempotent_patch

    targets = (
        "verl.utils.tensordict_utils",
        "verl.workers.engine.base",
        "verl.workers.engine_workers",
        "verl_omni.workers.engine_workers",
    )
    for index, target in enumerate(targets):
        @idempotent_patch(
            name=f"huanyu_position_batch_{index}", target_module=target,
            target_attr="maybe_fix_3d_position_ids", fingerprint="verl four-axis jagged position helper",
            probe_signature=True,
        )
        def install(original, __patch_signature__=None):
            if list(inspect.signature(original).parameters) != ["data"]:
                raise RuntimeError("Unexpected maybe_fix_3d_position_ids signature")

            @wraps(original)
            def fix(data):
                normalize_huanyu_position_batch(data)
                return original(data)
            return fix

        if not install():
            raise RuntimeError(f"Could not install Huanyu position batch repair in {target}")
