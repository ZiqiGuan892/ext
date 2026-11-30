"""Trainer-side missing-reward masking (pure, CPU-testable).

Masked samples get the group's valid mean reward (so their GRPO advantage is
zero) and a zero response mask (so they do not contribute to the loss).
"""
from __future__ import annotations

import torch

from .reward import mask_plan


def mask_batch_rewards(
    keys: list[str],
    tags: list[dict],
    uids: list[str],
    scores: torch.Tensor,
    response_mask: torch.Tensor,
    extras: list[dict],
    *,
    expected_size: int,
    max_missing_per_group: int,
    max_missing_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor, dict, dict]:
    """Apply ``mask_plan`` to padded scores/response masks in place.

    ``scores`` and ``response_mask`` are 2D padded tensors [N, T]; ``extras``
    carry ``reward_extra_info.diagnostics`` from the reward manager.
    """
    plan = mask_plan(
        keys,
        tags,
        extras,
        expected_size=expected_size,
        max_missing_per_group=max_missing_per_group,
        max_missing_fraction=max_missing_fraction,
    )
    masked = set(plan["masked"])
    if not masked:
        return scores, response_mask, plan, plan["metrics"]

    group_values: dict[str, list[float]] = {}
    for i, uid in enumerate(uids):
        if i in masked or tags[i].get("is_padding", False):
            continue
        group_values.setdefault(uid, []).append(float(scores[i].sum()))
    means = {uid: sum(values) / len(values) for uid, values in group_values.items() if values}

    for i in masked:
        uid = uids[i]
        positions = torch.nonzero(response_mask[i], as_tuple=False).flatten()
        scores[i] = 0
        if positions.numel() and uid in means:
            scores[i, positions[-1]] = means[uid]
        response_mask[i] = 0
    return scores, response_mask, plan, plan["metrics"]
