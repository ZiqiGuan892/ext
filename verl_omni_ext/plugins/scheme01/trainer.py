"""B-class trainer hook: apply 2/G8 + 5% missing-reward masking before advantage.

Registered as ``scheme01_sync`` so the run wrapper can select it via
``trainer.v1.trainer_mode=scheme01_sync`` without editing verl/verl-omni.
"""
from __future__ import annotations

import os

import transfer_queue as tq
from tensordict import TensorDict
from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.workers.utils.padding import response_to_nested
from verl_omni.trainer.omni.ray_omni_trainer import OmniPPOTrainerSync

from .mask import mask_batch_rewards


@register_trainer("scheme01_sync")
class Scheme01PPOTrainerSync(OmniPPOTrainerSync):
    """Same as omni_sync, but masks missing rewards before computing advantage."""

    def _compute_advantage(self, batch, metrics):
        fields = ["uid", "rm_scores", "response_mask", "extra_fields"]
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=fields,
        )
        # 正式版 verl 的 to_padded_tensor 需要 padding 位置参数（参考版无参调用在此报 TypeError）。
        scores = data["rm_scores"].to_padded_tensor(padding=0.0)
        original_mask = data["response_mask"].to_padded_tensor(padding=0)
        uids = data["uid"]
        if hasattr(uids, "tolist"):
            uids = uids.tolist()
        extras = [getattr(item, "data", item) for item in list(data["extra_fields"])]

        scores, masked_mask, plan, plan_metrics = mask_batch_rewards(
            list(batch.keys),
            list(batch.tags),
            list(uids),
            scores,
            original_mask.clone(),
            extras,
            expected_size=int(self.config.actor_rollout_ref.rollout.n),
            max_missing_per_group=int(os.environ.get("SCHEME01_MAX_MISSING_PER_GROUP", 2)),
            max_missing_fraction=float(os.environ.get("SCHEME01_MAX_MISSING_FRACTION", 0.05)),
        )
        metrics.update(plan_metrics)
        if plan["masked"]:
            output = TensorDict(
                {
                    "rm_scores": response_to_nested(scores, original_mask),
                    "response_mask": response_to_nested(masked_mask, original_mask),
                },
                batch_size=len(batch),
            )
            tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
        return super()._compute_advantage(batch, metrics)
