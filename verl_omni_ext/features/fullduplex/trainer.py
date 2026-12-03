import logging
import os
from copy import copy

import numpy as np
import transfer_queue as tq

import torch
from transfer_queue import KVBatchMeta
from tensordict import TensorDict

from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl_omni.trainer.omni.ray_omni_trainer import OmniPPOTrainerSync


logger = logging.getLogger(__name__)


def _add_score_time_metrics(self, batch, metrics):
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
    times = []
    items = data.get("extra_fields")
    if items is not None:
        for item in list(items):
            item = getattr(item, "data", item)
            if isinstance(item, dict) and item.get("compute_score_time") is not None:
                times.append(float(item["compute_score_time"]))
    if times:
        metrics["timing_s/compute_score"] = float(np.mean(times))
    else:
        metrics["timing_s/compute_score"] = 0.0


def _install_compute_score_metrics_patch():
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    orig = getattr(PPOTrainer, "_compute_metrics", None)

    if getattr(orig, "_duplex_score_time_patch", False):
        return

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        orig(self, batch, metrics, timing_raw, global_steps, epoch)
        try:
            _add_score_time_metrics(self, batch, metrics)
        except Exception as e:
            logger.warning(f"[duplex] compute_score_time aggregation failed, training continues: {e}", exc_info=True)

    _compute_metrics._duplex_score_time_patch = True
    PPOTrainer._compute_metrics = _compute_metrics


@register_trainer('duplex_audio_sync')
class HuanyuFrameworkTrainer(OmniPPOTrainerSync):
    def _compute_old_log_prob(self, batch, metrics):
        result = super()._compute_old_log_prob(batch, metrics)
        directory = os.getenv("B800_PREFILL_TRACE_DIR", "").strip()
        if directory:
            correction = self.config.algorithm.get("rollout_correction")
            if correction and correction.get("bypass_mode", False):
                raise ValueError("B800 actor/rollout traces require independently recomputed logprobs")
            from .context_trace import write_actor_traces
            fields = ["responses", "response_mask", "old_log_probs", "rollout_log_probs", "extra_fields"]
            data = tq.kv_batch_get(keys=result.keys, partition_id=result.partition_id, select_fields=fields)
            write_actor_traces(directory, self.global_steps, result.keys, data)
        return result

    def __init__(self, config):
        super().__init__(config)
        self.missing_reward_mask =  os.environ.get("MISSING_REWARD_MASK", "").strip().lower() in ("1", "true")
        self.max_missing_per_group = int(os.environ.get('MAX_MISSING_REWARDS_PER_GROUP', '2'))
        self.max_missing_fraction = float(os.environ.get('MAX_MISSING_REWARD_FRACTION', '0.05'))
        self.keep_tail_batch = os.environ.get("KEEP_TAIL_BATCH", "").strip().lower() in ("1", "true")
        self.debug_missing_reward_sample = os.environ.get("DEBUG_MISSING_REWARD_SAMPLE", "").strip().lower() in ("1", "true")
        self.debug_selected_data = os.environ.get("DEBUG_SELECTED_DATA", "").strip().lower() in ("1", "true")
        reward_path = str(getattr(self.config.reward.custom_reward_function, 'path', '') or '').removeprefix('pkg://')
        self.reward_mode = ('C' if reward_path.endswith('scheme01_c') else
                            'b02' if reward_path.endswith('scheme01_b02') else
                            'B1' if reward_path.endswith('scheme01_b1') else 'b')

        from verl_omni_ext.reward.duplex_audio.scheme01_reward import validate_training_groups
        from verl_omni_ext.reward.duplex_audio.reward_availability import mask_plan
        self.validate_training_groups = validate_training_groups
        self.mask_plan = mask_plan

        self._check_arguments()

    def _check_arguments(self):
        reward_fn = self.config.reward.custom_reward_function
        compute_score = getattr(reward_fn, 'name', None)
        if compute_score is None:
            raise ValueError(
                "duplex_audio_reward requires reward.custom_reward_function.path/name"
            )
        reward_path = str(getattr(reward_fn, 'path', '') or '').removeprefix('pkg://')
        _reward_key = f"{reward_path}:{compute_score}"
        if self.missing_reward_mask:
            if (_reward_key not in ('verl_omni_ext.reward.duplex_audio.scheme01_b02:score',
                                    'verl_omni_ext.reward.duplex_audio.scheme01_c:score')
                    or self.config.actor_rollout_ref.rollout.n != 8
                    or self.max_missing_per_group != 2
                    or self.max_missing_fraction != 0.05):
                raise ValueError('Expected authorized b02/C G8 missing-score budget: 2/group and 5%/batch')

        if self.debug_missing_reward_sample and (
                not self.missing_reward_mask
                or self.config.trainer.total_training_steps != 1
                or not self.debug_selected_data):
            raise ValueError('No scoring fault injection in formal training')

        score_config_path = os.environ.get('SCHEME01_SCORE_HTTP_CONFIG')
        if not score_config_path:
            raise ValueError('duplex_audio_reward requires SCHEME01_SCORE_HTTP_CONFIG')

    def _compute_advantage(self, batch, metrics):
        """缺失奖励掩蔽下的优势计算

        语义：scheme01 奖励审计（组完整性校验 + 缺失掩码预算）先行；有缺失时只对
        valid 子集调用原生优势估计器，masked/padding 槽位写零占位，物理 G8 槽位
        保留给分布式执行；真实轨迹数经 extra_info 传给 actor 作 loss 分母。
        """

        verified_real_batch_size = None
        score_plan = None
        if self.missing_reward_mask:
            fields = ['huanyu_metadata', 'rm_scores', 'extra_fields']
            data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
            rewards = [float(row.sum().item()) for row in data['rm_scores'].unbind()]
            score_plan = self.mask_plan(batch.keys, batch.tags, list(data['extra_fields']),
                expected_size=self.config.actor_rollout_ref.rollout.n,
                max_missing_per_group=self.max_missing_per_group,
                max_missing_fraction=self.max_missing_fraction)
            for i in score_plan['masked']: rewards[i] = None
            metrics.update(score_plan['metrics'])
            count = self.validate_training_groups(batch.keys, list(data['huanyu_metadata']),
                batch.tags, rewards, expected_size=self.config.actor_rollout_ref.rollout.n,
                expected_groups=self.config.data.train_batch_size,
                policy_version=self.global_steps - 1, allow_missing=score_plan is not None,
                reward_mode=self.reward_mode)
            metrics['scheme01/complete_groups'] = count
            if self.keep_tail_batch:
                verified_real_batch_size = score_plan['valid_count'] if score_plan else count * self.config.actor_rollout_ref.rollout.n
                metrics['scheme01/loss_denominator_trajectories'] = verified_real_batch_size

        if score_plan and score_plan['masked']:
            valid = score_plan['valid']
            selected = KVBatchMeta(keys=[batch.keys[i] for i in valid],
                tags=[batch.tags[i] for i in valid], partition_id=batch.partition_id,
                extra_info=dict(batch.extra_info))
            computed = super()._compute_advantage(selected, metrics=metrics)
            excluded = score_plan['masked'] + score_plan['padding']
            keys = [batch.keys[i] for i in excluded]
            masks = tq.kv_batch_get(keys=keys, partition_id=batch.partition_id,
                                    select_fields=['response_mask'])['response_mask']
            zero = torch.nested.as_nested_tensor([torch.zeros_like(row) for row in masks.unbind()], layout=torch.jagged)
            zero_float = zero.float()
            tq.kv_batch_put(keys=keys, partition_id=batch.partition_id,
                fields=TensorDict(dict(response_mask=zero, loss_mask=zero.clone(),
                    advantages=zero_float, returns=zero_float.clone()), batch_size=len(keys)))
            # Actor dispatch reads fields from KVBatchMeta; include native writeback fields.
            batch.fields = computed.fields
            self._reward_missing_keys = {batch.keys[i] for i in score_plan['masked']}
        else:
            self._reward_missing_keys = set()
            batch = super()._compute_advantage(batch, metrics=metrics)

        if verified_real_batch_size is not None:
            batch.extra_info['huanyu_real_batch_size'] = verified_real_batch_size
        return batch

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        from verl_omni_ext.reward.duplex_audio.reward_metrics import summarize

        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=['rm_scores', 'extra_fields']
        )
        rows = []
        metric_batch = batch
        samples = zip(batch.tags, data['rm_scores'].unbind(), data['extra_fields'], strict=True)
        for index, (tag, score, extra) in enumerate(samples):
            if tag.get('is_padding', False):
                continue
            extra = getattr(extra, 'data', extra) or {}
            diagnostics = extra.get('reward_extra_info', {}).get('diagnostics', {})
            available = diagnostics.get('reward_available', True)
            rows.append({
                'actual_reward': float(score.sum().item()) if available else None,
                'diagnostics': diagnostics,
                'stratum': diagnostics.get('kind'),
            })
            if not available:
                # The missing receipt counts toward coverage. Its transport zero
                # must be excluded from the native score mean, like rank padding.
                if metric_batch is batch:
                    metric_batch = copy(batch)
                    metric_batch.tags = list(batch.tags)
                metric_batch.tags[index] = dict(tag, is_padding=True)

        super()._compute_metrics(metric_batch, metrics, timing_raw, global_steps, epoch)
        metrics.update(summarize(rows, 'train'))

    def _val_metrics_update(self, data_sources, sample_uids, reward_extra_infos_dict, sample_turns,
                            **kwargs):
        """Aggregate the final reward receipt of each validation trajectory across all batches.

        scored-only：缺评（reward_available=False / masked_missing_reward）不进
        原生均值，但全部轨迹计入 valid 分层面板（missing_reward_fraction 覆盖）。
        签名经 ``**kwargs`` 兼容不同 verl 版本的额外参数（训练机部署版 verl 实测
        传 ``expected_acc_counts``——2026-12-01 TypeError 实证）。receipt 兼容
        dict 与 JSON 串两种 transport（8eaf8303 的验证序列化路径）。
        """
        import json as _json

        from verl_omni_ext.reward.duplex_audio.reward_metrics import summarize

        scores = reward_extra_infos_dict.get('reward', [])
        diagnostics = reward_extra_infos_dict.get('diagnostics', [None] * len(scores))
        statuses = reward_extra_infos_dict.get('used_for_training', [None] * len(scores))
        rows = []
        scored = []
        samples = zip(data_sources, scores, diagnostics, statuses)
        for i, (source, score, receipt, status) in enumerate(samples):
            if isinstance(receipt, str):
                try:
                    receipt = _json.loads(receipt)
                except ValueError:
                    receipt = None
            receipt = receipt or {}
            available = (score is not None and receipt.get('reward_available', True)
                         and status != 'masked_missing_reward')
            rows.append({
                'actual_reward': float(score) if available else None,
                'diagnostics': receipt,
                'source': receipt.get('validation_source') or source,
                'stratum': receipt.get('validation_stratum') or receipt.get('kind'),
            })
            if available:
                scored.append(i)

        # The native reducer expects scalar columns. Exclude missing reward carriers
        # from its means, while counting all generated trajectories for turn metrics.
        native_columns = {
            key: [values[i] for i in scored]
            for key, values in reward_extra_infos_dict.items()
            if key not in ('diagnostics', 'used_for_training')
        }
        metrics = super()._val_metrics_update(
            [data_sources[i] for i in scored],
            [sample_uids[i] for i in scored],
            native_columns,
            sample_turns,
            **kwargs,
        )
        metrics.update(summarize(rows, 'valid'))
        metrics['valid/policy_version'] = self.global_steps
        return metrics
