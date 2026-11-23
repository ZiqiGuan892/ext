# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""全词表 OPD 的 Ray trainer（子类覆写，不改上游源码树）。

注册键 ``omni_sync_opd``（``trainer.v1.trainer_mode`` 选中）。相对基类的三处改动：

1. ``_init_resource_pool_mgr``：Actor 角色钉到 ``OPDActorRolloutRefWorker``。
2. ``_ensure_teacher_unembeds``：driver 从 safetensors 读 teacher lm_head，bf16
   后经 ``set_teacher_unembeds`` 推给 actor。
3. ``_update_actor``：logits-processor 触发条件从 ``use_topk`` 扩成
   ``use_topk or use_hidden_states``，并在 nitrobrew mode 下先
   ``_ensure_teacher_unembeds()``。
"""

import ray
import torch

from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict

from verl_omni.trainer.omni.ray_omni_trainer import OmniPPOTrainerSync

from verl_omni_ext.features.opd.config import HIDDEN_STATE_LOSS_MODES


@register_trainer("omni_sync_opd")
class OmniPPOTrainerOPD(OmniPPOTrainerSync):
    """``OmniPPOTrainerSync`` 的 hidden-state（nitrobrew）OPD 变体。"""

    def _init_resource_pool_mgr(self):
        super()._init_resource_pool_mgr()
        from verl_omni_ext.features.opd.worker import OPDActorRolloutRefWorker

        for role in (Role.ActorRolloutRef, Role.ActorRollout):
            if role in self.role_worker_mapping:
                self.role_worker_mapping[role] = ray.remote(OPDActorRolloutRefWorker)

    def _ensure_teacher_unembeds(self):
        if getattr(self, "_teacher_unembeds", None) is not None:
            return

        from verl_omni_ext.features.opd.lm_head import load_lm_head_weight

        teacher_models = self.distillation_config.teacher_models
        unembeds = {}
        for key, teacher_config in teacher_models.items():
            w = load_lm_head_weight(teacher_config.model_path)
            unembeds[key] = w.to(dtype=torch.bfloat16).contiguous()

        self._teacher_unembeds = unembeds
        self.actor_rollout_wg.set_teacher_unembeds(unembeds)

    def _update_actor(self, batch, metrics):
        """hidden-state mode 的 ``use_hidden_states`` 也需触发 logits processor。"""
        calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
            self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
        )
        distillation_use_topk = False
        distillation_only = False
        if is_distillation_enabled(self.config.get("distillation")):
            loss_settings = self.distillation_config.distillation_loss.loss_settings
            # getattr：topk/estimator 的 loss_settings 来自 verl 注册表，无该字段。
            distillation_use_topk = bool(loss_settings.use_topk or getattr(loss_settings, "use_hidden_states", False))
            distillation_loss_cfg = self.distillation_config.distillation_loss
            distillation_only = (
                distillation_use_topk
                and not distillation_loss_cfg.use_task_rewards
                and not distillation_loss_cfg.use_policy_gradient
            )

            if distillation_loss_cfg.loss_mode in HIDDEN_STATE_LOSS_MODES:
                self._ensure_teacher_unembeds()

        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        extra_info = {
            "calculate_entropy": calculate_entropy,
            "distillation_use_topk": distillation_use_topk,
            "distillation_only": distillation_only,
            "global_batch_size": ppo_mini_batch_size,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": self.config.actor_rollout_ref.actor.ppo_epochs,
            "seed": self.config.actor_rollout_ref.actor.data_loader_seed,
            "dataloader_kwargs": {"shuffle": self.config.actor_rollout_ref.actor.shuffle},
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        batch.extra_info.update(extra_info)

        output = self.actor_rollout_wg.update_actor(batch)
        output = rename_dict(output["metrics"], "actor/")
        output["perf/mfu/actor"] = output.pop("actor/mfu")
        actor_metrics = reduce_metrics(output)
        metrics.update(actor_metrics)
        return batch
