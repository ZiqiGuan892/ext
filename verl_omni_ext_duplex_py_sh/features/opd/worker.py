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

"""OPD 的 ActorRolloutRefWorker 子类（子类覆写，不改上游源码树）。

1. ``init_model``：hidden-state（nitrobrew）loss mode 下把 ``loss_fn`` 换成
   ``omni_distillation_ppo_loss`` 并重推给 TrainingWorker。TrainingWorker 只在
   基类 ``init_model`` 里创建、loss_fn 也在那里选好，故替换必须在 ``super()``
   之后。
2. ``set_teacher_unembeds``：ONE_TO_ALL 收 teacher lm_head 权重，落进程本地
   注册表（见 ``process_hidden_states.py``，R2 设计）。

**CPU import 契约**：本模块依赖 verl-omni engine，仅 OPD 运行
（``VERL_OMNI_EXT_OPD_ENABLED=1``）时加载。
"""

import torch
from functools import partial

from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.config import omega_conf_to_dataclass

from verl_omni.workers.engine_workers import ActorRolloutRefWorker

from verl_omni_ext.features.opd.config import HIDDEN_STATE_LOSS_MODES
from verl_omni_ext.features.opd.process_hidden_states import set_teacher_state


class OPDActorRolloutRefWorker(ActorRolloutRefWorker):
    """Actor 侧: hidden-state OPD 的 loss_fn 选择 + teacher unembeds 存储。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._opd_loss_fn = None
        if self.distillation_enabled and self.distillation_config is not None:
            loss_config = getattr(self.distillation_config, "distillation_loss", None)
            loss_mode = getattr(loss_config, "loss_mode", None)
            if loss_mode in HIDDEN_STATE_LOSS_MODES:
                from verl_omni_ext.features.opd.losses import omni_distillation_ppo_loss

                actor_config = omega_conf_to_dataclass(self.config.actor)
                # worker 收到原始 DictConfig，kd_temperature 等 ext dataclass 默认值不会
                # 物化，需像基类一样先转 dataclass（distillation_loss 经 _target_ 变
                # 成 OmniDistillationLossConfig）。
                distillation_config = omega_conf_to_dataclass(self.distillation_config)
                self._opd_loss_fn = partial(
                    omni_distillation_ppo_loss,
                    config=actor_config,
                    distillation_config=distillation_config,
                )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # 基类 init_model 里才创建 TrainingWorker 并选好主线 loss_fn 推给 actor
        # （__init__ 阶段 actor 恒为 None）；主线分支查不到 nitrobrew loss 会崩，
        # 这里 super() 之后替换成 OPD loss_fn 重推。
        super().init_model()
        if self._opd_loss_fn is not None and self.actor is not None:
            self.loss_fn = self._opd_loss_fn
            self.actor.set_loss_fn(self.loss_fn)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_teacher_unembeds(self, teacher_unembeds: dict[str, torch.Tensor]) -> None:
        """Store teacher lm_head weights for hidden-state (nitrobrew) loss.

        Each entry is ``{teacher_key: W [V, D_t]}``.  Stored bf16 CPU with the
        detach/contiguous contract the chunked KL kernel expects, and registered
        process-locally so ``omni_distillation_ppo_loss`` can read it back.
        """
        assert "actor" in self.role, "set_teacher_unembeds is only valid for actor workers"
        state = {
            key: W.detach().to(dtype=torch.bfloat16).cpu().contiguous() for key, W in teacher_unembeds.items()
        }
        set_teacher_state(state)
        self._teacher_unembeds = state
        self._teacher_key_vocab = sorted(state.keys())
