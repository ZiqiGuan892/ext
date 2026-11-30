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

"""模型配置层运行时注入（L2，verl/verl-omni 零源码修改）：教师侧 trust_remote_code 通道修复。

**问题**：verl 的 teacher 流程（``verl.experimental.teacher_loop.teacher_model``
的 ``_initialize_llm_servers``）构造教师 ``model_config`` 时只写
``OmegaConf.create({"_target_": "verl.workers.config.HFModelConfig", "path": ...})``，
**不带** ``trust_remote_code`` 键；``HFModelConfig.trust_remote_code`` 默认 False。
omni checkpoint（MiniCPM-O 等）的 tokenizer/processor/model 是 remote code，
于是 colocated teacher 的 ``CheckpointEngineWorker`` 在构造阶段挂掉：:

    HFModelConfig.__post_init__ → hf_tokenizer(trust_remote_code=False)
      → ValueError: ... contains custom code ... pass trust_remote_code=True

actor 侧同名 checkpoint 没问题，是因为启动脚本显式设了
``actor_rollout_ref.model.trust_remote_code=True``；teacher 侧没有任何配置旋钮
（``DistillationTeacherModelConfig`` 没有该字段），config 层无解。

**修法**：教师 replica 在 driver 侧构造（``RolloutReplica.__init__`` 存
``self.model_config``）后、check engine worker / vllm server 子进程拉起前，给
教师 ``model_config``（OmegaConf DictConfig，可变）补 ``trust_remote_code=True``。
该字段随 DictConfig 原样跨 Ray 传输，actor 侧 ``omega_conf_to_dataclass`` 重新
实例化 ``HFModelConfig`` 时即带 True；教师 vllm server 的 EngineArgs 也拿到 True
（``vllm_async_server`` 把 ``model_config.trust_remote_code`` 展开进 server args）。
一处修复同时覆盖 tokenizer 加载与模型加载两跳。

- 目标：verl-omni 的 ``vLLMOmniReplica``（教师/学生 vllm_omni 同一 replica 类，
  以基类落盘的 ``self.is_teacher_model`` 区分，只动教师，学生零行为变化）。
- 幂等、fail-closed：经 ``_patchkit.idempotent_patch``（签名指纹 + strict + 共识）。
- 仅 OPD 运行（``VERL_OMNI_EXT_OPD_ENABLED=1``）时安装（``features/opd/__init__.py``）。
"""

import logging
from collections.abc import Mapping

from verl_omni_ext._patchkit import idempotent_patch

logger = logging.getLogger(__name__)

# _patchkit 只依赖 stdlib，本模块（顶层 import）CPU import 安全；verl/verl-omni
# 的目标类只在 install_model_config_patch() 里经 idempotent_patch 惰性导入。


def _trust_teacher_model_config(model_config):
    """给教师 HFModelConfig 的配置载体补 ``trust_remote_code=True``。

    - DictConfig / 普通 dict（当前 verl 的 teacher 流程）：直接加键，随序列化
      原样跨进程传输。
    - 旧 verl 直接传 ``HFModelConfig`` 实例：字段冻结（``BaseConfig``），用
      ``object.__setattr__`` 绕过；这种形态 driver 侧就已构造 tokenizer，仅作
      兼容兜底。
    - 已是 True / 类型不对：no-op，不改变任何其他字段。
    """
    if model_config is None:
        return
    if isinstance(model_config, Mapping):
        if not model_config.get("trust_remote_code"):
            model_config["trust_remote_code"] = True
        return
    current = getattr(model_config, "trust_remote_code", True)
    if not current:
        object.__setattr__(model_config, "trust_remote_code", True)


@idempotent_patch(
    name="opd_teacher_model_config_trust",
    target_module="verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server",
    target_attr="vLLMOmniReplica",
    fingerprint="verl-omni omni teacher colocated (vLLMOmniReplica.__init__)",
    expected_signature="__init__",
    probe_signature=True,
)
def _patch_vllm_omni_replica_model_config(original_init, __patch_signature__=None):
    """在 ``vLLMOmniReplica.__init__`` 之后给教师模型配置补 trust。

    注意不解析位置参数签名——基类 ``RolloutReplica.__init__`` 已把
    ``is_teacher_model`` / ``model_config`` 落为实例属性，wrapper 统一按属性读，
    签名漂移也能 pass-through（漂移本身由 probe_signature 指纹 + 共识兜底）。
    """

    def _init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if getattr(self, "is_teacher_model", False):
            _trust_teacher_model_config(getattr(self, "model_config", None))
        return None

    return _init


def install_model_config_patch() -> bool:
    """安装教师 model_config 补丁（幂等；strict 语义在 _patchkit 内）。"""
    return _patch_vllm_omni_replica_model_config()
