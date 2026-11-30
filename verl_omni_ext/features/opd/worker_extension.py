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

"""OPD 的 worker extension：替代 GP-004 的引擎子进程扩展，vllm-omni / verl-omni 零源码修改。

``engine_kwargs.vllm_omni.worker_extension_cls =
verl_omni_ext.features.opd.worker_extension.OPDWorkerExtension`` 经 verl
``**engine_kwargs`` → ``ParallelConfig.worker_extension_cls``，由 vllm V1
``WorkerBase.__init__`` 在引擎 StageEngineCoreProc 子进程内按 qualname 解析后
混入 worker 类 ``__bases__``——本类的 ``__new__`` 在**引擎子进程**执行：

  1. 装 L2 隐藏态补丁（``GPUARModelRunner`` / ``NPUARModelRunner``）。
  2. 加载 ext 模型 omni pipeline 模块（``VERL_OMNI_EXT_OPD_EXTERNAL_MODULES``，
     模块 import 期 ``register_pipeline``；替代 GP-004 的历史职责）。

**CPU import 契约**：顶层只 import stdlib。基类 ``vLLMOmniColocateWorkerExtension``
（import 会连带拉起 vllm_omni）经 PEP 562 ``__getattr__`` 惰性解析。
"""

import importlib
import logging
import os

logger = logging.getLogger(__name__)

_EXTERNAL_MODULES_ENV = "VERL_OMNI_EXT_OPD_EXTERNAL_MODULES"


def _load_external_omni_modules() -> None:
    """Import ext 模型 module，使引擎子进程内完成 omni pipeline 注册。

    GP-004 的实现就是 vllm-omni ``registry.py`` 里 import 环境变量指定的模块；
    这里在 worker ``__new__`` 里手动做同样的事，不需要给 vllm-omni 打补丁。
    """
    for name in (
        n.strip() for n in os.environ.get(_EXTERNAL_MODULES_ENV, "").split(",") if n.strip()
    ):
        try:
            importlib.import_module(name)
        except ImportError as e:
            logger.warning("OPD worker extension: failed to import external module %s: %s", name, e)


# ---------------------------------------------------------------------------
# 惰性构建 worker extension 类
# ---------------------------------------------------------------------------


_OPDWorkerExtension = None


def _make_opd_worker_extension():
    from verl_omni.workers.rollout.vllm_rollout.utils import vLLMOmniColocateWorkerExtension

    from verl_omni_ext.features.opd.process_hidden_states import apply_hidden_states_patches

    class OPDWorkerExtension(vLLMOmniColocateWorkerExtension):
        """用户可配置的 colocate worker extension。

        ``super().__new__`` 已处理 set_death_signal + VLLMOmniHijack.hijack()；
        本类再装隐藏态补丁 + 加载 ext pipeline 模块。装补丁失败必须炸掉 worker
        （fail-closed）：引擎 API 与 pinned vllm-omni 版本漂移时，缺了
        teacher-hidden-states 通道的引擎会静默跑废 OPD。
        """

        def __new__(cls, **kwargs):
            instance = super().__new__(cls)
            apply_hidden_states_patches()
            _load_external_omni_modules()
            return instance

    return OPDWorkerExtension


def __getattr__(name: str):
    if name == "OPDWorkerExtension":
        global _OPDWorkerExtension
        if _OPDWorkerExtension is None:
            _OPDWorkerExtension = _make_opd_worker_extension()
        return _OPDWorkerExtension
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
