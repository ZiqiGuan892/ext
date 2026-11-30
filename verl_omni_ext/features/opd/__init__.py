"""全词表 OPD（离线策略蒸馏, Nitrobrew chunked-vocabulary KL）特性。

对 verl-omni / vllm-omni **均零源码修改**（运行时注入，见
``verl_omni_ext/gates/ledger.md``「OPD 运行时注入」）。

**CPU import 契约**：顶层只 import 纯计算 / 配置 / 注入点模块（仅 verl +
torch + tensordict）。训练侧重模块（trainer / worker / agent_loop，依赖
ray / transfer_queue / verl_omni engine / vllm）仅当
``VERL_OMNI_EXT_OPD_ENABLED=1`` 时导入（启动脚本设置，CPU 单测不设）。

**接线（recipe / hydra override in ``examples/opd/``）**::

    env VERL_OMNI_EXT_OPD_ENABLED=1
    trainer.v1.trainer_mode: omni_sync_opd          # trainer.py @register_trainer
    actor_rollout_ref.rollout.engine_kwargs.vllm_omni.worker_extension_cls: \\
        verl_omni_ext.features.opd.worker_extension.OPDWorkerExtension
    distillation.distillation_loss._target_: verl_omni_ext.features.opd.config.OmniDistillationLossConfig
    distillation._target_: verl_omni_ext.features.opd.config.OmniDistillationConfig
    # 可选：agent_loop_manager_class=verl_omni_ext.features.opd.agent_loop.NitrobrewOPDAgentLoopManagerTQ

组件职责：
- config / nitrobrew_loss / lm_head   — 纯计算与配置（L1）；多教师条目的
  teacher 模板默认值继承也在 config.OmniDistillationConfig（不做任何运行时 patch）
- losses.py                          — @register_distillation_loss + 双角色 loss 分发
- process_hidden_states.py           — L2 引擎隐藏态补丁 + 进程内 teacher unembeds（R2，CPU 安全）
- _server_patch.py / worker_extension.py — 两个 OPD 运行时注入点（策略层 + 引擎层）
- model_config_patch.py              — 教师侧配置兜底（trust_remote_code）
- trainer.py / worker.py / agent_loop.py — 训练侧（env 门控；agent_loop 内联纯辅助函数）
"""

import os

# CPU 安全模块（见 docstring CPU import 契约）。
from . import config  # noqa: F401
from . import lm_head  # noqa: F401
from . import losses  # noqa: F401
from . import nitrobrew_loss  # noqa: F401
from . import process_hidden_states  # noqa: F401
from . import _server_patch  # noqa: F401
from . import worker_extension  # noqa: F401
from . import model_config_patch  # noqa: F401

# 训练侧重量级模块：依赖 ray / transfer_queue / verl_omni engine / vllm，
# 仅 OPD 运行时导入（启动脚本 export VERL_OMNI_EXT_OPD_ENABLED=1）。
if os.environ.get("VERL_OMNI_EXT_OPD_ENABLED", "0") == "1":
    from . import agent_loop  # noqa: F401
    from . import trainer  # noqa: F401
    from . import worker  # noqa: F401

    # ARStrategy 只在 server actor 用；所有 Ray worker 激活期 import 本包即覆盖全部 server。
    from ._server_patch import maybe_install_server_patch  # noqa: E402

    maybe_install_server_patch()

    from .model_config_patch import install_model_config_patch

    install_model_config_patch()

__all__ = [
    "config",
    "lm_head",
    "losses",
    "nitrobrew_loss",
    "process_hidden_states",
    "_server_patch",
    "model_config_patch",
    "worker_extension",
]
if os.environ.get("VERL_OMNI_EXT_OPD_ENABLED", "0") == "1":
    __all__ += ["agent_loop", "trainer", "worker"]
