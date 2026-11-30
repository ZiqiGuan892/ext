"""
原生全双工 rollout（引擎侧 duplex session 直驱）

干净 verl-omni（70bb551）没有上游那套 deploy profile 支持和
``output_mode="duplex"`` 策略分发，本包用「运行时注入」补齐，模式与
``features/opd/_server_patch.py`` 一致：``setattr`` 替换 ``ARStrategy`` /
``vLLMOmniHttpServer`` 的方法，前置断言签名未漂移，失败即抛。不占 L3 台账。

组件：
  config.py          — ``OmniRolloutConfig`` / ``DuplexRolloutConfig``（dataclass）
  deploy_profiles.py — adapter 的 deploy profile 声明与解析（``DeployProfileMixin``）
  policy.py          — duplex 决策策略类解析（阶段 2 换模型只改这里）
  driver.py          — ``DuplexSessionDriver``：驱动一条引擎侧 duplex session
  strategy.py        — ``DuplexStrategy``：verl rollout → session → ``TokenOutput``
  _server_patch.py   — 引擎侧注入（deploy profile / duplex 策略分发）

导入即尝试安装 server patch；CPU-only 环境（无 vllm_omni / verl）静默跳过，遵守
CPU import 契约。``strategy`` / ``driver`` 依赖 vllm_omni，按需显式 import。

逐样本 sidecar（``duplex_meta``）由 ``features/fullduplex/agent_loop_tq.py`` 的
``AgentLoopWorkerTQDuplex`` 重写方法注入，不再走 monkey patch。
"""

from __future__ import annotations

import logging

from .config import DuplexRolloutConfig, OmniRolloutConfig
from .deploy_profiles import DeployProfileMixin

logger = logging.getLogger(__name__)

__all__ = [
    "DuplexRolloutConfig",
    "OmniRolloutConfig",
    "DeployProfileMixin",
    "SERVER_PATCH_INSTALLED",
    "ROLLOUT_CORR_DUMP_INSTALLED",
]


def _install_server_patch() -> bool:
    try:
        from ._server_patch import maybe_install_server_patch
    except ImportError as exc:
        logger.debug("duplex rollout server patch skipped (import unavailable): %s", exc)
        return False
    return maybe_install_server_patch()


def _install_rollout_corr_dump() -> bool:
    # 训推一致性诊断：ROLLOUT_CORR_DUMP_DIR 非空才安装，生产零开销。
    try:
        from .rollout_corr_dump import install_rollout_corr_dump_patch
    except ImportError as exc:
        logger.debug("rollout_corr dump skipped (import unavailable): %s", exc)
        return False
    return install_rollout_corr_dump_patch()


SERVER_PATCH_INSTALLED = _install_server_patch()
ROLLOUT_CORR_DUMP_INSTALLED = _install_rollout_corr_dump()
