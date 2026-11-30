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
"""deploy profile 解析辅助。

上游 verl-omni 把这套逻辑加在 ``OmniRolloutPipelineBase`` 上（``deploy_profiles`` +
``deploy_base_config`` / ``deploy_overrides``）。干净 verl-omni 没有，所以在 ext 侧
以 mixin 提供：适配器继承 :class:`DeployProfileMixin`，消费者
（``_server_patch`` 里的 ``_write_deploy_config``）按同名 classmethod 调用。

约定：``deploy_profiles[pipeline_mode] = (upstream_profile, delta)``
- ``upstream_profile``：vLLM-Omni ``deploy/`` 下的文件名，生成配置通过 ``base_config``
  继承它；
- ``delta``：适配器包内 ``deploy/`` 下的文件名，按 ``stage_id`` 深合并覆盖。
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Optional

__all__ = ["DeployProfileMixin", "vllm_omni_deploy_path", "adapter_deploy_delta"]


def vllm_omni_deploy_path(name: str) -> Path:
    """解析 vLLM-Omni ``deploy/`` 目录下的 YAML 名。"""
    import vllm_omni

    path = Path(vllm_omni.__file__).parent / "deploy" / name
    if not path.is_file():
        raise FileNotFoundError(f"vLLM-Omni deploy profile not found: {name}")
    return path


def adapter_deploy_delta(adapter_cls: type, name: str) -> dict:
    """加载适配器包内 ``deploy/<name>``，支持 ``base_config`` 继承。"""
    from vllm_omni.config.stage_config import resolve_deploy_yaml

    path = Path(inspect.getfile(adapter_cls)).parent / "deploy" / name
    if not path.is_file():
        raise FileNotFoundError(f"Adapter deploy delta not found: {path}")
    return resolve_deploy_yaml(path)


class DeployProfileMixin:
    """给 rollout 适配器补上 deploy profile 声明与解析。

    适配器只声明文件名；绝对路径在这里生成，因为 ``base_config`` 是相对生成文件
    所在目录解析的，而那是临时目录。
    """

    #: 每个 ``pipeline_mode`` 的 ``(upstream_profile, delta)``；与上游 vLLM-Omni
    #: 部署 profile 完全一致的模型什么都不用声明。
    deploy_profiles: dict[str, tuple[Optional[str], Optional[str]]] = {}

    @classmethod
    def _deploy_profile(cls, pipeline_mode: str) -> tuple[Optional[str], Optional[str]]:
        return cls.deploy_profiles.get(pipeline_mode, (None, None))

    @classmethod
    def deploy_base_config(cls, pipeline_mode: str = "thinker_only") -> Optional[str]:
        """返回生成配置要继承的上游 deploy profile 绝对路径。"""
        profile_name, _ = cls._deploy_profile(pipeline_mode)
        if profile_name is None:
            return None
        return str(vllm_omni_deploy_path(profile_name))

    @classmethod
    def deploy_overrides(cls, pipeline_mode: str = "thinker_only") -> dict:
        """返回叠加到生成配置上的 deploy 覆盖（按 ``stage_id`` 合并）。"""
        _, delta_name = cls._deploy_profile(pipeline_mode)
        if delta_name is None:
            return {}
        return adapter_deploy_delta(cls, delta_name)
