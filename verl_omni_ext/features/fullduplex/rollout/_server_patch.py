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
"""server actor 侧运行时注入：deploy profile 与 duplex 策略分发。

干净 verl-omni（70bb551）没有上游那套 deploy profile 支持，也没有 ``output_mode=
"duplex"`` 的策略分发。这里用运行时 setattr 复刻，避免改 verl-omni 源码（不占 L3
台账），模式与 ``features/opd/_server_patch.py`` 一致：前置断言目标存在、签名未漂移，
失败即抛（strict 语义），幂等。

注入内容：
- ``ARStrategy._write_deploy_config``：原实现 + adapter 的 ``deploy_profiles``
  （``base_config`` 继承 + delta 按 ``stage_id`` 深合并）+ CLI 字段抑制。
- ``ARStrategy.prepare_engine_args``：抑制被 adapter 拥有的字段（vLLM 的 CLI 解析器
  会重新物化默认值并广播到每个 stage 的 runtime_overrides，晚于 YAML 生效）。
- ``ARStrategy.rollout_config_cls``：换成 ext 的 ``OmniRolloutConfig``（带 ``duplex``）。
- ``vLLMOmniHttpServer._init_config``：``output_mode="duplex"`` 时选 ``DuplexStrategy``。

语义等价性：adapter 没有 ``deploy_profiles`` 时，替换函数与干净仓实现逐步一致，只多了
一个恒为空的 merge，因此对非双工运行零行为变化。
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import logging
import os
import tempfile
from typing import Any

import yaml
from verl.utils.device import get_visible_devices_keyword

from verl_omni.workers.rollout.vllm_rollout.vllm_omni_ar_strategy import ARStrategy
from verl_omni_ext.features.fullduplex.rollout.config import OmniRolloutConfig

logger = logging.getLogger(__name__)

_FLAG = "_verl_omni_ext_duplex_server_patch"
_APPLIED = False

# 与上游同义：这些是 vLLM-Omni 认可的 per-stage runtime override 字段。
_DEPLOY_RUNTIME_OVERRIDE_KEYS: frozenset[str] = frozenset()
# 由 pipeline 拓扑拥有、不属于 deploy schema 的 engine 字段。
_TOPOLOGY_OWNED_ENGINE_FIELDS = frozenset({"model_stage"})
# adapter 通过 engine_extras 声明的字段：CLI 默认值不能广播进来盖掉它。
# 目前只有 GDN recurrent cache 精度（由 rollout_adapter.gdn_cache_dtype 推导）。
_ADAPTER_OWNED_ENGINE_FIELDS = frozenset({"mamba_ssm_cache_dtype"})


def _signature_fingerprint(obj: Any) -> str:
    try:
        return hashlib.sha256(str(inspect.signature(obj)).encode()).hexdigest()[:16]
    except (TypeError, ValueError):
        return "N/A"


def _assert_method(cls: type, name: str, expected_params: tuple[str, ...]) -> Any:
    """断言方法存在且参数名未漂移；漂移即拒绝打补丁（fail-closed）。"""
    method = getattr(cls, name, None)
    if method is None or not callable(method):
        raise RuntimeError(
            f"{cls.__name__}.{name} not found; the pinned verl-omni does not match the duplex "
            "server patch. Refusing to start with a silently inactive deploy-profile patch."
        )
    params = tuple(inspect.signature(method).parameters)
    if params != expected_params:
        raise RuntimeError(
            f"{cls.__name__}.{name} signature drifted: expected {expected_params}, got {params}. "
            "Update verl_omni_ext/features/fullduplex/rollout/_server_patch.py for this verl-omni version."
        )
    return method


def _adapter_deploy_overrides(adapter_cls: Any, pipeline_mode: str) -> dict:
    """adapter 的 deploy 覆盖；没继承 ``DeployProfileMixin`` 的一律为空。

    替换后的 ``_write_deploy_config`` 是所有 adapter 共用的，非 duplex 模型
    （qwen3_5_moe 等）不能因为它多调了两个 classmethod 就炸。
    """
    method = getattr(adapter_cls, "deploy_overrides", None)
    return method(pipeline_mode=pipeline_mode) if callable(method) else {}


def _adapter_deploy_base_config(adapter_cls: Any, pipeline_mode: str) -> Any:
    method = getattr(adapter_cls, "deploy_base_config", None)
    return method(pipeline_mode=pipeline_mode) if callable(method) else None


def _merge_deploy_overrides(deploy_dict: dict[str, Any], adapter_cls: Any, pipeline_mode: str) -> None:
    """把 adapter 的 deploy 覆盖深合并进生成配置（原地修改）。

    dict 逐键合并；``stages`` / ``platforms.*.stages`` 这类 per-stage 列表按
    ``stage_id`` 逐项合并，与 vLLM-Omni 覆盖 ``base_config`` 的语义一致。
    """
    overrides = _adapter_deploy_overrides(adapter_cls, pipeline_mode)
    if not overrides:
        return

    def merge_into(base: Any, override: Any) -> None:
        if isinstance(base, dict) and isinstance(override, dict):
            for key, value in override.items():
                if key not in base:
                    base[key] = copy.deepcopy(value)
                elif isinstance(base[key], list) and isinstance(value, list):
                    base_items = {
                        item.get("stage_id"): item
                        for item in base[key]
                        if isinstance(item, dict) and "stage_id" in item
                    }
                    if not base_items:
                        base[key] = copy.deepcopy(value)
                        continue
                    for entry in value:
                        if isinstance(entry, dict) and entry.get("stage_id") in base_items:
                            merge_into(base_items[entry["stage_id"]], entry)
                        else:
                            base[key].append(copy.deepcopy(entry))
                elif isinstance(base[key], dict) and isinstance(value, dict):
                    merge_into(base[key], value)
                else:
                    base[key] = copy.deepcopy(value)
        else:
            raise TypeError(f"Deploy override shape mismatch: {type(base).__name__} vs {type(override).__name__}.")

    merge_into(deploy_dict, overrides)


def _limit_duplex_concurrency(
    deploy_dict: dict, requested: int, *, max_sessions_override: str = ""
) -> None:
    """Apply the Huanyu thinker's session and scheduler limits."""
    if requested < 1:
        raise ValueError("Duplex max_num_seqs must be positive")
    if max_sessions_override:
        try:
            max_sessions = int(max_sessions_override)
        except ValueError:
            raise ValueError("DUPLEX_MAX_SESSIONS must be a positive integer") from None
        if max_sessions < 1:
            raise ValueError("DUPLEX_MAX_SESSIONS must be a positive integer")
        capacity = min(max_sessions, requested)
        for stage in deploy_dict["stages"]:
            stage["max_num_seqs"] = capacity
        deploy_dict["duplex_session"]["max_sessions"] = capacity
        return

    for stage in deploy_dict.get("stages", []):
        if "max_num_seqs" in stage:
            stage["max_num_seqs"] = min(int(stage["max_num_seqs"]), requested)
    session = deploy_dict.get("duplex_session", {})
    if "max_sessions" in session:
        session["max_sessions"] = min(int(session["max_sessions"]), requested)


def _write_deploy_config(self, engine_kwargs, pipeline_name, adapter_cls, pipeline_mode) -> None:
    """干净仓实现的超集：adapter 可声明 ``deploy_profiles`` 并抑制 CLI 广播。"""
    adapter_cls.ensure_pipeline_registered(pipeline_mode)
    stages = adapter_cls.build_stage_configs(pipeline_mode=pipeline_mode)
    stage_ids = [stage.stage_id for stage in stages]
    policy_stage_id = adapter_cls.policy_stage_id(pipeline_mode=pipeline_mode)
    if policy_stage_id not in stage_ids:
        raise ValueError(
            f"{adapter_cls.__name__}.policy_stage_id() returned unknown stage {policy_stage_id}; "
            f"available stages are {stage_ids}."
        )
    self._policy_stage_index = stage_ids.index(policy_stage_id)
    self._policy_sampling_constraints = dict(stages[self._policy_stage_index].sampling_constraints)

    weight_sync_stage_ids = adapter_cls.weight_sync_stage_ids(pipeline_mode=pipeline_mode)
    if weight_sync_stage_ids is not None:
        unknown_stage_ids = sorted(set(weight_sync_stage_ids) - set(stage_ids))
        if unknown_stage_ids:
            raise ValueError(
                f"{adapter_cls.__name__}.weight_sync_stage_ids() returned unknown stages {unknown_stage_ids}; "
                f"available stages are {stage_ids}."
            )
    self._weight_sync_stage_ids = weight_sync_stage_ids

    pipeline_id = adapter_cls.get_pipeline_id(pipeline_mode)
    final_output_types = [stage.final_output_type for stage in stages if stage.final_output]
    adapter_combiner = getattr(adapter_cls.combine_engine_outputs, "__func__", adapter_cls.combine_engine_outputs)
    from verl_omni.pipelines.model_base import OmniRolloutPipelineBase

    default_combiner = getattr(
        OmniRolloutPipelineBase.combine_engine_outputs,
        "__func__",
        OmniRolloutPipelineBase.combine_engine_outputs,
    )
    self._rollout_output_modalities = (
        list(dict.fromkeys(final_output_types))
        if len(final_output_types) > 1 and adapter_combiner is not default_combiner
        else None
    )
    stage_extras = {
        stage.stage_id: dict(adapter_cls.get_stage_engine_extras(stage.stage_id, pipeline_mode=pipeline_mode))
        for stage in stages
    }
    capacity_fields = ("max_model_len", "max_num_batched_tokens")
    declared_in_extras = any(field in extras for extras in stage_extras.values() for field in capacity_fields)

    override_payload = _adapter_deploy_overrides(adapter_cls, pipeline_mode) or {}
    override_entries: list[dict[str, Any]] = []
    override_entries.extend(entry for entry in (override_payload.get("stages") or []) if isinstance(entry, dict))
    for platform in (override_payload.get("platforms") or {}).values():
        if isinstance(platform, dict):
            override_entries.extend(entry for entry in (platform.get("stages") or []) if isinstance(entry, dict))
    per_stage_override_keys = {
        key for entry in override_entries for key in entry if key in _DEPLOY_RUNTIME_OVERRIDE_KEYS
    }

    if declared_in_extras:
        for extras in stage_extras.values():
            for field in capacity_fields:
                extras.setdefault(field, getattr(self.server.config, field))

    # adapter 拥有的字段不能被 CLI 广播：stage 的 runtime_overrides 在 YAML 之后应用，
    # 而 vLLM-Omni 的 CLI 解析器即使收到空 flag 也会重新物化默认值。
    suppress_keys = set(_TOPOLOGY_OWNED_ENGINE_FIELDS)
    suppress_keys |= set(override_payload) & _DEPLOY_RUNTIME_OVERRIDE_KEYS
    suppress_keys |= per_stage_override_keys
    # adapter 在 engine_extras 里声明的字段同样归它所有。只抑制它真的声明了的，
    # 未声明的 adapter 行为不变。
    suppress_keys |= _ADAPTER_OWNED_ENGINE_FIELDS & {
        key for extras in stage_extras.values() for key in extras
    }
    if declared_in_extras:
        suppress_keys |= set(capacity_fields)
    for field in suppress_keys:
        engine_kwargs[field] = None
    self._deploy_suppressed_fields = frozenset(suppress_keys)

    device_control_env = get_visible_devices_keyword()
    visible_devices = os.environ.get(device_control_env, "")
    tp_size = self.server.config.tensor_model_parallel_size

    deploy_dict: dict[str, object] = {"pipeline": pipeline_id}
    base_config = _adapter_deploy_base_config(adapter_cls, pipeline_mode)
    if base_config is not None:
        deploy_dict["base_config"] = str(base_config)
    async_chunk = engine_kwargs.get("async_chunk", engine_kwargs.get("async-chunk"))
    if async_chunk is not None:
        deploy_dict["async_chunk"] = async_chunk

    if visible_devices:
        device_count = len([device for device in visible_devices.split(",") if device.strip()])
        devices = ",".join(str(device_id) for device_id in range(device_count))
        stage_ids = [stage.stage_id for stage in stages]
        deploy_dict["stages"] = [
            {
                "stage_id": stage_id,
                "devices": devices,
                "tensor_parallel_size": tp_size,
                "text_encoder_tp_size": getattr(self.server.config, "text_encoder_tp_size", 1),
                "engine_extras": stage_extras[stage_id],
            }
            for stage_id in stage_ids
        ]
    else:
        raise RuntimeError(
            f"Environment variable `{device_control_env}` is not set, cannot generate deploy config."
        )

    # 调用方显式给的 deploy config 是权威：生成会静默替换它。拓扑状态（policy
    # stage / weight sync）已经在上方算好，这里只跳过写文件。
    caller_deploy = engine_kwargs.get("deploy_config") or engine_kwargs.get("deploy-config")
    if caller_deploy:
        logger.info("Caller provided deploy_config=%r; skipping generation from topology.", caller_deploy)
        return

    _merge_deploy_overrides(deploy_dict, adapter_cls, pipeline_mode)
    if pipeline_id == "qwen3_6_huanyu_duplex_thinker":
        _limit_duplex_concurrency(
            deploy_dict,
            int(self.server.config.max_num_seqs),
            max_sessions_override=os.environ.get("DUPLEX_MAX_SESSIONS", ""),
        )
        # stage profile 会覆盖外层引擎参数，因此在合并后写入实际 rollout 显存预算。
        for stage in deploy_dict["stages"]:
            if stage["stage_id"] == policy_stage_id:
                stage["gpu_memory_utilization"] = float(self.server.config.gpu_memory_utilization)
                if os.environ.get("HUANYU_GRAPH_MODE") in {"1", "true"}:
                    stage["enforce_eager"] = self.server.config.enforce_eager
                    logger.warning(
                        "[huanyu-graph] deploy stage=%s enforce_eager=%s",
                        policy_stage_id, stage["enforce_eager"],
                    )

    yaml_str = yaml.dump(deploy_dict).strip()
    logger.info("Generated deploy config:\n%s", yaml_str)
    self.server._temp_deploy_ctx = tempfile.TemporaryDirectory(prefix="verl_omni_deploy_")
    deploy_path = os.path.join(self.server._temp_deploy_ctx.name, f"{pipeline_name}.yaml")
    try:
        with open(deploy_path, "w") as file:
            file.write(yaml_str)
    except OSError as error:
        self.server._temp_deploy_ctx.cleanup()
        self.server._temp_deploy_ctx = None
        raise RuntimeError(f"Failed to write deploy config to {deploy_path}: {error}") from error
    engine_kwargs["deploy_config"] = deploy_path
    if pipeline_id == "qwen3_6_huanyu_duplex_thinker":
        self._deploy_duplex_max_sessions = deploy_dict["duplex_session"]["max_sessions"]


def _prepare_engine_args(self, engine_args, args) -> None:
    """CLI 解析后再次清空 adapter 拥有的字段，防止默认值广播覆盖 YAML。"""
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_ar_strategy import _drop_none_mapping_values

    for field in getattr(self, "_deploy_suppressed_fields", frozenset()):
        engine_args[field] = None
    for timeout_key in ("stage_init_timeout", "init_timeout"):
        timeout_value = getattr(args, timeout_key, None)
        if timeout_value is not None:
            engine_args[timeout_key] = int(timeout_value)
    engine_args["logprobs_mode"] = getattr(self.server.config, "logprobs_mode", "processed_logprobs")
    if isinstance(engine_args.get("compilation_config"), dict):
        engine_args["compilation_config"] = _drop_none_mapping_values(engine_args["compilation_config"])


def _init_config(self, config):
    """按 ``output_mode`` 选择策略类；仅新增 duplex 分支。"""
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_diffusion_strategy import DiffusionStrategy

    engine_kwargs = getattr(config, "engine_kwargs", None) or {}
    omni_kwargs = engine_kwargs.get("vllm_omni", {}) or {}
    output_mode = omni_kwargs.get("output_mode", "diffusion")
    if output_mode == "duplex":
        from verl_omni_ext.features.fullduplex.rollout.strategy import DuplexStrategy

        strategy_cls = DuplexStrategy
    elif output_mode == "ar":
        strategy_cls = ARStrategy
    else:
        strategy_cls = DiffusionStrategy
    self._generate_strategy = strategy_cls(self)
    self._rollout_flags: dict[int, dict] = {}
    rollout_config = self._generate_strategy.init_config(config)
    if getattr(rollout_config, "seed", None) is None:
        rollout_config.seed = 42
    return rollout_config


def install_server_patch() -> bool:
    """安装全部 server 侧注入（幂等、fail-closed）。"""
    global _APPLIED, _DEPLOY_RUNTIME_OVERRIDE_KEYS

    if _APPLIED or getattr(ARStrategy, _FLAG, False):
        _APPLIED = True
        return True

    from vllm_omni.config.stage_config import deploy_runtime_override_keys
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniHttpServer

    _DEPLOY_RUNTIME_OVERRIDE_KEYS = frozenset(deploy_runtime_override_keys())

    targets = (
        (ARStrategy, "_write_deploy_config", ("self", "engine_kwargs", "pipeline_name", "adapter_cls", "pipeline_mode")),
        (ARStrategy, "prepare_engine_args", ("self", "engine_args", "args")),
        (vLLMOmniHttpServer, "_init_config", ("self", "config")),
    )
    for cls, name, expected in targets:
        original = _assert_method(cls, name, expected)
        logger.info("duplex server patch: %s.%s sig=%s", cls.__name__, name, _signature_fingerprint(original))

    ARStrategy._write_deploy_config = _write_deploy_config
    ARStrategy.prepare_engine_args = _prepare_engine_args
    vLLMOmniHttpServer._init_config = _init_config
    ARStrategy.rollout_config_cls = OmniRolloutConfig
    setattr(ARStrategy, _FLAG, True)

    # 引擎/服务进程侧的 vllm_omni 补丁（原 fork 源码里未提交的 diff，按 L2 规范
    # 运行时注入）。必须与 server patch 同进程安装：Orchestrator/data plane 都跑
    # 在这里，晚于该进程的 worker 启动就会漏掉。
    from verl_omni_ext.features.fullduplex.rollout.vllm_omni_compat import install_vllm_omni_compat

    install_vllm_omni_compat()

    _APPLIED = True
    logger.info("verl-omni duplex server patch applied (deploy profiles + duplex strategy dispatch)")
    return True


def maybe_install_server_patch() -> bool:
    """在能 import vllm_omni 的进程里安装；CPU-only 环境跳过（不破坏 import 契约）。"""
    try:
        return install_server_patch()
    except ImportError as exc:
        logger.debug("duplex server patch skipped (vllm_omni unavailable): %s", exc)
        return False
