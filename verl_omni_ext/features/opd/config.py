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

"""Omni 蒸馏配置：为 verl on-policy 蒸馏路径新增 ``vllm_omni`` rollout 引擎
支持与 hidden-state（nitrobrew）loss mode（消费 teacher hidden states，新增
``kd_temperature``）。

另含多教师条目的 teacher 模板默认值继承（纯配置逻辑）：上游多教师分支 ``pop`` 掉
``teacher_model`` 模板后，裸条目只拿到 ``RolloutConfig`` 的类默认值；本模块的
``OmniDistillationConfig`` 在解析前把模板 inference 默认值补进缺失键，并在同一
``__post_init__`` 路径统一校验 ``load_format='dummy'``。
"""

import logging
from dataclasses import MISSING, FrozenInstanceError, dataclass, fields
from typing import Optional

from omegaconf import DictConfig, OmegaConf
from verl.trainer.distillation.losses import DistillationLossSettings
from verl.workers.config import DistillationConfig, DistillationLossConfig, DistillationTeacherModelConfig

logger = logging.getLogger(__name__)
logger.setLevel("WARN")

__all__ = [
    "OmniDistillationConfig",
    "OmniDistillationTeacherModelConfig",
    "OmniDistillationLossConfig",
    "OmniDistillationLossSettings",
]

# Loss modes that consume per-position teacher hidden states.
HIDDEN_STATE_LOSS_MODES = ("nitrobrew", "nitrobrew_reverse_kl")


@dataclass
class OmniDistillationLossSettings(DistillationLossSettings):
    """Loss settings for the omni path."""

    use_hidden_states: bool = False

    def __post_init__(self):
        self.names = [self.names] if isinstance(self.names, str) else self.names
        if sum([self.use_topk, self.use_estimator, self.use_hidden_states]) != 1:
            raise ValueError(
                "Exactly one of use_topk, use_estimator, use_hidden_states must be True, "
                f"but got {self.use_topk}, {self.use_estimator}, {self.use_hidden_states}."
            )


@dataclass
class OmniDistillationTeacherModelConfig(DistillationTeacherModelConfig):
    """Teacher config accepting ``inference.name == "vllm_omni"``。

    CPU 测试的独立副本（逐字一致 verl-omni mainline）；生产 teacher ``_target_``
    用 verl-omni 那份，勿引用本副本。
    """

    def _validate_topk_logprobs(self, use_topk: bool, topk: Optional[int]) -> None:
        if not use_topk:
            return
        if topk is None:
            raise ValueError("topk must be specified when use_topk is True.")

        if self.inference.name != "vllm_omni":
            raise ValueError(f"the inference.name should be 'vllm_omni', got {self.inference.name}")

        engine_kwargs = self.inference.engine_kwargs
        omni_engine_kwargs = dict(engine_kwargs.get("vllm_omni", {}))
        max_logprobs = omni_engine_kwargs.get("max_logprobs")
        if max_logprobs is None:
            omni_engine_kwargs["max_logprobs"] = topk
            max_logprobs = topk
        if max_logprobs < topk:
            raise ValueError(
                f"vllm_omni max_logprobs ({max_logprobs}) must be >= distillation_loss topk "
                f"({topk}) to enable distillation loss computation."
            )
        engine_kwargs["vllm_omni"] = omni_engine_kwargs


@dataclass
class OmniDistillationLossConfig(DistillationLossConfig):
    """Loss config for the omni path.

    Adds ``kd_temperature``; hidden-state（nitrobrew）modes 不在 verl 注册表里，
    它们的 ``loss_settings`` 在这里以 ``use_hidden_states=True`` 合成。
    """

    kd_temperature: float = 1.0

    def __post_init__(self):
        if self.loss_mode in HIDDEN_STATE_LOSS_MODES:
            self._mutable_fields.add("loss_settings")
            if self.loss_settings is None:
                self.loss_settings = OmniDistillationLossSettings(names=self.loss_mode, use_hidden_states=True)
            else:
                self.loss_settings = OmniDistillationLossSettings(**self.loss_settings.__dict__)
                if not self.loss_settings.use_hidden_states:
                    raise ValueError("loss_settings.use_hidden_states must be True for hidden-state loss modes.")

            if self.policy_loss_mode != "vanilla":
                raise NotImplementedError(
                    f"Only vanilla policy loss is currently supported when use_policy_gradient is True, "
                    f"but got {self.policy_loss_mode}."
                )
            if self.use_policy_gradient:
                raise ValueError(
                    f"loss_mode={self.loss_mode!r} full-vocabulary KL is a supervised distillation loss "
                    "(use_policy_gradient=False), so the whole-vocab signal is backpropagated directly. "
                    "Set distillation.distillation_loss.use_policy_gradient=false."
                )
            return

        # Non-hidden modes delegate to verl's registry + validations.
        super().__post_init__()


@dataclass
class OmniDistillationConfig(DistillationConfig):
    """``DistillationConfig`` + 多教师条目继承 teacher 模板默认值。

    verl 的 ``_resolve_teacher_models`` 在多教师分支直接 ``pop("teacher_model")``，
    裸条目（``+distillation.teacher_models.teacher_modelN.*``）拿到的是
    ``RolloutConfig`` 的**数据类默认值**（``load_format='dummy'``、
    ``enforce_eager=False``），distillation.yaml 模板里的值全部丢失。这里在
    解析前把模板 inference 默认值补进缺失键（显式值不动），解析后再对残留的
    ``dummy`` 做兜底纠正。

    用法：启动脚本加一行
    ``distillation._target_=verl_omni_ext.features.opd.config.OmniDistillationConfig``。
    继承逻辑是本文件下方的模块级辅助函数（纯配置函数，对所有 inference 字段通用）；
    校验也在这里统一完成（``__post_init__`` 的解析路径），未声明该行时上游行为不变。
    """

    def _resolve_teacher_models(self):
        inherited, template_defaults = inherit_teacher_template_defaults(self.teacher_models)
        if inherited:
            report_defaults_inheritance(inherited, template_defaults)

        resolved = super()._resolve_teacher_models()
        self._validate_teacher_load_format(resolved)
        return resolved

    @staticmethod
    def _validate_teacher_load_format(teacher_models) -> None:
        """统一校验：教师权重只来自磁盘 checkpoint，``load_format='dummy'`` 无合法用途。

        继承对三种条目形态都通用，但若某条路径仍停留在 schema 类默认 ``dummy``
        （例如未来 verl 改了条目构造方式），这里在配置解析期 fail-fast，而不是让
        教师以随机权重起引擎、训练若干小时后才发现 verify 全是噪声。
        """
        dummy = [
            str(key)
            for key, teacher in (teacher_models or {}).items()
            if getattr(getattr(teacher, "inference", None), "load_format", None) == "dummy"
        ]
        if dummy:
            raise ValueError(
                f"teacher inference.load_format='dummy' [{dummy}]：教师会以随机权重起引擎，"
                "蒸馏目标退化为噪声（verify A/B top1≈0、loss≈ln(V)）。请确认启动脚本声明了 "
                "distillation._target_=verl_omni_ext.features.opd.config.OmniDistillationConfig"
                "（多教师裸条目据此继承 teacher 模板默认值），或在对应教师条目上显式写 "
                "+distillation.teacher_models.teacher_modelN.inference.load_format=auto。"
            )


# =============================================================================
# 多教师条目继承 distillation.yaml 的 teacher 模板默认值（纯配置逻辑，CPU 安全）
# =============================================================================
#
# **上游行为**：``distillation.yaml`` 只给 ``teacher_models.teacher_model`` 这一个模板
# 条目写了全套默认值（``_target_`` + ``inference`` 下 ``load_format: auto``、
# ``enforce_eager: true``、prompt/response 长度插值等）；多教师用 hydra 的
# ``+distillation.teacher_models.teacher_modelN.*`` 新增条目时，这些节点是裸条目，
# 不参与任何模板合并。``DistillationConfig._resolve_teacher_models`` 多教师分支直接
# ``pop("teacher_model")``，剩余条目经 ``omega_conf_to_dataclass`` 按
# ``DistillationTeacherModelConfig`` 的结构化 schema 合并——缺省字段一律落
# ``RolloutConfig`` 的**类默认值**，而不是 yaml 模板值。
#
# 实测后果（MiniCPM-o MoPD）：教师以随机权重起 vLLM 引擎（``load_format`` 落到类默认
# ``dummy``），且教师 replica 从不接收训练侧 ``update_weights``（checkpoint engine
# 只挂 actor replica），教师 logits 一直是近似均匀分布。verify 表现：A 组
# ``top1=0 overlap=0 |Δlp|≈0.7``（健康 ≈1e-6），B 组 ``gap≈-12.2 top1Δ≈12.27``，
# ``loss≈12.28≈ln(V)``——不报错，蒸馏目标变成噪声。
#
# 规则只有一条，对所有 inference 字段通用：
# - 裸条目（dict / DictConfig）：模板默认值补进**缺失键**，显式写的值不动；
# - 已实例化条目（自带 ``_target_``）：无法区分「显式写了」与「schema 默认值」，
#   因此只把**当前值仍等于类默认值**的字段替换为模板值。
#
# 注意：``instantiate(_convert_="partial")`` 之后 ``teacher_models`` 已是普通 ``dict``，
# 多教师条目可能是 ``dict``、``DictConfig`` 或已实例化数据类；三种形态都处理。

_TEMPLATE_ENTRY = "teacher_model"

# 允许写回容器的模板值类型；dataclass 实例（profiler / checkpoint_engine 等）不搬，
# 交由结构化 schema 自行补默认值。
_PLAIN_SCALARS = (str, int, float, bool, type(None))


def _class_field_defaults(cls) -> dict:
    """取数据类字段的类级默认值（不实例化，避开 ``MISSING`` 字段）。"""
    out = {}
    for f in fields(cls):
        if f.default is not MISSING:
            out[f.name] = f.default
        elif f.default_factory is not MISSING:  # type: ignore[misc]
            out[f.name] = f.default_factory()  # type: ignore[misc]
    return out


def _plain_value_ok(value) -> bool:
    if isinstance(value, _PLAIN_SCALARS):
        return True
    if isinstance(value, list):
        return all(isinstance(item, _PLAIN_SCALARS) for item in value)
    if isinstance(value, dict):
        try:
            OmegaConf.create(value)
        except Exception:
            return False
        return True
    return False


def _node_to_map(node) -> dict | None:
    """把 inference 节点（普通 dict / DictConfig）统一成普通 dict。

    ``None`` 表示节点不是容器（例如条目已被实例化成数据类），无法判读。
    """
    if isinstance(node, DictConfig):
        container = OmegaConf.to_container(node, resolve=True)
        return container if isinstance(container, dict) else {}
    if isinstance(node, dict):
        return dict(node)
    return None


def _entry_inference_map(entry) -> dict | None:
    """取多教师条目**显式写的** inference；``None`` 表示条目已实例化。"""
    if isinstance(entry, DictConfig | dict):
        node = entry.get("inference")
        return {} if node is None else (_node_to_map(node) or {})
    return None


def _set_entry_inference(entry, merged: dict) -> None:
    """把合并后的 inference 写回裸条目（dict / DictConfig 两种形态）。"""
    if isinstance(entry, dict) and not isinstance(entry, DictConfig):
        entry["inference"] = merged
        return
    merged_cfg = OmegaConf.create(merged)
    try:
        entry["inference"] = merged_cfg
    except Exception:
        # hydra 的 struct 模式不允许新增键；临时打开该节点。
        OmegaConf.set_struct(entry, False)
        entry["inference"] = merged_cfg


def _set_instance_field(inference, name: str, value) -> None:
    """给已实例化的 inference 写字段；``BaseConfig`` 冻结时直接落 ``__dict__``。"""
    try:
        setattr(inference, name, value)
    except (FrozenInstanceError, AttributeError):
        object.__setattr__(inference, name, value)


def _template_inference_defaults(template) -> dict:
    """从 ``teacher_model`` 模板提取 inference 默认值。

    模板是 hydra 实例化后的 ``DistillationTeacherModelConfig``（生产里 ``inference``
    是 ``RolloutConfig``）：``temperature`` / ``prompt_length`` 等插值已在实例化时
    解析成具体值，直接照抄即可。也兼容未实例化的 dict 模板（CPU 单测手工构造）。
    """
    inference = getattr(template, "inference", None)
    if inference is None and isinstance(template, dict):
        inference = template.get("inference")

    as_map = _node_to_map(inference)
    if as_map is not None:
        return {
            key: value
            for key, value in as_map.items()
            if not str(key).startswith("_") and _plain_value_ok(value)
        }
    if inference is None:
        return {}

    defaults = {}
    for f in fields(inference):
        if f.name.startswith("_"):
            continue
        value = getattr(inference, f.name, None)
        if _plain_value_ok(value):
            defaults[f.name] = value
    return defaults


def _inherit_into_instance(entry, defaults: dict) -> list[str]:
    """已实例化条目：把「当前仍是 schema 类默认值」的字段替换成模板值。

    ``_target_`` 条目由 hydra 按 schema 构造，未写的字段已是类默认值；显式写了、
    且值与类默认值不同的字段保持不变（无法区分「显式写成类默认值」，按保持处理）。
    """
    inference = getattr(entry, "inference", None)
    if inference is None or isinstance(inference, DictConfig | dict):
        return []
    class_defaults = _class_field_defaults(type(inference))
    replaced = []
    for name, value in defaults.items():
        if name not in class_defaults or class_defaults[name] == value:
            continue
        if getattr(inference, name, object()) != class_defaults[name]:
            continue
        _set_instance_field(inference, name, value)
        replaced.append(name)
    return replaced


def inherit_teacher_template_defaults(teacher_models) -> tuple[list[tuple[str, list[str]]], dict]:
    """把模板 inference 默认值补进每个多教师条目。

    Returns:
        ``([(entry_name, 继承的字段), ...], 模板默认值)``；report 为空表示无需处理。
    """
    if teacher_models is None or len(teacher_models) <= 1:
        return [], {}
    try:
        template = teacher_models[_TEMPLATE_ENTRY]
    except (KeyError, TypeError):
        return [], {}
    defaults = _template_inference_defaults(template)
    if not defaults:
        return [], {}

    report: list[tuple[str, list[str]]] = []
    for name in list(teacher_models.keys()):
        if name == _TEMPLATE_ENTRY:
            continue
        entry = teacher_models[name]
        explicit_map = _entry_inference_map(entry)
        if explicit_map is None:
            inherited = _inherit_into_instance(entry, defaults)
        else:
            merged = dict(defaults)
            merged.update(explicit_map)
            inherited = [key for key in defaults if key not in explicit_map]
            if not inherited:
                continue
            _set_entry_inference(entry, merged)
        if inherited:
            report.append((str(name), inherited))
    return report, defaults


def report_defaults_inheritance(report: list[tuple[str, list[str]]], defaults: dict) -> None:
    """打印继承结果；只把「与该字段类默认值不同」的键列为值得注意的差异。"""
    from verl.workers.config import RolloutConfig

    baseline = _class_field_defaults(RolloutConfig)
    parts = []
    for name, keys in report:
        interesting = sorted(
            key for key in keys if key in baseline and baseline[key] != defaults.get(key)
        )
        label = f"{name}(+{len(keys)} keys)"
        if interesting:
            label += f" notable={interesting}"
        parts.append(label)
    print(
        "[opd] 多教师条目已继承 distillation.yaml 的 teacher 模板默认值: "
        + ", ".join(parts)
        + "。这些条目（+distillation.teacher_models.teacher_modelN.*）不会自动带上"
        " teacher_model 模板的 inference 默认值；不继承时这些字段会退回 "
        "RolloutConfig 的类默认值（例如 load_format='dummy' 会让教师以随机权重起引擎、"
        "enforce_eager 从 true 变 false）。",
        flush=True,
    )
