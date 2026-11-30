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
"""duplex 决策策略类的解析。

上游参考实现直接在模块顶部写死
``vllm_omni.experimental.fullduplex.minicpmo45.policy.MiniCPMO45DuplexPolicy``，
那套类同时负责：token 名 → id、会话上下文文本、参考音频的 audio token 数。

**策略类由 checkpoint 决定，不由环境变量决定。** 解析链（第一环命中即止）：

1. 调用方显式给的 ``path``（``module:attr``）——只给测试与 smoke A/B 用；
2. ``model_config`` 的 HF config（``hf_config`` 属性，缺失时读 checkpoint 目录的
   ``config.json``）按 ``architectures`` / ``model_type`` 判别家族：
   - arch 含 ``MiniCPMO45`` → 4.5，含 ``MiniCPMO50`` → 5.0；
   - ``model_type == "qwen3_5_moe"``（或 arch 含 ``Qwen3_5Moe``）是 Huanyu：它的
     双工前端与 5.0 同一套契约（12 embedding per unit、同样的决策面），见
     ``verl_omni_ext.models.qwen3_6_huanyu.duplex_runtime_ext``；
   - MiniCPM-o 家族（``model_type == "minicpmo"`` 或 arch 含 ``MiniCPMO``）内部
     只有 ``version`` 能区分代次（4.5 与 5.0 的 ``model_type``/``architectures``
     逐字相同），映射见 ``_MINICPMO_VERSION_POLICY``；
3. 兜底 ``DEFAULT_POLICY_PATH``（5.0）。

MiniCPM-o 家族判别不出已知 ``version`` 时直接 raise：4.5 / 5.0 的 policy 方法体
虽逐字相同，但语义随代次变化，猜错会静默算错 stop token 与上下文预留，比启动即炸
贵得多。其余未知模型落到默认值并打 warning，不阻断非 MiniCPM-o 链路。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

MINICPMO45_POLICY_PATH = "vllm_omni.experimental.fullduplex.minicpmo45.policy:MiniCPMO45DuplexPolicy"
MINICPMO50_POLICY_PATH = "vllm_omni.experimental.fullduplex.minicpmo50.policy:MiniCPMO50DuplexPolicy"
DEFAULT_POLICY_PATH = MINICPMO50_POLICY_PATH

# MiniCPM-o 家族内部 4.5 / 5.0 的唯一区分字段是 checkpoint config 的 ``version``
# （两者 ``model_type`` 都是 ``minicpmo``、``architectures`` 都是 ``["MiniCPMO"]``）。
# 上游 vllm-omni 的 pipeline 注册用同一字段做 ``hf_config_predicate``。
_MINICPMO_VERSION_POLICY = {
    "4.5": MINICPMO45_POLICY_PATH,
    "4.6": MINICPMO50_POLICY_PATH,
}

_CACHE: dict[str, Any] = {}
_MODEL_HINT_CACHE: dict[tuple[str, str, str], str | None] = {}


def _as_dict(value: Any) -> dict[str, Any]:
    """把 DictConfig / dataclass / Mapping 尽量转成可读取的 dict（只读，不写回）。"""
    if isinstance(value, dict):
        return value
    getter = getattr(value, "items", None)
    if callable(getter):
        try:
            return {str(key): item for key, item in getter()}
        except Exception:  # noqa: BLE001 - 读不到就退化成属性访问
            return {}
    return {}


def _read_field(source: Any, name: str) -> Any:
    """先取属性，再退回 Mapping 键；都没有返回 None。"""
    if source is None:
        return None
    value = getattr(source, name, None)
    if value is not None:
        return value
    return _as_dict(source).get(name)


def _config_json_from(model_config: Any) -> dict[str, Any] | None:
    """按 checkpoint 目录读 ``config.json``；路径拿不到或读不动时返回 None。

    调用频率极低（一次解析 + 一次缓存），且只是读几百字节头部，不构成 IO 负担。
    """
    for name in ("local_path", "path", "model_path", "hf_config_path", "local_hf_config_path"):
        raw = _read_field(model_config, name)
        if not isinstance(raw, str) or not raw:
            continue
        candidate = raw
        if name.endswith("hf_config_path"):
            candidate = os.path.dirname(raw) or raw
        path = os.path.join(candidate, "config.json")
        try:
            with open(path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
        except (OSError, ValueError):
            continue
        if isinstance(loaded, dict):
            return loaded
    return None


def _hf_config_of(model_config: Any) -> Any:
    """取出 HF config：优先对象自带的 ``hf_config``，其次 checkpoint 的 config.json。"""
    hf_config = _read_field(model_config, "hf_config")
    if hf_config is not None:
        return hf_config
    # 有些调用方直接传 HF config 本身（smoke / 单测），此时它自己就带 architectures。
    if _read_field(model_config, "architectures") is not None:
        return model_config
    return _config_json_from(model_config)


def _architectures_of(hf_config: Any) -> list[str]:
    raw = _read_field(hf_config, "architectures")
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple, set)):
        return [str(item) for item in raw]
    getter = getattr(raw, "__iter__", None)
    if raw is not None and callable(getter):
        try:
            return [str(item) for item in raw]
        except Exception:  # noqa: BLE001
            return []
    return []


def policy_path_for_model_config(model_config: Any) -> Optional[str]:
    """按 checkpoint 判别 policy 路径；判别不出返回 None（交给默认值）。

    判别顺序（第一环命中即止）：
    1. ``architectures`` 里显式带代次的（``MiniCPMO45`` / ``MiniCPMO50``）；
    2. ``model_type`` 分家族——``qwen3_5_moe`` 是 Huanyu，双工前端与 5.0 同一套
       契约（12 embedding/unit、同样的决策面）；
    3. MiniCPM-o 家族（``model_type == "minicpmo"`` 或 arch 含 ``MiniCPMO``）内部
       只有 ``version`` 能区分代次：4.5 与 5.0 的 ``model_type`` 与
       ``architectures`` 逐字相同（``"minicpmo"`` / ``["MiniCPMO"]``）。上游
       vllm-omni 的 pipeline 也用同一字段做 ``hf_config_predicate``。取不到已知
      版本时 fail-closed（猜错代次会静默算错 stop token 与 session context 预留）。

    同一份 model_config 只算一次（按 model_type + version + arch 指纹缓存），因为
    判别在每条样本的预处理路径上都会被调用。
    """
    hf_config = _hf_config_of(model_config)
    if hf_config is None:
        return None
    raw_version = _read_field(hf_config, "version")
    version = str(raw_version).strip() if raw_version is not None else ""
    model_type = str(_read_field(hf_config, "model_type") or "").strip()
    architectures = _architectures_of(hf_config)

    cache_key = (model_type, version, "|".join(architectures))
    if cache_key in _MODEL_HINT_CACHE:
        return _MODEL_HINT_CACHE[cache_key]

    is_minicpmo_family = model_type == "minicpmo" or any("MiniCPMO" in arch for arch in architectures)
    is_huanyu = model_type == "qwen3_5_moe" or any("Qwen3_5Moe" in arch for arch in architectures)

    resolved: Optional[str]
    if any("MiniCPMO45" in arch for arch in architectures):
        resolved = MINICPMO45_POLICY_PATH
    elif any("MiniCPMO50" in arch for arch in architectures):
        resolved = MINICPMO50_POLICY_PATH
    elif is_huanyu:
        resolved = MINICPMO50_POLICY_PATH
    elif is_minicpmo_family:
        resolved = _MINICPMO_VERSION_POLICY.get(version)
        if resolved is None:
            _MODEL_HINT_CACHE[cache_key] = None
            raise RuntimeError(
                "Cannot map this MiniCPM-o checkpoint to a duplex policy generation: "
                f"version={version!r} (known: {sorted(_MINICPMO_VERSION_POLICY)}), "
                f"model_type={model_type!r}, architectures={architectures}. "
                "4.5 and 5.0 share model_type/architectures, so version is the only "
                "discriminator; add the generation to "
                "verl_omni_ext/features/fullduplex/rollout/policy.py rather than "
                "falling back silently: a wrong policy resolves wrong stop tokens and "
                "session-context reserves."
            )
    else:
        logger.warning(
            "duplex policy: no generation hint in checkpoint config (model_type=%r, architectures=%s, "
            "version=%r); falling back to %s",
            model_type,
            architectures,
            version,
            DEFAULT_POLICY_PATH,
        )
        resolved = None

    _MODEL_HINT_CACHE[cache_key] = resolved
    return resolved


def resolve_duplex_policy(path: Optional[str] = None, model_config: Any = None) -> Any:
    """返回 duplex 策略类（带缓存）。

    Args:
        path: 显式 ``module:attr``（测试 / smoke A/B 用），优先于 checkpoint 判别。
        model_config: 任一持有 HF config 的对象（vLLM ``OmniModelConfig``、verl
            ``HFModelConfig``、DictConfig，或 HF config 本身）。
    """
    target = path or policy_path_for_model_config(model_config) or DEFAULT_POLICY_PATH
    cached = _CACHE.get(target)
    if cached is not None:
        return cached
    module_name, sep, attr = target.partition(":")
    if not sep or not module_name or not attr:
        raise RuntimeError(
            f"Invalid duplex policy path {target!r}; expected 'module:attr' "
            "(e.g. vllm_omni.experimental.fullduplex.minicpmo50.policy:MiniCPMO50DuplexPolicy)."
        )
    import importlib

    try:
        module = importlib.import_module(module_name)
        policy_cls = getattr(module, attr)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"Cannot resolve duplex policy {target!r}; the installed vllm-omni build must ship "
            f"that module: {exc}"
        ) from exc
    for required in ("token_ids_from_tokenizer", "session_context_texts", "audio_token_count"):
        if not callable(getattr(policy_cls, required, None)):
            raise RuntimeError(f"Duplex policy {target!r} is missing classmethod {required!r}.")
    _CACHE[target] = policy_cls
    logger.info("duplex policy: %s", target)
    return policy_cls
