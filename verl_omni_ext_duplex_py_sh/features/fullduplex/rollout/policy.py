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

阶段 2 换模型（qwen3.6-whisper）时策略类会换，所以这里把「类从哪来」抽成一次性
解析：默认 miniCPM-o 4.5，可用环境变量 ``VERL_OMNI_DUPLEX_POLICY`` 指定
``module:attr``。解析失败直接抛（fail-closed）：拿不到策略类时 stop token /
上下文预留都会静默算错，最后表现为 reward 慢慢偏掉，比启动即炸贵得多。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_POLICY_PATH = "vllm_omni.experimental.fullduplex.minicpmo45.policy:MiniCPMO45DuplexPolicy"

_CACHE: dict[str, Any] = {}


def resolve_duplex_policy(path: Optional[str] = None) -> Any:
    """返回 duplex 策略类（带缓存）。``path`` 形如 ``module:attr``。"""
    target = path or os.environ.get("VERL_OMNI_DUPLEX_POLICY") or DEFAULT_POLICY_PATH
    cached = _CACHE.get(target)
    if cached is not None:
        return cached
    module_name, sep, attr = target.partition(":")
    if not sep or not module_name or not attr:
        raise RuntimeError(
            f"Invalid duplex policy path {target!r}; expected 'module:attr' "
            "(e.g. vllm_omni.experimental.fullduplex.minicpmo45.policy:MiniCPMO45DuplexPolicy)."
        )
    import importlib

    try:
        module = importlib.import_module(module_name)
        policy_cls = getattr(module, attr)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"Cannot resolve duplex policy {target!r}; set VERL_OMNI_DUPLEX_POLICY to the policy class "
            f"shipped with the installed vllm-omni build: {exc}"
        ) from exc
    for required in ("token_ids_from_tokenizer", "session_context_texts", "audio_token_count"):
        if not callable(getattr(policy_cls, required, None)):
            raise RuntimeError(f"Duplex policy {target!r} is missing classmethod {required!r}.")
    _CACHE[target] = policy_cls
    logger.info("duplex policy: %s", target)
    return policy_cls
