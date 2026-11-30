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
"""``pipeline_mode="duplex_thinker"`` 用的 1-stage duplex runtime 扩展。

vLLM-Omni 的 :class:`MiniCPMO45DuplexRuntimeExtension` 只在*非终态* stage 上做
决策（``stage_id >= final_stage_id`` → ``None``），因为 3-stage 流水线里客户端
可见的决策由终态 Code2Wav stage 承载。1-stage ``duplex_thinker`` 图里 stage 0
*就是*终态，于是每个结束的 listen 段都被丢掉，客户端永远收不到
``response.listen`` 事件。

1-stage 图还有第二个缺口：stage 0 以 ``engine_output_type="text"`` 跑，
``NPUARModelRunner._build_multimodal_outputs`` 返回 ``None``，模型
``meta.special_token_ids``（``MiniCPMO45OmniForConditionalGeneration.forward``
确实产出）到不了输出。所以 ``decide_output`` 在这个图里读不到段元数据里的
``listen_token_id``。本扩展由引擎按字符串路径**无参构造**，拿不到 model
config/tokenizer，因此优先使用 verl 的 ``DuplexStrategy`` 在
``runtime_config["duplex_decision_token_ids"]`` 里下发的 id（它自己就有
config 里的 tokenizer）。没有别的来源：缺这个字段就解不出 listen 决策（只警告
一次），不读环境变量、也不在引擎里加载 checkpoint tokenizer。

本子类保留原生逻辑，只补 stage-0-即终态的分支。

注意：本模块由引擎按字符串路径 import（``duplex_runtime_extension`` 字段），
运行在 engine 进程里，可以直接 import vllm/vllm_omni。
"""

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger
from vllm_omni.experimental.fullduplex.engine.contracts import (
    DuplexOutputAction,
    DuplexOutputDecision,
)
from vllm_omni.experimental.fullduplex.minicpmo45.runtime import (
    MiniCPMO45DuplexRuntimeExtension,
    _coerce_int,
    _coerce_int_list,
    _first_completion,
    _multimodal_output,
    _special_token_ids,
)

logger = init_logger(__name__)


class VerlMiniCPMO45DuplexRuntimeExtension(MiniCPMO45DuplexRuntimeExtension):
    """补 1-stage 图用的「stage-0 即终态」决策分支。"""

    _runtime_token_ids: dict[str, int] = {}
    _warned_missing_listen_id = False

    def configure_sampling_params(self, *, runtime_config, defaults):
        # 引擎无参构造本扩展，拿不到 model config；决策 token id 由 verl 的
        # DuplexStrategy 在 runtime_config 里下发。这里只是先于 decide_output
        # 缓存下来。
        self._capture_runtime_token_ids(runtime_config)
        return super().configure_sampling_params(runtime_config=runtime_config, defaults=defaults)

    def plan_append(self, **kwargs):
        self._capture_runtime_token_ids(kwargs.get("runtime_config"))
        return super().plan_append(**kwargs)

    def _capture_runtime_token_ids(self, runtime_config: Any) -> None:
        if not isinstance(runtime_config, dict):
            return
        raw = runtime_config.get("duplex_decision_token_ids")
        if not isinstance(raw, dict):
            return
        captured = {
            name: int(value)
            for name, value in raw.items()
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        }
        if captured:
            self._runtime_token_ids = captured

    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, Any],
        output: object,
    ) -> DuplexOutputDecision | None:
        decision = super().decide_output(
            stage_id=stage_id,
            final_stage_id=final_stage_id,
            segment_finished=segment_finished,
            segment_token_ids=segment_token_ids,
            segment_output_metadata=segment_output_metadata,
            output=output,
        )
        if decision is not None:
            return decision
        if not segment_finished or stage_id != 0 or stage_id < final_stage_id:
            return None

        listen_id = self._resolve_listen_token_id(segment_output_metadata, output)
        if listen_id is None:
            return None
        completion = _first_completion(output)
        stop_reason = getattr(completion, "stop_reason", None) if completion is not None else None
        token_ids = _coerce_int_list(getattr(completion, "token_ids", None)) if completion is not None else []
        if not token_ids:
            token_ids = list(segment_token_ids)
        if _coerce_int(stop_reason) != listen_id and (not token_ids or token_ids[-1] != listen_id):
            return None

        metadata = dict(_multimodal_output(output, completion))
        metadata.update(_special_token_ids(segment_output_metadata))
        metadata.update(
            {
                "meta.listen_token_id": listen_id,
                "duplex_direct_response": True,
                "duplex_native_decision": "listen",
                "model_listen": True,
                "listen_source": "model_listen",
            }
        )
        return DuplexOutputDecision(
            action=DuplexOutputAction.DIRECT_RESPONSE,
            metadata=metadata,
        )

    def _resolve_listen_token_id(
        self,
        segment_output_metadata: dict[str, Any] | None,
        output: object,
    ) -> int | None:
        special = _special_token_ids(segment_output_metadata or {})
        special.update(_special_token_ids(_multimodal_output(output, _first_completion(output))))
        listen_id = special.get("listen_token_id")
        if isinstance(listen_id, int) and listen_id >= 0:
            return listen_id
        runtime_listen_id = self._runtime_token_ids.get("listen")
        if isinstance(runtime_listen_id, int) and runtime_listen_id >= 0:
            return runtime_listen_id
        if not type(self)._warned_missing_listen_id:
            type(self)._warned_missing_listen_id = True
            logger.warning(
                "No listen token id in output metadata or runtime_config; stage-0 listen "
                "decisions cannot be resolved in the 1-stage duplex graph."
            )
        return None
