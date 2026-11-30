"""``pipeline_mode="duplex_thinker"`` 用的 Huanyu 1-stage duplex runtime 扩展。

Huanyu 的 rollout 拓扑是单 stage：stage 0 同时是终态。vLLM-Omni 原生
``MiniCPMO50DuplexRuntimeExtension`` 只在*非终态* stage 上做决策
（``stage_id >= final_stage_id`` → ``None``），直接跑会丢掉每个结束的 listen
段。这里按 5.0 的实现补「stage-0 即终态」分支——Huanyu 的模型 wrapper 是
``MiniCPMO50OmniForConditionalGeneration``，决策面必须跟 5.0 对齐（4.5 的扩展
读的是 4.5 的元数据 helper）。

本扩展由引擎按字符串路径**无参构造**，拿不到 model config/tokenizer，所以 listen
token id 优先从输出/段元数据取，取不到时用 verl 的 ``DuplexStrategy`` 在
``runtime_config["duplex_decision_token_ids"]`` 里下发的 id。缺这个字段只警告一次，
不读环境变量、也不在引擎里加载 checkpoint tokenizer。

普通请求沿用引擎的 scheduler 预算。B800 每次提交一个 960 ms unit，按
share 首轮 system + 15、续轮 17 个 token 去除原生规划多留的槽位。
"""

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger
from vllm_omni.experimental.fullduplex.engine.duplex_runtime import (
    DuplexOutputAction,
    DuplexOutputDecision,
)
from vllm_omni.experimental.fullduplex.minicpmo50.runtime import (
    MiniCPMO50DuplexRuntimeExtension,
    _coerce_int,
    _completion_token_ids,
    _first_completion,
    _multimodal_output,
    _special_token_ids,
)

logger = init_logger(__name__)


class VerlQwen36HuanyuDuplexRuntimeExtension(MiniCPMO50DuplexRuntimeExtension):
    """补 1-stage 图用的「stage-0 即终态」决策分支（5.0 决策面）。"""

    _runtime_token_ids: dict[str, int] = {}
    _warned_missing_listen_id = False

    def configure_sampling_params(self, *, runtime_config, defaults):
        self._capture_runtime_token_ids(runtime_config)
        return super().configure_sampling_params(runtime_config=runtime_config, defaults=defaults)

    def plan_append(self, **kwargs):
        config = kwargs.get("runtime_config")
        self._capture_runtime_token_ids(config)
        plan = super().plan_append(**kwargs)
        if isinstance(config, dict) and config.get("scheme01_input_schema") == "huanyu_scheme01_input_v1":
            from verl_omni_ext.features.fullduplex.scheme01_worker import apply_prompt_budget

            return apply_prompt_budget(plan, config, kwargs["payload"])
        return plan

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
        token_ids = _completion_token_ids(completion) if completion is not None else []
        if not token_ids:
            token_ids = list(segment_token_ids)
        if _coerce_int(stop_reason) != listen_id and (not token_ids or token_ids[-1] != listen_id):
            return None

        output_metadata = _multimodal_output(output, completion)
        special_token_ids = _special_token_ids(segment_output_metadata)
        special_token_ids.update(_special_token_ids(output_metadata))
        metadata = dict(output_metadata)
        for key, value in special_token_ids.items():
            metadata.setdefault(f"meta.{key}", value)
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
