"""Qwen3.6-Huanyu 全双工（``duplex_thinker``）pipeline 拓扑（frozen）。

拓扑与 thinker-only 相同：单个 stage 0，``MiniCPMO50OmniForConditionalGeneration``
wrapper，``model_stage="llm"``，``engine_output_type="text"``。Huanyu 的音频编码由
该 wrapper 按 ``audio_config.model_type`` 分派（见 ``rollout_adapter``），拓扑本身
不需要区分。

差异只在双工控制面：
  - ``duplex_control_enabled=True``：引擎挂 sessions / epochs / barge 决策流；
  - ``duplex_runtime_extension``：1-stage 图里 stage 0 就是终态，原生扩展
    「只在非终态 stage 决策」会把每个 listen 段丢掉，必须换成 ext 的实现；
  - ``default_deploy_config_name=None``：不继承任何上游 deploy profile，RL 增量
    由 ``deploy/qwen3_6_huanyu_duplex_thinker.yaml`` 独立提供。

复用 MiniCPM-o 5.0 的决策面（决策 token / 段元数据 / serving adapter）是当前 fork
的约定。若 Huanyu 在 fork 里有专用 runtime，只改 ``duplex_runtime_extension`` /
``duplex_serving_adapter`` 字符串即可，verl 侧接口不变。
"""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

_DUPLEX_RUNTIME_EXTENSION = (
    "verl_omni_ext.models.qwen3_6_huanyu.duplex_runtime_ext.VerlQwen36HuanyuDuplexRuntimeExtension"
)
# Huanyu 走 5.0 模型 wrapper（``MiniCPMO50OmniForConditionalGeneration``），duplex
# 会话的 serving adapter 必须同样是 5.0 那套；4.5 的 adapter 不认 5.0 的 session
# schema。
_DUPLEX_SERVING_ADAPTER = (
    "vllm_omni.experimental.fullduplex.minicpmo50.serving_adapter.MiniCPMO50ServingRuntimeAdapter"
)

QWEN36_HUANYU_DUPLEX_THINKER_PIPELINE = PipelineConfig(
    model_type="qwen3_6_huanyu_duplex_thinker",
    model_arch="MiniCPMO50OmniForConditionalGeneration",
    duplex_control_enabled=True,
    duplex_runtime_extension=_DUPLEX_RUNTIME_EXTENSION,
    duplex_serving_adapter=_DUPLEX_SERVING_ADAPTER,
    default_deploy_config_name=None,
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="llm",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            sampling_constraints={"detokenize": True},
        ),
    ),
)

QWEN36_HUANYU_DUPLEX_THINKER_STAGES = QWEN36_HUANYU_DUPLEX_THINKER_PIPELINE.stages
