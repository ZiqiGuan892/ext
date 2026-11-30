"""
Qwen3.5-Dense vllm-omni thinker-only pipeline 拓扑定义（frozen，对齐 vllm-omni 验证值）

验证值来源：vllm-omni 提交 610403e ``qwen3_5_dense_thinker_only``。

Stage 0: Thinker — 多模态理解 + 文本生成（单 stage，无 talker/code2wav）。
"""
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

QWEN3_5_DENSE_THINKER_ONLY_PIPELINE = PipelineConfig(
    model_type="qwen3_5_dense_thinker_only",
    model_arch="Qwen3_5ForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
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

# 与 rollout adapter 约定的旧名保持兼容
QWEN3_5_DENSE_THINKER_ONLY_STAGES = QWEN3_5_DENSE_THINKER_ONLY_PIPELINE.stages
