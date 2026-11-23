"""
槽位②: Qwen3.5-Dense 推理侧拓扑适配器

@OmniRolloutPipelineBase.register("qwen3_5_dense")

拓扑定义在 ``verl_omni_ext.models.qwen3_5_dense.vllm_omni.pipeline``，对齐
vllm-omni 提交 610403e 的验证值（model_type ``qwen3_5_dense_thinker_only``）。
样板逻辑收敛在基类 ``PipelineFwdAdapter``。
"""
from verl_omni.pipelines.model_base import OmniRolloutPipelineBase

from verl_omni_ext.models.common import PipelineFwdAdapter


@OmniRolloutPipelineBase.register("qwen3_5_dense")
class Qwen35DenseRolloutAdapter(PipelineFwdAdapter):
    """Qwen3.5-Dense 推理拓扑"""

    _pipeline_module = "verl_omni_ext.models.qwen3_5_dense.vllm_omni.pipeline"
    _pipeline_attr = "QWEN3_5_DENSE_THINKER_ONLY_PIPELINE"
    _stages_attr = "QWEN3_5_DENSE_THINKER_ONLY_STAGES"
    _pipeline_label = "qwen3_5_dense"
