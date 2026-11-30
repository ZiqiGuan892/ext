"""
Qwen3.5-Dense vllm-omni 外部模块（通过 VLLM_OMNI_EXTERNAL_MODULES 加载）

像 qwen3_5_moe 一样，Qwen3.5-Dense 直接加载上游 vLLM 的
``Qwen3_5ForConditionalGeneration``（verl-omni 提交 610403e 的 pipeline.py 明确
"loads upstream vLLM Qwen3_5 directly, no omni wrapper"），vllm-omni 源码树里
没有对应 wrapper 目录。因此**不**往 _OMNI_MODELS 注册——注册会生成指向不存在模块的
lazy model，并在 _VLLM_OMNI_MODELS 里覆盖有效的上游 vLLM 条目。
本模块在 import 期还必须把 pipeline 注册进 ``OMNI_PIPELINES``：deploy config 只带
``pipeline: <model_type>``，引擎子进程靠 GP-004 的 ``VLLM_OMNI_EXTERNAL_MODULES``
import 本模块时，不在 import 期注册则引擎侧解析 ``qwen3_5_dense_thinker_only`` 失败。
driver 侧 ``ensure_pipeline_registered`` 走同一入口，幂等。
"""
from vllm_omni.config.pipeline_registry import register_pipeline

from .pipeline import QWEN3_5_DENSE_THINKER_ONLY_PIPELINE

register_pipeline(QWEN3_5_DENSE_THINKER_ONLY_PIPELINE)
