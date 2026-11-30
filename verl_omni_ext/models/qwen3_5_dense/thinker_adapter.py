"""
槽位①: Qwen3.5-Dense Thinker 训练适配器

@OmniModelBase.register("Qwen3_5ForConditionalGeneration", stage="thinker")

Qwen3.5-Dense 的架构是上游 transformers 的 ``Qwen3_5ForConditionalGeneration``。
```
"""
from typing import Any

from verl_omni.pipelines.model_base import OmniModelBase


@OmniModelBase.register("Qwen3_5ForConditionalGeneration", stage="thinker")
class Qwen35DenseThinkerAdapter(OmniModelBase):
    """Qwen3.5-Dense Thinker 训练适配器"""

    @classmethod
    def get_strip_modules(cls, model_config) -> list[str]:
        """不剥离任何模块——全量训练"""
        return []

    @classmethod
    def configure_processor(cls, model_path: str, model_config) -> Any:
        """标准 hf_processor——Qwen3.5-Dense 的 processor 类名在 verl.utils.hf_processor 白名单内"""
        from verl.utils.hf_processor import hf_processor
        return hf_processor(model_config.local_path, trust_remote_code=model_config.trust_remote_code)

    @classmethod
    def configure_tokenizer(cls, model_path: str, model_config) -> Any:
        """标准 hf_tokenizer"""
        from verl.utils.hf_tokenizer import hf_tokenizer
        return hf_tokenizer(model_config.local_path, trust_remote_code=model_config.trust_remote_code)
