"""Select the existing Huanyu-capable vLLM wrapper with an isolated verl alias.

两种 ``pipeline_mode``：

- ``thinker_only``（默认）— 单阶段纯文本 AR，pipeline 定义继承 Whisper 的
  frozen 配置（``qwen3_6_whisper_thinker_only``），fork 已导出对应实现。
- ``duplex_thinker`` — 同一个单阶段拓扑，但挂原生双工控制面（sessions /
  epochs / barge），pipeline id 为 ``qwen3_6_huanyu_duplex_thinker``，由 ext
  在启动时注册。stage 0 输出 ``text``：RL policy 是 stage-0 token 流，reward
  输入全部来自它，引擎不合成音频。

三阶段 ``duplex`` 不适用于 Huanyu（没有 Talker / Code2Wav stage），显式拒绝。
"""

import os

from verl_omni.pipelines.model_base import OmniRolloutPipelineBase
from verl_omni_ext.features.fullduplex.rollout.deploy_profiles import DeployProfileMixin
from verl_omni_ext.models.qwen3_6_whisper.rollout_adapter import Qwen36WhisperRolloutAdapter

_DUPLEX_PIPELINE_MODE = "duplex_thinker"
_DUPLEX_PIPELINE_MODULE = "verl_omni_ext.models.qwen3_6_huanyu.vllm_omni.pipeline"
_DUPLEX_PIPELINE_ATTR = "QWEN36_HUANYU_DUPLEX_THINKER_PIPELINE"
_DUPLEX_STAGES_ATTR = "QWEN36_HUANYU_DUPLEX_THINKER_STAGES"


def gdn_cache_dtype_name():
    """recurrent cache 的 dtype 名，由 GDN decode 实现唯一决定。

    ``MINICPMO_GDN_FP32_REFERENCE=1`` 的纯 torch 参考递推只接受 float32
    state（``recurrent_gdn_fp32`` 开头即 raise）；置 0 落到原生 CANN 算子，
    CANN 9.1 的实现只支持 bfloat16。没有第三种选择，所以这不应该是 deploy
    yaml 里手写的自由字段——两边脱钩时要么 init 期 raise，要么静默走 bf16。
    """
    return "float32" if os.environ.get("MINICPMO_GDN_FP32_REFERENCE", "1") == "1" else "bfloat16"


@OmniRolloutPipelineBase.register("qwen3_6_huanyu")
class Qwen36HuanyuRolloutAdapter(DeployProfileMixin, Qwen36WhisperRolloutAdapter):
    """Reuse topology, not Whisper audio code.

    The inherited single llm stage uses MiniCPMO50OmniForConditionalGeneration.
    In the selected vLLM-Omni checkout that implementation dispatches to Huanyu
    by audio_config.model_type. Retain the registered vLLM pipeline ID because
    the existing backend exports the corresponding external pipeline module.
    """

    _pipeline_label = "qwen3_6_huanyu"

    @classmethod
    def _validate_pipeline_mode(cls, pipeline_mode: str) -> None:
        if pipeline_mode not in ("thinker_only", _DUPLEX_PIPELINE_MODE):
            raise ValueError(
                f"Unknown pipeline_mode={pipeline_mode!r} for qwen3_6_huanyu. Supported: "
                "'thinker_only', 'duplex_thinker'. Huanyu has no Talker/Code2Wav stages, "
                "so the 3-stage 'duplex' mode does not exist."
            )

    @classmethod
    def _duplex_spec(cls):
        """惰性解析 ext 内的 duplex pipeline 定义（CPU import 不碰 vllm_omni）。"""
        import importlib

        try:
            module = importlib.import_module(_DUPLEX_PIPELINE_MODULE)
            return getattr(module, _DUPLEX_PIPELINE_ATTR), getattr(module, _DUPLEX_STAGES_ATTR)
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                f"vllm_omni pipeline for qwen3_6_huanyu duplex_thinker not available: {exc}"
            ) from exc

    @classmethod
    def build_stage_configs(cls, pipeline_mode: str = "thinker_only") -> list:
        cls._validate_pipeline_mode(pipeline_mode)
        if pipeline_mode == _DUPLEX_PIPELINE_MODE:
            _, stages = cls._duplex_spec()
            stages = list(stages)
            assert len(stages) == 1, (
                f"Expected 1 stage in the qwen3_6_huanyu duplex-thinker pipeline, got {len(stages)}. "
                "The frozen pipeline definition in vllm_omni/pipeline.py is wrong."
            )
            return stages
        return super().build_stage_configs(pipeline_mode)

    @classmethod
    def get_pipeline_id(cls, pipeline_mode: str = "thinker_only") -> str:
        cls._validate_pipeline_mode(pipeline_mode)
        if pipeline_mode == _DUPLEX_PIPELINE_MODE:
            pipeline, _ = cls._duplex_spec()
            return pipeline.model_type
        return super().get_pipeline_id(pipeline_mode)

    @classmethod
    def ensure_pipeline_registered(cls, pipeline_mode: str = "thinker_only") -> None:
        cls._validate_pipeline_mode(pipeline_mode)
        if pipeline_mode == _DUPLEX_PIPELINE_MODE:
            from vllm_omni.config.pipeline_registry import register_pipeline

            pipeline, _ = cls._duplex_spec()
            register_pipeline(pipeline)
            return
        super().ensure_pipeline_registered(pipeline_mode)

    @classmethod
    def policy_stage_id(cls, pipeline_mode: str = "thinker_only") -> int:
        cls._validate_pipeline_mode(pipeline_mode)
        return 0

    @classmethod
    def weight_sync_stage_ids(cls, pipeline_mode: str = "thinker_only") -> list[int] | None:
        """双工和单工都只有 stage 0 接 actor 权重。"""
        cls._validate_pipeline_mode(pipeline_mode)
        if pipeline_mode == _DUPLEX_PIPELINE_MODE:
            return [0]
        return None

    # 无上游 deploy profile 可继承：Huanyu 的单阶段拓扑由 ext 冻结，RL 增量独立
    # 成文件。``thinker_only`` 不声明 profile，完全走干净仓路径。
    deploy_profiles = {
        _DUPLEX_PIPELINE_MODE: (None, "qwen3_6_huanyu_duplex_thinker.yaml"),
    }

    @classmethod
    def get_stage_engine_extras(cls, stage_id: int, pipeline_mode: str = "thinker_only") -> dict:
        cls._validate_pipeline_mode(pipeline_mode)
        extras = dict(super().get_stage_engine_extras(stage_id, pipeline_mode=pipeline_mode))
        if stage_id == 0:
            # Resolve/bind IPC handling through the actual worker factory, not
            # only the registry's best-effort external import (which may run
            # while the original extension module is still being imported).
            extras["worker_extension_cls"] = (
                "verl_omni_ext.models.qwen3_6_huanyu.worker_extension.HuanyuColocateWorkerExtension"
            )
            # Cache dtype belongs to the decode implementation, not to the
            # deploy yaml. engine_extras wins over the stage's own field
            # (stage_config.py: engine_args.update(ds.engine_extras) runs after
            # asdict), so a stale yaml value cannot override this.
            extras["mamba_ssm_cache_dtype"] = gdn_cache_dtype_name()
            # Keep generated stage extras and outer CLI kwargs consistent:
            # native deploy precedence may replace the entire additional_config.
            # This adapter belongs to the actor, not the separate GenRM pipeline.
            batch_mode = os.environ.get("HUANYU_TEXT_AB_BATCH_INVARIANT")
            if batch_mode in ("0", "1"):
                additional = dict(extras.get("additional_config", {}))
                additional["rl_config"] = {"enabled": True, "enable_batch_invariant": batch_mode == "1"}
                extras["additional_config"] = additional
        return extras
