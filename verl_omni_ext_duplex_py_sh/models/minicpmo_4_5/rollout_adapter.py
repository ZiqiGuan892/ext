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
"""MiniCPM-o 4.5 rollout pipeline adapter（thinker-only AR + 全双工）。

vLLM-Omni 只提供 3-stage MiniCPM-o 4.5 pipeline，其 stage 0 为 Talker 输出
``engine_output_type="latent"``。RL 训练在 ``minicpmo_4_5`` 这个名字下分三条路径：

- ``thinker_only`` — 纯文本 AR 训练。运行期克隆 stage 0 并把
  ``engine_output_type`` 改成 ``"text"``。
- ``duplex`` — 全双工语音训练。原生 3-stage pipeline（thinker → talker →
  code2wav）在 duplex session（``session_mode: duplex``）下跑；RL 侧增量放在本包
  ``deploy/minicpmo_4_5_duplex.yaml``，叠在 vLLM-Omni 的
  ``deploy/minicpmo_4_5.yaml`` 之上。
- ``duplex_thinker`` — 只用 thinker 引擎跑 duplex 流程：原生双工控制面
  （sessions / epochs / barge / 决策流）只挂 stage 0，不带 Talker/Code2Wav。
  RL policy 是 stage-0 token 流，reward 输入（``duplex_text`` /
  ``duplex_timeline`` / ``duplex_stop_distance``）全部来自 stage-0 输出，所以引擎
  根本不需要合成音频——``final_audio`` 缺席，verl 的双工流程把它当可选项。用它在
  单卡上先验证 rollout→logprob→trainer 数据通路，再上合成 stage。

本适配器覆盖干净 verl-omni 自带的 ``minicpmo_4_5`` thinker-only 适配器
（``OmniRolloutPipelineBase._registry`` 后注册者胜）。加载顺序由
``VERL_USE_EXTERNAL_MODULES=verl_omni,verl_omni_ext`` 保证：verl_omni 先注册、
本包后注册。
"""

from dataclasses import replace

from vllm_omni.config.pipeline_registry import register_pipeline
from vllm_omni.config.stage_config import PipelineConfig
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE

from verl_omni.pipelines.minicpm.vllm_plugin import assert_entry_point_installed
from verl_omni.pipelines.model_base import OmniRolloutPipelineBase

from verl_omni_ext.features.fullduplex.rollout.deploy_profiles import DeployProfileMixin

# 走全双工流程（相对 ``thinker_only`` 纯 AR）的模式。
_DUPLEX_PIPELINE_MODES = ("duplex", "duplex_thinker")

MINICPMO_4_5_THINKER_ONLY_PIPELINE = PipelineConfig(
    model_type="minicpmo_4_5_thinker_only",
    model_arch="MiniCPMO45OmniForConditionalGeneration",
    # 与 3-stage pipeline 相同的 4.5 路由契约：共享的 ``MiniCPMO`` 架构名不能
    # 把 2.6 的 checkpoint 也捞进来。
    hf_architectures=("MiniCPMO", "MiniCPMO45OmniForConditionalGeneration"),
    hf_config_predicate=lambda config: str(getattr(config, "version", "")) == "4.5",
    # 新建的 PipelineConfig 不带 duplex_runtime_extension /
    # duplex_control_enabled / default_deploy_config_name，所以按字段值解析
    # deploy config 时不会误拉 3-stage 的 minicpmo_4_5.yaml。
    stages=(
        replace(
            MINICPMO_4_5_PIPELINE.stages[0],
            engine_output_type="text",
        ),
    ),
)


# ``pipeline_mode="duplex_thinker"`` 的引擎拓扑：只有 stage 0，但挂着原生双工
# 控制面（sessions / epochs / barge）。用 ``replace()`` 克隆可保留
# ``duplex_control_enabled`` 以及 MiniCPM-o 4.5 的 duplex runtime/serving
# adapter；stage 0 输出 ``text``（1-stage 图里没人消费它的 latent），并清空
# ``default_deploy_config_name``，防止 deploy-config 解析误拉 3-stage 的
# ``minicpmo_4_5.yaml``。
MINICPMO_4_5_DUPLEX_THINKER_PIPELINE = replace(
    MINICPMO_4_5_PIPELINE,
    model_type="minicpmo_4_5_duplex_thinker",
    default_deploy_config_name=None,
    # 这里 stage 0 同时是终态，原生扩展「只在非终态 stage 决策」的闸门会把每个
    # listen 段都丢掉。
    duplex_runtime_extension=(
        "verl_omni_ext.models.minicpmo_4_5.duplex_runtime_ext.VerlMiniCPMO45DuplexRuntimeExtension"
    ),
    stages=(
        replace(
            MINICPMO_4_5_PIPELINE.stages[0],
            engine_output_type="text",
        ),
    ),
)


@OmniRolloutPipelineBase.register("minicpmo_4_5")
class MiniCPMORolloutAdapter(DeployProfileMixin, OmniRolloutPipelineBase):
    """MiniCPM-o 4.5 的 rollout 拓扑适配器。

    注册键 ``model_type="minicpmo_4_5"``，三种 ``pipeline_mode``：

    - ``thinker_only``（默认）— 运行期克隆 vLLM-Omni ``MINICPMO_4_5_PIPELINE``
      的 stage 0，把 ``engine_output_type`` 从 ``latent``（Talker 桥）改成
      ``text``。
    - ``duplex`` — 原生 3-stage pipeline 原样跑。``deploy_base_config`` 继承
      vLLM-Omni 的 ``minicpmo_4_5.yaml``（本身已 ``session_mode: duplex``），
      ``deploy_overrides`` 在其上叠 RL 增量；AR strategy 生成的 deploy YAML 按
      ``stage_id`` 深合并两者。
    - ``duplex_thinker`` — 只用 thinker 引擎跑 duplex 流程：1-stage
      ``MINICPMO_4_5_DUPLEX_THINKER_PIPELINE`` 把原生双工控制面挂在 stage 0 上
      （无 Talker/Code2Wav），单卡放得下，sessions / epochs / barge 和 stage-0
      policy 流都正常。``final_audio`` 缺席，RL 只消费 stage-0 输出。

    MiniCPM-o 的 Talker / Code2Wav stage 只在 duplex 路径里参与集成；训练
    纯 Talker/Code2Wav rollout 需要另写适配器。
    """

    @classmethod
    def _validate_pipeline_mode(cls, pipeline_mode: str) -> None:
        if pipeline_mode not in ("thinker_only", *_DUPLEX_PIPELINE_MODES):
            raise ValueError(
                f"Unknown pipeline_mode={pipeline_mode!r}. MiniCPM-o 4.5 supports: "
                "'thinker_only', 'duplex', 'duplex_thinker'."
            )

    @classmethod
    def build_stage_configs(cls, pipeline_mode="thinker_only"):
        """返回 *pipeline_mode* 对应的 stage 拓扑。

        Raises:
            ValueError: 请求了不支持的模式。
        """
        cls._validate_pipeline_mode(pipeline_mode)
        if pipeline_mode == "duplex":
            stages = list(MINICPMO_4_5_PIPELINE.stages)
            # 防上游静默改拓扑。
            assert len(stages) == 3, (
                f"Expected 3 stages in the MiniCPM-o 4.5 duplex pipeline, got {len(stages)}. "
                "vLLM-Omni may have changed the pipeline definition."
            )
            return stages
        if pipeline_mode == "duplex_thinker":
            stages = list(MINICPMO_4_5_DUPLEX_THINKER_PIPELINE.stages)
            assert len(stages) == 1, (
                f"Expected 1 stage in the MiniCPM-o 4.5 duplex-thinker pipeline, got {len(stages)}. "
                "The runtime clone of MINICPMO_4_5_PIPELINE.stages[0] is wrong."
            )
            return stages
        stages = list(MINICPMO_4_5_THINKER_ONLY_PIPELINE.stages)
        assert len(stages) == 1, (
            f"Expected 1 stage in the thinker-only pipeline, got {len(stages)}. "
            "The runtime clone of MINICPMO_4_5_PIPELINE.stages[0] is wrong."
        )
        return stages

    @classmethod
    def get_pipeline_id(cls, pipeline_mode: str = "thinker_only") -> str:
        """返回 *pipeline_mode* 的 vLLM-Omni pipeline model_type。

        ``duplex`` 用原生 3-stage 的 ``minicpmo_4_5`` id，而不是 thinker-only
        克隆的 id。
        """
        cls._validate_pipeline_mode(pipeline_mode)
        if pipeline_mode == "duplex":
            return MINICPMO_4_5_PIPELINE.model_type
        if pipeline_mode == "duplex_thinker":
            return MINICPMO_4_5_DUPLEX_THINKER_PIPELINE.model_type
        return MINICPMO_4_5_THINKER_ONLY_PIPELINE.model_type

    @classmethod
    def ensure_pipeline_registered(cls, pipeline_mode: str = "thinker_only") -> None:
        """在 vLLM-Omni 里注册 *pipeline_mode* 的 pipeline。

        thinker-only 注册前先查插件入口点，让 stale plugin 在引擎核心起进程之前
        就报出来。duplex 路径注册原生 pipeline（不做插件断言——它用的是 vanilla
        arch 类）。
        """
        # TODO: pin bump 时连同 vllm_plugin 模块一起删掉——插件入口点合法消失后
        # 这个断言会失败。
        cls._validate_pipeline_mode(pipeline_mode)
        if pipeline_mode == "duplex":
            register_pipeline(MINICPMO_4_5_PIPELINE)
            return
        if pipeline_mode == "duplex_thinker":
            register_pipeline(MINICPMO_4_5_DUPLEX_THINKER_PIPELINE)
            return
        assert_entry_point_installed()
        register_pipeline(MINICPMO_4_5_THINKER_ONLY_PIPELINE)

    @classmethod
    def get_engine_hf_overrides(cls, pipeline_mode: str = "thinker_only") -> dict:
        """两个 encoder 都保持开启——prompt 可能同时带视觉和音频。"""
        return {}

    @classmethod
    def weight_sync_stage_ids(cls, pipeline_mode: str = "thinker_only") -> list[int] | None:
        """duplex 模式下只有 Thinker stage 接收 actor 权重。

        Stage 1（Talker）和 Stage 2（Code2Wav）各自持有独立 checkpoint，RL 期间
        保持冻结；把 Thinker 权重同步进去会破坏语音合成路径。thinker-only 模式
        回退默认（全部 stage——也就是唯一那个克隆 stage）。
        """
        cls._validate_pipeline_mode(pipeline_mode)
        if pipeline_mode in _DUPLEX_PIPELINE_MODES:
            return [0]
        return None

    @classmethod
    def policy_stage_id(cls, pipeline_mode: str = "thinker_only") -> int:
        """Thinker stage 定义 RL policy（文本 + 决策 token）。"""
        cls._validate_pipeline_mode(pipeline_mode)
        return 0

    @classmethod
    def get_stage_engine_extras(cls, stage_id: int, pipeline_mode: str = "thinker_only") -> dict:
        """返回 *pipeline_mode* 的 per-stage 引擎覆盖。

        duplex 模式跑 duplex pipeline；per-stage 旋钮（显存切分、容量、connector）
        放在 deploy_overrides 里。
        """
        cls._validate_pipeline_mode(pipeline_mode)
        if pipeline_mode in _DUPLEX_PIPELINE_MODES:
            return {}
        if pipeline_mode == "thinker_only" and stage_id == 0:
            return {
                # 纯 vLLM LLM 类：支持 logprob（omni wrapper 把
                # logprobs_tensors 写死成 None），权重名也是 thinker-LLM-only，
                # 与 merged-LoRA 同步对得上。
                "model_arch": "MiniCPMO45OmniLLMForConditionalGeneration",
                # TODO: vllm-omni 的 AR async scheduler 转发 is_stale 之后删掉。
                # 它会丢掉这个标志，置零事件之后逃出 drain 判定的帧会在
                # vllm 的 async_scheduler.py 里撞断言（KV cache 开始抢占时）。
                # 上游 MiniCPM-o deploy profile 也钉了这条。
                "async_scheduling": False,
            }
        return {}

    # duplex 模式继承 vLLM-Omni 的 MiniCPM-o 4.5 deploy profile——它已经带着
    # duplex session 接线（session_mode / duplex_session / connectors / platform
    # 块）——再把本包 ``deploy/`` 下的 RL 增量叠上去。``thinker_only`` 不共享
    # 上游 profile：它的 1-stage 拓扑是 verl 克隆出来的，输出类型不同。
    deploy_profiles = {
        "duplex": ("minicpmo_4_5.yaml", "minicpmo_4_5_duplex.yaml"),
        "duplex_thinker": ("minicpmo_4_5.yaml", "minicpmo_4_5_duplex_thinker.yaml"),
    }

    @classmethod
    def postprocess_agent_loop_output(cls, output, *, tokenizer, response_length: int):
        """把模型原生 policy 流映射成 RL policy 序列。

        duplex policy 就是 stage-0 token 流：MiniCPM 的决策 token
        （``<|listen|>`` / ``<|speak|>``）加上 thinker 生成的 assistant 文本。
        ``omni_single_turn_agent`` 跑的是标准循环，已经把这个流和音频 prompt 合
        并、并一对一对齐了 ``response_mask`` / ``response_logprobs``（按 duplex
        设计：每个 policy token 都参与训练，决策 token 也不例外——模型要学*何时
        开口*）。这里不需要再整形，但契约归适配器所有，所以重新断言 ``run()``
        依赖的形状，并在 reward manager 需要的 duplex transcript 被中途丢掉时
        大声失败。
        """
        sequence_length = len(output.response_ids)
        if sequence_length > response_length:
            raise ValueError(
                f"MiniCPM-o duplex policy emitted {sequence_length} stage-0 tokens, exceeding "
                f"response_length={response_length}. The decision stream was truncated mid-turn."
            )
        if len(output.response_mask) != sequence_length:
            raise ValueError(
                "MiniCPM-o duplex response_mask must align one-to-one with the policy stream, "
                f"got {len(output.response_mask)} and {sequence_length}."
            )
        if output.response_logprobs is not None and len(output.response_logprobs) != sequence_length:
            raise ValueError(
                "MiniCPM-o duplex response_logprobs must align one-to-one with the policy stream, "
                f"got {len(output.response_logprobs)} and {sequence_length}."
            )
        if not isinstance(output.extra_fields, dict):
            raise TypeError(
                f"MiniCPM-o duplex extra_fields must be a dict, got {type(output.extra_fields).__name__}."
            )
        # reward manager 从 extra_fields 打分 duplex transcript（文本 + per-unit
        # listen/speak 时间线）；跑过 duplex session 的样本必须带这些键，让接线
        # 回退在这里暴露，而不是变成一列缺失数据。thinker-only AR 不带 duplex
        # transcript，跳过检查。
        duplex_keys_in_output = [key for key in output.extra_fields if str(key).startswith("duplex_")]
        if duplex_keys_in_output:
            missing = [key for key in ("duplex_text", "duplex_timeline") if key not in output.extra_fields]
            if missing:
                raise ValueError(
                    "MiniCPM-o duplex extra_fields missing reward inputs "
                    f"{missing}. The duplex transcript must survive the agent loop."
                )
            # Override response_mask with duplex-specific mask if present.
            # The standard ct_merge_assistant_token marks all response tokens as
            # mask=1. Duplex needs to exclude <|interrupt|> (barge-in, external
            # event) and <|tts_pad|> (empty filler) from gradient computation.
            duplex_mask = output.extra_fields.get("duplex_response_mask")
            if duplex_mask is not None and len(duplex_mask) == len(output.response_mask):
                output.response_mask = duplex_mask
        return output
