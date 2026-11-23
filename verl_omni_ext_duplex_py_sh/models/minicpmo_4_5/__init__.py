"""
MiniCPM-o 4.5 rollout 拓扑适配器（thinker_only / duplex / duplex_thinker）

槽位② ``@OmniRolloutPipelineBase.register("minicpmo_4_5")``：覆盖干净 verl-omni
自带的 thinker-only 适配器（``register_pipeline`` 后注册者胜，本包由
``VERL_USE_EXTERNAL_MODULES=verl_omni,verl_omni_ext`` 在 verl_omni 之后 import）。

槽位① thinker 训练适配器沿用干净 verl-omni 的
``verl_omni.pipelines.minicpm.thinker_training_adapter``，这里不重复实现。
"""

from . import rollout_adapter  # noqa: F401
