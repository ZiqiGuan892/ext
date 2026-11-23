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
"""原生全双工 rollout 的配置 dataclass。

上游 verl-omni 把这两个类放在 ``verl_omni/workers/config/omni/rollout.py``；这里在
ext 侧重建，让干净 verl-omni 不需要改源码。``omega_conf_to_dataclass(config,
dataclass_type=...)`` 直接按 dataclass 类型转换，不走 yaml 的 ``_target_``，所以
调用方只改 ``ARStrategy.rollout_config_cls`` 即可（见 ``_server_patch.py``）。
"""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Optional

from verl.base_config import BaseConfig
from verl.workers.config.rollout import RolloutConfig

__all__ = ["DuplexRolloutConfig", "OmniRolloutConfig", "coerce_omni_rollout_config"]


@dataclass
class DuplexRolloutConfig(BaseConfig):
    """全双工会话策略（MiniCPM-o 4.5）。

    这些值本来是引擎 serving adapter 注入 ``runtime_config`` 的；verl 直接走数据面
    驱动会话，必须自己提供。
    """

    # 每个会话携带的参考音色；null 回退到 <model_path>/assets/HT_ref_audio.wav。
    ref_audio: Optional[str] = None

    # 系统提示词与首句用户输入；null 走引擎默认。
    instructions: Optional[str] = None
    initial_user_text: Optional[str] = None

    # 输入音频采样率（Hz）。driver 按此值解释 append 的 PCM 并按它切 unit；
    # 默认与引擎侧 16 kHz 输入契约一致。
    input_sample_rate_hz: int = 16000

    # driver 侧 VAD 阈值（float32 RMS）。真实录音底噪远高于官方 0.003，
    # 所以做成可调；显式传入的 ``is_speech`` 永远优先。
    silence_rms: float = 0.003

    # 每次从引擎收 chunk 的轮询超时（秒）。引擎负载高时单个 unit 的输出可能晚到，
    # 需要按机器/并发调大。driver 不再有默认值，唯一真源在这里。
    collect_poll_timeout_s: float = 2.0

    # 连续多少个空轮询判流结束。与上面的超时一起决定「多久没输出算说完」，
    # 调大等于允许更长的尾部静默。
    max_empty_polls: int = 60

    # 单个样本最多喂多少个 unit，超过即标记 truncated。
    max_units: int = 1200

    # 一个连续流 unit 的时长（毫秒）。unit 切分和 reply_meta 时间戳共用这一处；
    # 默认与 vLLM-Omni stage0 的 chunk_ms 默认值一致。
    unit_ms: int = 1000

    # stage-0（thinker）每个 duplex chunk 的最大生成 token 数。
    stage0_max_tokens: int = 20

    # stage-0 chunk 的结束 token，由引擎 tokenizer 解析成 id。
    stage0_stop_tokens: list[str] = field(
        default_factory=lambda: ["<|chunk_eos|>", "<|chunk_tts_eos|>", "<|listen|>", "<|turn_eos|>"]
    )

    # 数据面填 scheduler token id 时按顺序尝试的 token。
    stage0_scheduler_tokens: list[str] = field(default_factory=lambda: ["<unit>", "<|audio|>"])

    # Stage-1（talker）token 预算。min_tokens 保持 0：一个 duplex chunk 只有 26 个
    # codec sample，上游 50 token 的下限会把 thinker 卡死。
    stage1_max_tokens: int = 8192
    stage1_min_tokens: int = 0


@dataclass
class OmniRolloutConfig(RolloutConfig):
    """omni trainer 的 rollout 配置，扩展出全双工会话策略。"""

    duplex: DuplexRolloutConfig = field(default_factory=DuplexRolloutConfig)


def coerce_omni_rollout_config(config):
    """把 rollout 配置统一成 :class:`OmniRolloutConfig`。

    ``RolloutReplica.__init__`` 会先按 yaml 的 ``_target_: ...RolloutConfig`` 做一次
    ``omega_conf_to_dataclass(config)``（不带 dataclass_type），到 server 侧时已经
    是实例。而 ``omega_conf_to_dataclass`` 遇到对象直接原样返回，``duplex`` 字段就
    永远不会被补上——表现是 ``'RolloutConfig' object has no attribute 'duplex'``。
    smoke 走 DictConfig 路径碰不到这个坑，训练 recipe 一定碰到。
    """
    if isinstance(config, OmniRolloutConfig):
        return config
    if is_dataclass(config) and not isinstance(config, type):
        field_names = {f.name for f in fields(OmniRolloutConfig) if f.init}
        data = {f.name: getattr(config, f.name) for f in fields(config) if f.init and f.name in field_names}
        return OmniRolloutConfig(**data)
    from verl.utils.config import omega_conf_to_dataclass

    return omega_conf_to_dataclass(config, dataclass_type=OmniRolloutConfig)
