"""
Qwen3.5-Dense Thinker 适配器

槽位① OmniModelBase.register | 槽位② OmniRolloutPipelineBase

L2：暂无已验证补丁——patches.py 是占位文档（MoE 的 vision device fix 不能照抄，
vision tower 类不同）。遇到 device mismatch 时先探针再补。
"""
from . import thinker_adapter, rollout_adapter, patches  # noqa: F401
