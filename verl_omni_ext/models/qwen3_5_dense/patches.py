"""
L2: Qwen3.5-Dense monkey patch

暂无已验证的补丁。Qwen3.5-MoE 的 ``Qwen3_5MoeVisionModel`` 设备修复**不能**照抄到
Dense——二者的 vision tower 类不同（Moe vs Dense），且 vllm-omni 提交 610403e
只提供了推理侧 pipeline，verl-omni 训练侧没有对应的 dense vision 设备修复验证值。

若在 FSDP2 CPUOffload 下实际遇到位置编码 device mismatch，先探测本文档所述的
vision tower 类名/结构，再补对应的设备修复，参考 qwen3_5_moe/patches.py 的写法。
"""
