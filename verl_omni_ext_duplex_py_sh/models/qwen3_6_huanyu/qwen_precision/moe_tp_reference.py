"""Opt-in actor reference for the rollout's TP2/TP4 MoE rounding boundaries.

This retains trainable full weights and uses the installed differentiable NPU
GMM. Two ranks use one BF16 sum; four ranks use the measured default HCCL or
strict AIV tree. Expert parallelism is not supported.
"""
import os
from types import MethodType

import torch
import torch.nn.functional as F


def reduce_tp4(parts):
    mode = os.environ.get('HCCL_OP_EXPANSION_MODE')
    deterministic = os.environ.get('HCCL_DETERMINISTIC')
    if mode == 'AIV' and deterministic == 'strict':
        return (parts[0] + parts[2]) + (parts[1] + parts[3])
    if not mode and not deterministic:
        return (parts[0] + parts[1]) + (parts[2] + parts[3])
    raise ValueError('TP4 reference requires measured default HCCL or AIV with HCCL_DETERMINISTIC=strict')


def _tp_forward(self, hidden_states, partitions):
    import torch_npu
    from verl.models.transformers.npu_patch import NPUGmmFunction

    shape = hidden_states.shape
    x = hidden_states.reshape(-1, shape[-1])
    _, weights, ids = self.gate(x)
    permuted, rows = torch_npu.npu_moe_token_permute(x, ids.to(torch.int32))
    experts = self.experts
    counts = torch.histc(ids, bins=experts.num_experts, min=0, max=experts.num_experts)
    width = experts.intermediate_dim
    shared = self.shared_expert
    shared_width = shared.gate_proj.weight.shape[0]
    if width % partitions or shared_width % partitions:
        raise ValueError('MoE reference requires expert widths divisible by its TP size')
    shared_gate = torch.sigmoid(self.shared_expert_gate(x))
    parts = []
    for rank in range(partitions):
        start, end = rank * (width // partitions), (rank + 1) * (width // partitions)
        w13 = torch.cat((experts.gate_up_proj[:, start:end],
                        experts.gate_up_proj[:, width + start:width + end]), 1)
        gu = NPUGmmFunction.apply(permuted, w13.transpose(1, 2).contiguous(), counts)
        activated = torch_npu.npu_swiglu(gu, dim=-1)
        down = experts.down_proj[:, :, start:end].transpose(1, 2).contiguous()
        values = NPUGmmFunction.apply(activated, down, counts)
        with torch.autocast(device_type=x.device.type, enabled=False):
            routed = torch_npu.npu_moe_token_unpermute(values.to(weights.dtype), rows, probs=weights).to(x.dtype)
        start, end = rank * (shared_width // partitions), (rank + 1) * (shared_width // partitions)
        shared_gu = F.linear(x, torch.cat((shared.gate_proj.weight[start:end],
                                          shared.up_proj.weight[start:end]), 0))
        shared_act = torch_npu.npu_swiglu(shared_gu, dim=-1)
        shared_value = F.linear(shared_act, shared.down_proj.weight[:, start:end])
        # The native runner adds the gated shared partial before all-reduce.
        parts.append(routed + shared_gate * shared_value)
    output = parts[0] + parts[1] if partitions == 2 else reduce_tp4(parts)
    return output.reshape(shape)


def tp2_forward(self, hidden_states):
    return _tp_forward(self, hidden_states, 2)


def tp4_forward(self, hidden_states):
    return _tp_forward(self, hidden_states, 4)


def install_actor(model):
    setting = os.environ.get('MINICPMO_MOE_TP_REFERENCE', '0')
    if setting == '0':
        return 0
    if setting not in ('2', '4'):
        raise ValueError('MINICPMO_MOE_TP_REFERENCE supports only 0, 2 or 4')
    mode = os.environ.get('HCCL_OP_EXPANSION_MODE')
    deterministic = os.environ.get('HCCL_DETERMINISTIC')
    if setting == '4' and not ((mode == 'AIV' and deterministic == 'strict') or (not mode and not deterministic)):
        raise ValueError('TP4 reference requires measured default HCCL or strict AIV')
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

    count = 0
    for child in model.modules():
        if isinstance(child, Qwen3_5MoeSparseMoeBlock) and not getattr(child, '_q36_moe_tp_reference', False):
            child._q36_original_moe_forward = child.forward
            child.forward = MethodType(tp2_forward if setting == '2' else tp4_forward, child)
            child._q36_moe_tp_reference = True
            count += 1
    print(f'[q36-precision] actor TP{setting} MoE arithmetic reference: {count} blocks', flush=True)
    return count
