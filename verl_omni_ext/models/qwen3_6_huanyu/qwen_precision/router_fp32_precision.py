"""Optional FP32 router logits/probabilities for Huanyu actor and native MoE.

Keep expert weights and outputs BF16. Avoid rounding gate logits and normalized
routing probabilities to BF16 before combining expert outputs.
"""
import os
from contextvars import ContextVar
from functools import wraps
from types import MethodType

import torch
import torch.nn.functional as F

_ACTOR_REPORTED = False
_NATIVE_REPORTED = False
_COMBINE_REPORTED = False
_TOPK_REPORTED = False
_GATE_REPORTED = False
_ACTIVE_COMBINE = ContextVar('huanyu_fp32_router_combine', default=False)


def wrap_combine(original):
    @wraps(original)
    def combine(self, hidden_states, combine_metadata, bias=None):
        global _COMBINE_REPORTED
        if not _ACTIVE_COMBINE.get():
            return original(self, hidden_states, combine_metadata, bias)
        if combine_metadata.topk_weights.dtype != torch.float32:
            raise RuntimeError('FP32 router combine received rounded routing weights')
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            result = original(self, hidden_states.float(), combine_metadata, bias)
        if not _COMBINE_REPORTED:
            _COMBINE_REPORTED = True
            print(f'[huanyu-router] native FP32 combine executed pid={os.getpid()} '
                  f'probabilities={combine_metadata.topk_weights.dtype} output={hidden_states.dtype}', flush=True)
        return result.to(hidden_states.dtype)
    combine._huanyu_fp32_combine = True
    return combine


def install_native_combine():
    from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
    original = TokenDispatcherWithAllGather.token_combine
    if getattr(original, '_huanyu_fp32_combine', False):
        return False
    TokenDispatcherWithAllGather.token_combine = wrap_combine(original)
    return True


def enabled():
    return os.environ.get('HUANYU_ROUTER_FP32', '0') == '1'


class _FixedGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        from .row_fp32_precision import fp32_partial
        ctx.save_for_backward(x, weight)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return fp32_partial(x, weight)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        flat_grad = grad.reshape(-1, grad.shape[-1])
        flat_x = x.reshape(-1, x.shape[-1])
        with torch.autocast(device_type=grad.device.type, enabled=False):
            dx = (flat_grad.float() @ weight.float()).reshape_as(x).to(x.dtype) if ctx.needs_input_grad[0] else None
            dw = (flat_grad.float().T @ flat_x.float()).to(weight.dtype) if ctx.needs_input_grad[1] else None
        return dx, dw


def gate_logits(x, weight):
    global _GATE_REPORTED
    if os.environ.get('HUANYU_ROUTER_STABLE_LINEAR', '0') == '1':
        result = _FixedGate.apply(x, weight)
        if not _GATE_REPORTED:
            _GATE_REPORTED = True
            print(f'[huanyu-router] fixed FP32 gate executed pid={os.getpid()} '
                  f'input_dtype={x.dtype} output_dtype={result.dtype}', flush=True)
        return result
    with torch.autocast(device_type=x.device.type, enabled=False):
        inputs, matrix = x.float(), weight.float()
        if x.device.type == 'npu':
            import torch_npu
            if torch_npu.get_npu_format(inputs) != 2:
                inputs = torch_npu.npu_format_cast(inputs, 2)
            if torch_npu.get_npu_format(matrix) != 2:
                matrix = torch_npu.npu_format_cast(matrix, 2)
        return F.linear(inputs, matrix)


def actor_forward(self, hidden_states):
    global _ACTOR_REPORTED
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    logits = gate_logits(hidden_states, self.weight)
    weights, indices = actor_topk(logits, self.top_k)
    if not _ACTOR_REPORTED:
        _ACTOR_REPORTED = True
        print(f'[huanyu-router] actor FP32 routing executed pid={os.getpid()} '
              f'logits={logits.dtype} weights={weights.dtype}', flush=True)
    return logits, weights, indices


def actor_topk(logits, top_k):
    probabilities = logits.softmax(-1, dtype=torch.float32)
    weights, indices = probabilities.topk(top_k, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    return weights, indices


def attach_native_topk(router):
    if getattr(router, '_huanyu_hf_fp32_topk', False):
        return False
    if (not router.renormalize or router.scoring_func != 'softmax'
            or getattr(router, 'num_expert_group', None) not in (None, 1)
            or getattr(router, 'topk_group', None) not in (None, 1)
            or getattr(router, 'routed_scaling_factor', 1.) != 1.):
        raise ValueError('HF FP32 topk requires ungrouped normalized softmax routing with scale 1')

    def compute(self, hidden_states, router_logits, indices_type=None, *, input_ids=None):
        global _TOPK_REPORTED
        if router_logits.dtype != torch.float32:
            raise RuntimeError('Native HF topk received rounded gate logits')
        with torch.autocast(device_type=router_logits.device.type, enabled=False):
            weights, indices = actor_topk(router_logits, self.top_k)
        if not _TOPK_REPORTED:
            _TOPK_REPORTED = True
            print(f'[huanyu-router] native HF FP32 topk executed pid={os.getpid()} '
                  f'weights={weights.dtype}', flush=True)
        return weights, indices.to(indices_type or torch.int32)

    # Keep the outer selection path, including logical/physical expert mapping
    # and profile load balancing. Replace only its floating-point computation.
    router._compute_routing = MethodType(compute, router)
    router._huanyu_hf_fp32_topk = True
    return True


def install_actor(language):
    if not enabled():
        return 0
    if os.environ.get('MINICPMO_HF_ROUTER_REFERENCE', '0') != '0':
        raise ValueError('FP32 routing requires MINICPMO_HF_ROUTER_REFERENCE=0')
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter
    count = 0
    for module in language.modules():
        if isinstance(module, Qwen3_5MoeTopKRouter) and not getattr(module, '_huanyu_fp32_router', False):
            module.forward = MethodType(actor_forward, module)
            module._huanyu_fp32_router = True
            count += 1
    print(f'[huanyu-router] actor FP32 logits/probabilities installed: {count}', flush=True)
    return count


def attach_native(routed, gate):
    if getattr(routed, '_huanyu_fp32_router', False):
        return False
    if getattr(routed, '_q36_actor_router_reference', False):
        raise ValueError('FP32 routing requires MINICPMO_HF_ROUTER_REFERENCE=0 to avoid the BF16 parent wrapper')
    original = routed.forward_impl
    fp32_combine = os.environ.get('HUANYU_ROUTER_FP32_COMBINE', '0') == '1'

    def forward(self, *, hidden_states, router_logits, input_ids=None):
        global _NATIVE_REPORTED
        logits = gate_logits(hidden_states, gate.weight)
        if not _NATIVE_REPORTED:
            _NATIVE_REPORTED = True
            print(f'[huanyu-router] native FP32 logits executed pid={os.getpid()} dtype={logits.dtype}', flush=True)
        token = _ACTIVE_COMBINE.set(fp32_combine)
        try:
            return original(hidden_states=hidden_states, router_logits=logits, input_ids=input_ids)
        finally:
            _ACTIVE_COMBINE.reset(token)

    routed.forward_impl = MethodType(forward, routed)
    routed._huanyu_fp32_router = True
    return True


def install_rollout(native):
    if not enabled():
        return 0
    if os.environ.get('HUANYU_ROUTER_FP32_COMBINE', '0') == '1':
        install_native_combine()
    language = getattr(native, 'llm', None)
    if language is None:
        language = native.thinker.llm
    count = 0
    topk_count = 0
    for layer in language.model.layers:
        mlp = layer.mlp
        if mlp.experts.moe_config.ep_size != 1 or mlp.is_sequence_parallel:
            raise ValueError('Huanyu FP32 routing requires EP1 and no sequence parallel MoE')
        count += attach_native(mlp.experts.routed_experts, mlp.gate)
        if os.environ.get('HUANYU_ROUTER_FP32_TOPK', '0') == '1':
            topk_count += attach_native_topk(mlp.experts.routed_experts.router)
    print(f'[huanyu-router] native FP32 logits installed: {count}', flush=True)
    if topk_count:
        print(f'[huanyu-router] native HF FP32 topk installed: {topk_count}', flush=True)
    return count
