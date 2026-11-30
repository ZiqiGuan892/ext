"""Keep language output-projection partials FP32 until the native TP reduction.

The model weights, activation inputs and final outputs remain BF16. Only the
projection result communicated between TP ranks is FP32. No weights or media
features are copied or cached, and the original RowParallelLinear still owns
its collective and return contract.
"""
import os
from functools import wraps
from types import MethodType

import torch

_EXECUTED = False
_ACTOR_EXECUTED = False


def fp32_partial(x, weight):
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("FP32 TP reduction requires BF16 inputs and weights")
    if x.device.type == "cpu":
        return torch.nn.functional.linear(x.float(), weight.float())
    import torch_npu
    from vllm_ascend.ops.triton.batch_invariant.matmul import linear_persistent_kernel
    if torch_npu.get_npu_format(x) != 2:
        x = torch_npu.npu_format_cast(x, 2)
    if torch_npu.get_npu_format(weight) != 2:
        weight = torch_npu.npu_format_cast(weight, 2)
    flat = x.reshape(-1, x.shape[-1])
    m, k = flat.shape
    n = weight.shape[0]
    result = torch.empty((m, n), device=x.device, dtype=torch.float32)
    if m:
        blocks_m, blocks_n = (m + 127) // 128, (n + 127) // 128
        linear_persistent_kernel[(blocks_m * blocks_n,)](
            flat, weight, result, m, n, k,
            *flat.stride(), *weight.stride(), *result.stride(),
            BLOCK_M=128, BLOCK_N=128, BLOCK_K=256,
            NUM_BLOCKS_M=blocks_m, NUM_BLOCKS_N=blocks_n,
            GRID_SIZE=blocks_m * blocks_n,
        )
    return result.reshape(*x.shape[:-1], n)


def tp2_projection(x, weight):
    """Match two native FP32 projection partials and their two-rank sum."""
    if x.shape[-1] != weight.shape[-1] or x.shape[-1] % 2:
        raise ValueError('TP2 output projection requires an even input width')
    half = x.shape[-1] // 2
    with torch.autocast(device_type=x.device.type, enabled=False):
        first = fp32_partial(x[..., :half], weight[:, :half])
        second = fp32_partial(x[..., half:], weight[:, half:])
        return (first + second).to(x.dtype)


class _ActorProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return tp2_projection(x, weight)

    @staticmethod
    def backward(ctx, grad):
        from .linear_precision import _weight_gradient
        x, weight = ctx.saved_tensors
        flat_grad = grad.reshape(-1, grad.shape[-1])
        flat_x = x.reshape(-1, x.shape[-1])
        grad_x = (flat_grad @ weight).reshape_as(x) if ctx.needs_input_grad[0] else None
        grad_weight = _weight_gradient(flat_grad, flat_x) if ctx.needs_input_grad[1] else None
        return grad_x, grad_weight


def attach_actor(layer):
    if getattr(layer, '_huanyu_actor_row_fp32', False):
        return False
    if layer.bias is not None:
        raise ValueError('Actor TP2 FP32 projection requires no bias')

    def forward(self, x):
        global _ACTOR_EXECUTED
        result = _ActorProjection.apply(x, self.weight)
        if not _ACTOR_EXECUTED:
            _ACTOR_EXECUTED = True
            print(f'[huanyu-precision] actor TP2 FP32 output reduction executed pid={os.getpid()} '
                  f'output_dtype={result.dtype}', flush=True)
        return result

    layer.forward = MethodType(forward, layer)
    layer._huanyu_actor_row_fp32 = True
    return True


def install_actor(language):
    if os.environ.get('HUANYU_ACTOR_ROW_FP32', '0') != '1':
        return 0
    if (os.environ.get('MINICPMO_ROW_FP32_REDUCTION') != '1'
            or os.environ.get('MINICPMO_HUANYU_ROLLOUT_TP') != '2'
            or os.environ.get('MINICPMO_ROW_TP_REFERENCE', '0') != '0'):
        raise ValueError('Actor TP2 FP32 projection requires native TP2 FP32 reductions and no older row reference')
    count = 0
    for name, child in language.named_modules():
        if name.endswith(('linear_attn.out_proj', 'self_attn.o_proj')):
            count += attach_actor(child)
    print(f'[huanyu-precision] actor TP2 FP32 output projections installed: {count}', flush=True)
    return count


def attach(layer):
    if getattr(layer, "_huanyu_row_fp32_reduction", False):
        return False
    if layer.bias is not None or not layer.reduce_results:
        raise ValueError("FP32 output projection requires bias-free native TP reduction")
    original_apply = layer.quant_method.apply
    original_forward = layer.forward

    @wraps(original_apply)
    def apply(self, target, x, bias=None):
        if target is not layer:
            return original_apply(target, x, bias)
        if bias is not None:
            raise ValueError("Unexpected output projection bias")
        with torch.autocast(device_type=x.device.type, enabled=False):
            return fp32_partial(x, target.weight)

    @wraps(original_forward)
    def forward(self, x):
        global _EXECUTED
        output = original_forward(x)
        value = output[0] if isinstance(output, tuple) else output
        if value.dtype != torch.float32:
            raise RuntimeError("Native row projection did not preserve FP32 through its collective")
        if not _EXECUTED:
            _EXECUTED = True
            print(f"[huanyu-precision] FP32 output reduction executed pid={os.getpid()} "
                  f"tp={getattr(self, 'tp_size', None)} collective_dtype={value.dtype} "
                  f"output_dtype={x.dtype}", flush=True)
        if isinstance(output, tuple):
            _, bias = output
            return value.to(x.dtype), bias
        return value.to(x.dtype)

    layer.quant_method.apply = MethodType(apply, layer.quant_method)
    layer.forward = MethodType(forward, layer)
    layer._huanyu_row_fp32_reduction = True
    return True


def install_rollout(native):
    setting = os.environ.get("MINICPMO_ROW_FP32_REDUCTION", "0")
    if setting not in ("0", "1"):
        raise ValueError("MINICPMO_ROW_FP32_REDUCTION must be 0 or 1")
    if setting == "0":
        return 0
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
    language = getattr(native, "llm", None)
    if language is None:
        language = native.thinker.llm
    count = total = 0
    for name, child in language.named_modules():
        if not name.endswith(("linear_attn.out_proj", "self_attn.o_proj")):
            continue
        if not isinstance(child, RowParallelLinear) or not isinstance(child.quant_method, AscendUnquantizedLinearMethod):
            raise ValueError("FP32 output projection requires an unquantized RowParallelLinear")
        total += 1
        count += attach(child)
    if not total:
        raise RuntimeError("FP32 output projection found no eligible language layers")
    print(f"[huanyu-precision] FP32 native output projection reductions: new={count} total={total}", flush=True)
    return count
