"""Bound native Ascend CE workspaces without changing its per-row arithmetic.

Like verl's flash CE, inplace_backward=True consumes the logits in backward.
The Huanyu padded engine supplies a separate packed logits tensor and disables
in-place backward whenever entropy also needs that storage. No CPU offload or
second-order derivatives are used here.
"""
import functools
import importlib
import os
import sys
from types import ModuleType

import torch
from torch.autograd.function import once_differentiable


def _blocks(logits, size):
    if logits.ndim == 2:
        for start in range(0, logits.shape[0], size):
            index = slice(start, start + size)
            yield index, logits[index]
    else:
        for batch in range(logits.shape[0]):
            for start in range(0, logits.shape[1], size):
                index = (batch, slice(start, start + size))
                yield index, logits[index]


class _ChunkedLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, backend, chunk_size, inplace_backward):
        ctx.backend, ctx.chunk_size = backend, chunk_size
        ctx.inplace_backward = inplace_backward and logits.is_contiguous()
        ctx.autocast_enabled = torch.is_autocast_enabled(logits.device.type)
        ctx.autocast_dtype = torch.get_autocast_dtype(logits.device.type)
        ctx.save_for_backward(logits, labels)
        result = None
        for index, chunk in _blocks(logits, chunk_size):
            block_result = backend(chunk.contiguous(), labels[index].reshape(-1))
            if result is None:
                result = torch.empty(labels.shape, dtype=block_result.dtype, device=logits.device)
            result[index] = block_result
            del block_result
        return result if result is not None else torch.empty(labels.shape, dtype=logits.dtype, device=logits.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        logits, labels = ctx.saved_tensors
        # A second full [tokens,vocab] gradient would defeat the memory saving.
        # Consume only when the caller explicitly permits verl's flash-CE
        # in-place contract; otherwise return an independent full gradient.
        grad_logits = logits if ctx.inplace_backward else torch.empty_like(logits)
        for index, chunk in _blocks(logits, ctx.chunk_size):
            with torch.enable_grad(), torch.autocast(
                device_type=logits.device.type, enabled=ctx.autocast_enabled, dtype=ctx.autocast_dtype
            ):
                local = chunk.detach().contiguous().requires_grad_(True)
                value = ctx.backend(local, labels[index].reshape(-1))
                (gradient,) = torch.autograd.grad(value, local, grad_output[index].reshape(-1))
            grad_logits[index].copy_(gradient)
            del value, gradient, local
        return grad_logits, None, None, None, None


def chunked_logprobs(logits, labels, backend, chunk_size=256, inplace_backward=False):
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('Huanyu logprobs chunk_size must be a positive integer')
    if logits.ndim not in (2, 3) or logits.shape[-1] == 0 or not logits.is_floating_point():
        raise ValueError('Huanyu logprobs require floating [tokens,vocab] or [batch,seq,vocab] logits')
    if labels.shape != logits.shape[:-1] or labels.dtype != torch.long or labels.device != logits.device:
        raise ValueError('Huanyu logprobs require matching int64 labels on the logits device')
    return _ChunkedLogprobs.apply(logits, labels, backend, chunk_size, inplace_backward)


def _is_npu(logits):
    return logits.device.type == 'npu'


def install_huanyu_logprobs_chunking(chunk_size=256):
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('Huanyu logprobs chunk_size must be a positive integer')
    functional = importlib.import_module('verl.utils.torch_functional')
    original = functional.logprobs_from_logits
    if getattr(original, '_huanyu_logprobs_chunked', False):
        if original._huanyu_logprobs_chunk_size != chunk_size:
            raise RuntimeError('Huanyu logprobs chunk size is already fixed for this worker')
        return original
    backend = functional.logprobs_from_logits_torch_npu

    @functools.wraps(original)
    def bounded(logits, labels, inplace_backward=True):
        if not _is_npu(logits):
            return original(logits, labels, inplace_backward=inplace_backward)
        return chunked_logprobs(logits, labels, backend, chunk_size, inplace_backward)

    bounded._huanyu_logprobs_chunked = True
    bounded._huanyu_logprobs_chunk_size = chunk_size
    targets = []
    # FSDP imports this function by value before the Huanyu model is configured.
    for name, module in tuple(sys.modules.items()):
        if name.startswith('verl.') and isinstance(module, ModuleType):
            if vars(module).get('logprobs_from_logits') is original:
                module.logprobs_from_logits = bounded
                targets.append(name)
    functional.logprobs_from_logits = bounded
    print(f'[huanyu-logprobs] installed pid={os.getpid()} chunk_size={chunk_size} '
          f'native_backend=logprobs_from_logits_torch_npu targets={targets}', flush=True)
    return bounded
