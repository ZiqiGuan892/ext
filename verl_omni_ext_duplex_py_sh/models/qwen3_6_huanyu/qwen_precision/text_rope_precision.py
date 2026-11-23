"""Opt-in language RoPE matching the actual verl NPU actor operation/cache."""
import os
from functools import wraps
from types import MethodType

import torch


def install_actor(module):
    """Keep canonical FP32 text frequencies through FSDP device/dtype moves."""
    if os.environ.get('HUANYU_TEXT_ROPE_FP32', '0') != '1':
        return False
    if os.environ.get('MINICPMO_HF_TEXT_ROPE_REFERENCE', '0') != '1':
        raise ValueError('FP32 text RoPE requires the matching rollout reference')
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding
    rotary = module.model.language_model.rotary_emb
    if getattr(rotary, '_huanyu_fp32_frequencies', False):
        return False
    if rotary.config.rope_parameters.get('rope_type', 'default') != 'default':
        raise ValueError('FP32 text RoPE currently requires default rope scaling')
    with torch.device('cpu'):
        canonical = Qwen3_5MoeTextRotaryEmbedding(rotary.config).inv_freq.detach().float().clone()
    original = rotary.forward
    current = None
    reported = False

    @wraps(original)
    def forward(self, x, position_ids):
        nonlocal current, reported
        if (self.inv_freq is not current or self.inv_freq.dtype != torch.float32
                or self.inv_freq.device != x.device):
            current = canonical.to(device=x.device, dtype=torch.float32)
            self.inv_freq = current
            self.original_inv_freq = current.clone()
        if not reported:
            reported = True
            print(f'[huanyu-rope] actor FP32 frequency forward executed pid={os.getpid()} '
                  f'dtype={self.inv_freq.dtype}', flush=True)
        return original(x, position_ids)

    rotary.forward = MethodType(forward, rotary)
    rotary._huanyu_fp32_frequencies = True
    print('[huanyu-rope] actor FP32 frequencies restored before rotary forward', flush=True)
    return True


def actor_rotary(self, x, cos, sin):
    """Apply the actor's npu_rotary_mul in its actual [1, heads, tokens, dim] layout."""
    import torch_npu
    cos = torch.cat((cos, cos), dim=-1)[None, None]
    sin = torch.cat((sin, sin), dim=-1)[None, None]
    result = torch_npu.npu_rotary_mul(x.transpose(0, 1)[None], cos, sin)[0].transpose(0, 1)
    if not getattr(self, '_q36_actor_rotary_applied', False):
        self._q36_actor_rotary_applied = True
        print(f'[q36-rope] actual actor NPU rotation: x={tuple(x.shape)}, dtype={x.dtype}', flush=True)
    return result


def install_rotary(rotary, config):
    fp32 = os.environ.get('HUANYU_TEXT_ROPE_FP32', '0') == '1'
    precision = 'float32' if fp32 else 'bfloat16'
    # A parent's installation marker does not prove this precision contract.
    if getattr(rotary, '_huanyu_actor_text_rope_precision', None) == precision:
        return False
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding

    if not rotary.mrope_interleaved or rotary.head_size != 256 or rotary.rotary_dim != 64:
        raise ValueError('Actor text RoPE reference requires the configured interleaved Qwen3.6 rotation')
    if config.rope_parameters.get('rope_type', 'default') != 'default':
        raise ValueError('Actor text RoPE cache reference requires default rope scaling')
    if list(config.rope_parameters['mrope_section']) != list(rotary.mrope_section):
        raise ValueError('Actor/native RoPE sections differ')
    device = rotary.cos_sin_cache.device
    # Construct on CPU as the actor does, then compute the cache using HF's
    # exact FP32 matmul/trigonometry. Native einsum/pow differs at a few BF16
    # rounding boundaries even when position numbering is identical.
    with torch.device('cpu'):
        generator = Qwen3_5MoeTextRotaryEmbedding(config)
    # FSDP2 casts the actor's nonpersistent inv_freq buffer to BF16. HF
    # upcasts those already-rounded values for the FP32 phase matmul; using
    # the original FP32 frequencies changes angles even at identical IDs.
    generator = generator.to(device=device, dtype=torch.float32 if fp32 else torch.bfloat16)
    length = rotary.cos_sin_cache.shape[0]
    chunks = []
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        dummy = torch.empty(1, dtype=torch.bfloat16, device=device)
        for start in range(0, length, 8192):
            positions = torch.arange(start, min(start + 8192, length), device=device)[None, None].expand(3, 1, -1)
            cos, sin = generator(dummy, positions)
            chunks.append(torch.cat((cos[0, :, :32], sin[0, :, :32]), dim=-1))
    rotary.cos_sin_cache = torch.cat(chunks, dim=0).contiguous()
    rotary.apply_rotary_emb.forward_native = MethodType(actor_rotary, rotary.apply_rotary_emb)
    rotary._q36_actor_text_rope = True
    rotary._huanyu_actor_text_rope_precision = precision
    return True


def install_rollout(native):
    if os.environ.get('MINICPMO_HF_TEXT_ROPE_REFERENCE', '0') != '1':
        return False
    if not getattr(native, '_q36_hf_norm_reference', False):
        raise ValueError('Actor text RoPE reference requires MINICPMO_HF_NORM_REFERENCE=1')
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    cfg = native.vllm_config.model_config.hf_config.text_config
    config = Qwen3_5MoeTextConfig(**(cfg if isinstance(cfg, dict) else cfg.to_dict()))
    language = native.thinker.llm
    paths = caches = 0
    for child in language.modules():
        if isinstance(child, Qwen3NextAttention):
            paths += 1
            caches += install_rotary(child.rotary_emb, config)
    if paths != 10:
        raise RuntimeError(f'Expected 10 actual text attention paths, found {paths}')
    precision = 'FP32' if os.environ.get('HUANYU_TEXT_ROPE_FP32', '0') == '1' else 'BF16'
    print(f'[huanyu-rope] actor {precision} frequency cache installed: paths={paths}, new_caches={caches}', flush=True)
    return True
