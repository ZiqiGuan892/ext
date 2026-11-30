"""Opt-in native vision arithmetic matching the frozen HF SDPA tower."""
import os
from types import MethodType

import torch
import torch.nn.functional as F


def enabled():
    return os.environ.get('MINICPMO_NATIVE_VISION_REFERENCE', '0') == '1'


def prepare_rollout(vllm_config):
    """Use full vision matrices on each TP rank before weight allocation."""
    if not enabled() or vllm_config is None:
        return False
    model_config = vllm_config.model_config
    if getattr(model_config, 'model_stage', None) != 'llm':
        return False
    mm = getattr(model_config, 'multimodal_config', None)
    if mm is None or not mm.get_limit_per_prompt('image'):
        return False
    # This custom model calls visual directly on every TP rank. Each rank
    # therefore needs the same complete tower, without TP partial sums.
    mm.mm_encoder_tp_mode = 'data'
    print('[q36-vision] thinker uses full vision weights on every TP rank', flush=True)
    return True


def hf_positions(self, grid_list):
    from transformers.vision_utils import get_vision_bilinear_indices_and_weights
    grid = torch.tensor(grid_list, device=self.device)
    ids, coefficients = get_vision_bilinear_indices_and_weights(
        grid, self.num_grid_per_side, self.spatial_merge_size)
    if not getattr(self, '_q36_hf_positions_applied', False):
        self._q36_hf_positions_applied = True
        print(f'[q36-vision] actual HF interpolation: grid={grid_list}, '
              f'coefficients={coefficients.dtype}', flush=True)
    with torch.autocast(device_type=self.device.type, enabled=False):
        return (self.pos_embed(ids) * coefficients[:, :, None]).sum(0).to(self.dtype)


def hf_rotary_positions(self, grid_list):
    from transformers.vision_utils import get_vision_position_ids
    grid = torch.tensor(grid_list, device=self.device)
    ids = get_vision_position_ids(grid, self.spatial_merge_size)
    with torch.autocast(device_type=self.device.type, enabled=False):
        frequencies = (ids.unsqueeze(-1) * self._q36_vision_inv_freq).flatten(1)
        # FSDP2 wraps every actor vision block with cast_forward_inputs=True:
        # its FP32 cos/sin arguments become BF16 before HF upcasts them again
        # inside the rotation. Preserve that actual boundary.
        return frequencies.cos().to(self.dtype), frequencies.sin().to(self.dtype)


def hf_rotary(x, cos, sin):
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
    with torch.autocast(device_type=x.device.type, enabled=False):
        return ApplyRotaryEmb.forward_static(x, cos, sin, is_neox_style=True,
                                             enable_fp32_compute=True)


def hf_attention(self, query, key, value, cu_seqlens=None, **kwargs):
    """Use the actor's noncausal, per-frame SDPA operation and layout."""
    q, k, v = (a.transpose(1, 2) for a in (query, key, value))
    if cu_seqlens is None:
        offsets = [0, query.shape[1]]
    else:
        offsets = cu_seqlens.detach().cpu().tolist()
    if offsets[0] != 0 or offsets[-1] != query.shape[1] or any(
            start >= end for start, end in zip(offsets[:-1], offsets[1:])):
        raise ValueError('Invalid vision attention sequence boundaries')
    outputs = []
    if getattr(self, '_q36_report_hf_attention', False):
        self._q36_report_hf_attention = False
        print(f'[q36-vision] actual HF SDPA: q={tuple(query.shape)}, frames={len(offsets)-1}', flush=True)
    for start, end in zip(offsets[:-1], offsets[1:]):
        output = F.scaled_dot_product_attention(
            q[:, :, start:end], k[:, :, start:end], v[:, :, start:end],
            dropout_p=0., is_causal=False, scale=self.scale)
        outputs.append(output.transpose(1, 2))
    return torch.cat(outputs, dim=1).contiguous()


def install_visual(visual):
    """Install on one already allocated, unsharded native vision tower."""
    if getattr(visual, '_q36_hf_vision_reference', False):
        return False
    if visual.tp_size != 1:
        raise ValueError('HF vision reference requires full vision weights (tp_size=1)')
    head_dim = visual.hidden_size // visual.num_heads
    if head_dim % 4:
        raise ValueError('Unsupported vision rotary dimension')
    dim = head_dim // 2
    # HF constructs its FP32 buffer on CPU, then moves it with the model.
    inv_freq = 1. / (10000. ** (torch.arange(0, dim, 2, dtype=torch.float32,
                                          device='cpu') / dim))
    visual.register_buffer('_q36_vision_inv_freq', inv_freq.to(visual.device), persistent=False)
    visual.fast_pos_embed_interpolate = MethodType(hf_positions, visual)
    visual.rot_pos_emb = MethodType(hf_rotary_positions, visual)
    for block in visual.blocks:
        block.attn.apply_rotary_emb._forward_method = hf_rotary
        block.attn.attn.forward = MethodType(hf_attention, block.attn.attn)
    visual.blocks[0].attn.attn._q36_report_hf_attention = True
    visual._q36_hf_vision_reference = True
    print(f'[q36-vision] HF reference active: tp_size={visual.tp_size}, '
          f'blocks={len(visual.blocks)}, FP32 interpolation, FSDP rotary boundary, per-frame SDPA', flush=True)
    return True


def install_rollout(model):
    if not enabled():
        return False
    visual = getattr(getattr(model, 'thinker', None), 'visual', None)
    return install_visual(visual) if visual is not None else False
