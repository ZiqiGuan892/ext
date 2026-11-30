"""Use the actor's CPU-generated FP32 frequencies in native Huanyu audio.

NPU pow differs slightly from CPU pow. Through BF16 Conformer layers even
these small differences change the audio embeddings. Keep only the tiny
frequency constants, never media features or encoder outputs.
"""
from functools import wraps

import torch


def wrap_init(original):
    @wraps(original)
    def initialize(self, embed_dim=1536, num_heads=8, rope_base=10000.0):
        original(self, embed_dim=embed_dim, num_heads=num_heads, rope_base=rope_base)
        exponent = torch.arange(0, self.head_dim, 2, device="cpu", dtype=torch.float32) / self.head_dim
        self._huanyu_cpu_audio_inv_freq = 1.0 / (rope_base ** exponent)
        self._huanyu_live_audio_inv_freq = None
    return initialize


def wrap_cos_sin(original):
    @wraps(original)
    def cos_sin(self, seq_len, device):
        # A later .to(bfloat16) or layerwise reload may replace/round buffers.
        # Recover the original values, rather than upcasting rounded values.
        if (self.inv_freq is not self._huanyu_live_audio_inv_freq
                or self.inv_freq.dtype != torch.float32
                or self.inv_freq.device != torch.device(device)):
            self.inv_freq = self._huanyu_cpu_audio_inv_freq.to(device=device, dtype=torch.float32)
            self._huanyu_live_audio_inv_freq = self.inv_freq
        return original(self, seq_len, device)
    return cos_sin
