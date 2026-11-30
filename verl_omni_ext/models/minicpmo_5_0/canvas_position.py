"""Keep MiniCPM-O canvas image bounds associated with their batch rows."""

from types import MethodType

import torch


def install_per_sample_canvas_positions(module):
    original = getattr(module, "_compute_canvas_position_ids", None)
    if original is None or getattr(original, "_minicpmo_per_sample", False):
        return False

    def per_sample(self, input_ids, attention_mask, image_bound, tgt_sizes):
        batch_size = input_ids.shape[0]
        if batch_size <= 1:
            return original(input_ids, attention_mask, image_bound, tgt_sizes)

        def rows(value, name):
            if isinstance(value, (list, tuple)) and len(value) == batch_size:
                return value
            if isinstance(value, torch.Tensor) and value.ndim == 3 and value.shape[0] == batch_size:
                return value.unbind(0)
            raise ValueError(f"MiniCPM-O canvas {name} must have one entry per sample (batch={batch_size})")

        bounds = rows(image_bound, "image_bound")
        sizes = rows(tgt_sizes, "tgt_sizes")
        positions, deltas = [], []
        for i in range(batch_size):
            mask = attention_mask[i:i + 1] if attention_mask is not None else None
            pos, delta = original(input_ids[i:i + 1], mask, bounds[i], sizes[i])
            positions.append(pos)
            deltas.append(delta)
        return torch.cat(positions, dim=1), torch.cat(deltas, dim=0)

    per_sample._minicpmo_per_sample = True
    module._compute_canvas_position_ids = MethodType(per_sample, module)
    return True
