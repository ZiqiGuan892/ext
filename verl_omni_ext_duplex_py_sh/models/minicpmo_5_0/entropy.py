"""Bound entropy temporary memory during MiniCPM-O log-prob inference."""

import os

import torch


def install_inference_entropy_chunking():
    from verl.utils import torch_functional as verl_F

    original = verl_F.entropy_from_logits
    if getattr(original, "_minicpmo_inference_chunked", False):
        return
    chunk_size = int(os.environ.get("MINICPMO_ENTROPY_CHUNK_SIZE", "512"))
    if chunk_size <= 0:
        raise ValueError("MINICPMO_ENTROPY_CHUNK_SIZE must be positive")

    def entropy(logits):
        if torch.is_grad_enabled() or logits.ndim not in (2, 3):
            return original(logits)
        batches = logits.unbind(0) if logits.ndim == 3 else (logits,)
        results = []
        for batch in batches:
            if batch.shape[0] == 0:
                results.append(original(batch))
            else:
                results.append(torch.cat([original(part) for part in batch.split(chunk_size, dim=0)]))
        if logits.ndim == 2:
            return results[0]
        if not results:
            return original(logits)
        return torch.stack(results)

    entropy._minicpmo_inference_chunked = True
    verl_F.entropy_from_logits = entropy
    print(f"[minicpmo] inference entropy chunking enabled: {chunk_size} tokens", flush=True)
