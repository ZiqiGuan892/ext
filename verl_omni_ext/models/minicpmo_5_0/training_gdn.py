"""Keep the HF GDN torch fallback's recurrence outside BF16 autocast."""

import functools

import torch

def install_fp32_torch_gdn(llm):
    count = 0
    for layer in llm.modules():
        kernel = getattr(layer, "chunk_gated_delta_rule", None)
        if getattr(kernel, "_minicpmo_fp32_guard", False):
            count += 1
            continue
        if (getattr(kernel, "__name__", "") != "torch_chunk_gated_delta_rule"
                or not getattr(kernel, "__module__", "").startswith("transformers.")):
            continue

        def wrap(reference):
            @functools.wraps(reference)
            def guarded(query, *args, **kwargs):
                if kwargs.get("cu_seqlens") is not None:
                    raise ValueError("The HF torch GDN fallback cannot consume packed boundaries")
                kwargs.pop("cu_seqlens", None)
                with torch.autocast(device_type=query.device.type, enabled=False):
                    return reference(query, *args, **kwargs)

            guarded._minicpmo_fp32_guard = True
            return guarded

        layer.chunk_gated_delta_rule = wrap(kernel)
        count += 1
    return count
