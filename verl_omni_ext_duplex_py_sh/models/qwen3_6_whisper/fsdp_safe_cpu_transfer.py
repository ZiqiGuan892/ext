"""Wait for NPU-to-CPU copies before FSDP2 pads an uneven shard."""

import functools


def install():
    import os
    import torch
    from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

    original = FSDPParam.reset_sharded_param
    if getattr(original, "_q36_safe_cpu_transfer", False):
        return False

    sync_count = 0

    @functools.wraps(original)
    def reset_sharded_param(self):
        nonlocal sync_count
        previous = getattr(self, "_sharded_param_data", None)
        info = self._module_info
        current = getattr(info.module, info.param_name)
        local = getattr(current, "_local_tensor", None)
        if (
            previous is not None
            and previous.device.type == "npu"
            and local is not None
            and local.device.type == "cpu"
            and local.numel() > 0
            and local.size() != self.padded_sharded_param_size
        ):
            # The original method immediately copies local on the host to pad
            # the shard. A non-blocking D2H may not have filled it yet.
            torch.npu.synchronize(device=previous.device)
            sync_count += 1
            if sync_count <= 3:
                print(
                    f"[qwen36-fsdp] D2H padding sync pid={os.getpid()} "
                    f"module={type(info.module).__name__} param={info.param_name} "
                    f"local_shape={tuple(local.shape)} padded_shape={tuple(self.padded_sharded_param_size)}",
                    flush=True,
                )
        return original(self)

    reset_sharded_param._q36_safe_cpu_transfer = True
    FSDPParam.reset_sharded_param = reset_sharded_param
    print("[qwen36-fsdp] synchronize NPU before padding CPU shards", flush=True)
    return True
