"""Join native rollout targets to independently recomputed v1 actor logprobs."""

import json
from pathlib import Path


def write_actor_traces(directory, step, keys, data):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    columns = [data[name].unbind() for name in ("responses", "response_mask", "old_log_probs", "rollout_log_probs")]
    for key, item, *values in zip(keys, data["extra_fields"], *columns, strict=True):
        extra = getattr(item, "data", item)
        assembly = extra.get("duplex_streaming_assembly", {})
        if assembly.get("mask_source") != "vllm_omni_native_sampler":
            continue
        request = assembly["request_id"]
        ids, mask, actor, rollout = (value.detach().cpu().reshape(-1).tolist() for value in values)
        positions = [i for i, keep in enumerate(mask) if keep]
        if len({len(ids), len(mask), len(actor), len(rollout)}) != 1:
            raise ValueError(f"vllm-omni actor/rollout comparison lengths differ for {request}")
        meta = (extra.get("reply_meta") or [{}])[0]
        result = {
            "request_id": request, "tq_key": str(key), "global_step": int(step),
            "session_id": assembly["native_session_id"], "sample_id": assembly["sample_id"],
            "member": meta.get("member"), "prompt_length": assembly["prompt_tokens"],
            "response_positions": positions, "token_ids": [ids[i] for i in positions],
            "rollout_logprobs": [rollout[i] for i in positions], "actor_logprobs": [actor[i] for i in positions],
        }
        (directory / f"{request}.actor.json").write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
