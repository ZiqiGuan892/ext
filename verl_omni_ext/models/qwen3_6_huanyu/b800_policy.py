"""Replay the share sampler's raw-action distribution at the aligned Actor boundary."""

import importlib.util
import json
import os
import struct
import zlib
from functools import lru_cache
from pathlib import Path

import torch


def pack_actor_trace(filters, actions, prompt, response, mask):
    """Check against the emitted trajectory before handing its policy records to TQ."""
    records = []
    for action in actions:
        if not action["loss_mask"]:
            continue
        position = action["position"]
        offset = position - len(prompt)
        if (not action["sampled"] or action["greedy"] or action.get("teacher_forced")
                or not 0 <= offset < len(response) or response[offset] != action["token_id"]
                or type(action["raw_token_id"]) is not int):
            raise ValueError(f"Inconsistent B800 sampled action at token {position}")
        records.append([position, action["token_id"], action["raw_token_id"],
                        action["recent_before"][-512:], action["penalize_control_tokens"]])
    if not records or [r[0] for r in records] != [len(prompt) + i for i, keep in enumerate(mask) if keep]:
        raise ValueError("B800 Actor actions differ from the rollout response mask")
    # Recent histories overlap substantially. Each independent frame survives
    # concatenation along dimension zero by FSDP's multimodal microbatch collator.
    payload = zlib.compress(json.dumps([filters, records], separators=(",", ":")).encode(), level=1)
    return struct.pack(">I", len(payload)) + payload


def _unpack(batch):
    raw = batch.detach().cpu().contiguous().numpy().tobytes()
    cursor = 0
    while cursor < len(raw):
        size, = struct.unpack_from(">I", raw, cursor)
        cursor += 4
        end = cursor + size
        if end > len(raw):
            raise ValueError("Truncated B800 policy record")
        yield json.loads(zlib.decompress(raw[cursor:end]))
        cursor = end


@lru_cache(maxsize=1)
def _share_policy(root):
    path = Path(root) / "huanyu_duplex" / "policy.py"
    spec = importlib.util.spec_from_file_location("_b800_actor_share_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"[b800-actor] loaded two-pass raw-action policy from {path}", flush=True)
    return module.action_log_prob


def _score(fn, vector, filters, record, entropy):
    _, _, raw, recent, penalize = record
    return fn(vector, raw, recent=recent, penalize_control_tokens=penalize,
              return_entropy=entropy, **filters)


class _ActionStats(torch.autograd.Function):
    """Recompute one vocabulary row at a time; retain only the existing LM logits."""

    @staticmethod
    def forward(ctx, logits, traces, policy, entropy):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(logits)
        ctx.traces, ctx.policy, ctx.entropy = traces, policy, entropy
        logp = logits.new_zeros(logits.shape[:2], dtype=torch.float32)
        ent = torch.zeros_like(logp)
        for batch, (filters, records) in enumerate(traces):
            for record in records:
                pos = record[0] - 1
                result = _score(policy, logits[batch, pos], filters, record, entropy)
                if entropy:
                    logp[batch, pos], ent[batch, pos] = result
                else:
                    logp[batch, pos] = result
        if (torch.isnan(logp) | torch.isposinf(logp)).any() or (entropy and not torch.isfinite(ent).all()):
            raise ValueError("Invalid B800 native action statistics")
        # Negative infinity is genuine zero support under top-p. The rollout
        # correction step must receive it before applying sequence rejection.
        if not entropy:
            ctx.mark_non_differentiable(ent)
        return logp, ent

    @staticmethod
    def backward(ctx, dlogp, dent):
        logits, = ctx.saved_tensors
        grad = torch.zeros_like(logits)
        with torch.enable_grad():
            for batch, (filters, records) in enumerate(ctx.traces):
                for record in records:
                    pos = record[0] - 1
                    vector = logits[batch, pos].detach().requires_grad_()
                    need_ent = ctx.entropy and dent is not None
                    stats = _score(ctx.policy, vector, filters, record, need_ent)
                    outputs = stats if need_ent else (stats,)
                    weights = [(dlogp[batch, pos] if dlogp is not None else vector.new_zeros(()))]
                    if need_ent:
                        weights.append(dent[batch, pos])
                    grad[batch, pos], = torch.autograd.grad(outputs, vector, grad_outputs=weights)
        return grad, None, None, None


def prepare_actor_outputs(output, micro_batch, entropy):
    ids = micro_batch["input_ids"]
    offsets = ids.offsets()
    traces = list(_unpack(output.huanyu_actor_trace))
    lengths = offsets.diff()
    if len(traces) != len(lengths) or output.logits.shape[0] != len(traces):
        raise ValueError("B800 policy trace count differs from the Actor microbatch")
    for row_ids, (_, records) in zip(ids.unbind(), traces, strict=True):
        positions = [r[0] for r in records]
        if not positions or positions[0] < 1 or positions[-1] >= row_ids.numel():
            raise ValueError("B800 policy action outside the unpadded Actor input")
        if row_ids[positions].tolist() != [r[1] for r in records]:
            raise ValueError("B800 policy trace is attached to different Actor tokens")
    policy = _share_policy(os.environ["B800_SHARE_ROOT"])
    logp, ent = _ActionStats.apply(output.logits, traces, policy, entropy)
    mask = torch.arange(output.logits.shape[1], device=logp.device)[None, :] < lengths.to(logp.device)[:, None]
    def pack(scalar):
        return torch.nested.nested_tensor_from_jagged(scalar[mask], offsets.to(logp.device))
    result = {"log_probs": pack(logp)}
    if entropy:
        result["entropy"] = pack(ent)
    return result
