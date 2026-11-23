"""Bounded, read-only snapshots of actual actor/rollout comparisons."""

from functools import wraps
import json
import os
from pathlib import Path


DIRECTORY = "MINICPMO_HUANYU_ALIGNMENT_CAPTURE_DIR"


def summarize(data):
    """Use response-token probabilities, matching verl's debug metric."""
    import torch

    actor = data["old_log_probs"].detach().cpu().exp()
    rollout = data["rollout_log_probs"].detach().cpu().exp()
    mask = data["response_mask"].detach().bool().cpu()[:, -actor.shape[1]:]
    if actor.shape != rollout.shape or mask.shape != actor.shape:
        raise ValueError("Alignment snapshot probability/mask shapes differ")
    rows = []
    for i in range(actor.shape[0]):
        a, b = actor[i][mask[i]], rollout[i][mask[i]]
        corr = torch.corrcoef(torch.stack((a, b)))[0, 1].item() if a.numel() > 1 else float("nan")
        diff = (a - b).abs()
        rows.append({"row": i, "tokens": a.numel(), "pearson": corr if torch.isfinite(torch.tensor(corr)) else None,
                     "mean_abs_probability_diff": diff.mean().item() if diff.numel() else None,
                     "max_abs_probability_diff": diff.max().item() if diff.numel() else None})
    return rows


def _host(value):
    import torch
    from tensordict import NonTensorData, NonTensorStack

    if isinstance(value, torch.Tensor):
        if value.is_nested:
            return [_host(v) for v in value.unbind()]
        return value.detach().to(device="cpu", non_blocking=False).clone()
    if isinstance(value, NonTensorStack):
        return [_host(v) for v in value.tolist()]
    if isinstance(value, NonTensorData):
        return _host(value.data)
    if isinstance(value, dict):
        return {k: _host(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_host(v) for v in value]
    return value


def capture(trainer, batch, metrics):
    import torch
    import transfer_queue as tq

    step = int(trainer.global_steps)
    maximum = int(os.environ.get("MINICPMO_HUANYU_ALIGNMENT_CAPTURE_STEPS", "1"))
    if step > maximum:
        return
    directory = Path(os.environ[DIRECTORY])
    directory.mkdir(parents=True, exist_ok=True)
    probability_fields = ["responses", "response_mask", "old_log_probs", "rollout_log_probs"]
    td = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=probability_fields)
    padded = td.to_padded_tensor()
    probabilities = {k: _host(padded[k]) for k in probability_fields}
    rows = summarize(probabilities)
    keys = list(batch.keys)
    for row, key in zip(rows, keys, strict=True):
        row["key"] = key
    # Select a bounded set by the observed error, without changing the batch.
    count = int(os.environ.get("MINICPMO_HUANYU_ALIGNMENT_CAPTURE_SAMPLES", "4"))
    substantive = [r for r in rows if r["tokens"] >= 32 and r["pearson"] is not None]
    selected = sorted(substantive or rows,
                      key=lambda r: (r["pearson"] if r["pearson"] is not None else -2, r["row"]))[:count]
    longest = max(rows, key=lambda r: r["tokens"])["row"]
    selected_indices = sorted({0, longest, *(r["row"] for r in selected)})
    selected_td = tq.kv_batch_get(keys=[keys[i] for i in selected_indices], partition_id=batch.partition_id)
    fields = [k for k in ("input_ids", "position_ids", "prompts", "responses", "multi_modal_inputs",
                          "raw_prompt", "audios", "videos", "images", "extra_info") if k in selected_td]
    from .position_batch import normalize_huanyu_position_batch

    normalize_huanyu_position_batch(selected_td)
    inputs = {k: _host(selected_td[k]) for k in fields}
    base = directory / f"step_{step:04d}"
    torch.save({"schema": 1, "step": step, "keys": keys, "data": probabilities}, str(base) + "_probabilities.pt")
    torch.save({"schema": 1, "step": step, "indices": selected_indices,
                "keys": [keys[i] for i in selected_indices], "fields": inputs}, str(base) + "_inputs.pt")
    record = {"schema": 1, "step": step, "rows": rows, "selected_indices": selected_indices,
              "selection": "first row, longest response, and lowest Pearson among responses>=32 tokens (all rows if none)",
              "available_fields": list(selected_td.keys()), "captured_input_fields": fields,
              "canonical_metrics": {k: v for k, v in metrics.items() if k.startswith("training/rollout_")},
              "precision_environment": {k: v for k, v in os.environ.items()
                                        if k.startswith("MINICPMO_") and ("REFERENCE" in k or "PRECISION" in k or "PRECOMPUTE" in k)}}
    Path(str(base) + "_summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"[huanyu-alignment] step={step} rows={len(rows)} selected={selected_indices} directory={directory}", flush=True)


def install_alignment_capture():
    if not os.environ.get(DIRECTORY, "").strip():
        return False
    from verl_omni_ext._patchkit import idempotent_patch

    @idempotent_patch(name="huanyu_alignment_capture", target_module="verl.trainer.ppo.v1.trainer_base",
                      target_attr="PPOTrainer", expected_signature="_compute_old_log_prob",
                      fingerprint="verl v1 TQ old-logprob boundary", probe_signature=True)
    def install(original, __patch_signature__=None):
        @wraps(original)
        def compute(self, batch, metrics):
            result = original(self, batch, metrics)
            capture(self, batch, metrics)
            return result
        return compute

    if not install():
        raise RuntimeError("Huanyu alignment capture could not install")
    return True
