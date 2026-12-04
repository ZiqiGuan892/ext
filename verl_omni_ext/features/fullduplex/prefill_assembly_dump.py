"""Readable B800 assembly timeline on the source recording's clock."""

import json
import os
import socket
from pathlib import Path

from .scheme01_audio import UNIT_MS


def prefill_record(meta, prior_reply_units, live_rows, request_id, tokenizer):
    source = meta["scheme01_source"]
    cut_ms = source["episode_offset_ms"]
    if prior_reply_units is None or len(prior_reply_units) * UNIT_MS != cut_ms:
        raise ValueError(f"{request_id}: prior reply timeline does not cover the cut at {cut_ms} ms")
    prefix = source["shared_prefix_units"]
    timeline = []
    for i, row in enumerate(prior_reply_units):
        prior = {
            "phase": "prior", "unit_idx": i, "start_ms": i * UNIT_MS, "end_ms": (i + 1) * UNIT_MS,
            "out_text": row["out_text"],
        }
        if "annotated_out_text" in row:
            prior["annotated_out_text"] = row["annotated_out_text"]
        timeline.append(prior)
    for row in live_rows:
        live = row["unit_idx"]
        i = len(prior_reply_units) + live
        text = row.get("out_text")
        if text is None:
            text = tokenizer.decode(row["token_ids"], skip_special_tokens=False)
        timeline.append({
            "phase": "live_prefix" if live < prefix else "live_window",
            "unit_idx": i, "live_unit_idx": live, "start_ms": i * UNIT_MS, "end_ms": (i + 1) * UNIT_MS,
            "input_len": len(row.get("input_token_ids") or []),
            "is_speech": row.get("is_speech"), "decision": row.get("decision"), "out_text": text,
        })
    validation = "scheme01_validation_step" in meta
    return {
        "sample_id": source["sample_id"], "request_id": request_id, "member": meta.get("member"),
        "split": "validation" if validation else "train",
        "step": meta.get("scheme01_validation_step") if validation else meta.get("global_steps"),
        "episode_offset_ms": cut_ms, "unit_ms": UNIT_MS, "shared_prefix_units": prefix,
        "timeline": timeline,
    }


def write_prefill_assembly(directory, record):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    # Ray workers on different nodes may have the same PID on a shared filesystem.
    path = directory / f"assembly_{socket.gethostname()}_{os.getpid()}.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path
