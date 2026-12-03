"""Read share B800 single-event manifests for the legacy duplex audio agent loop."""

import hashlib
import json
import math
import wave
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .duplex_rollout_dataset import DuplexRolloutDataset


def _manifest_paths(files):
    if isinstance(files, (str, Path)):
        files = [files]
    return [Path(filename).resolve() for filename in files]


class B800DatasetLoader:
    """Load one or more JSONL manifests. WAV files are opened only on item access."""

    def __init__(self, data_files):
        self.paths = _manifest_paths(data_files)

    def load(self, max_samples=-1):
        """Return the same map-style Dataset that verl constructs via data.custom_cls."""
        return B800Dataset(self.paths, max_samples=max_samples)

    def _events(self, max_samples, validation_paths=()):
        count = 0
        for path in self.paths:
            with path.open(encoding="utf-8-sig") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                        case = _validate_event(event, validation=path in validation_paths)
                        media = Path(case["audio"])
                        case["audio"] = str(media if media.is_absolute() else path.parent / media)
                    except (KeyError, TypeError, ValueError, AttributeError) as error:
                        raise ValueError(f"{path}:{line_number}: {error}") from error
                    event["source_manifest"] = str(path)
                    yield event
                    count += 1
                    if 0 < max_samples <= count:
                        return


def _validate_validation_source(gt, case):
    """Apply share's held-out/HumanDial provenance rules to an evaluation row."""
    evaluation = gt.get("evaluation") or {}
    source = gt["source"]
    kind = evaluation.get("source")
    if evaluation.get("schema") != "scheme01_validation_v1" or kind not in ("heldout", "humandial"):
        raise ValueError("expected explicit scheme01 validation provenance")
    stratum = evaluation.get("stratum")
    if not isinstance(stratum, str) or not stratum.strip():
        raise ValueError("missing validation stratum")
    if source["uid"] != case["parent_uid"] or source["effective_split"] not in ("validation", "test"):
        raise ValueError("validation parent/split mismatch")
    if not source["fixed_heldout"] or source["original_split"] not in ("train", "validation", "test"):
        raise ValueError("validation parent is not held out")
    if kind == "heldout" and source["effective_split"] != "validation":
        raise ValueError("internal test rows cannot enter repeated validation")
    if kind == "humandial" and evaluation.get("expected_tag") not in ("C_RESPOND", "C_RESUME"):
        raise ValueError("missing HumanDial behavior target")


def _validate_event(event, *, validation):
    """Mirror share's scheme01 live row checks without importing the rollout runtime."""
    inputs = event["scheme01_input"]
    if inputs["schema"] != "huanyu_scheme01_input_v1":
        raise ValueError("expected huanyu_scheme01_input_v1")
    case, gt = inputs["case"], event["gt"]
    if case["id"] != event["id"] or case["view"] != "single_event" or case.get("fork"):
        raise ValueError("expected a matching single-event case")
    opportunity, = gt["opportunities"]
    if opportunity["kind"] != case["kind"] or opportunity["event_id"] != inputs["target_event_id"]:
        raise ValueError("target event differs from case")
    if case["last_user_end_ms"] != opportunity["end_ms"]:
        raise ValueError("last user endpoint differs from target")
    annotation = opportunity.get("event_annotation") or {}
    start_ms = annotation.get("start", opportunity["start_ms"] / 1000) * 1000
    # The native 960 ms media clock has 80 ms of right context.
    if case["resume_unit"] < 1 or case["resume_unit"] != math.floor((start_ms - 80) / 960):
        raise ValueError("invalid causal prefix for target event")
    source = gt["source"]
    if validation and gt.get("evaluation"):
        _validate_validation_source(gt, case)
    elif (gt.get("evaluation") or source["original_split"] != "train" or source["effective_split"] != "train"
          or source["fixed_heldout"] or source["uid"] != case["parent_uid"]):
        raise ValueError("expected an original/effective training parent")
    if not source.get("source_group") or not source.get("labels_json"):
        raise ValueError("missing original labels or source group")
    if inputs["sampling"] != {
        "policy": "huanyu_native_two_pass_v1", "temperature": 0.7, "top_p": 0.8,
        "top_k": 100, "eos_gate": "unscaled_raw_softmax", "max_tokens_per_chunk": 20,
    }:
        raise ValueError("unexpected scheme01 sampler metadata")
    if not case.get("audio") or not case.get("pcm_sha256"):
        raise ValueError("missing WAV path or frozen PCM checksum")
    return case


def _read_waveform(case):
    path = case["audio"]
    with wave.open(path, "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path}: expected mono PCM16 at 16 kHz")
        frames = wav.getnframes()
        pcm = wav.readframes(frames)
    if not frames or len(pcm) != frames * 2 or hashlib.sha256(pcm).hexdigest() != case["pcm_sha256"]:
        raise ValueError(f"{path}: incomplete audio or frozen PCM checksum mismatch")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768)


class B800Dataset(DuplexRolloutDataset):
    """verl custom Dataset. Preserve event GT separately from the model's audio input."""

    def __init__(self, data_files, tokenizer=None, config=None, processor=None, max_samples=-1, **kwargs):
        # VeRL passes the same data config to both datasets, without a split argument.
        # A train manifest reused for a validation smoke retains train-only admission.
        validation_paths = set()
        if config is not None:
            validation_paths = set(_manifest_paths(config.get("val_files") or ()))
            validation_paths.difference_update(_manifest_paths(config.get("train_files") or ()))
        self._rows = list(B800DatasetLoader(data_files)._events(max_samples, validation_paths))
        if not self._rows:
            raise ValueError("empty B800 manifest")

    def __len__(self):
        return len(self._rows)

    def get_event(self, index):
        """Inspect the original metadata without opening its WAV file."""
        if index < 0:
            raise IndexError(index)
        return deepcopy(self._rows[index])

    def __getitem__(self, index):
        event = self.get_event(index)
        case = event["scheme01_input"]["case"]
        row = {
            "index": index,
            "data_source": "duplex_b800",
            "event": event,
            "raw_audio_waveform": _read_waveform(case),
            "reward_model": {"ground_truth": event["gt"]},
            "extra_info": {"index": index, "sample_id": event["id"]},
            "dummy_tensor": torch.zeros(1, dtype=torch.uint8),
        }
        return self._to_rollout_row(row, index)