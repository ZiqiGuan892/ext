"""B800 audio embeddings from the same frozen frontend used by share."""

from __future__ import annotations

import importlib
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import numpy as np


_DEFAULT_SHARE_ROOT = "/opt/huawei/dataset/workspace_lyj_guiyang/0328/huanyu_rl_share_20261117"
_LOAD_LOCK = RLock()
_VENDOR_MODULES = ("duplex_spec", "huanyu_duplex_audio", "huanyu_loader", "huanyu8")


def _verify_imports(vendor):
    for name, module in tuple(sys.modules.items()):
        if module is None or name.partition(".")[0] not in _VENDOR_MODULES:
            continue
        origin = getattr(module, "__file__", None)
        # huanyu8 can also be a namespace package.
        paths = [origin] if origin else list(getattr(module, "__path__", ()))
        if not paths or any(not Path(path).resolve().is_relative_to(vendor) for path in paths):
            raise ImportError(f"B800 share module {name} comes from {paths}, expected {vendor}")


@contextmanager
def _vendor_imports(vendor):
    # The deployment has absolute imports between sibling files. Add only this
    # frontend directory, during construction; share/env.sh would also replace
    # the trainer's vLLM, transformers and verl installations.
    _verify_imports(vendor)
    entry = str(vendor)
    sys.path.insert(0, entry)
    try:
        yield
        _verify_imports(vendor)
    finally:
        sys.path.remove(entry)


def _pcm16le(samples):
    samples = np.asarray(samples)
    if samples.ndim != 1 or samples.dtype.kind != "f" or samples.dtype.itemsize != 4:
        raise ValueError("B800 reference frontend requires mono float32 samples from PCM16")
    scaled = samples * np.float32(32768)
    if not np.all((scaled >= -32768) & (scaled <= 32767) & (scaled == np.trunc(scaled))):
        raise ValueError("B800 waveform cannot be represented losslessly as PCM16")
    return scaled.astype("<i2").tobytes()


@dataclass
class _Tower:
    vendor: Path
    checkpoint: Path
    device: object
    spec: object
    frontend_cls: type
    weights: tuple
    lock: object = field(default_factory=RLock)


def _new_session(helper, state, config):
    share = Path(os.environ.get("B800_SHARE_ROOT") or _DEFAULT_SHARE_ROOT).resolve()
    requested_share = config.get("scheme01_share_root")
    if requested_share and Path(requested_share).resolve() != share:
        raise ValueError("B800 share source differs from the worker's B800_SHARE_ROOT")
    vendor = share / "third_party" / "huanyu-inference"
    if not (vendor / "huanyu_duplex_audio.py").is_file() or not (vendor / "duplex_spec.py").is_file():
        raise FileNotFoundError(f"B800 share frontend source is missing in {vendor}")

    engine_model = getattr(helper, "model_path", None)
    model = config.get("scheme01_checkpoint") or engine_model
    if not model:
        raise ValueError("B800 requires a rollout checkpoint for the frozen audio encoder")
    checkpoint = Path(model).resolve()
    if engine_model and Path(engine_model).resolve() != checkpoint:
        raise ValueError(f"B800 audio checkpoint {checkpoint} differs from the model loaded by the worker: {engine_model}")
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"B800 audio checkpoint has no config.json: {checkpoint}")
    device = getattr(helper, "device", None)
    if device is None:
        device = helper._model_device()

    with _LOAD_LOCK:
        tower = getattr(helper, "_scheme01_reference_tower", None)
        if tower is None:
            with _vendor_imports(vendor):
                spec_module = importlib.import_module("duplex_spec")
                audio_module = importlib.import_module("huanyu_duplex_audio")
                _verify_imports(vendor)
                spec = spec_module.DuplexSpec.from_checkpoint(str(checkpoint))
                weights = audio_module.load_audio_weights(spec, device)
                tower = _Tower(vendor, checkpoint, device, spec, audio_module.HuanyuAudioFrontend, tuple(weights))
            helper._scheme01_reference_tower = tower
        elif (tower.vendor, tower.checkpoint, str(tower.device)) != (vendor, checkpoint, str(device)):
            raise ValueError("The frozen B800 audio tower belongs to a different checkpoint, device or share source")
        with tower.lock, _vendor_imports(vendor):
            frontend = tower.frontend_cls(tower.spec, *tower.weights)
        state._scheme01_reference_audio = (tower, frontend)
        return state._scheme01_reference_audio


def encode_reference_audio(helper, state, config, index, core, right, eof):
    """Run the share encoder on a single committed unit. KV history belongs to state."""
    pcm16 = _pcm16le(core)
    lookahead = _pcm16le(right) if right is not None else b""
    unit = SimpleNamespace(index=index, pcm16=pcm16, lookahead_pcm16=lookahead, eof=eof)
    session = getattr(state, "_scheme01_reference_audio", None)
    if session is None:
        if index != 0:
            raise ValueError(f"B800 reference encoder has no session history before unit {index}")
        session = _new_session(helper, state, config)
    tower, frontend = session
    with tower.lock:
        result = frontend.encode(unit)
        last = frontend.aligned.trace[-1]
        trace = {
            "index": last["index"], "local": last["local"], "frames": last["real_fbank_frames"],
            "width": last["fbank_width"], "history_before": last["history_before"], "cache_after": last["cache_after"],
            "boundary": last["segment_end"] or last["EOF"], "final": last["EOF"], "reset": last["reset"],
        }
        if trace["index"] != index or trace["final"] != eof:
            raise ValueError(f"B800 share encoder trace is inconsistent with unit {index}")
        return result.embeddings, trace
