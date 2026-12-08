"""Exercise the B800 production frontend with a CPU encoder double."""

import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


def test_frontend_retains_pcm_lookahead_and_isolates_session_state(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2] / "verl_omni_ext/features/fullduplex"
    spec = SimpleNamespace(sample_rate=16000, chunk_samples=15360, audio_tokens_per_unit=12, hidden_size=2, unit_ms=960)
    weights = []
    windows = []
    package = ModuleType("_test_duplex")
    package.__path__ = [str(root)]

    class Aligned:
        segment_units = 31

        def __init__(self, encoder, projection, extractor, *, unit_ms):
            assert unit_ms == 960
            self.next_index = 0
            self.trace = []
            self.stream = None

        def encode(self, window):
            i = self.next_index
            assert not torch.is_grad_enabled()
            windows.append(window)
            self.trace.append(dict(index=i, local=i % 31, real_fbank_frames=96, fbank_width=96,
                                   history_before=i % 31 * 24, cache_after=(i % 31 + 1) * 24,
                                   segment_end=i % 31 == 30, EOF=window["eof"], reset=i % 31 == 0))
            self.next_index += 1
            return torch.full((12, 2), i, dtype=torch.float32)

    def load_weights(model_spec, device):
        weights.append((model_spec, device))
        return object(), object()

    vendor = tmp_path / "inference"
    vendor.mkdir()
    def dependency(name, **attrs):
        module = ModuleType(name)
        module.__file__ = str(vendor / (name.replace(".", "/") + ".py"))
        module.__dict__.update(attrs)
        return module

    deps = {
        package.__name__: package,
        "huanyu_duplex_audio": dependency("huanyu_duplex_audio", load_audio_weights=load_weights),
        "duplex_spec": dependency("duplex_spec", DuplexSpec=SimpleNamespace(from_checkpoint=lambda _: spec)),
        "huanyu8.fbank40": dependency("huanyu8.fbank40", HuanyuFbank40=object),
        "huanyu8.block_causal": dependency("huanyu8.block_causal", TrainAlignedEncoder=Aligned),
    }
    with patch.dict(sys.modules, deps):
        impl = importlib.import_module("_test_duplex.scheme01_reference_audio")
        monkeypatch.setattr(impl, "_INFERENCE_DIR", vendor)
        (tmp_path / "config.json").write_text("{}")
        helper = SimpleNamespace(model_path=str(tmp_path), device="cpu")
        a, b = SimpleNamespace(), SimpleNamespace()
        core = np.full(15360, -0.25, dtype=np.float32)
        peek = np.full(1280, 0.5, dtype=np.float32)
        for i in range(32):
            right = peek if i != 30 else None
            out, trace = impl.encode_reference_audio(helper, a, {}, i, core, right, False)
            assert out.shape == (12, 2) and out[0, 0] == i
            assert trace["reset"] == (i % 31 == 0)
            pcm = windows[-1]["pcm"]
            assert pcm.dtype == np.dtype("<i2") and (pcm[:15360] == -8192).all()
            assert pcm.size == (15360 if right is None else 16640)
            assert (pcm[15360:] == 16384).all()
        impl.encode_reference_audio(helper, b, {}, 0, core, None, True)
        assert windows[-1]["available_samples"] == 15360 and windows[-1]["eof"]
        assert weights == [(spec, "cpu")]
        assert a._scheme01_reference_audio[1].next_index == 32
        assert b._scheme01_reference_audio[1].next_index == 1
        with pytest.raises(ValueError, match="80ms"):
            impl.encode_reference_audio(helper, b, {}, 1, core, None, False)
