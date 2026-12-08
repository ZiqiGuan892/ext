"""Training-aligned block-causal frontend from huanyu-inference/huanyu_duplex_audio.py."""

from dataclasses import dataclass
import time

import numpy as np
import torch


@dataclass
class AudioUnit:
    pcm: object
    embeddings: torch.Tensor
    feature_frames: int
    encoder_seconds: float


class HuanyuAudioFrontend:
    lookahead_ms = 80

    def __init__(self, spec, encoder, projection, *, extractor=None, attention_mode="block_causal"):
        from huanyu8.block_causal import TrainAlignedEncoder
        from huanyu8.fbank40 import HuanyuFbank40

        if attention_mode != "block_causal":
            raise ValueError("Production frontend requires training block_causal attention")
        self.spec = spec
        self.encoder = encoder
        self.projection = projection
        self.extractor = extractor if extractor is not None else HuanyuFbank40()
        self.aligned = TrainAlignedEncoder(encoder, projection, self.extractor, unit_ms=spec.unit_ms)
        self.closed = False

    @property
    def next_index(self):
        return self.aligned.next_index

    @property
    def stream(self):
        return self.aligned.stream

    def encode(self, unit):
        if self.closed:
            raise RuntimeError("Audio frontend closed")
        if unit.index != self.next_index:
            raise ValueError("Nonsequential audio unit")
        if len(unit.pcm16) != self.spec.chunk_samples * 2:
            raise ValueError("Expected one padded checkpoint-sized unit")
        boundary = (unit.index + 1) % self.aligned.segment_units == 0 or unit.eof
        look_samples = self.spec.sample_rate * self.lookahead_ms // 1000
        if not boundary and len(unit.lookahead_pcm16) != look_samples * 2:
            raise ValueError("Internal audio unit requires 80ms right context; use LookaheadPCMUnitBuffer")

        started = time.monotonic()
        pcm = np.frombuffer(unit.pcm16 + unit.lookahead_pcm16, dtype="<i2")
        window = dict(index=unit.index, pcm=pcm, eof=unit.eof,
                      available_samples=self.spec.chunk_samples if unit.eof else len(pcm))
        with torch.inference_mode():
            embeddings = self.aligned.encode(window)
            if (tuple(embeddings.shape) != (self.spec.audio_tokens_per_unit, self.spec.hidden_size)
                    or not torch.isfinite(embeddings).all()):
                raise ValueError("Invalid audio embedding shape/values")
        frames = self.aligned.trace[-1]["real_fbank_frames"]
        return AudioUnit(unit, embeddings, frames, time.monotonic() - started)

    def close(self):
        self.closed = True
        self.aligned.stream = None
