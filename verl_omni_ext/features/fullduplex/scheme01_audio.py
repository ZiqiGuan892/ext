"""Audio available at each B800 decision, following share's stream_window."""

import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
UNIT_MS = 960
UNIT_SAMPLES = SAMPLE_RATE * UNIT_MS // 1000
LOOKAHEAD_MS = 80
UNITS_PER_SEGMENT = 30_000 // UNIT_MS
INPUT_SCHEMA = "huanyu_scheme01_input_v1"


def input_transport():
    mode = os.environ.get("B800_INPUT_TRANSPORT", "file")
    if mode not in {"file", "tq"}:
        raise ValueError(f"Unknown B800_INPUT_TRANSPORT={mode!r}; expected file or tq")
    return mode


def uses_share_audio(meta):
    return meta.get("scheme01_input_schema") == INPUT_SCHEMA


def snapshot_path(root, session_id, index):
    session_key = sha256(session_id.encode("utf-8")).hexdigest()
    return Path(root) / "duplex_input_snapshots" / "b800" / session_key / f"{index:08d}.json"


def decision_kind(decision):
    if decision == "listen":
        return "listen"
    if decision in ("speak", "speak_done"):
        return "speak_done"
    raise ValueError(f"B800 unit has no native listen/speak decision: {decision!r}")


def embedding_cache_identity(meta, waveform_sha):
    # A legacy fixed-stride and a lookahead observation can have identical source
    # audio and unit index, but produce different encoder outputs.
    if waveform_sha and uses_share_audio(meta):
        if meta.get("scheme01_cache_id"):
            return meta["scheme01_cache_id"]
        return f"b800-share-pcm-v1:{waveform_sha}"
    return waveform_sha


def event_clock_ms(unit_index):
    number = unit_index + 1
    return number * UNIT_MS + (0 if number % UNITS_PER_SEGMENT == 0 else LOOKAHEAD_MS)


def packet_ranges(num_samples):
    """Yield disjoint [start, end) slices; an incomplete lookahead is never padded."""
    start = 0
    for index in range(num_samples // UNIT_SAMPLES):
        end = event_clock_ms(index) * SAMPLE_RATE // 1000
        if end > num_samples:
            break
        yield start, end
        start = end


@dataclass(frozen=True)
class AudioUnit:
    index: int
    pcm: np.ndarray
    lookahead: np.ndarray
    valid_samples: int
    eof: bool = False

    @property
    def segment_end(self):
        return (self.index + 1) % UNITS_PER_SEGMENT == 0

    def commit_lookahead(self):
        """Flush only audio already delivered before the stop decision."""
        if not self.lookahead.size:
            return None
        pcm = np.zeros(UNIT_SAMPLES, dtype="<f4")
        pcm[:self.lookahead.size] = self.lookahead
        return AudioUnit(self.index + 1, pcm, pcm[:0], self.lookahead.size, eof=True)


def model_units(waveform):
    """Convert share's disjoint network packets to the worker's core + peek contract."""
    samples = np.asarray(waveform, dtype="<f4")
    if samples.ndim != 1:
        raise ValueError(f"B800 requires a mono waveform, got {samples.shape}")
    for index, (_, received) in enumerate(packet_ranges(len(samples))):
        start = index * UNIT_SAMPLES
        end = start + UNIT_SAMPLES
        yield AudioUnit(index, samples[start:end], samples[end:received], UNIT_SAMPLES)