"""Pure NumPy Whisper FFT blocks shared by ordered CPU execution paths."""
from types import MethodType
import numpy as np


def extract_fbank_blocks(waveform_batch, n_fft, hop_length, mel_filters):
    # Match the source window_function(400, 'hann'): periodic Hann, float64.
    window = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    result = []
    for waveform in waveform_batch:
        waveform = np.pad(waveform, [(200, 200)], mode="reflect").astype(np.float64)
        frames = np.lib.stride_tricks.sliding_window_view(waveform, 400)[::160]
        spec = np.empty((len(frames), 201), dtype=np.complex64)
        for start in range(0, len(frames), 256):
            end = min(start + 256, len(frames))
            block = np.zeros((end - start, 400), dtype=np.float64)
            block[:] = frames[start:end]
            block *= window
            # Casting here, BEFORE magnitude, matches the original scalar loop.
            spec[start:end] = np.fft.rfft(block, axis=-1)
        magnitude = (np.abs(spec, dtype=np.float64) ** 2.0).T
        del spec, block, frames
        log_spec = np.maximum(1e-10, np.dot(mel_filters.T, magnitude))
        del magnitude
        log_spec = np.log10(log_spec)
        log_spec = np.asarray(log_spec, np.float32)[:, :-1]
        log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
        result.append((log_spec + 4.0) / 4.0)
    return np.array(result)


def _extract_fbank_blocks(self, waveform_batch, device):
    if (device != 'cpu' or not isinstance(waveform_batch, np.ndarray)
            or waveform_batch.ndim != 2 or min(waveform_batch.shape) <= 0
            or waveform_batch.dtype not in (np.dtype('float32'), np.dtype('float64'))
            or getattr(self, 'dither', 0.0) != 0.0):
        return self._omni_fbank_original_numpy(waveform_batch, device)
    return extract_fbank_blocks(waveform_batch, self.n_fft, self.hop_length, self.mel_filters)


def install_omni_fbank_blocks(feature_extractor):
    """Use blocked FFT only for the supported CPU Whisper configuration."""
    if getattr(feature_extractor, "_omni_fbank_blocks_installed", False):
        return feature_extractor
    if (getattr(feature_extractor, "n_fft", None) != 400
            or getattr(feature_extractor, "hop_length", None) != 160
            or getattr(feature_extractor, "sampling_rate", None) != 16000
            or np.shape(getattr(feature_extractor, "mel_filters", None)) != (201, 80)):
        return feature_extractor
    original = getattr(feature_extractor, "_np_extract_fbank_features", None)
    if original is None:
        return feature_extractor
    feature_extractor._omni_fbank_original_numpy = original
    feature_extractor._np_extract_fbank_features = MethodType(_extract_fbank_blocks, feature_extractor)
    feature_extractor._torch_extract_fbank_features = feature_extractor._np_extract_fbank_features
    feature_extractor._omni_fbank_blocks_installed = True
    return feature_extractor
