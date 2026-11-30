"""Standalone trusted-parent pipe protocol; never import torch or MindSpore."""
import pickle
import struct
import sys
import traceback
import importlib.util
from pathlib import Path
import numpy as np

_audio_utils = None
_fbank_blocks = None


def audio_utils():
    global _audio_utils
    if _audio_utils is None:
        # Load the repository's pure NumPy implementation without importing
        # transformers.__init__ (which can initialize a tensor runtime).
        path = Path(__file__).resolve().parents[6] / 'transformers/audio_utils.py'
        spec = importlib.util.spec_from_file_location('_cpu_audio_utils', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _audio_utils = module
    return _audio_utils


def process(task):
    kind, args = task
    if kind == 'normalize':
        pixels, original_size, target_size = args
        from PIL import Image
        mode, size, data = pixels
        image = Image.frombytes(mode, size, data)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        if image.size != original_size:
            image = image.resize(original_size, Image.Resampling.BICUBIC)
        if original_size != target_size:
            image = image.resize(target_size, Image.Resampling.BICUBIC)
        a = np.asarray(image, dtype=np.uint8).transpose(2, 0, 1).astype(np.float32) / 255.0
        mean = np.asarray((.5, .5, .5), dtype=np.float32).reshape(-1, 1, 1)
        return np.ascontiguousarray((a - mean) / mean)
    if kind == 'fbank':
        waveform, n_fft, hop_length, mel_filters = args
        if (n_fft == 400 and hop_length == 160 and np.shape(mel_filters) == (201, 80)
                and np.asarray(waveform).dtype in (np.dtype('float32'), np.dtype('float64'))):
            global _fbank_blocks
            if _fbank_blocks is None:
                path = Path(__file__).with_name('audio') / 'omni_whisper_fbank.py'
                spec = importlib.util.spec_from_file_location('_cpu_fbank_blocks', path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _fbank_blocks = module.extract_fbank_blocks
            return _fbank_blocks(np.asarray(waveform)[None, :], n_fft, hop_length, mel_filters)[0]
        utils = audio_utils()
        s = utils.spectrogram(waveform, utils.window_function(n_fft, 'hann'),
                        frame_length=n_fft, hop_length=hop_length,
                        power=2.0, mel_filters=mel_filters, log_mel='log10')
        s = s[:, :-1]
        s = np.maximum(s, s.max() - 8.0)
        return (s + 4.0) / 4.0
    raise ValueError('Unknown CPU task: ' + kind)


def main():
    source, dest = sys.stdin.buffer, sys.stdout.buffer
    while True:
        header = source.read(8)
        if not header:
            return
        length = struct.unpack('!Q', header)[0]
        payload = source.read(length)
        try:
            result = [process(t) for t in pickle.loads(payload)]
            if 'mindspore' in sys.modules or 'torch' in sys.modules:
                raise RuntimeError('Tensor runtime imported into pure CPU worker')
            response = (True, result)
        except Exception:
            response = (False, traceback.format_exc())
        payload = pickle.dumps(response, protocol=5)
        dest.write(struct.pack('!Q', len(payload)))
        dest.write(payload)
        dest.flush()


if __name__ == '__main__':
    main()
