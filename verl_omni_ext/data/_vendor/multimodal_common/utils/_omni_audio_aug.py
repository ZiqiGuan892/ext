"""Omni PCM conversion and resampling; legacy augmentation stays upstream."""

import io
import random
import numpy as np
import soundfile as sf
import torch
from .audio_aug import AudioAugmentor


class OmniAudioAugmentor(AudioAugmentor):

    @staticmethod
    def _load_audio_array(audio_bytes):
        buf = io.BytesIO(audio_bytes)
        try:
            data, sr = sf.read(buf, dtype="float32", always_2d=True)
            arr = data.T
        except Exception:
            import librosa

            buf.seek(0)
            arr, sr = librosa.load(buf, sr=None, mono=False, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
        return (np.ascontiguousarray(arr, dtype=np.float32), int(sr))

    @staticmethod
    def _load_audio_bytes(audio_bytes):
        arr, sr = OmniAudioAugmentor._load_audio_array(audio_bytes)
        return (torch.from_numpy(arr), sr)

    def _normalize_audio_bytes(self, audio_bytes):
        audio, sr = self._load_audio_array(audio_bytes)
        if audio.shape[0] > 1:
            audio = audio.mean(axis=0, keepdims=True, dtype=np.float32)
        if sr != self.sample_rate:
            from ._ta_resample import ta_resample_np

            audio = ta_resample_np(audio, sr, int(self.sample_rate))
        random.random()
        random.random()
        return self._tensor_to_wav_bytes(audio, self.sample_rate)

    @staticmethod
    def _resample_tensor(audio, orig_sr, target_sr):
        if int(orig_sr) == int(target_sr):
            return audio
        from ._ta_resample import ta_resample_np

        arr = (
            audio.detach().cpu().numpy()
            if hasattr(audio, "detach")
            else np.asarray(audio)
        )
        out = ta_resample_np(
            np.ascontiguousarray(arr, dtype=np.float32), int(orig_sr), int(target_sr)
        )
        return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))

    @staticmethod
    def _tensor_to_wav_bytes(audio_tensor, sample_rate):
        arr = (
            audio_tensor.detach().cpu().numpy()
            if hasattr(audio_tensor, "detach")
            else np.asarray(audio_tensor)
        )
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.T
        quantized = np.clip(
            np.rint(arr.astype(np.float64) * 32768.0), -32768.0, 32767.0
        ).astype(np.int16)
        buffer = io.BytesIO()
        sf.write(buffer, quantized, int(sample_rate), format="WAV", subtype="PCM_16")
        buffer.seek(0)
        try:
            return buffer.read()
        finally:
            buffer.close()

    def __call__(self, audio_bytes, return_bytes=True):
        if return_bytes and self.prob_reverb == 0 and self.prob_noise == 0:
            return self._normalize_audio_bytes(audio_bytes)
        return super().__call__(audio_bytes, return_bytes=return_bytes)
