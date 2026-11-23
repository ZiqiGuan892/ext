# coding=utf-8
"Omni soundfile/soxr audio frontend with legacy fallbacks."

from __future__ import annotations

import io
import logging
import os

import numpy as np
import soundfile as sf
from pydub import AudioSegment

logger = logging.getLogger(__name__)

__all__ = [
    "soxr_quality",
    "_omni_load_resample",
    "_omni_decode_mp3_to_segment",
    "_omni_resample_segment",
]


def soxr_quality():
    """两端必须一致的重采样质量档；`HQ` == librosa 0.11 的 `res_type='soxr_hq'`。"""
    return os.environ.get("OMNI_SOXR_QUALITY", "HQ")


def _fix_length(y, size):
    """== ``librosa.util.fix_length``：末尾补零到 size，或截断到 size。

    见 `_omni_load_resample` 里对长度语义的说明 —— 这一步不能省。
    """
    n = int(y.shape[-1])
    if n == size:
        return y
    if n > size:
        return y[..., :size]
    return np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, size - n)], mode="constant")


def _omni_load_resample(buffer, target_sr, omni=False):
    "Decode via libsndfile + resample via soxr. Drop-in for ``librosa.load(sr=target, mono=True)``."
    if not omni:
        import librosa

        return librosa.load(buffer, sr=target_sr, mono=True)
    if hasattr(buffer, "seek"):
        buffer.seek(0)
    # ⚠ 必须用 SoundFile(...).read(...) 而不是 sf.read(...)：二者在 soundfile 里是不同
    # librosa 的 `__soundfile_load` 走的正是 SoundFile.read + `.T`，GPU 仍跑 librosa，
    # 所以这里逐行镜像它才能真正等价。`.T` 对单声道是 no-op；多声道 (n,ch) -> (ch,n)，
    # 随后 `mean(axis=-2)` == `librosa.to_mono`（求均值的轴与顺序都保持一致）。
    with sf.SoundFile(buffer) as _f:
        native_sr = int(_f.samplerate)
        data = _f.read(frames=-1, dtype="float32", always_2d=False).T
    if getattr(data, "ndim", 1) > 1:
        data = np.mean(data, axis=-2).astype(np.float32)
    if int(native_sr) != int(target_sr):
        import soxr

        # ⚠ 运算顺序必须与 librosa.resample 逐字一致：
        #     ratio = float(target_sr) / orig_sr
        #     n_samples = int(np.ceil(y.shape[axis] * ratio))
        # 先除后乘会引入浮点残差，`ceil` 因此可能相差 1 —— 44100→24000、22050 样本时
        # `n*(24000/44100) = 12000.000000000002 -> 12001`，而 `n*24000/44100 = 12000.0 -> 12000`。
        ratio = float(target_sr) / native_sr
        n_samples = int(np.ceil(data.shape[-1] * ratio))
        data = soxr.resample(
            data, int(native_sr), int(target_sr), quality=soxr_quality()
        ).astype(np.float32)
        data = _fix_length(data, n_samples)
    return np.ascontiguousarray(data, dtype=np.float32), int(target_sr)


def _omni_decode_mp3_to_segment(audio_buffer, omni=False):
    """Decode MP3 via libsndfile (soundfile) instead of pydub->ffmpeg.

    重新包回 ``AudioSegment`` 以保持下游接口。**声道数按源保留**（与
    ``AudioSegment.from_file`` 语义一致）—— 不在"换解码器"里夹带降混。
    """
    if not omni:
        return AudioSegment.from_file(audio_buffer, format="mp3")
    src = (
        io.BytesIO(audio_buffer)
        if isinstance(audio_buffer, (bytes, bytearray))
        else audio_buffer
    )
    if hasattr(src, "seek"):
        src.seek(0)
    data, sr = sf.read(src, dtype="int16", always_2d=False)
    channels = 1 if getattr(data, "ndim", 1) == 1 else int(data.shape[1])
    # AudioSegment 吃交织(interleaved)裸字节；sf 的 (n, ch) 是 C-order，ravel 即交织。
    raw = np.ascontiguousarray(data, dtype="<i2").ravel().tobytes()
    return AudioSegment(data=raw, sample_width=2, frame_rate=int(sr), channels=channels)


def _omni_resample_segment(seg, frame_rate, omni=False):
    """Resample an ``AudioSegment`` via soxr instead of pydub -> ffmpeg.

    多声道也走 soxr（按 (n, ch) 逐通道重采样后重新交织），**不再静默回落 pydub**：
    静默回落会把版本相关的 ffmpeg 路径悄悄放回 parity 链路里。只有遇到非 16-bit
    采样宽度这类本模块无法忠实处理的情况，才回落并**大声告警**。
    """
    if not omni:
        return seg.set_frame_rate(frame_rate)
    if int(seg.frame_rate) == int(frame_rate):
        return seg

    channels = int(getattr(seg, "channels", 1))
    if int(getattr(seg, "sample_width", 2)) != 2:
        logger.warning(
            "[audio-frontend] sample_width=%s (非 16-bit)，回落 pydub/ffmpeg 重采样；"
            "该路径是版本相关的，跨端 parity 不保证。",
            getattr(seg, "sample_width", None),
        )
        return seg.set_frame_rate(frame_rate)

    samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels)

    import soxr

    res = soxr.resample(
        samples, int(seg.frame_rate), int(frame_rate), quality=soxr_quality()
    )
    res = np.clip(np.rint(res), -32768, 32767).astype(np.int16)
    raw = np.ascontiguousarray(res, dtype="<i2").ravel().tobytes()
    return AudioSegment(
        data=raw, sample_width=2, frame_rate=int(frame_rate), channels=channels
    )
