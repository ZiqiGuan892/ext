# Copyright (c) 2026, MiniCPM-O migration (data-audio agent).
'``torchaudio.functional.resample`` 的 numpy 等价实现（方案 C 的补齐）。'
from __future__ import annotations

import math

import numpy as np

__all__ = ["ta_resample_np"]

_LOWPASS_FILTER_WIDTH = 6
_ROLLOFF = 0.99


def _sinc_resample_kernel(orig_freq: int, new_freq: int, gcd: int,
                          lowpass_filter_width: int = _LOWPASS_FILTER_WIDTH,
                          rolloff: float = _ROLLOFF):
    """对应 torchaudio ``_get_sinc_resample_kernel``（sinc_interp_hann 分支）。

    Returns:
        (kernels[new_freq, width_total] float32, width int)
    """
    orig_freq = int(orig_freq) // gcd
    new_freq = int(new_freq) // gcd
    if lowpass_filter_width <= 0:
        raise ValueError("Low pass filter width should be positive.")

    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)

    # torchaudio 在 dtype=None 时用 float64 造 idx/t，最后才转 float32。
    idx = np.arange(-width, width + orig_freq, dtype=np.float64)[None, None] / orig_freq
    t = np.arange(0, -new_freq, -1, dtype=np.float64)[:, None, None] / new_freq + idx
    t = t * base_freq
    t = np.clip(t, -lowpass_filter_width, lowpass_filter_width)

    # sinc_interp_hann：window = cos(t*pi/width/2)**2
    window = np.cos(t * math.pi / lowpass_filter_width / 2) ** 2

    t = t * math.pi
    scale = base_freq / orig_freq
    with np.errstate(invalid="ignore", divide="ignore"):
        kernels = np.where(t == 0, 1.0, np.sin(t) / t)
    kernels = kernels * window * scale
    return kernels.astype(np.float32).reshape(new_freq, -1), width


def _apply_kernel(row: np.ndarray, orig_freq: int, new_freq: int,
                  kernel: np.ndarray, width: int) -> np.ndarray:
    """对应 torchaudio ``_apply_sinc_resample_kernel``（单条波形）。

    conv1d(input[1,1,L], weight[new_freq,1,W], stride=orig_freq) 等价于：
    先 pad，再按 stride 取滑窗做一次 [n_out, W] @ [W, new_freq] 的矩阵乘，
    最后按时间轴交织展平（= transpose(1,2).reshape）。
    """
    length = row.shape[0]
    padded = np.pad(row, (width, width + orig_freq))
    w_len = kernel.shape[-1]
    n_out = (padded.shape[0] - w_len) // orig_freq + 1
    windows = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_out, w_len),
        strides=(padded.strides[0] * orig_freq, padded.strides[0]),
    )
    resampled = windows @ kernel.T              # [n_out, new_freq]
    resampled = resampled.reshape(-1)           # 时间轴交织展平
    target_length = int(math.ceil(new_freq * length / orig_freq))
    return np.ascontiguousarray(resampled[:target_length], dtype=np.float32)


def ta_resample_np(waveform, orig_freq: int, new_freq: int,
                   lowpass_filter_width: int = _LOWPASS_FILTER_WIDTH,
                   rolloff: float = _ROLLOFF) -> np.ndarray:
    """与 ``torchaudio.functional.resample(waveform, orig_freq, new_freq)`` 同算法。

    Args:
        waveform: ``(..., T)`` 的数组；沿**最后一轴**重采样，保持前置维度
                  （与 ``librosa.resample`` / torchaudio 一致）。
        orig_freq / new_freq: 整数采样率。

    Returns:
        float32 ndarray，形状 ``(..., T')``，``T' = ceil(T * new/orig)``。
    """
    arr = np.ascontiguousarray(np.asarray(waveform, dtype=np.float32))
    if int(orig_freq) == int(new_freq):
        return arr
    if not (int(orig_freq) == orig_freq and int(new_freq) == new_freq):
        raise ValueError("Frequencies must be of integer type.")

    gcd = math.gcd(int(orig_freq), int(new_freq))
    kernel, width = _sinc_resample_kernel(orig_freq, new_freq, gcd,
                                          lowpass_filter_width, rolloff)
    of, nf = int(orig_freq) // gcd, int(new_freq) // gcd

    lead_shape = arr.shape[:-1]
    rows = arr.reshape(-1, arr.shape[-1])
    outs = [_apply_kernel(rows[i], of, nf, kernel, width) for i in range(rows.shape[0])]
    out = np.stack(outs, axis=0)
    return np.ascontiguousarray(out.reshape(lead_shape + (out.shape[-1],)), dtype=np.float32)
