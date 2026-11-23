from __future__ import annotations
import io
from dataclasses import dataclass
from typing import Optional, Tuple, Union, List, Sequence

import numpy as np
import soundfile as sf
import time
from pydub import AudioSegment

try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

# 可选重采样后端
try:
    import librosa
    _HAS_LIBROSA = True
except Exception:
    _HAS_LIBROSA = False

try:
    from scipy.signal import resample_poly  # type: ignore
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def _assert(cond: bool, msg: str):
    if not cond:
        raise ValueError(msg)


def _sec_to_samples(sec: float, sr: int) -> int:
    return int(round(sec * sr))


def load_audio_bytes(
    audio_bytes: bytes,
    target_sr: Optional[int] = None,
    mono: bool = True,
    robust: bool = True,            # True: 启用 ffmpeg 兜底
    format_hint: Optional[str] = None,  # 如 "mp3"/"m4a"/"ogg"，无则 None
) -> Tuple[np.ndarray, int]:
    """
    返回: (wav, sr)
      - wav: ndarray, shape=(C, T), float32, 值域[-1,1]
      - sr:  采样率
    """
    if not audio_bytes:
        raise ValueError("audio_bytes 为空")

    def _read_sf(b: bytes):
        with sf.SoundFile(io.BytesIO(b)) as f:
            data = f.read(always_2d=True, dtype="float32")  # (T, C)
            return np.ascontiguousarray(data.T), int(f.samplerate)  # (C, T)

    # 1) 首选 soundfile
    try:
        wav, sr = _read_sf(audio_bytes)
    except Exception as e:
        if not robust:
            raise RuntimeError(f"soundfile 解码失败: {e}") from e
        # 2) 兜底：ffmpeg (pydub) 转 WAV → soundfile 读
        buf_in = io.BytesIO(audio_bytes)
        buf_wav = io.BytesIO()
        if format_hint:
            AudioSegment.from_file(buf_in, format=format_hint).export(buf_wav, format="wav")
        else:
            AudioSegment.from_file(buf_in).export(buf_wav, format="wav")
        wav, sr = _read_sf(buf_wav.getvalue())

    # 3) 下混为单声道（如需）
    if mono and wav.shape[0] > 1:
        wav = wav.mean(axis=0, keepdims=True, dtype=np.float32)

    # 4) 重采样（如需）
    if target_sr is not None and target_sr != sr:
        if _HAS_LIBROSA:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr, axis=1).astype(np.float32, copy=False)
        elif _HAS_SCIPY:
            import math
            g = math.gcd(sr, target_sr)
            up, down = target_sr // g, sr // g
            wav = resample_poly(wav, up=up, down=down, axis=1).astype(np.float32, copy=False)
        else:
            raise RuntimeError("重采样需要 librosa 或 scipy，请安装其一。")
        sr = target_sr

    return wav, sr


@dataclass
class AudioTensor:
    """(C, T) float32 波形容器"""
    wav: np.ndarray  # shape: (C, T), float32 in [-1, 1]
    sr: int

    @classmethod
    def from_bytes(
        cls,
        audio_bytes: bytes,
        target_sr: Optional[int] = None,
        mono: Optional[bool] = None,
        robust: bool = True,
        format_hint: Optional[str] = None,
    ) -> "AudioTensor":
        wav, sr = load_audio_bytes(
            audio_bytes,
            target_sr=target_sr,
            mono=True if mono is None else bool(mono),
            robust=robust,
            format_hint=format_hint,
        )
        _assert(wav.ndim == 2 and wav.shape[0] >= 1, "解码后形状异常")
        _assert(wav.dtype == np.float32, "内部必须为 float32")
        return cls(wav=wav, sr=sr)

    @classmethod
    def from_array(cls, wav: np.ndarray, sr: int, copy: bool = False) -> "AudioTensor":
        """
        直接用已有 ndarray 构造。要求 wav shape=(C, T)，float32，值域[-1,1]。
        """
        _assert(wav.ndim == 2, "wav 必须是 (C,T)")
        if copy:
            wav = wav.copy()
        if wav.dtype != np.float32:
            wav = wav.astype(np.float32, copy=False)
        return cls(wav=wav, sr=sr)  # 不要 ascontiguousarray，这样 slice(copy=False) 真正零拷贝

    @property
    def channels(self) -> int:
        return int(self.wav.shape[0])

    @property
    def num_samples(self) -> int:
        return int(self.wav.shape[1])

    @property
    def duration(self) -> float:
        return float(self.num_samples) / float(self.sr)

    def clone(self) -> "AudioTensor":
        return AudioTensor(np.ascontiguousarray(self.wav.copy()), self.sr)

    # ---------- 导入导出 ----------

    def to_bytes(self, format: str = "WAV") -> bytes:
        """
        将内部 (C,T) float32 写回字节（默认 WAV）。
        format 可为 'WAV'/'FLAC'/'OGG' 等，取决于 libsndfile 支持。
        """
        buf = io.BytesIO()
        sf.write(buf, self.wav.T, self.sr, format=format)
        return buf.getvalue()

    def to_path(
        self,
        path: str,
        *,
        format: Optional[str] = None,    # None 则按文件后缀推断；也可显式传 "WAV"/"FLAC"/"OGG"
        subtype: Optional[str] = None,   # WAV: "PCM_16"/"FLOAT" 等；不传让 libsndfile 挑默认
        clip: bool = False,              # 写 PCM_16 时如需安全裁剪 [-1,1]
        ensure_dirs: bool = True,
    ) -> str:
        """将 (C,T) float32 直接写盘（使用 soundfile/libsndfile）。

        - 默认根据路径后缀推断格式；也可传 format="WAV" 强制。
        - 建议：
            * 精确保真：subtype="FLOAT"
            * 兼容常见播放器/体积小：subtype="PCM_16"（可配 clip=True）
        """
        print(f"to_path: {path}")
        import os
        if ensure_dirs:
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

        data = self.wav
        if clip:
            data = np.clip(data, -1.0, 1.0).astype(np.float32, copy=False)

        # soundfile 需要 (T, C)
        kwargs = {}
        if format is not None:
            kwargs["format"] = format
        if subtype is not None:
            kwargs["subtype"] = subtype

        sf.write(path, data.T, self.sr, **kwargs)
        return path
    def to_torch(
        self,
        device: Optional[Union[str, "torch.device"]] = None,
        dtype: Optional["torch.dtype"] = None,
        copy: bool = False,
    ):
        """
        转为 torch.Tensor，形状 (C, T)；默认保持 float32。
        """
        _assert(_HAS_TORCH, "需要安装 PyTorch 才能导出 torch.Tensor")
        t = torch.from_numpy(self.wav if not copy else self.wav.copy())
        if dtype is not None:
            t = t.to(dtype)
        if device is not None:
            t = t.to(device)
        return t

    # ---------- 核心操作（全在内存里） ----------

    def slice(
        self,
        start: Union[int, float],
        end: Union[int, float],
        unit: str = "sec",
        copy: bool = False,
    ) -> "AudioTensor":
        """
        按区间切片。unit='sec' 或 'samples'。
        返回 view（copy=False）或独立拷贝（copy=True）。
        """
        if unit == "sec":
            s = max(0, _sec_to_samples(float(start), self.sr))
            e = max(0, _sec_to_samples(float(end), self.sr))
        elif unit == "samples":
            s = int(start)
            e = int(end)
        else:
            raise ValueError("unit 仅支持 'sec' 或 'samples'")

        s = max(0, min(s, self.num_samples))
        e = max(0, min(e, self.num_samples))
        if e < s:
            e = s

        view = self.wav[:, s:e]
        arr = np.ascontiguousarray(view.copy()) if copy else view
        return AudioTensor.from_array(arr, self.sr)

    def split(
        self,
        window: Union[int, float],
        hop: Optional[Union[int, float]] = None,
        unit: str = "sec",
        drop_last: bool = False,
        keep_tail: bool = True,
    ) -> List["AudioTensor"]:
        """
        将音频切分为若干窗口。
        - unit: 'sec' 或 'samples'
        - hop: 省略则与 window 相同（无重叠）
        - drop_last: True 时丢弃不满窗的尾巴
        - keep_tail: False 时即使 drop_last=False 也会丢弃尾巴（两者需理解清楚）
        """
        if unit == "sec":
            w = _sec_to_samples(float(window), self.sr)
            h = _sec_to_samples(float(hop), self.sr) if hop is not None else w
        elif unit == "samples":
            w = int(window)
            h = int(hop) if hop is not None else int(window)
        else:
            raise ValueError("unit 仅支持 'sec' 或 'samples'")

        _assert(w > 0 and h > 0, "window/hop 必须为正")
        out: List[AudioTensor] = []
        t = 0
        while t < self.num_samples:
            end = t + w
            if end <= self.num_samples:
                out.append(self.slice(t, end, unit="samples", copy=False))
            else:
                tail_len = self.num_samples - t
                if tail_len <= 0:
                    break
                if drop_last or not keep_tail:
                    break
                out.append(self.slice(t, self.num_samples, unit="samples", copy=False))
                break
            t += h
        return out

    def pad_to(
        self,
        target: Union[int, float],
        unit: str = "sec",
        side: str = "right",
        value: float = 0.0,
    ) -> "AudioTensor":
        """
        将音频补到指定长度（默认右侧补静音）。
        side: 'right' | 'left' | 'both'
        """
        if unit == "sec":
            tgt = _sec_to_samples(float(target), self.sr)
        elif unit == "samples":
            tgt = int(target)
        else:
            raise ValueError("unit 仅支持 'sec' 或 'samples'")

        if tgt <= self.num_samples:
            return self.clone()

        if side == "right":
            pad_shape = (self.channels, tgt - self.num_samples)
            pad = np.full(pad_shape, value, dtype=np.float32)
            return AudioTensor.from_array(
                np.ascontiguousarray(np.concatenate([self.wav, pad], axis=1)), self.sr
            )
        elif side == "left":
            pad_shape = (self.channels, tgt - self.num_samples)
            pad = np.full(pad_shape, value, dtype=np.float32)
            return AudioTensor.from_array(
                np.ascontiguousarray(np.concatenate([pad, self.wav], axis=1)), self.sr
            )
        elif side == "both":
            total = tgt - self.num_samples
            left = total // 2
            right = total - left
            lpad = np.full((self.channels, left), value, dtype=np.float32)
            rpad = np.full((self.channels, right), value, dtype=np.float32)
            return AudioTensor.from_array(
                np.ascontiguousarray(np.concatenate([lpad, self.wav, rpad], axis=1)),
                self.sr,
            )
        else:
            raise ValueError("side 仅支持 'right'/'left'/'both'")

    def concat(self, *others: "AudioTensor") -> "AudioTensor":
        """
        将多个 AudioTensor 在时间维拼接。
        要求 sr 相同；通道不同时，若其中存在单声道，自动广播到多声道。
        """
        parts: List[np.ndarray] = [self.wav]
        C_ref = self.channels
        sr_ref = self.sr

        for o in others:
            _assert(o.sr == sr_ref, "采样率不一致，无法拼接")
            # 通道处理：若 o 是单声道而参考是多声道，则复制到多声道
            if o.channels == C_ref:
                parts.append(o.wav)
            elif o.channels == 1 and C_ref > 1:
                parts.append(np.tile(o.wav, (C_ref, 1)))
            elif C_ref == 1 and o.channels > 1:
                # 参考是单声道，其他是多声道；将参考复制到多声道
                parts = [np.tile(parts[0], (o.channels, 1))] + parts[1:]
                C_ref = o.channels
                parts.append(o.wav)
            else:
                raise ValueError("通道数不兼容，且无法自动广播")

        cat = np.ascontiguousarray(np.concatenate(parts, axis=1))
        return AudioTensor.from_array(cat, sr_ref)

    def gather_segments(
        self,
        segments: Sequence[Tuple[Union[int, float], Union[int, float]]],
        unit: str = "sec",
    ) -> "AudioTensor":
        """
        将若干时间段（真实片段）按顺序抽取并拼接，常用于 VAD 后拼接语音。
        segments: [(start, end), ...]
        """
        clips = [self.slice(s, e, unit=unit, copy=False).wav for (s, e) in segments]
        if len(clips) == 0:
            # 返回 0 长度静音
            return AudioTensor.from_array(np.zeros((self.channels, 0), dtype=np.float32), self.sr)
        cat = np.ascontiguousarray(np.concatenate(clips, axis=1))
        return AudioTensor.from_array(cat, self.sr)

    # ---------- 混音操作 ----------

    def mix(
        self,
        other: "AudioTensor",
        volume: float = 1.0,
        align: str = "left",
    ) -> "AudioTensor":
        """
        将另一个音频叠加到当前音频上（混音）。
        
        参数:
            other: 要叠加的音频
            volume: other 的音量系数（0-1），默认 1.0
            align: 对齐方式 'left'/'right'/'center'，默认 'left'
        
        返回:
            混合后的新 AudioTensor
        """
        _assert(other.sr == self.sr, "采样率不一致，请先 resample")
        
        # 通道对齐
        wav1 = self.wav
        wav2 = other.wav * volume
        
        if wav1.shape[0] != wav2.shape[0]:
            # 单声道 -> 多声道广播
            if wav1.shape[0] == 1:
                wav1 = np.tile(wav1, (wav2.shape[0], 1))
            elif wav2.shape[0] == 1:
                wav2 = np.tile(wav2, (wav1.shape[0], 1))
            else:
                raise ValueError("通道数不兼容")
        
        len1, len2 = wav1.shape[1], wav2.shape[1]
        out_len = max(len1, len2)
        
        # 创建输出数组
        out = np.zeros((wav1.shape[0], out_len), dtype=np.float32)
        
        # 放置 wav1（始终左对齐）
        out[:, :len1] = wav1
        
        # 放置 wav2（按 align 对齐）
        if align == "left":
            offset = 0
        elif align == "right":
            offset = out_len - len2
        elif align == "center":
            offset = (out_len - len2) // 2
        else:
            raise ValueError("align 仅支持 'left'/'right'/'center'")
        
        out[:, offset:offset + len2] += wav2
        
        # clip 防止溢出
        out = np.clip(out, -1.0, 1.0)
        
        return AudioTensor.from_array(out, self.sr)

    def mix_with_volume_ratio(
        self,
        other: "AudioTensor",
        volume_ratio: float = 0.3,
    ) -> "AudioTensor":
        """
        将另一个音频叠加到当前音频上，other 的音量根据 self 的峰值动态调整。
        
        参数:
            other: 要叠加的背景音频
            volume_ratio: other 相对于 self 峰值的最大音量比例（0-1）
        
        返回:
            混合后的新 AudioTensor
        """
        _assert(other.sr == self.sr, "采样率不一致，请先 resample")
        
        # 计算 self 的峰值
        self_peak = float(np.abs(self.wav).max())
        if self_peak < 1e-6:
            self_peak = 0.1  # 避免除零
        
        # 计算 other 的峰值
        other_peak = float(np.abs(other.wav).max())
        if other_peak < 1e-6:
            return self.clone()  # other 是静音，直接返回 self
        
        # 计算目标峰值
        target_peak = self_peak * volume_ratio
        
        # 计算缩放系数
        scale = target_peak / other_peak
        
        return self.mix(other, volume=scale, align="left")

    def get_peak(self) -> float:
        """返回音频的峰值（绝对值最大值）"""
        return float(np.abs(self.wav).max())

    # ----------（可选）重采样 ----------

    def resample_to(self, target_sr: int) -> "AudioTensor":
        if target_sr == self.sr:
            return self.clone()
        wav = self._resample(self.wav, self.sr, target_sr)
        return AudioTensor.from_array(wav, target_sr)

    @staticmethod
    def _resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr:
            return wav
        if _HAS_LIBROSA:
            # librosa 支持多通道 axis=1
            out = librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr, axis=1)
            return np.ascontiguousarray(out.astype(np.float32, copy=False))
        elif _HAS_SCIPY:
            # 使用 polyphase 更快更稳
            g = np.gcd(orig_sr, target_sr)
            up, down = target_sr // g, orig_sr // g
            out = resample_poly(wav, up=up, down=down, axis=1)
            return np.ascontiguousarray(out.astype(np.float32, copy=False))
        else:
            raise RuntimeError("需要 librosa 或 scipy 才能重采样")


# --------- 便捷工厂/静音工具 ---------

def silence(duration: Union[int, float], sr: int, channels: int = 1, unit: str = "sec",
            value: float = 0.0) -> AudioTensor:
    if unit == "sec":
        n = _sec_to_samples(float(duration), sr)
    elif unit == "samples":
        n = int(duration)
    else:
        raise ValueError("unit 仅支持 'sec' 或 'samples'")
    _assert(n >= 0, "时长必须非负")
    wav = np.full((channels, n), float(value), dtype=np.float32)
    return AudioTensor.from_array(wav, sr)


def concat_many(audios: Sequence[AudioTensor]) -> AudioTensor:
    _assert(len(audios) > 0, "传入空序列")
    base = audios[0]
    return base.concat(*audios[1:])

from typing import Union, List
import io
import numpy as np
from pydub import AudioSegment

def _audiosegment_to_tensor(seg: AudioSegment) -> AudioTensor:
    """
    将已解码的 AudioSegment 快速转成 AudioTensor（避免再转码一次）。
    """
    # 取原始整型样本
    arr = np.array(seg.get_array_of_samples())
    C = seg.channels
    if C > 1:
        arr = arr.reshape(-1, C).T  # (C, T)
    else:
        arr = arr[None, :]  # (1, T)

    bits = seg.sample_width * 8
    denom = float(1 << (bits - 1))  # 8bit->128, 16bit->32768 ...
    wav = (arr.astype(np.float32) / denom)
    return AudioTensor.from_array(wav, seg.frame_rate)

def slice_audio_per_window(
    audio_bytes: Union[bytes, AudioSegment], 
    window_duration: float = 30.0
) -> List[bytes]:
    """
    将音频按 window_duration 切片，返回每段的 WAV bytes。
    内部使用 AudioTensor 完成所有时间操作，最后统一编码为 WAV。
    - 保留原始通道数与采样率（不做下混/重采样）。
    """
    if isinstance(audio_bytes, bytes):
        at = AudioTensor.from_bytes(audio_bytes, target_sr=None, mono=True, robust=True)
    elif isinstance(audio_bytes, AudioSegment):
        at = _audiosegment_to_tensor(audio_bytes)
    else:
        raise TypeError("audio_bytes must be bytes or AudioSegment")

    dur = at.duration
    # 时长不足一窗：直接返回原音频（若输入是 AudioSegment，也转一次 WAV）
    if window_duration <= 0:
        # 防止非法窗长
        return [at.to_bytes(format="WAV")]
    if dur <= window_duration:
        return [at.to_bytes(format="WAV")]
    parts: List[bytes] = []
    start = 0.0
    while start < dur:
        end = min(start + window_duration, dur)
        # 这里用零拷贝 view（copy=False），最后写盘时才物化
        chunk = at.slice(start, end, unit="sec", copy=False)
        parts.append(chunk.to_bytes(format="WAV"))
        start += window_duration
    return parts


if __name__ == "__main__":
    def bench_audiosegment(wav_bytes):
        seg = AudioSegment.from_file(io.BytesIO(wav_bytes), format="wav")
        t0 = time.perf_counter()
        parts = []
        for i in range(300):
            s = i*2*1000; e = s+1500  # 每段1.5s, 步长2s
            if e > len(seg): break
            parts.append(seg[s:e])
        out = sum(parts[1:], parts[0])  # 多次拼接
        _ = out.raw_data  # 强制物化
        return time.perf_counter() - t0

    def bench_tensor(wav_bytes):
        at = AudioTensor.from_bytes(wav_bytes, target_sr=16000, mono=True)
        sr = at.sr
        t0 = time.perf_counter()
        parts = []
        for i in range(300):
            s = i*2.0; e = s+1.5
            if e > at.duration: break
            parts.append(at.slice(s, e, unit="sec", copy=False))
        out = parts[0].concat(*parts[1:])  # 一次性拼接
        _ = out.wav  # 物化 ndarray
        return time.perf_counter() - t0

    # 先准备10分钟噪声 WAV
    sr = 16000
    wav = np.random.uniform(-0.5, 0.5, (1, 10*60*sr)).astype(np.float32)  # (C,T)
    buf = io.BytesIO(); sf.write(buf, wav.T, sr, format='WAV'); data = buf.getvalue()

    print("AudioSegment:", bench_audiosegment(data), "sec")
    print("Tensor:", bench_tensor(data), "sec")
