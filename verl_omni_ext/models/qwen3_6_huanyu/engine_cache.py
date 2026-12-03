"""引擎产出的逐 unit 音频 embedding 缓存（rollout 写、训练读）。

双工引擎在 rollout 时对每个 1 s unit 产出 ``[12, hidden]`` 的流式音频 embedding；
训练侧如果自己用离线前端重算，特征和引擎对不上（实测 training_ppl 14.5 → 295）。
这里把引擎的真实 embedding 按内容 key 落盘，训练 processor 命中时直接注入，
不再跑离线编码器。

key 的组成：

- user audio：dataset 已经算好的 ``duplex_meta["audio_fingerprint"]["sha256"]``，
  strategy 已校验 rollout 波形与它逐字节一致；引擎和训练两侧用同一个值。
- unit index：该 embedding 在 sample 内的 0-based **live** unit 序号；
  chunk context prefill 的 prior clip 不走这个 key。
- ref audio：agent loop 对 trim 后的 ref 波形算 sha256（引擎与训练用同一段）。
- prior audio：chunk context prefill 的每个 1s prior clip 单独按 clip 内容
  sha256 寻址（``prior_key``），与 live unit 的 ``waveform_sha + index`` 隔离。
- contract：``HUANYU_ENGINE_EMBED_CACHE_CONTRACT``，默认
  ``<model_path>|huanyu_duplex_stream_v1``，避免换模型/换流式契约后命中旧缓存。

缓存目录由 ``HUANYU_ENGINE_EMBED_CACHE_DIR`` 指定；为空时功能整体关闭。
写入使用 tmp + ``os.replace``，重复写入是幂等的。读取严格校验
``[tokens, hidden]`` 形状与有限值，缺失即报错，绝不静默回退到在线编码。
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any
from uuid import uuid4


CACHE_DIR_ENV = "HUANYU_ENGINE_EMBED_CACHE_DIR"
CONTRACT_ENV = "HUANYU_ENGINE_EMBED_CACHE_CONTRACT"
DEFAULT_CONTRACT = "huanyu_duplex_stream_v1"


def cache_dir() -> str:
    """返回缓存根目录；空字符串表示功能关闭。"""
    return os.environ.get(CACHE_DIR_ENV, "").strip()


def contract() -> str:
    raw = os.environ.get(CONTRACT_ENV, "").strip() or DEFAULT_CONTRACT
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def waveform_sha256(samples: Any) -> str:
    """对 1-D float32 波形做内容哈希（agent loop 计算 ref audio 用）。"""
    import numpy as np

    array = np.ascontiguousarray(np.asarray(samples, dtype=np.float32).reshape(-1))
    return hashlib.sha256(array.tobytes()).hexdigest()


def unit_key(waveform_sha: str, unit_index: int) -> str:
    if not isinstance(waveform_sha, str) or not waveform_sha:
        raise ValueError("engine cache unit key requires the dataset audio sha256")
    return hashlib.sha256(
        f"unit|{contract()}|{waveform_sha}|{int(unit_index)}".encode("utf-8")
    ).hexdigest()


def ref_key(ref_sha: str) -> str:
    if not isinstance(ref_sha, str) or not ref_sha:
        raise ValueError("engine cache ref key requires a non-empty sha256")
    return hashlib.sha256(f"ref|{contract()}|{ref_sha}".encode("utf-8")).hexdigest()


def prior_key(clip_sha: str) -> str:
    """prior 1s clip 的内容 key（chunk context prefill 通道）。

    prior 音频不属于 live waveform，不能复用 ``unit_key(waveform_sha, i)``；
    按 clip 自身的 float32 字节哈希寻址，rollout 与训练两侧都从同一份
    ``prior_audio_clips`` 计算，顺序无关、重复 clip 幂等。
    """
    if not isinstance(clip_sha, str) or not clip_sha:
        raise ValueError("engine cache prior key requires a non-empty sha256")
    return hashlib.sha256(f"prior|{contract()}|{clip_sha}".encode("utf-8")).hexdigest()


def entry_path(root: str, key: str) -> Path:
    if len(key) < 2:
        raise ValueError(f"engine cache key is too short: {key!r}")
    return Path(root) / key[:2] / f"{key}.pt"


def write_entry(root: str, key: str, embedding: Any) -> Path:
    """为一个 unit/ref 写入 embedding；已存在则直接复用（内容寻址）。"""
    import torch

    path = entry_path(root, key)
    if path.is_file():
        return path
    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2 or embedding.shape[0] < 1:
        raise ValueError(f"engine cache expects a 2-D [tokens, hidden] tensor, got {type(embedding)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # TP 各 rank 会同时写同一个 key：临时文件名必须唯一，否则 os.replace 会
    # 抢同一个 .tmp（先完成者移走，其余 rank 报 FileNotFoundError）。
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        torch.save({"emb": embedding.detach().to(torch.bfloat16).cpu()}, tmp)
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    return path


def read_entry(root: str, key: str, *, expected_tokens: int, hidden_size: int) -> Any:
    """读取并严格校验一个 unit/ref embedding。缺失即 FileNotFoundError。"""
    import torch

    path = entry_path(root, key)
    if not path.is_file():
        raise FileNotFoundError(
            f"engine audio embedding cache miss: {path}. The rollout engine must write this entry "
            f"before the trainer reads it (HUANYU_ENGINE_EMBED_CACHE_DIR must be shared and "
            f"HUANYU_ENGINE_EMBED_CACHE_CONTRACT must match on both sides)."
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    emb = payload.get("emb") if isinstance(payload, dict) else None
    if not isinstance(emb, torch.Tensor) or emb.ndim != 2:
        raise ValueError(f"engine audio cache entry {path} is not a 2-D tensor payload")
    expected = (int(expected_tokens), int(hidden_size))
    if tuple(emb.shape) != expected:
        raise ValueError(
            f"engine audio cache entry {path} shape {tuple(emb.shape)} != expected {expected}"
        )
    if emb.dtype != torch.bfloat16:
        emb = emb.to(torch.bfloat16)
    if not torch.isfinite(emb).all():
        raise ValueError(f"engine audio cache entry {path} contains NaN/Inf")
    return emb
