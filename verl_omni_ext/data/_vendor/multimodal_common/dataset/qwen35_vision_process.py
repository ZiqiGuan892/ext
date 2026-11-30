# coding=utf-8
"""Qwen3.5 image/video preprocessing and unit-based temporal grouping.

Uses NumPy normalization before tensor creation; patch/merge/temporal sizes
are 16/2/2. MiniCPM slice preprocessing remains separate.
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
import re

_UNIT_RE = re.compile(r"<unit>(.*?)</unit>", re.DOTALL)
_IMAGE_TAG = "<image>"


# Official Qwen3.5-4B processor configs，可通过环境变量覆盖（对齐 qwenvl 的
# MIN_PIXELS/MAX_PIXELS 用法）。默认值按当前训练规格：图 4096~262144，视频同。
QWEN35_PATCH_SIZE = 16
QWEN35_MERGE_SIZE = 2
QWEN35_TEMPORAL_PATCH_SIZE = 2
QWEN35_IMAGE_MEAN = (0.5, 0.5, 0.5)
QWEN35_IMAGE_STD = (0.5, 0.5, 0.5)
QWEN35_IMAGE_MIN_PIXELS = int(os.environ.get("QWEN35_IMAGE_MIN_PIXELS", "4096"))       # shortest_edge
QWEN35_IMAGE_MAX_PIXELS = int(os.environ.get("QWEN35_IMAGE_MAX_PIXELS", "262144"))     # longest_edge
QWEN35_VIDEO_MIN_PIXELS = int(os.environ.get("QWEN35_VIDEO_MIN_PIXELS", "4096"))
QWEN35_VIDEO_MAX_PIXELS = int(os.environ.get("QWEN35_VIDEO_MAX_PIXELS", "262144"))
# Duplex bounds apply to H*W per source frame, before temporal duplication.
# Simplex bounds also apply per frame; temporal padding never divides this budget.
QWEN35_DUPLEX_VIDEO_MIN_PIXELS = int(os.environ.get(
    "QWEN35_DUPLEX_VIDEO_MIN_PIXELS", str(QWEN35_VIDEO_MIN_PIXELS)
))
QWEN35_DUPLEX_VIDEO_MAX_PIXELS = int(os.environ.get(
    "QWEN35_DUPLEX_VIDEO_MAX_PIXELS", str(QWEN35_VIDEO_MAX_PIXELS)
))
QWEN35_MAX_RATIO = 200


def qwen35_video_pixel_bounds(video_profile: str = "simplex") -> Tuple[int, int]:
    """Return per-frame H*W bounds for the selected video profile."""
    if video_profile == "simplex":
        bounds = (QWEN35_VIDEO_MIN_PIXELS, QWEN35_VIDEO_MAX_PIXELS)
    elif video_profile == "duplex":
        bounds = (
            QWEN35_DUPLEX_VIDEO_MIN_PIXELS,
            QWEN35_DUPLEX_VIDEO_MAX_PIXELS,
        )
    else:
        raise ValueError(f"unsupported Qwen3.5 video profile: {video_profile!r}")
    min_pixels, max_pixels = bounds
    if min_pixels <= 0 or max_pixels <= 0 or min_pixels > max_pixels:
        raise ValueError(
            f"invalid Qwen3.5 {video_profile} video pixel bounds: "
            f"min={min_pixels}, max={max_pixels}"
        )
    return bounds


def smart_resize(
    height: int,
    width: int,
    factor: int = QWEN35_PATCH_SIZE * QWEN35_MERGE_SIZE,
    min_pixels: int = QWEN35_IMAGE_MIN_PIXELS,
    max_pixels: int = QWEN35_IMAGE_MAX_PIXELS,
) -> Tuple[int, int]:
    """Rescale (H, W) so both are divisible by factor and pixels in [min, max]."""
    if max(height, width) / min(height, width) > QWEN35_MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {QWEN35_MAX_RATIO}, "
            f"got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def smart_resize_video(
    num_frames: int,
    height: int,
    width: int,
    temporal_factor: int = QWEN35_TEMPORAL_PATCH_SIZE,
    factor: int = QWEN35_PATCH_SIZE * QWEN35_MERGE_SIZE,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
    video_profile: str = "simplex",
) -> Tuple[int, int]:
    """Resize each frame using H*W bounds, independently of clip length.

    Temporal padding is handled by preprocessing after spatial resizing.
    num_frames and temporal_factor remain accepted for existing callers.
    """
    profile_min, profile_max = qwen35_video_pixel_bounds(video_profile)
    min_pixels = profile_min if min_pixels is None else int(min_pixels)
    max_pixels = profile_max if max_pixels is None else int(max_pixels)
    if height < factor or width < factor:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    if max(height, width) / min(height, width) > QWEN35_MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {QWEN35_MAX_RATIO}, "
            f"got {max(height, width) / min(height, width)}"
        )
    return smart_resize(
        height, width, factor=factor,
        min_pixels=min_pixels, max_pixels=max_pixels,
    )


# numpy 常量 (对齐 image_utils.py:_ToTensorNormalize 的约束: 不能用 torch.tensor 造，
# 否则主进程 Ascend / worker CPU 跨设备二元运算会报 rtMemcpyAsync 错)。
_QWEN35_MEAN_NP = np.asarray(QWEN35_IMAGE_MEAN, dtype=np.float32).reshape(-1, 1, 1)
_QWEN35_STD_NP = np.asarray(QWEN35_IMAGE_STD, dtype=np.float32).reshape(-1, 1, 1)


def _fill_normalized_image_numpy(image: Image.Image, out: np.ndarray) -> None:
    """Fill owned float32 CHW storage; preserve three separate rounding steps."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    out[...] = arr.transpose(2, 0, 1)
    np.divide(out, 255.0, out=out)
    np.subtract(out, _QWEN35_MEAN_NP, out=out)
    np.divide(out, _QWEN35_STD_NP, out=out)


def _video_frames_numpy(pil_frames, width, height, resized_h, resized_w,
                        patch_size, merge_size, temporal_patch_size):
    """Make independent contiguous C,T,H,W groups, then one Tensor per group."""
    tgt_size = [resized_h // patch_size, resized_w // patch_size]
    n_tokens = visual_token_count(resized_h, resized_w, patch_size, merge_size, 1)
    groups, tgt_sizes, n_tokens_list = [], [], []
    workers = int(os.environ.get('OMNI_CPU_PREPROCESS_PROCESSES', '0'))
    arrays = None
    if workers > 0:
        from .cpu_preprocess_pool import ordered_cpu_map
        arrays = ordered_cpu_map([
            ('normalize', ((frame.mode, frame.size, frame.tobytes()),
                           (width, height), (resized_w, resized_h)))
            for frame in pil_frames
        ], workers)
    for start in range(0, len(pil_frames), temporal_patch_size):
        buffer = np.empty((3, temporal_patch_size, resized_h, resized_w), dtype=np.float32)
        for slot in range(temporal_patch_size):
            index = start + slot
            if index >= len(pil_frames):
                # The final real frame is already normalized; independent copy.
                buffer[:, slot] = buffer[:, slot - 1]
                continue
            if arrays is not None:
                buffer[:, slot] = arrays[index]
                continue
            frame = pil_frames[index]
            if frame.size != (width, height):
                frame = frame.resize((width, height), Image.Resampling.BICUBIC)
            if (resized_h, resized_w) != (height, width):
                frame = frame.resize((resized_w, resized_h), Image.Resampling.BICUBIC)
            _fill_normalized_image_numpy(frame, buffer[:, slot])
        groups.append(torch.from_numpy(buffer))
        tgt_sizes.append(list(tgt_size))
        n_tokens_list.append(n_tokens)
    return groups, tgt_sizes, n_tokens_list


def _pil_to_normalized_tensor(image: Image.Image) -> torch.Tensor:
    """PIL(HWC, uint8[0,255]) -> torch.float32 (C,H,W) normalized.

    纯 numpy 实现，等价 torchvision 的 ToTensor + Normalize(mean=std=0.5)，
    绕开本仓已损坏的 torchvision (nms 算子缺失)。全程 numpy 运算，最后一步
    torch.from_numpy 落成 tensor。
    """
    buffer = np.empty((3, image.height, image.width), dtype=np.float32)
    _fill_normalized_image_numpy(image, buffer)
    return torch.from_numpy(buffer)


def visual_token_count(
    height: int,
    width: int,
    patch_size: int = QWEN35_PATCH_SIZE,
    merge_size: int = QWEN35_MERGE_SIZE,
    temporal_patches: int = 1,
) -> int:
    """Post-merger vision token count for one visual unit.

    n_tokens = temporal_patches * (H//patch//merge) * (W//patch//merge)
    单图 (temporal_patches=1): n_tokens = (H//32) * (W//32)。
    与 VPM 契约一致: 每图 token 数 = h*w/4，其中 h=H//patch, w=W//patch 为 patch grid，
    merge_size=2 → h*w/4 = (H//16)*(W//16)/4 = (H//32)*(W//32)。
    """
    if patch_size <= 0 or merge_size <= 0:
        raise ValueError(
            "patch_size/merge_size must be positive, got %r/%r" % (patch_size, merge_size)
        )
    if height % patch_size or width % patch_size:
        raise ValueError(
            "image size (%s, %s) is not divisible by patch_size=%s; "
            "smart_resize 应保证可整除，出现此错说明上游绕过了 smart_resize"
            % (height, width, patch_size)
        )
    grid_h, grid_w = height // patch_size, width // patch_size
    if grid_h % merge_size or grid_w % merge_size:
        raise ValueError(
            "patch grid (%s, %s) is not divisible by merge_size=%s; "
            "VPM 侧 qwen35_vision_adapter 也会因此报错（patch_h %% merge != 0）"
            % (grid_h, grid_w, merge_size)
        )
    return temporal_patches * (grid_h // merge_size) * (grid_w // merge_size)


def preprocess_qwen35_image(
    image: Image.Image,
    patch_size: int = QWEN35_PATCH_SIZE,
    merge_size: int = QWEN35_MERGE_SIZE,
    min_pixels: int = QWEN35_IMAGE_MIN_PIXELS,
    max_pixels: int = QWEN35_IMAGE_MAX_PIXELS,
) -> Tuple[torch.Tensor, List[int], int]:
    """Return (pixel_values[C,H,W], tgt_size[h,w], n_tokens)."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    width, height = image.size
    resized_h, resized_w = smart_resize(
        height,
        width,
        factor=patch_size * merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    if (resized_h, resized_w) != (height, width):
        image = image.resize((resized_w, resized_h), Image.Resampling.BICUBIC)
    workers = int(os.environ.get('OMNI_CPU_PREPROCESS_PROCESSES', '0'))
    if workers > 0:
        from .cpu_preprocess_pool import ordered_cpu_map
        # Spatial stripes preserve the original elementwise normalization.
        edges = np.linspace(0, resized_h, min(workers, resized_h) + 1, dtype=int)
        stripes = [image.crop((0, int(lo), resized_w, int(hi)))
                   for lo, hi in zip(edges[:-1], edges[1:])]
        arrays = ordered_cpu_map([('normalize', ((p.mode, p.size, p.tobytes()), p.size, p.size)) for p in stripes], workers)
        pixel_values = torch.from_numpy(np.ascontiguousarray(np.concatenate(arrays, axis=1)))
    else:
        pixel_values = _pil_to_normalized_tensor(image)
    tgt_size = [resized_h // patch_size, resized_w // patch_size]
    n_tokens = visual_token_count(resized_h, resized_w, patch_size, merge_size, 1)
    return pixel_values, tgt_size, n_tokens


def preprocess_qwen35_video_frames(
    frames: Sequence[Image.Image],
    patch_size: int = QWEN35_PATCH_SIZE,
    merge_size: int = QWEN35_MERGE_SIZE,
    temporal_patch_size: int = QWEN35_TEMPORAL_PATCH_SIZE,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
    video_profile: str = "simplex",
) -> Tuple[List[torch.Tensor], List[List[int]], List[int]]:
    """group every ``temporal_patch_size`` frames into one Conv3d unit.

    Returns:
        pixel_values_list: each (C, T, H, W) with T == temporal_patch_size
        tgt_sizes: each [h, w] patch grid (temporal collapsed by Conv3d)
        n_tokens_list: post-merger tokens per group
    """
    if not frames:
        raise ValueError("empty video frames")

    pil_frames = [f.convert("RGB") if f.mode != "RGB" else f for f in frames]
    # Use first frame size as reference (packer already aligns frames).
    width, height = pil_frames[0].size

    num_frames = len(pil_frames)
    resized_h, resized_w = smart_resize_video(
        num_frames=num_frames,
        height=height,
        width=width,
        temporal_factor=temporal_patch_size,
        factor=patch_size * merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        video_profile=video_profile,
    )

    if type(temporal_patch_size) is int and temporal_patch_size > 0:
        return _video_frames_numpy(
            pil_frames, width, height, resized_h, resized_w,
            patch_size, merge_size, temporal_patch_size)

    workers = int(os.environ.get('OMNI_CPU_PREPROCESS_PROCESSES', '0'))
    if workers > 0:
        from .cpu_preprocess_pool import ordered_cpu_map
        arrays = ordered_cpu_map([
            ('normalize', ((f.mode, f.size, f.tobytes()), (width, height), (resized_w, resized_h))) for f in pil_frames
        ], workers)
        tensors = [torch.from_numpy(a) for a in arrays]
    else:
        tensors = []
        for f in pil_frames:
            if f.size != (width, height):
                f = f.resize((width, height), Image.Resampling.BICUBIC)
            if (resized_h, resized_w) != (height, width):
                f = f.resize((resized_w, resized_h), Image.Resampling.BICUBIC)
            tensors.append(_pil_to_normalized_tensor(f))

    # Pad last frame so T % temporal_patch_size == 0 (official behavior).
    pad = (-num_frames) % temporal_patch_size
    if pad:
        tensors.extend([tensors[-1].clone() for _ in range(pad)])

    tgt_size = [resized_h // patch_size, resized_w // patch_size]
    n_tokens = visual_token_count(resized_h, resized_w, patch_size, merge_size, 1)

    groups: List[torch.Tensor] = []
    tgt_sizes: List[List[int]] = []
    n_tokens_list: List[int] = []
    for i in range(0, len(tensors), temporal_patch_size):
        # (T, C, H, W) -> (C, T, H, W)
        clip = torch.stack(tensors[i : i + temporal_patch_size], dim=0).permute(1, 0, 2, 3)
        groups.append(clip.contiguous())
        tgt_sizes.append(list(tgt_size))
        n_tokens_list.append(n_tokens)

    return groups, tgt_sizes, n_tokens_list


def preprocess_qwen35_frames(
    frames: Sequence[Image.Image],
    video_profile: str = "simplex",
    force_video: bool = False,
) -> Tuple[List[torch.Tensor], List[List[int]], List[int]]:
    """Dispatch; duplex frames always retain video geometry and temporal padding."""
    if len(frames) == 1 and not force_video and video_profile != "duplex":
        pv, tgt, n = preprocess_qwen35_image(frames[0])
        return [pv], [tgt], [n]
    return preprocess_qwen35_video_frames(frames, video_profile=video_profile)


def split_msg_unit_segments(raw_msg: str) -> List[Tuple[str, str]]:
    """Split message into ``('unit'|'text', content)`` segments."""
    parts: List[Tuple[str, str]] = []
    last = 0
    for match in _UNIT_RE.finditer(raw_msg):
        if match.start() > last:
            parts.append(("text", raw_msg[last : match.start()]))
        parts.append(("unit", match.group(1)))
        last = match.end()
    if last < len(raw_msg):
        parts.append(("text", raw_msg[last:]))
    return parts


def plan_unit_temporal_group_sizes(
    raw_msg: str,
    temporal_patch_size: int = QWEN35_TEMPORAL_PATCH_SIZE,
) -> Optional[List[int]]:
    """Plan source-frame counts per visual group when ``<unit>`` is present.

    - Inside each ``<unit>``: consecutive ``<image>`` are chunked by
      ``temporal_patch_size`` (last chunk may be shorter -> data-line pad).
    - Outside units: each ``<image>`` is its own group (independent image).

    Returns:
        List of group sizes (sum == total ``<image>`` count), or ``None`` if
        the message has no ``<unit>`` (caller should use global grouping).
    """
    if "<unit>" not in raw_msg:
        return None

    group_sizes: List[int] = []
    for kind, content in split_msg_unit_segments(raw_msg):
        n = content.count(_IMAGE_TAG)
        if n <= 0:
            continue
        if kind == "text":
            group_sizes.extend([1] * n)
            continue
        # unit: merge consecutive images by temporal_patch_size
        offset = 0
        while offset < n:
            take = min(temporal_patch_size, n - offset)
            group_sizes.append(take)
            offset += take
    return group_sizes


def preprocess_qwen35_frames_by_groups(
    frames: Sequence[Image.Image],
    group_sizes: Sequence[int],
    video_profile: str = "simplex",
) -> Tuple[List[torch.Tensor], List[List[int]], List[int]]:
    """Preprocess frames according to explicit group sizes.

    Data-line padding: a short final group (size < temporal_patch_size) is
    padded by repeating the last frame inside ``preprocess_qwen35_video_frames``.
    A duplex singleton uses video preprocessing and duplicates its own frame.
    Other singleton groups use the image path (ViT later expands T).
    """
    if sum(group_sizes) != len(frames):
        raise ValueError(
            f"group_sizes sum {sum(group_sizes)} != num frames {len(frames)}: "
            f"{list(group_sizes)}"
        )

    pixel_values_list: List[torch.Tensor] = []
    tgt_sizes: List[List[int]] = []
    n_tokens_list: List[int] = []
    cursor = 0
    for size in group_sizes:
        chunk = list(frames[cursor : cursor + size])
        cursor += size
        if size == 1 and video_profile != "duplex":
            pv, tgt, n = preprocess_qwen35_image(chunk[0])
            pixel_values_list.append(pv)
            tgt_sizes.append(tgt)
            n_tokens_list.append(n)
        else:
            # size can be < temporal_patch_size for a trailing incomplete group;
            # video preprocessor pads T by repeating the last frame.
            pvs, tgts, nts = preprocess_qwen35_video_frames(
                chunk, video_profile=video_profile
            )
            pixel_values_list.extend(pvs)
            tgt_sizes.extend(tgts)
            n_tokens_list.extend(nts)
    return pixel_values_list, tgt_sizes, n_tokens_list


def validate_against_checkpoint(config_dir, require_video: bool = False) -> dict:
    '：断言本模块硬编码的几何常量 == checkpoint 的 preprocessor 配置。'
    import json
    import os as _os

    result = {"checked": False, "reason": "", "checked_keys": [],
              "config_dir": str(config_dir or "")}
    if not config_dir:
        result["reason"] = "no config_dir given"
        return result
    image_cfg_path = _os.path.join(str(config_dir), "preprocessor_config.json")
    if not _os.path.isfile(image_cfg_path):
        result["reason"] = "preprocessor_config.json not found under %s" % config_dir
        return result

    def _load(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    mismatched = []
    checked = []

    def _cmp(name, observed, expected):
        checked.append(name)
        if observed != expected:
            mismatched.append((name, observed, expected))

    image_cfg = _load(image_cfg_path)
    size = image_cfg.get("size") or {}
    _cmp("patch_size", image_cfg.get("patch_size"), QWEN35_PATCH_SIZE)
    _cmp("merge_size", image_cfg.get("merge_size"), QWEN35_MERGE_SIZE)
    _cmp("temporal_patch_size", image_cfg.get("temporal_patch_size"),
         QWEN35_TEMPORAL_PATCH_SIZE)
    _cmp("image.size.shortest_edge", size.get("shortest_edge"), QWEN35_IMAGE_MIN_PIXELS)
    _cmp("image.size.longest_edge", size.get("longest_edge"), QWEN35_IMAGE_MAX_PIXELS)
    _cmp("image_mean", tuple(image_cfg.get("image_mean") or ()), tuple(QWEN35_IMAGE_MEAN))
    _cmp("image_std", tuple(image_cfg.get("image_std") or ()), tuple(QWEN35_IMAGE_STD))

    video_cfg_path = _os.path.join(str(config_dir), "video_preprocessor_config.json")
    if _os.path.isfile(video_cfg_path):
        video_cfg = _load(video_cfg_path)
        vsize = video_cfg.get("size") or {}
        _cmp("video.size.shortest_edge", vsize.get("shortest_edge"), QWEN35_VIDEO_MIN_PIXELS)
        _cmp("video.size.longest_edge", vsize.get("longest_edge"), QWEN35_VIDEO_MAX_PIXELS)
    elif require_video:
        mismatched.append(("video_preprocessor_config.json", "<missing>", video_cfg_path))

    if mismatched:
        detail = "; ".join(
            "%s: observed=%r expected=%r" % (name, obs, exp) for name, obs, exp in mismatched
        )
        raise ValueError(
            "qwen35 vision geometry contract mismatch against checkpoint %s -> %s. "
            "硬编码常量与 checkpoint 的 preprocessor 配置不一致，几何会静默错位；"
            "要么换回匹配的 checkpoint，要么同步改 QWEN35_* 常量"
            "（两份 qwen35_vision_process.py 必须同改，见 test_r8_qwen35_sync.py）。"
            % (config_dir, detail)
        )

    result["checked"] = True
    result["checked_keys"] = checked
    result["reason"] = "ok"
    return result


def spatial_hw_from_pixel_values(pixel_values: torch.Tensor) -> Tuple[int, int]:
    """Return (H, W) for (C,H,W) or (C,T,H,W)."""
    if pixel_values.ndim == 3:
        return int(pixel_values.shape[1]), int(pixel_values.shape[2])
    if pixel_values.ndim == 4:
        return int(pixel_values.shape[2]), int(pixel_values.shape[3])
    raise ValueError(f"unsupported pixel_values ndim={pixel_values.ndim}, shape={tuple(pixel_values.shape)}")


def flatten_native_patches(
    frames,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    patch_size: int = QWEN35_PATCH_SIZE,
    merge_size: int = QWEN35_MERGE_SIZE,
    temporal_patch_size: int = QWEN35_TEMPORAL_PATCH_SIZE,
    channels: int = 3,
) -> torch.Tensor:
    '``[grid_t*T, C, H, W]`` -> ``[grid_t*grid_h*grid_w, C*T*patch*patch]``。'
    expected = (
        int(grid_t) * int(temporal_patch_size),
        int(channels),
        int(grid_h) * int(patch_size),
        int(grid_w) * int(patch_size),
    )
    if tuple(int(v) for v in frames.shape) != expected:
        raise ValueError(
            "flatten_native_patches expects frames %s, got %s "
            "(grid_t=%d grid_h=%d grid_w=%d patch=%d temporal=%d channels=%d)"
            % (expected, tuple(int(v) for v in frames.shape), int(grid_t),
               int(grid_h), int(grid_w), int(patch_size),
               int(temporal_patch_size), int(channels))
        )
    if int(grid_h) % int(merge_size) or int(grid_w) % int(merge_size):
        raise ValueError(
            "native patch grid (%d, %d) must be divisible by merge_size=%d; "
            "数据侧 smart_resize 保证 H/W 是 patch*merge=%d 的倍数，对不上说明几何"
            "已经错位（qwen35_vision_process.smart_resize）"
            % (int(grid_h), int(grid_w), int(merge_size),
               int(patch_size) * int(merge_size))
        )
    x = frames.reshape(
        1,
        int(grid_t),
        int(temporal_patch_size),
        int(channels),
        int(grid_h) // int(merge_size),
        int(merge_size),
        int(patch_size),
        int(grid_w) // int(merge_size),
        int(merge_size),
        int(patch_size),
    )
    x = x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    return x.reshape(
        int(grid_t) * int(grid_h) * int(grid_w),
        int(channels) * int(temporal_patch_size) * int(patch_size) * int(patch_size),
    )


def flatten_native_image(
    pixel_values,
    patch_size: int = QWEN35_PATCH_SIZE,
    merge_size: int = QWEN35_MERGE_SIZE,
    temporal_patch_size: int = QWEN35_TEMPORAL_PATCH_SIZE,
) -> torch.Tensor:
    '单张静态图 ```` -> ````（h=H//patch, w=W//patch）。'
    if int(pixel_values.ndim) != 3:
        raise ValueError(
            "flatten_native_image expects a single image [C,H,W], got ndim=%d "
            "shape=%s；4-D 的 [C,T,H,W] 是视频时间组，走 flatten_native_video_unit"
            % (int(pixel_values.ndim), tuple(int(v) for v in pixel_values.shape))
        )
    height, width = spatial_hw_from_pixel_values(pixel_values)
    if height % int(patch_size) or width % int(patch_size):
        raise ValueError(
            "image (H=%d, W=%d) is not a multiple of patch_size=%d"
            % (height, width, int(patch_size))
        )
    frames = pixel_values.unsqueeze(0)
    if int(temporal_patch_size) > 1:
        frames = torch.cat(
            [frames] + [frames[-1:]] * (int(temporal_patch_size) - 1), dim=0
        )
    return flatten_native_patches(
        frames,
        grid_t=1,
        grid_h=height // int(patch_size),
        grid_w=width // int(patch_size),
        patch_size=patch_size,
        merge_size=merge_size,
        temporal_patch_size=temporal_patch_size,
        channels=int(pixel_values.shape[0]),
    )


def flatten_native_video_unit(
    clip,
    patch_size: int = QWEN35_PATCH_SIZE,
    merge_size: int = QWEN35_MERGE_SIZE,
    temporal_patch_size: int = QWEN35_TEMPORAL_PATCH_SIZE,
) -> torch.Tensor:
    '一个 Conv3d 时间单元 ```` -> ````。'
    if int(clip.ndim) != 4:
        raise ValueError(
            "flatten_native_video_unit expects [C,T,H,W], got ndim=%d shape=%s"
            % (int(clip.ndim), tuple(int(v) for v in clip.shape))
        )
    if int(clip.shape[1]) != int(temporal_patch_size):
        raise ValueError(
            "video unit T=%d must equal temporal_patch_size=%d "
            "(preprocess_qwen35_video_frames 已按官方补齐末帧)"
            % (int(clip.shape[1]), int(temporal_patch_size))
        )
    height, width = spatial_hw_from_pixel_values(clip)
    frames = clip.permute(1, 0, 2, 3)
    return flatten_native_patches(
        frames,
        grid_t=1,
        grid_h=height // int(patch_size),
        grid_w=width // int(patch_size),
        patch_size=patch_size,
        merge_size=merge_size,
        temporal_patch_size=temporal_patch_size,
        channels=int(clip.shape[0]),
    )


def native_expected_pixel_rows(grid_thw) -> int:
    '``sum(prod(grid_thw, dim=1))`` —— **tiny 自带的验收判据本体**。'
    total = 0
    for row in grid_thw:
        if len(row) != 3:
            raise ValueError(
                "grid_thw row must be (t, h, w), got %r" % (list(row),)
            )
        total += int(row[0]) * int(row[1]) * int(row[2])
    return int(total)
