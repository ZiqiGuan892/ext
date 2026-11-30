"""Build native image/video prompts and materialization plans."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from ..dataset.audio.qwen35_materialization_contract import Qwen35NativeVisionError


SCHEMA_VERSION = "qwen35-native-vision-adapter-v1"


VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"
IMAGE_TOKEN = "<|image_pad|>"
VIDEO_TOKEN = "<|video_pad|>"

IMAGE_NATIVE_SPAN = VISION_START_TOKEN + IMAGE_TOKEN + VISION_END_TOKEN
VIDEO_NATIVE_SPAN = VISION_START_TOKEN + VIDEO_TOKEN + VISION_END_TOKEN

EXPECTED_VISION_CONFIG = {
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "hidden_size": 1024,
    "out_hidden_size": 2560,
    "depth": 24,
}


_GEOMETRY: Optional[Dict[str, Any]] = None


def _geometry() -> Dict[str, Any]:
    '惰性取仓内几何实现与常量。'
    global _GEOMETRY
    if _GEOMETRY is None:
        from ..dataset import qwen35_vision_process as _vp

        _GEOMETRY = {
            "patch_size": int(_vp.QWEN35_PATCH_SIZE),
            "merge_size": int(_vp.QWEN35_MERGE_SIZE),
            "temporal_patch_size": int(_vp.QWEN35_TEMPORAL_PATCH_SIZE),
            "video_min_pixels": int(_vp.QWEN35_VIDEO_MIN_PIXELS),
            "video_max_pixels": int(_vp.QWEN35_VIDEO_MAX_PIXELS),
            "image_min_pixels": int(_vp.QWEN35_IMAGE_MIN_PIXELS),
            "image_max_pixels": int(_vp.QWEN35_IMAGE_MAX_PIXELS),
            "smart_resize_video": _vp.smart_resize_video,
            "smart_resize": _vp.smart_resize,
        }
        mismatch = {
            key: (_GEOMETRY[key], EXPECTED_VISION_CONFIG[key])
            for key in ("patch_size", "temporal_patch_size")
            if _GEOMETRY[key] != EXPECTED_VISION_CONFIG[key]
        }
        if _GEOMETRY["merge_size"] != EXPECTED_VISION_CONFIG["spatial_merge_size"]:
            mismatch["spatial_merge_size"] = (
                _GEOMETRY["merge_size"],
                EXPECTED_VISION_CONFIG["spatial_merge_size"],
            )
        if mismatch:
            raise Qwen35NativeVisionError(
                "qwen35_vision_process 与 EXPECTED_VISION_CONFIG 不一致（actual, expected）: "
                f"{mismatch}"
            )
    return _GEOMETRY


def patch_size() -> int:
    return _geometry()["patch_size"]


def merge_size() -> int:
    return _geometry()["merge_size"]


def temporal_patch_size() -> int:
    return _geometry()["temporal_patch_size"]


def smart_resize_video(
    num_frames: int,
    height: int,
    width: int,
    video_profile: str = "simplex",
) -> Tuple[int, int]:
    '转发到仓内唯一那份实现（`dataset/qwen35_vision_process.py:87`），默认参数照它的。'
    return _geometry()["smart_resize_video"](
        int(num_frames), int(height), int(width), video_profile=video_profile
    )


def video_grid_thw(
    num_frames: int,
    height: int,
    width: int,
    video_profile: str = "simplex",
) -> Tuple[int, int, int]:
    '(帧数, 原始 H, 原始 W) -> 官方口径的 `grid_thw`。'
    geom = _geometry()
    tps = geom["temporal_patch_size"]
    patch = geom["patch_size"]
    if int(num_frames) <= 0:
        raise Qwen35NativeVisionError(f"num_frames must be positive, got {num_frames}")
    h_bar, w_bar = geom["smart_resize_video"](
        int(num_frames), int(height), int(width), video_profile=video_profile
    )
    t_bar = math.ceil(int(num_frames) / tps) * tps
    return (t_bar // tps, h_bar // patch, w_bar // patch)


def calculate_timestamps(
    indices: Sequence[int],
    video_fps: float,
    merge: Optional[int] = None,
) -> Tuple[float, ...]:
    '逐字复刻 transformers 5.5.4'
    if merge is None:
        merge = temporal_patch_size()
    merge = int(merge)
    if merge <= 0:
        raise Qwen35NativeVisionError(f"merge must be positive, got {merge}")
    values = [int(index) for index in indices]
    if not values:
        raise Qwen35NativeVisionError("calculate_timestamps requires at least one index")
    if not (isinstance(video_fps, (int, float)) and math.isfinite(float(video_fps))
            and float(video_fps) > 0):
        raise Qwen35NativeVisionError(
            f"Video prompt expansion requires positive FPS: {video_fps}"
        )
    if len(values) % merge:
        values.extend(values[-1] for _ in range(merge - len(values) % merge))
    stamps = [index / float(video_fps) for index in values]
    return tuple(
        (stamps[i] + stamps[i + merge - 1]) / 2
        for i in range(0, len(stamps), merge)
    )


def qwen35_video_marker(request_index: int, frame_index: int) -> str:
    """Return a frame marker within a video request."""
    return (
        f"__FORMTRAIN_QWEN35_VIDEO_{int(request_index)}_"
        f"FRAME_{int(frame_index)}__"
    )


QWEN35_VIDEO_MARKER_PATTERN = r"__FORMTRAIN_QWEN35_VIDEO_\d+_FRAME_\d+__"


@dataclass(frozen=True)
class Qwen35VisualPlan:
    """Native visual prompt, grid and materialization result."""

    modality: str
    grid_thw: Tuple[int, int, int]
    resized_height: int
    resized_width: int
    patch_count: int
    visual_token_count: int
    prompt_text: str
    prompt_token_ids: Tuple[int, ...]
    template_prompt_text: str
    prompt_ordinal: int
    modality_index: int
    selected_frame_indices: Tuple[int, ...] = ()
    source_fps: Optional[float] = None
    timestamps: Tuple[float, ...] = ()
    processor_fingerprint: str = ""
    schema_version: str = SCHEMA_VERSION

    @property
    def prompt_token_count(self) -> int:
        return len(self.prompt_token_ids)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the public visual-plan fields."""
        return {
            "schema_version": self.schema_version,
            "modality": self.modality,
            "grid_thw": list(self.grid_thw),
            "resized_height": self.resized_height,
            "resized_width": self.resized_width,
            "patch_count": self.patch_count,
            "visual_token_count": self.visual_token_count,
            "prompt_text": self.prompt_text,
            "prompt_token_ids": list(self.prompt_token_ids),
            "prompt_ordinal": self.prompt_ordinal,
            "modality_index": self.modality_index,
            "selected_frame_indices": list(self.selected_frame_indices),
            "source_fps": self.source_fps,
            "timestamps": list(self.timestamps),
            "processor_fingerprint": self.processor_fingerprint,
        }


@dataclass(frozen=True)
class Qwen35PresampledVideo:
    """Selected frames and their positions in the original video."""

    frames: Any = field(repr=False, compare=False, default=None)
    frame_indices: Tuple[int, ...] = ()
    source_fps: float = 0.0
    source_total_num_frames: Optional[int] = None
    source_width: Optional[int] = None
    source_height: Optional[int] = None
    source_duration: Optional[float] = None
    video_backend: str = "omni-presampled"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "frame_indices",
            tuple(int(index) for index in self.frame_indices),
        )
        object.__setattr__(self, "source_fps", float(self.source_fps))


def visual_tokens_from_grid(grid: Sequence[int]) -> int:
    """Count tokens after spatial merging."""
    g = normalize_grid(grid)
    merge = merge_size()
    merge_square = merge ** 2
    count = g[0] * g[1] * g[2]
    if g[1] % merge or g[2] % merge or count % merge_square:
        raise Qwen35NativeVisionError(
            f"Native grid is incompatible with merge size {merge}: {g}"
        )
    return count // merge_square


def normalize_grid(grid_thw: Sequence[int]) -> Tuple[int, int, int]:
    """Validate and normalize a vision grid."""
    values = list(grid_thw)
    if len(values) != 3:
        raise Qwen35NativeVisionError(f"grid_thw must contain [T,H,W], got {grid_thw!r}")
    grid = tuple(int(value) for value in values)
    if any(value <= 0 for value in grid):
        raise Qwen35NativeVisionError(f"grid_thw values must be positive: {grid}")
    return grid


def image_component_prompt(grid: Sequence[int]) -> str:
    """Build the native image-token span."""
    return (
        VISION_START_TOKEN
        + IMAGE_TOKEN * visual_tokens_from_grid(grid)
        + VISION_END_TOKEN
    )


def video_component_prompt(
    grid: Sequence[int],
    frame_indices: Sequence[int],
    source_fps: float,
) -> Tuple[str, Tuple[float, ...]]:
    """Build timestamped video-token spans."""
    g = normalize_grid(grid)
    indices = tuple(int(index) for index in frame_indices)
    if not indices:
        raise Qwen35NativeVisionError(
            "Video prompt expansion requires selected frame indices"
        )
    timestamps = calculate_timestamps(indices, source_fps)
    if len(timestamps) != g[0]:
        raise Qwen35NativeVisionError(
            "Timestamp/grid-T mismatch: "
            f"timestamps={len(timestamps)}, grid_t={g[0]}, frame_indices={indices}"
        )
    merge = merge_size()
    spatial_pads = g[1] * g[2] // (merge ** 2)
    parts = []
    for timestamp in timestamps:
        parts.extend(
            (
                f"<{timestamp:.1f} seconds>",
                VISION_START_TOKEN,
                VIDEO_TOKEN * spatial_pads,
                VISION_END_TOKEN,
            )
        )
    return "".join(parts), timestamps


def default_tokenize(tokenizer: Any, prompt_text: str) -> Tuple[int, ...]:
    """Encode a visual prompt without special tokens."""
    encoded = None
    if callable(tokenizer):
        try:
            out = tokenizer(prompt_text, add_special_tokens=False)
            encoded = out["input_ids"] if isinstance(out, dict) else out
        except TypeError:
            encoded = None
    if encoded is None:
        encode = getattr(tokenizer, "encode", None)
        if not callable(encode):
            raise Qwen35NativeVisionError(
                f"tokenizer {type(tokenizer)!r} exposes neither __call__ nor encode"
            )
        try:
            encoded = encode(prompt_text, add_special_tokens=False)
        except TypeError:
            encoded = encode(prompt_text)
    if hasattr(encoded, "ids"):
        encoded = encoded.ids
    values = list(encoded)
    if not values or any(not isinstance(value, int) for value in values):
        raise Qwen35NativeVisionError(
            f"Tokenizer returned unexpected input_ids: {type(encoded)!r}"
        )
    return tuple(values)


def _make_plan(
    *,
    modality: str,
    grid: Tuple[int, int, int],
    component_prompt: str,
    raw_span: str,
    prompt_ordinal: int,
    modality_index: int,
    prompt_token_ids: Tuple[int, ...],
    selected_frame_indices: Tuple[int, ...] = (),
    source_fps: Optional[float] = None,
    timestamps: Tuple[float, ...] = (),
    processor_fingerprint: str = "",
) -> Qwen35VisualPlan:
    """Assemble and validate a native visual plan."""
    geom = _geometry()
    patch_count = grid[0] * grid[1] * grid[2]
    plan = Qwen35VisualPlan(
        modality=modality,
        grid_thw=grid,
        resized_height=grid[1] * geom["patch_size"],
        resized_width=grid[2] * geom["patch_size"],
        patch_count=patch_count,
        visual_token_count=patch_count // (geom["merge_size"] ** 2),
        prompt_text=component_prompt,
        prompt_token_ids=prompt_token_ids,
        template_prompt_text=raw_span,
        prompt_ordinal=prompt_ordinal,
        modality_index=modality_index,
        selected_frame_indices=selected_frame_indices,
        source_fps=source_fps,
        timestamps=timestamps,
        processor_fingerprint=processor_fingerprint,
    )
    validate_plan(plan)
    return plan


def materialize_image(
    *,
    height: int,
    width: int,
    tokenize: Callable[[str], Sequence[int]],
    prompt_ordinal: int = 0,
    modality_index: int = 0,
    processor_fingerprint: str = "",
    grid: Optional[Sequence[int]] = None,
) -> Qwen35VisualPlan:
    """单帧图像的 plan。`grid` 给了就直接用（调用方已经从自己的几何路算出来了）。"""
    if grid is None:
        geom = _geometry()
        h_bar, w_bar = geom["smart_resize"](int(height), int(width))
        grid_thw = (1, h_bar // geom["patch_size"], w_bar // geom["patch_size"])
    else:
        grid_thw = normalize_grid(grid)
    component = image_component_prompt(grid_thw)
    return _make_plan(
        modality="image",
        grid=grid_thw,
        component_prompt=component,
        raw_span=IMAGE_NATIVE_SPAN,
        prompt_ordinal=prompt_ordinal,
        modality_index=modality_index,
        prompt_token_ids=tuple(int(v) for v in tokenize(component)),
        processor_fingerprint=processor_fingerprint,
    )


def materialize_video(
    video: Qwen35PresampledVideo,
    *,
    tokenize: Callable[[str], Sequence[int]],
    height: Optional[int] = None,
    width: Optional[int] = None,
    grid: Optional[Sequence[int]] = None,
    prompt_ordinal: int = 0,
    modality_index: int = 0,
    processor_fingerprint: str = "",
    video_profile: str = "simplex",
) -> Qwen35VisualPlan:
    """Materialize selected frames into a visual plan."""
    if not isinstance(video, Qwen35PresampledVideo):
        raise TypeError(f"Expected Qwen35PresampledVideo, got {type(video)!r}")
    if grid is None:
        if height is None or width is None:
            raise Qwen35NativeVisionError(
                "materialize_video needs either grid=... or both height=/width="
            )
        grid_thw = video_grid_thw(
            len(video.frame_indices), int(height), int(width),
            video_profile=video_profile,
        )
    else:
        grid_thw = normalize_grid(grid)
    component, timestamps = video_component_prompt(
        grid_thw, video.frame_indices, video.source_fps
    )
    return _make_plan(
        modality="video",
        grid=grid_thw,
        component_prompt=component,
        raw_span=VIDEO_NATIVE_SPAN,
        prompt_ordinal=prompt_ordinal,
        modality_index=modality_index,
        prompt_token_ids=tuple(int(v) for v in tokenize(component)),
        selected_frame_indices=video.frame_indices,
        source_fps=video.source_fps,
        timestamps=timestamps,
        processor_fingerprint=processor_fingerprint,
    )


def validate_plan(plan: Qwen35VisualPlan) -> None:
    '几何 / 时间戳 / pad 数自洽性校验。'
    if not isinstance(plan, Qwen35VisualPlan):
        raise TypeError(f"Expected Qwen35VisualPlan, got {type(plan)!r}")
    if plan.schema_version != SCHEMA_VERSION:
        raise Qwen35NativeVisionError(f"Visual plan schema mismatch: {plan.schema_version}")

    grid = normalize_grid(plan.grid_thw)
    geom = _geometry()
    merge_square = geom["merge_size"] ** 2
    expected_patch_count = grid[0] * grid[1] * grid[2]
    if expected_patch_count % merge_square:
        raise Qwen35NativeVisionError(f"Grid cannot be spatially merged: {grid}")
    expected = {
        "resized_height": grid[1] * geom["patch_size"],
        "resized_width": grid[2] * geom["patch_size"],
        "patch_count": expected_patch_count,
        "visual_token_count": expected_patch_count // merge_square,
    }
    actual = {key: getattr(plan, key) for key in expected}
    if actual != expected:
        raise Qwen35NativeVisionError(
            f"Visual plan geometry mismatch: actual={actual}, expected={expected}, grid={grid}"
        )

    pad_token = IMAGE_TOKEN if plan.modality == "image" else VIDEO_TOKEN
    if plan.prompt_text.count(pad_token) != plan.visual_token_count:
        raise Qwen35NativeVisionError(
            f"{plan.modality} plan pad/grid mismatch in prompt_text: "
            f"pads={plan.prompt_text.count(pad_token)}, expected={plan.visual_token_count}"
        )

    if plan.modality == "image":
        if grid[0] != 1:
            raise Qwen35NativeVisionError(f"Image grid T must be 1, got {grid}")
        if plan.selected_frame_indices or plan.source_fps is not None or plan.timestamps:
            raise Qwen35NativeVisionError("Image plan unexpectedly contains video timing")
    elif plan.modality == "video":
        if not plan.selected_frame_indices or plan.source_fps is None:
            raise Qwen35NativeVisionError(
                "Video plan lacks selected frame indices or source FPS"
            )
        expected_grid_t = math.ceil(
            len(plan.selected_frame_indices) / geom["temporal_patch_size"]
        )
        if grid[0] != expected_grid_t:
            raise Qwen35NativeVisionError(
                "Video temporal grid mismatch: "
                f"grid_t={grid[0]}, selected_frames={len(plan.selected_frame_indices)}, "
                f"temporal_patch_size={geom['temporal_patch_size']}"
            )
        _, timestamps = video_component_prompt(
            grid, plan.selected_frame_indices, plan.source_fps
        )
        if timestamps != plan.timestamps:
            raise Qwen35NativeVisionError(
                f"Video timestamps drifted: actual={plan.timestamps}, expected={timestamps}"
            )
    else:
        raise Qwen35NativeVisionError(f"Unknown visual modality: {plan.modality!r}")


def visual_plan_components(
    visual_plans: Sequence[Qwen35VisualPlan],
    *,
    vision_start_id: int,
    vision_end_id: int,
    image_pad_id: int,
    video_pad_id: int,
) -> Tuple[Tuple[int, ...], ...]:
    """Map visual spans to packed prompt positions."""
    components = []
    for plan_index, plan in enumerate(tuple(visual_plans)):
        prompt_token_ids = tuple(int(token_id) for token_id in plan.prompt_token_ids)
        if not prompt_token_ids:
            raise Qwen35NativeVisionError(
                f"native visual plan {plan_index} has no prompt tokens"
            )
        plan_components = []
        cursor = 0
        for token_index, token_id in enumerate(prompt_token_ids):
            if token_id != vision_end_id:
                continue
            component = prompt_token_ids[cursor : token_index + 1]
            if component.count(vision_start_id) != 1:
                raise Qwen35NativeVisionError(
                    "native temporal component must contain exactly one "
                    f"vision_start (plan={plan_index})"
                )
            plan_components.append(component)
            cursor = token_index + 1
        if cursor != len(prompt_token_ids) or not plan_components:
            raise Qwen35NativeVisionError(
                "native visual plan tokens do not end in complete "
                f"temporal components (plan={plan_index})"
            )

        modality = str(plan.modality)
        if modality == "image":
            expected_components = 1
            expected_pad_id = image_pad_id
        elif modality == "video":
            expected_components = int(plan.grid_thw[0])
            expected_pad_id = video_pad_id
            if len(plan.timestamps) != expected_components:
                raise Qwen35NativeVisionError(
                    "native video timestamp/component count differs: "
                    f"timestamps={len(plan.timestamps)}, components={expected_components}"
                )
        else:
            raise Qwen35NativeVisionError(
                f"unsupported native visual modality: {modality!r}"
            )
        if len(plan_components) != expected_components:
            raise Qwen35NativeVisionError(
                "native visual plan component/grid count differs: "
                f"components={len(plan_components)}, "
                f"expected={expected_components}, plan={plan_index}"
            )
        if prompt_token_ids.count(expected_pad_id) != int(plan.visual_token_count):
            raise Qwen35NativeVisionError(
                "native visual plan pad/token count differs: "
                f"pads={prompt_token_ids.count(expected_pad_id)}, "
                f"expected={plan.visual_token_count}, plan={plan_index}"
            )
        components.extend(plan_components)
    return tuple(components)


__all__ = (
    "SCHEMA_VERSION",
    "VISION_START_TOKEN", "VISION_END_TOKEN", "IMAGE_TOKEN", "VIDEO_TOKEN",
    "IMAGE_NATIVE_SPAN", "VIDEO_NATIVE_SPAN",
    "EXPECTED_VISION_CONFIG", "QWEN35_VIDEO_MARKER_PATTERN",
    "Qwen35NativeVisionError",
    "Qwen35VisualPlan", "Qwen35PresampledVideo",
    "patch_size", "merge_size", "temporal_patch_size",
    "smart_resize_video", "video_grid_thw", "calculate_timestamps", "qwen35_video_marker",
    "normalize_grid", "visual_tokens_from_grid",
    "image_component_prompt", "video_component_prompt",
    "default_tokenize",
    "materialize_image", "materialize_video",
    "validate_plan", "visual_plan_components",
)
