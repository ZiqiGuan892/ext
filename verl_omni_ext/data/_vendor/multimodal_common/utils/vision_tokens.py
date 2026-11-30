'Shared visual-token geometry helpers.'

from collections.abc import Sequence
from numbers import Integral
from typing import Any, Tuple


QWEN35_NATIVE_MODEL_TYPES = frozenset(
    {
        "qwen35_native",
        "qwen3_5_native",
        "qwen3.5_native",
    }
)


def is_qwen35_native_model_type(model_type: str) -> bool:
    return str(model_type).lower() in QWEN35_NATIVE_MODEL_TYPES


def merged_grid_from_patch_grid(
    patch_height: int,
    patch_width: int,
    spatial_merge_size: int = 2,
) -> Tuple[int, int]:
    patch_height = int(patch_height)
    patch_width = int(patch_width)
    spatial_merge_size = int(spatial_merge_size)
    if patch_height <= 0 or patch_width <= 0:
        raise ValueError(
            f"patch grid must be positive, got {patch_height}x{patch_width}"
        )
    if spatial_merge_size <= 0:
        raise ValueError(
            f"spatial_merge_size must be positive, got {spatial_merge_size}"
        )
    if (
        patch_height % spatial_merge_size != 0
        or patch_width % spatial_merge_size != 0
    ):
        raise ValueError(
            "patch grid must be divisible by Qwen3.5 spatial merge size: "
            f"grid={patch_height}x{patch_width}, merge={spatial_merge_size}"
        )
    return (
        patch_height // spatial_merge_size,
        patch_width // spatial_merge_size,
    )


def visual_tokens_from_patch_grid(
    patch_height: int,
    patch_width: int,
    spatial_merge_size: int = 2,
) -> int:
    merged_height, merged_width = merged_grid_from_patch_grid(
        patch_height,
        patch_width,
        spatial_merge_size,
    )
    return merged_height * merged_width


def visual_tokens_from_grid_thw(
    grid_thw: Any,
    spatial_merge_size: int = 2,
) -> int:
    'Return the exact number of merged LLM tokens for native THW grids.'
    if hasattr(grid_thw, "tolist"):
        grid_thw = grid_thw.tolist()
    if not isinstance(grid_thw, Sequence) or isinstance(
        grid_thw,
        (str, bytes),
    ):
        raise TypeError(f"grid_thw must be a [T,H,W] sequence, got {grid_thw!r}")
    if len(grid_thw) == 3 and all(isinstance(value, Integral) for value in grid_thw):
        rows = [grid_thw]
    else:
        rows = list(grid_thw)
    if not rows:
        return 0

    total = 0
    for index, row in enumerate(rows):
        if hasattr(row, "tolist"):
            row = row.tolist()
        if not isinstance(row, Sequence) or len(row) != 3:
            raise ValueError(
                f"grid_thw[{index}] must contain exactly [T,H,W], got {row!r}"
            )
        temporal, patch_height, patch_width = map(int, row)
        if temporal <= 0:
            raise ValueError(
                f"grid_thw[{index}] temporal dimension must be positive, "
                f"got {temporal}"
            )
        merged_height, merged_width = merged_grid_from_patch_grid(
            patch_height,
            patch_width,
            spatial_merge_size,
        )
        total += temporal * merged_height * merged_width
    return total


def patch_grid_from_image_size(
    image_size: Tuple[int, int],
    patch_size: int = 16,
) -> Tuple[int, int]:
    width, height = map(int, image_size)
    patch_size = int(patch_size)
    if width <= 0 or height <= 0:
        raise ValueError(f"image size must be positive, got {width}x{height}")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if width % patch_size != 0 or height % patch_size != 0:
        raise ValueError(
            "image size must be divisible by patch size: "
            f"image={width}x{height}, patch={patch_size}"
        )
    return height // patch_size, width // patch_size


def visual_tokens_from_image_size(
    image_size: Tuple[int, int],
    patch_size: int = 16,
    spatial_merge_size: int = 2,
) -> int:
    patch_height, patch_width = patch_grid_from_image_size(image_size, patch_size)
    return visual_tokens_from_patch_grid(
        patch_height,
        patch_width,
        spatial_merge_size,
    )
