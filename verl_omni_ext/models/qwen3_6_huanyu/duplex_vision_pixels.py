"""让 Huanyu 双工相机帧使用与 actor 相同的像素处理。"""

from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from types import MethodType

from PIL import Image


_PROCESSOR = ContextVar("huanyu_duplex_image_processor", default=None)
_NATIVE = "vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni_llm"


def install(model, checkpoint):
    if getattr(model, "_huanyu_duplex_image_processor", None) is not None:
        return False
    from transformers import Qwen2VLImageProcessor

    processor = Qwen2VLImageProcessor.from_pretrained(checkpoint)
    native = import_module(_NATIVE)
    original = native.q36_frame_to_patches
    if not getattr(original, "_huanyu_duplex_image_processor", False):
        @wraps(original)
        def frame_to_patches(frame):
            active = _PROCESSOR.get()
            if active is None:
                return original(frame)
            if not isinstance(frame, Image.Image):
                # Native 兼容 ndarray，先统一成 actor 的 RGB PIL 输入。
                array = frame
                if array.ndim != 3 or array.shape[-1] not in (1, 3):
                    raise ValueError(f"Invalid Huanyu duplex frame shape {array.shape}")
                if array.shape[-1] == 1:
                    frame = Image.fromarray(array[..., 0]).convert("RGB")
                else:
                    frame = Image.fromarray(array).convert("RGB")
            result = active(images=[frame.convert("RGB")], return_tensors="pt")
            return result["pixel_values"], result["image_grid_thw"]

        frame_to_patches._huanyu_duplex_image_processor = True
        native.q36_frame_to_patches = frame_to_patches

    original_preprocess = model.preprocess

    @wraps(getattr(original_preprocess, "__func__", original_preprocess))
    def preprocess(self, *args, **kwargs):
        token = _PROCESSOR.set(processor if kwargs.get("duplex") else None)
        try:
            return original_preprocess(*args, **kwargs)
        finally:
            _PROCESSOR.reset(token)

    model._huanyu_duplex_image_processor = processor
    model.preprocess = MethodType(preprocess, model)
    print("[huanyu-vision] duplex camera uses the actor image processor", flush=True)
    return True
