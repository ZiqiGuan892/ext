"""Keep native Huanyu prompt markers identical to the training processor.

Native MiniCPMO literal replacements omit image boundary tokens and flatten
audio chunk boundaries. Huanyu training retains both. Build replacements from
the already processed grids/chunk lengths, selecting only interior embeddings.
"""

from functools import wraps
from importlib import import_module


def install_huanyu_prompt_expansion():
    native = import_module("vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni_llm")
    from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails

    cls = native.MiniCPMO50OmniLLMMultiModalProcessor
    original = cls._get_prompt_updates
    if getattr(original, "_huanyu_prompt_expansion", False):
        return True

    @wraps(original)
    def updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        result = original(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs)
        if not self.info._is_huanyu_audio_cfg() or self.info._get_huanyu_preprocessor_cfg() is None:
            return result
        tokenizer = self.info.get_tokenizer()

        def token(piece):
            ids = tokenizer.encode(piece, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Huanyu marker {piece!r} must be one token: {ids}")
            return ids[0]

        vs, ve, image = map(token, ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>"))
        aus, aue, audio = map(token, ("<|audio_start|>", "<|audio_end|>", "<unk>"))
        vision_config = self.info.get_hf_config().vision_config
        merge = int(vision_config["spatial_merge_size"] if isinstance(vision_config, dict)
                    else vision_config.spatial_merge_size) ** 2

        def image_replacement(index):
            grid = out_mm_kwargs["image"][index]["image_grid_thw"].data
            patches = int(grid.prod())
            if patches <= 0 or patches % merge:
                raise ValueError(f"Invalid Huanyu image grid: {grid}")
            return PromptUpdateDetails.select_token_id([vs] + [image] * (patches // merge) + [ve], image)

        def audio_replacement(index):
            item = out_mm_kwargs["audio"][index]
            if "audio_feature_lens" not in item:
                raise ValueError("Huanyu prompt expansion requires raw audio chunk lengths")
            lengths = item["audio_feature_lens"].data.reshape(-1).tolist()
            ids = []
            for frames in lengths:
                count = ((int(frames) + 3) // 4) // 2
                if count <= 0:
                    raise ValueError(f"Huanyu audio chunk produces no embeddings: {frames}")
                ids.extend([aus] + [audio] * count + [aue])
            if not ids:
                raise ValueError("Huanyu audio has no chunks")
            return PromptUpdateDetails.select_token_id(ids, audio)

        patched = []
        for update in result:
            if update.modality == "image" and update.target in (
                    "(<image>./</image>)", "<|vision_start|><|image_pad|><|vision_end|>"):
                patched.append(PromptReplacement(modality="image", target=update.target, replacement=image_replacement))
            elif update.modality == "audio" and update.target == self.info.audio_pattern:
                patched.append(PromptReplacement(modality="audio", target=update.target, replacement=audio_replacement))
            else:
                patched.append(update)
        return patched

    updates._huanyu_prompt_expansion = True
    cls._get_prompt_updates = updates
    print("[huanyu-processor] exact image markers and per-chunk audio prompt expansion installed", flush=True)
    return True
