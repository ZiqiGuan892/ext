"""Allow variable chunk counts per Huanyu audio item without padding lengths."""
from functools import lru_cache, wraps
from typing import Annotated
import os

import torch


@lru_cache(maxsize=1)
def _audio_feature_schema():
    from vllm.utils.tensor_schema import TensorShape
    from vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni_llm import (
        MiniCPMOAudioFeatureInputs,
    )

    class HuanyuAudioFeatureInputs(MiniCPMOAudioFeatureInputs):
        # Preserve every native field constraint, except each item's number of
        # chunks. Padding with zero lengths would change encoder inputs.
        audio_feature_lens: Annotated[
            torch.Tensor | list[torch.Tensor],
            TensorShape("bn", "s", dynamic_dims={"s"}),
        ]

    return HuanyuAudioFeatureInputs


def install_huanyu_audio_schema(thinker):
    """Patch only this Huanyu instance; embeddings retain the native parser."""
    original = getattr(thinker, "_parse_and_validate_audio_input", None)
    if not callable(original):
        return False
    if getattr(original, "_huanyu_dynamic_audio_chunks", False):
        return True

    reported = False

    @wraps(original)
    def parse(**kwargs):
        nonlocal reported
        features = kwargs.get("audio_features")
        if features is None or kwargs.get("audio_embeds") is not None:
            return original(**kwargs)
        lengths = kwargs["audio_feature_lens"]
        if isinstance(features, torch.Tensor) and features.ndim == 4:
            features = features.reshape(-1, *features.shape[2:])
        if isinstance(lengths, torch.Tensor) and lengths.ndim == 3:
            lengths = lengths.reshape(-1, *lengths.shape[2:])
        result = _audio_feature_schema()(
            type="audio_features", audio_features=features, audio_feature_lens=lengths,
        )
        if not reported and isinstance(lengths, (list, tuple)):
            counts = [group.numel() for group in lengths]
            if len(set(counts)) > 1:
                reported = True
                print(f"[huanyu-audio] component=input_schema phase=executed pid={os.getpid()} "
                      f"scope=huanyu groups={len(counts)} chunk_counts={counts}", flush=True)
        return result

    parse._huanyu_dynamic_audio_chunks = True
    thinker._parse_and_validate_audio_input = parse
    print(f"[huanyu-audio] component=input_schema phase=installed pid={os.getpid()} "
          "scope=huanyu variable_chunks_per_audio=True", flush=True)
    return True
