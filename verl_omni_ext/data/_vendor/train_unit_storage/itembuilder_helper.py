"""统一用真 itembuilder 算 input_ids 长度。

所有 audio train_unit 类型一视同仁 —— packer 内部 `TRAIN_UNIT_PROCESSORS[type(tu)]`
dispatch 后产出统一的 `(convs, sample_idx)`；这里只把 packer 输出喂给 itembuilder。

vision parquet row 类似：直接喂 vision itembuilder。

API：
  - `count_input_ids(packed_object_or_row, *, kind)` →
        kind="audio":  packed_object 是 packer 的 `(convs, sample_idx)` tuple
        kind="vision": packed_object 是 parquet row dict
"""

from __future__ import annotations

import os
import traceback
from typing import Any, Optional


# 训练 cmdline 默认值（与 train_minicpm4o.sh 对齐）
DEFAULT_LLM_TOKENIZER_PATH = "/user/cuijunbo/backbone/tokenizer/qwen3_tokenizer_BPE_add_chunk"
DEFAULT_APM_PROCESSOR_PATH = "/datasets/zhihu-hdfs/user/tc_agi/xubokai/migration/whisper_small_encoder"
DEFAULT_TTS_TEXT_TOK_PATH = "/datasets/zhihu-hdfs/user/tc_agi/xubokai/migration/ChatTTS/asset/tokenizer"


_AUDIO_BUILDER = None
_VISION_BUILDER = None


def _safe_print(*a, **k):
    try:
        print(*a, flush=True, **k)
    except Exception:
        pass


def _input_ids_len_from_item(item: Any) -> int:
    """从 itembuilder.build_item 的返回值里取 input_ids 的总长度。
    支持 list[dict] / dict / None；input_ids 支持 Tensor / list。"""
    if item is None:
        return 0
    items = item if isinstance(item, list) else [item]
    total = 0
    for sub in items:
        if not isinstance(sub, dict):
            continue
        ids = sub.get("input_ids")
        if ids is None:
            ids = sub.get("final_input_ids")
        if ids is None:
            continue
        try:
            if hasattr(ids, "shape"):
                total += int(ids.shape[-1])
            elif isinstance(ids, list) and ids and isinstance(ids[0], (list, tuple)):
                total += len(ids[0])
            else:
                total += len(ids)
        except Exception:
            continue
    return total


# ============================================================
# Audio: MiniCPM3AudioItemBuilder
# ============================================================

def get_audio_itembuilder():
    """Lazy-init MiniCPM3AudioItemBuilder，参数完全对齐训练 cmdline。"""
    global _AUDIO_BUILDER
    if _AUDIO_BUILDER is not None:
        return _AUDIO_BUILDER

    try:
        from multimodal_common.dataset.audio.data_processors import (
            MiniCPM3AudioTTSProcessorConfigurator,
        )
        from multimodal_common.dataset.audio.aduio_itembuilder import (
            MiniCPM3AudioItemBuilder,
        )
        from multimodal_common.utils import utils as _mc_utils
    except Exception as exc:
        _safe_print(f"[itembuilder_helper] audio itembuilder import failed: {exc}")
        _AUDIO_BUILDER = "FAILED"
        return _AUDIO_BUILDER

    try:
        llm_tok = os.environ.get("ITEMBUILDER_LLM_TOKENIZER_PATH", DEFAULT_LLM_TOKENIZER_PATH)
        apm_proc = os.environ.get("ITEMBUILDER_APM_PROC_PATH", DEFAULT_APM_PROCESSOR_PATH)
        tts_tok = os.environ.get("ITEMBUILDER_TTS_TEXT_TOK_PATH", DEFAULT_TTS_TEXT_TOK_PATH)

        cfg = MiniCPM3AudioTTSProcessorConfigurator(
            llm_tokenizer_path=llm_tok,
            apm_processor_path=apm_proc,
            tts_text_tokenizer_path=tts_tok,
        )
        tts_processor = cfg.configure_minicpmtts_processor()
        processor = cfg.configure(tts_processor=tts_processor)

        # 与训练 get_transfrom() 一致
        vision_transform = _mc_utils.build_transform(
            is_train=True,
            randaug=False,
            input_size=224,
            std_mode="IMAGENET_INCEPTION",
            use_adaptive_slice=True,
        )

        _AUDIO_BUILDER = MiniCPM3AudioItemBuilder(
            processor=processor,
            streaming=True,
            max_llm_token_len=8192,
            insert_listen_speak=False,
            pool_step=5,                            # --audio_pool_step 5
            chunk_length=1.0,                       # --audio_chunk_length 1
            patch_size=14,
            streaming_text_reserved_len=300,
            tts_sample_rate=16000,                  # --tts_audio_sample_rate 16000
            insert_vad=False,
            audio_normalize=False,
            interleaved=True,                       # --interleaved
            interleaved_chunk_size=10,              # --interleaved_chunk_size 10
            interleaved_online_ctc=False,
            prelook=3,                              # --prelook 3
            vision_transform=vision_transform,
            log_weight_for_builder=0.01,
            stable_audio_token_interval_for_duplex=False,
            pad_with_listen_id=False,
            use_ls_handler=True,                    # --use_ls_handler
            ls_fps=1,                               # --ls_fps 1
            ls_predict_mode="listen_speak",         # --ls_predict_mode listen_speak
            ls_mode="explicit",                     # --ls_mode explicit
            ls_stable=False,
            ls_enable_tts_markers=False,
            ls_add_ls_think_place=False,
            num_spk_embs=0,                         # --num_spk_embs 0
            use_spk_emb=False,                      # --disable_spk_emb
            use_minicpm4_tokenizer=False,
            model_type="resampler",
            frame_process_threads=5,
        )
        _safe_print("[itembuilder_helper] AudioItemBuilder initialized OK")
        return _AUDIO_BUILDER
    except Exception as exc:
        _safe_print(f"[itembuilder_helper] AudioItemBuilder init failed: {exc}")
        traceback.print_exc()
        _AUDIO_BUILDER = "FAILED"
        return _AUDIO_BUILDER


def count_audio_input_ids_from_packed(packed: Any, ds_name: str = "estimator") -> Optional[int]:
    """packer 输出 `(convs, sample_idx)` → itembuilder.build_item → input_ids 长度。

    所有 audio train_unit 类型走同一路径（packer 内部 dispatch 已经统一格式）。
    """
    if packed is None:
        return None
    builder = get_audio_itembuilder()
    if builder == "FAILED" or builder is None:
        return None
    try:
        item = builder.build_item(packed, ds_name=ds_name)
    except Exception:
        # build_item 内部很多 skip 分支会抛 — 训练时也会被 skip
        return None
    n = _input_ids_len_from_item(item)
    return n if n > 0 else None


# ============================================================
# Vision: Qwen2ChatBuilder
# ============================================================

def get_vision_itembuilder():
    """Lazy-init Qwen2ChatBuilder（与训练 get_item_builder() 一致）。"""
    global _VISION_BUILDER
    if _VISION_BUILDER is not None:
        return _VISION_BUILDER

    try:
        from multimodal_common.dataset.itembuilder import Qwen2ChatBuilder
        from multimodal_common.tokenizers.caterpillar_tokenizer import (
            Qwen2TokenizerFastWrapper,
        )
        from multimodal_common.utils import utils as _mc_utils
    except Exception as exc:
        _safe_print(f"[itembuilder_helper] vision builder import failed: {exc}")
        _VISION_BUILDER = "FAILED"
        return _VISION_BUILDER

    try:
        llm_tok_path = os.environ.get("ITEMBUILDER_LLM_TOKENIZER_PATH", DEFAULT_LLM_TOKENIZER_PATH)
        tokenizer = Qwen2TokenizerFastWrapper.from_pretrained(llm_tok_path)

        transform = _mc_utils.build_transform(
            is_train=True,
            randaug=False,
            input_size=224,
            std_mode="IMAGENET_INCEPTION",
            use_adaptive_slice=True,
        )

        adapt_slice_config = {
            "patch_size": 14,
            "max_slice_nums": 9,                 # --max_slice_nums 9
            "scale_resolution": 448,             # --scale_resolution 448
            "floating_ratio": 0.33,
            "slice_new": True,                   # --slice_new
        }
        dynamic_batch_config = {"patch_size": 14}
        video_frame_config = {
            "max_frame_nums": 96,                # --video_max_frame_nums 96
            "max_slice_nums": 2,
            "high_res_frame_nums": 16,
            "use_low_res": False,
            "low_res_query_nums": 1,
            "fps": 1,                            # --fps 1
            "stack_frame_nums": 1,
        }

        _VISION_BUILDER = Qwen2ChatBuilder(
            tokenizer=tokenizer,
            max_len=8192,
            transform=transform,
            query_len=64,                        # --query_num 64
            min_resolution=0,
            skip_overlength=False,
            skip_no_image=False,
            use_system_prompt=False,             # --no_system_prompt
            adapt_slice_config=adapt_slice_config,
            dynamic_batch_config=dynamic_batch_config,
            aug_size=True,                       # --aug_size
            use_image_id=True,                   # --use_image_id
            new_schema=True,                     # --use_new_schema
            video_frame_config=video_frame_config,
            enhance_ocr=True,                    # --enhance_ocr
            enable_distill=True,                 # --enable_distill
            model_type="resampler",
            time_stamp_train=True,               # --time_stamp_train
            random_stack_ratio=0.1,              # --random_stack_ratio 0.1
            mixed_downsample=0.0,
        )
        _safe_print("[itembuilder_helper] VisionItemBuilder (Qwen2ChatBuilder) initialized OK")
        return _VISION_BUILDER
    except Exception as exc:
        _safe_print(f"[itembuilder_helper] VisionItemBuilder init failed: {exc}")
        traceback.print_exc()
        _VISION_BUILDER = "FAILED"
        return _VISION_BUILDER


def count_vision_input_ids(row: dict) -> Optional[int]:
    """parquet row → vision itembuilder.build_item → input_ids 长度。"""
    if row is None:
        return None
    builder = get_vision_itembuilder()
    if builder == "FAILED" or builder is None:
        return None
    try:
        item = builder.build_item(row)
    except Exception:
        return None
    n = _input_ids_len_from_item(item)
    return n if n > 0 else None
