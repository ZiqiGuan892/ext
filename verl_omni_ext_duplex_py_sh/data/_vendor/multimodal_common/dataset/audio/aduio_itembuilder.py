from __future__ import annotations
import io
import os
import math
import numpy as np
import time
import torch
import librosa
import logging
import random
import unicodedata
from typing import List, Iterator, Optional, Union
from PIL import Image
import scipy.signal
import soundfile as sf
from transformers import Qwen2TokenizerFast
import re
import uuid
# from audiotools import transforms as tfm
# from audiotools import AudioSignal
import math
from pydub import AudioSegment


# helper 的唯一出处是 _omni_audio_frontend（此前分居本文件与 data_processors.py，易漂移）。
from multimodal_common.dataset.audio._omni_audio_frontend import (
    _omni_decode_mp3_to_segment,
    _omni_load_resample,
    _omni_resample_segment,
)

import base64
from concurrent.futures import ThreadPoolExecutor


def _allocate_integer_budget(total: int, weights) -> list[int]:
    """Allocate an integer token budget proportionally and deterministically."""
    weights = np.asarray(weights, dtype=np.float64)
    if weights.size == 0:
        return []
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    if not weights.any():
        weights = np.ones_like(weights)
    quotas = weights / weights.sum() * max(int(total), 0)
    allocation = np.floor(quotas).astype(np.int64)
    remainder = int(total) - int(allocation.sum())
    if remainder > 0:
        order = np.argsort(-(quotas - allocation), kind="stable")
        for index in order[:remainder]:
            allocation[int(index)] += 1
    return allocation.tolist()


def _omni_frame_weight(content) -> float:
    """Estimate a frame-list time span when explicit bounds are unavailable."""
    frames = content.get("frame_list") or []
    step_sec = content.get("step_sec")
    if step_sec is None:
        fps = content.get("fps", 1.0)
        step_sec = 1.0 / float(fps) if float(fps) > 0 else 1.0
    try:
        weight = len(frames) * float(step_sec)
    except (TypeError, ValueError):
        weight = float(len(frames) or 1)
    return max(weight, 0.0)

from multimodal_common.dataset.audio.data_processors import MiniCPM3AudioProcessor
from multimodal_common.dataset.audio.mbtable_dataset import (
    SingleSourceMBTableMessagesDataset,
)
# from multimodal_common.dataset.audio.ls_handler import (
    # LSConfig, LSIds, process as ls_process
# )
from multimodal_common.dataset.audio.ls_handler_v2 import (
    LSConfig, LSIds, process as ls_process, mask_native_visual_targets
)
from multimodal_common.dataset.audio.qwen35_materialization_contract import (
    Qwen35NativeVisionError,
)
from modelbest_audio_dataset.utils.text_norm import detect_lang, LangType
from multimodal_common.dataset.itembuilder import (
    get_image_placeholder,
    get_slice_image_placeholder,
)
from multimodal_common.dataset.audio.frame_visualization import maybe_save_frame_visualization, DEBUG_SAVE_FRAMES
from multimodal_common.dataset.utils import (
    slice_image,
    slice_image_new,
    reshape_by_patch,
    concat_images,
)
from modelbest_audio_dataset.utils.audio import (
    get_audio_duration,
    slice_audio_bytes,
    pad_audio_to_1s,
    get_metadata_of_wav_bytes,
    convert_to_mp3_bytes
)
from modelbest_audio_dataset.utils.audio_tensor import AudioTensor, slice_audio_per_window

# ItemBuilder IO 统计
try:
    from model_minicpm3o.utils.itembuilder_stats_client import (
        record_itembuilder_input,
        record_itembuilder_output,
        record_itembuilder_failed,
    )
    ITEMBUILDER_STATS_AVAILABLE = True
except ImportError:
    ITEMBUILDER_STATS_AVAILABLE = False
    # [data-audio migration] model_minicpm3o 遥测包未随受控副本迁入（属 model_vlu_minicpm
    # 模型代码，infra_base 已有 LLM，无需搬）。源码的 fallback stub 签名与调用点不符
    # （调用点传 1 个 reason 参数，stub 却是 0 参数）→ 会以 TypeError 掩盖真实
    # build_item 失败。这里把 stub 改成接受任意参数的 no-op，恢复「遥测不可用即静默」语义。
    try:
        from multimodal_common.utils.drop_stats import (
            record_itembuilder_input,
            record_itembuilder_output,
            record_itembuilder_failed,
        )
    except Exception:
        def record_itembuilder_input(*args, **kwargs): pass
        def record_itembuilder_output(*args, **kwargs): pass
        def record_itembuilder_failed(*args, **kwargs): pass

try:
    from multimodal_common.dataset.audio.qwen35_sample_filter import (
        Qwen35AudioSampleFilterError,
    )
    _TYPED_FILTER_PASSTHROUGH = (Qwen35AudioSampleFilterError,)
except Exception:
    Qwen35AudioSampleFilterError = None
    _TYPED_FILTER_PASSTHROUGH = ()

try:
    from multimodal_common.utils.drop_stats import record_event as _record_audio_event
except Exception:
    def _record_audio_event(*args, **kwargs): pass


def _record_audio_failure(reason, source=None):
    if os.environ.get("OMNI_DATALOADER") != "1":
        record_itembuilder_failed(reason)
        return
    try:
        from multimodal_common.utils.drop_stats import record_drop
        record_drop(reason, source=source)
    except Exception:
        pass  # Optional telemetry must not change sample filtering.

# online ctc
try:
    from modelbest_audio_dataset.algorithms.text_align_sense_voice.segment_schema import TextAlignSegmentInput
    from modelbest_audio_dataset.algorithms.text_align_sense_voice.segment_processor import TextAlignSegmentProcessor
    from modelbest_audio_dataset.algorithms.llm_pipeline.ctc_align import align_tokens_to_asr
    from modelbest_audio_dataset.algorithms.llm_pipeline.punc import PUNCTUATION_TOKENS
except ModuleNotFoundError:
    print("online ctc import error, please install funasr")

from multimodal_common.dataset.qwen35_vision_process import (
    QWEN35_TEMPORAL_PATCH_SIZE,
    plan_unit_temporal_group_sizes,
    preprocess_qwen35_frames,
    preprocess_qwen35_frames_by_groups,
    spatial_hw_from_pixel_values,
)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


_S3_ROPE_TOKENS = 2048
_S3_SAFETY_TOKENS = 48
_S3_SAMPLES_PER_TOKEN = 160 * 2 * 2


def _get_s3tokenizer_max_audio_samples():
    default_limit = (
        _S3_ROPE_TOKENS - _S3_SAFETY_TOKENS
    ) * _S3_SAMPLES_PER_TOKEN
    try:
        return int(os.environ.get(
            "S3TOKENIZER_MAX_AUDIO_SAMPLES",
            default_limit,
        ))
    except ValueError:
        return default_limit


def _precheck_duplex_tts_durations(
    durations,
    audio_count,
    sample_rate,
    max_samples,
    margin_seconds=0.05,
):
    """Validate duplex AI-turn durations without decoding audio buffers."""
    if not isinstance(durations, (list, tuple)):
        return False, "missing_duration", None, None, None
    if len(durations) != audio_count:
        return False, "duration_audio_count_mismatch", None, None, None

    for index, raw_duration in enumerate(durations):
        try:
            duration = float(raw_duration)
        except (TypeError, ValueError):
            return False, "invalid_duration", index, raw_duration, None
        if not math.isfinite(duration) or duration <= 0:
            return False, "invalid_duration", index, duration, None

        predicted_samples = math.ceil(
            (duration + margin_seconds) * sample_rate
        )
        if predicted_samples > max_samples:
            return (
                False,
                "duration_over_s3_limit",
                index,
                duration,
                predicted_samples,
            )

    return True, "ok", None, None, None


DEBUG_AUDIO_BUILDER = os.environ.get('NOT_DEBUG_AUDIO_BUILDER') is None
DEBUG_SHOW_UNK = os.environ.get('DEBUG_SHOW_UNK') is not None  # 设置后显示 <unk>，默认隐藏
DEBUG_DECODE_IDS = os.environ.get('DEBUG_DECODE_IDS') is not None  # 设置后使用 final_input_ids decode 输出
BUILD_DUPLEX_TTS = bool(int(os.environ.get('BUILD_DUPLEX_TTS', '0')))  # 设置后构建双工tts数据

# Qwen Omni native special-token contract. Legacy input strings are normalized
# immediately before tokenization so the dataset itself remains read-only.
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"


def _qwen35_splice_plan_into_markers(text, plan, markers, *, label):
    '把官方计划的时间片贴回 marker，并确认没有残留 —— 逐字照 tiny :1994-2026。'
    from multimodal_common.utils.qwen35_visual_plan import (
        Qwen35NativeVisionError as _PlanError,
        QWEN35_VIDEO_MARKER_PATTERN,
        temporal_patch_size,
    )

    patch = temporal_patch_size()
    keep = [index for index, marker in enumerate(markers) if marker in text]
    kept_markers = [markers[index] for index in keep]
    for marker in markers:
        _marker_count = text.count(marker)
        if _marker_count > 1:
            raise _PlanError(
                f"Qwen3.5 {label} frame marker appears {_marker_count} times: {marker}"
            )
    if plan is None or not keep:
        for marker in markers:
            text = text.replace(marker, "")
        dangling = re.findall(QWEN35_VIDEO_MARKER_PATTERN, text)
        if dangling:
            raise _PlanError(f"dangling Qwen3.5 video markers: {dangling}")
        return text

    spatial_pads = int(plan.grid_thw[1]) * int(plan.grid_thw[2]) // 4
    components = [
        f"<{timestamp:.1f} seconds>{VISION_START}{VIDEO_PAD * spatial_pads}{VISION_END}"
        for timestamp in plan.timestamps
    ]
    if "".join(components) != plan.prompt_text:
        raise _PlanError(
            f"locally reconstructed Qwen3.5 {label} video prompt differs from the plan"
        )
    if len(components) != int(plan.grid_thw[0]):
        raise _PlanError(
            f"Qwen3.5 {label} video temporal component/grid mismatch: "
            f"components={len(components)}, grid_t={int(plan.grid_thw[0])}"
        )
    _expected_components = -(-len(kept_markers) // patch)
    if len(components) != _expected_components:
        raise _PlanError(
            f"Qwen3.5 {label} plan/kept-marker mismatch: "
            f"components={len(components)}, kept_markers={len(kept_markers)}, "
            f"patch={patch}, expected_components={_expected_components}"
        )
    component_by_marker = {}
    for temporal_index, component in enumerate(components):
        marker = kept_markers[min(temporal_index * patch, len(kept_markers) - 1)]
        component_by_marker[marker] = component_by_marker.get(marker, "") + component
    for marker in kept_markers:
        text = text.replace(marker, component_by_marker.get(marker, ""), 1)
    for index, marker in enumerate(markers):
        if index not in keep:
            text = text.replace(marker, "")

    dangling = re.findall(QWEN35_VIDEO_MARKER_PATTERN, text)
    if dangling:
        raise _PlanError(f"dangling Qwen3.5 video markers: {dangling}")
    return text
AUDIO_PAD = "<|audio_pad|>"
TTS_TEXT_BOS = "<tts_text_bos>"
TTS_TEXT_EOD = "<tts_text_eod>"
OBJECT_REF_START = "<|object_ref_start|>"
OBJECT_REF_END = "<|object_ref_end|>"
TTS_PAD = "<tts_pad>"
LEGACY_IMAGE_START = "<image>"
LEGACY_IMAGE_END = "</image>"
LEGACY_REF_START = "<ref>"
LEGACY_REF_END = "</ref>"
LEGACY_TTS_BOS = "<|tts_bos|>"
LEGACY_TTS_EOS = "<|tts_eos|>"
LEGACY_TTS_PAD = "<|tts_pad|>"


_LEGACY_MARKERS_LEN_INVARIANT = (
    LEGACY_REF_START,
    LEGACY_REF_END,
    LEGACY_TTS_BOS,
    LEGACY_TTS_EOS,
)
_LEGACY_MARKERS_FRAGMENTING = (
    "<box>",
    "</box>",
    "<quad>",
    "</quad>",
)


def normalize_tts_pad_tag(text):
    'Canonicalize `<|tts_pad|>` only —— 与冻结包 tiny 逐条对齐（）。'
    if not text:
        return text
    if os.environ.get("OMNI_DATALOADER") != "1":
        for src, dst in (
            (LEGACY_REF_START, OBJECT_REF_START),
            (LEGACY_REF_END, OBJECT_REF_END),
            ("<box>", "<|box_start|>"),
            ("</box>", "<|box_end|>"),
            ("<quad>", "<|quad_start|>"),
            ("</quad>", "<|quad_end|>"),
            (LEGACY_TTS_PAD, TTS_PAD),
        ):
            text = text.replace(src, dst)
        return text
    for _marker in _LEGACY_MARKERS_LEN_INVARIANT:
        if _marker in text:
            _record_audio_event("native_legacy_marker_retained_silent",
                                source=_marker)
    for _marker in _LEGACY_MARKERS_FRAGMENTING:
        if _marker in text:
            _record_audio_event("native_legacy_marker_retained_splits",
                                source=_marker)
    return text.replace(LEGACY_TTS_PAD, TTS_PAD)


_FORBIDDEN_AUDIO_PROMPT_MARKERS = (
    "<|chunk_bos|>",
    "<|chunk_tts_bos|>",
    "<audio_end>",
    "<|system|>",
    "<|tts_pad|>",
) + tuple("<|timbre_%d|>" % i for i in range(7, 32))


def _validate_audio_prompt_markers(text, is_qwen35_native):
    'native prompt 的残留 legacy 标记 fail-closed 校验。'
    if not is_qwen35_native or not text:
        return
    for marker in _FORBIDDEN_AUDIO_PROMPT_MARKERS:
        if marker in text:
            raise ValueError(
                "Forbidden legacy audio/control marker in native prompt: "
                f"{marker!r}"
            )


def _copy_ctc_with_punctuation(text_with_time):
    '拼好 prefix/suffix 标点的 CTC 文本，**不改写源行**。'
    if text_with_time is None:
        return None
    aligned_text = []
    for item in text_with_time:
        aligned_item = dict(item)
        if 'prefix_punc' in item and 'suffix_punc' in item:
            aligned_item['text'] = item['prefix_punc'] + item['text'] + item['suffix_punc']
        aligned_text.append(aligned_item)
    return aligned_text


def _debug_print_sample_data(raw_msg, conversations, ds_name=None, print_tokens=False,
                             final_input_ids=None, targets=None, tokenizer=None, 
                             log_weight=None, prefix=""):
    """打印样本数据的调试信息
    
    使用环境变量 NOT_DEBUG_AUDIO_BUILDER 控制是否打印:
        export NOT_DEBUG_AUDIO_BUILDER=1  # 关闭调试
        unset NOT_DEBUG_AUDIO_BUILDER     # 
    
    使用环境变量 DEBUG_SHOW_UNK 控制是否显示 <unk>:
        export DEBUG_SHOW_UNK=1           # 显示 <unk>
        unset DEBUG_SHOW_UNK              # 隐藏 <unk>（默认）
    
    使用环境变量 DEBUG_DECODE_IDS 控制是否使用 final_input_ids decode 输出:
        export DEBUG_DECODE_IDS=1         # 使用 tokenizer.decode(final_input_ids) 输出
        unset DEBUG_DECODE_IDS            # 使用 raw_msg 输出（默认）
    
    Args:
        raw_msg: 原始消息内容
        conversations: 对话数据
        ds_name: 数据集名称
        print_tokens: 是否打印token信息（默认False）
        final_input_ids: 输入token ids（仅在print_tokens=True时需要）
        targets: 目标token ids（仅在print_tokens=True时需要）
        tokenizer: tokenizer对象（仅在print_tokens=True时需要）
        log_weight: 打印token的概率权重（仅在print_tokens=True时需要）
        prefix: 打印前缀，用于区分不同的调用位置
            - ALIGNMENT_FAILED: 音频对齐失败
            - INPUT_TOO_LONG: 输入过长
            - PROCESSOR_ERROR: 处理器错误
            - 等等...
    """
    if not DEBUG_AUDIO_BUILDER:
        return
    # 根据环境变量选择 raw_data 来源
    if DEBUG_DECODE_IDS and final_input_ids is not None and tokenizer is not None:
        # 使用 final_input_ids decode 输出
        raw_data = tokenizer.decode(final_input_ids[0], skip_special_tokens=False)
    else:
        raw_data = raw_msg.replace('<|audio|>_', '<|audio|>').replace('</image>_', '</image>')
    
    if DEBUG_SHOW_UNK:
        # 压缩连续的 <unk> 为 <unk*N> 格式
        def compress_unk(match):
            count = len(match.group(0)) // 5  # '<unk>' 长度为 5
            if count > 1:
                return f'<unk*{count}>'
            return '<unk>'
        raw_data = re.sub(r'(<unk>)+', compress_unk, raw_data)
        
        # 压缩连续的 <|audio|> 为 <|audio|*N> 格式
        def compress_audio(match):
            count = len(match.group(0)) // 9  # '<|audio|>' 长度为 9
            if count > 1:
                return f'<|audio|*{count}>'
            return '<|audio|>'
        raw_data = re.sub(r'(<\|audio\|>)+', compress_audio, raw_data)
    else:
        # 默认隐藏 <unk>
        raw_data = raw_data.replace('<unk>', '')
    
    if prefix:
        print(f"[{prefix}] --------------------------------")
    else:
        print("--------------------------------")
    
    # 从 conversations 中解析 step_sec
    # 结构: conversations -> msg -> msg["content"] -> content -> content.get("step_sec")
    step_sec = None
    try:
        # conversations 可能是 [对话列表, 元数据] 或直接是对话列表
        conv_list = conversations[0] if isinstance(conversations[0], list) else conversations
        for msg in conv_list:
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                for _content_idx, content in enumerate(msg["content"]):
                    if isinstance(content, dict) and "step_sec" in content:
                        step_sec = content.get("step_sec")
                        break
            if step_sec is not None:
                break
    except Exception:
        pass  # 获取失败则 step_sec 保持 None
    
    # 获取数据集名称
    step_sec_str = f' step_sec={step_sec}' if step_sec is not None else ''
    if (conversations and len(conversations) > 1 
        and isinstance(conversations[1], dict) 
        and conversations[1].get("sample_idx", False)):
        print(f'key={conversations[1]["sample_idx"]["dataset_info_name"]}{step_sec_str} res = {raw_data}')
    elif ds_name:
        print(f'key={ds_name}{step_sec_str} res = {raw_data}')
    else:
        print(f'{step_sec_str.strip()} res = {raw_data}' if step_sec_str else f'res = {raw_data}')
    
    # 可选：打印token对比信息
    if (print_tokens and final_input_ids is not None and targets is not None 
        and tokenizer is not None and log_weight is not None):
        if random.random() < log_weight:
            for i, (xid, yid) in enumerate(zip(final_input_ids[0].tolist(), targets[0].tolist())):
                x_tok = tokenizer.decode(xid)
                y_tok = "-100" if yid == -100 else tokenizer.decode(yid)
                if y_tok != "-100":
                    print(f"{i:03d}  x={x_tok:<10}  y={y_tok}")
    
    if prefix:
        print(f"[{prefix}] --------------------------------")
    else:
        print("--------------------------------")


def _compute_total_tokens_from_features(audio_features_list, pool_step):
    """
    基于 fbank 帧数与 pool_step 严格计算总 token 长度（与占位符构造一致）。
    返回 (total_tokens, per_feature_tokens_list)
    """
    total_tokens = 0
    per_tokens = []
    for feature in audio_features_list:
        fbank_frames = int(feature.shape[1])
        cnn_feat = (fbank_frames - 1) // 2 + 1
        tokens = (cnn_feat - pool_step) // pool_step + 1
        per_tokens.append(tokens)
        total_tokens += max(0, tokens)
    return total_tokens, per_tokens


def _strict_check_audio_alignment(audio_features, audio_bounds, pool_step, ds_name, prefix_tag=""):
    """
    统一的精确对齐校验：基于 fbank->cnn->pool 的同源公式，按总 token 数严格匹配。
    返回 True/False，不抛异常；失败时打详细日志。
    """
    try:
        expected_total_tokens, per_feat_tokens = _compute_total_tokens_from_features(audio_features, pool_step)
        bounds_np = audio_bounds.numpy() if hasattr(audio_bounds, "numpy") else audio_bounds
        bounds_np = np.asarray(bounds_np)
        bound_lengths = (bounds_np[:, 1] - bounds_np[:, 0]).tolist()
        total_bounds = int(sum(map(int, bound_lengths)))
        if expected_total_tokens != total_bounds:
            tag = f"[{prefix_tag}] " if prefix_tag else ""
            logger.error(
                f"{tag}音频占位与特征不对齐: ds={ds_name}, pool_step={pool_step}, per_feat_tokens={per_feat_tokens}, bound_lengths={total_bounds}"
            )
            return False
        return True
    except Exception as e:
        tag = f"[{prefix_tag}] " if prefix_tag else ""
        logger.error(f"{tag}精确音频对齐校验异常: {e}, ds={ds_name}")
        return False


_LEGACY_AUDIO_ALIGNMENT_EXEMPT_DATASETS = (
    "SIMPLEX_CONV",
    "xyz_filtered_0711",
)


def _should_check_audio_alignment(*, is_qwen35_native, dataset_name):
    """Native dynamic packing is never eligible for legacy alignment skips."""
    return bool(is_qwen35_native) or not any(
        exempt_name in dataset_name
        for exempt_name in _LEGACY_AUDIO_ALIGNMENT_EXEMPT_DATASETS
    )


def build_image_bound(
    tokenizer,
    r,
    images,
    query_nums=0,
    model_type="resampler",
    patch_size=14,
    vision_patch_multiple=1,
):
    """[numpy 化] 中间计算全走 numpy，出口 image_bound 仍转回 tensor（collator 契约不变）。

    为什么改 numpy（见 docs/MiniCPM-O音频取数静默hang之fork与tqdm死锁.md §5）：
      build_item 已挪进 device_target=CPU 的 fork worker（方案②-B）。纯音频/TTS 样本没有
      图像 → image_bound 是 shape [0, 2] 的空张量。mindspore **CPU 后端**的 ReduceAny 拒绝
      shape 含 0 的输入（`the shape of input cannot contain zero`），而 Ascend 后端容忍 ——
      于是整类纯音频样本被 IMAGE_RESHAPE_ERROR 丢光，攒不出 batch。
      numpy 的 np.any(空) 原生返回 False（语义上「没有任何 span 违规」，正确），
      且完全脱离 mindspore 算子派发（不受 device_target / use_pyboost 影响）。

    出口契约：r["image_bound"] 必须是 2-D tensor —— 下游 collator 用
      `self.image_bounds[i].dim() == 2`（dataloader_audio.py:450）和 `torch.vstack`（:452）。
    """
    # r['input_ids'] (1, len)
    # input_ids 可能是 tensor（当前）或 numpy（入口 numpy 化后），统一取 numpy 视图
    _ids = r["input_ids"][0]
    input_ids_np = _ids.numpy() if hasattr(_ids, "numpy") else np.asarray(_ids)

    start_cond = input_ids_np == tokenizer.im_start_id
    end_cond = input_ids_np == tokenizer.im_end_id

    image_start_tokens = np.where(start_cond)[0]
    image_start_tokens = image_start_tokens + 1  # skip im_start（不用 += ，避免改动共享 buffer）
    image_end_tokens = np.where(end_cond)[0]

    if len(image_start_tokens) != len(image_end_tokens) or len(
        image_start_tokens
    ) > len(images):
        raise ValueError(
            f"image_start_tokens: {image_start_tokens}, image_end_tokens: {image_end_tokens}, images: {len(images)}"
        )
        return r

    # 空样本时 hstack 两个 shape [0,1] → [0,2]，与原 torch 行为一致
    image_bound = np.hstack(
        [image_start_tokens[:, None], image_end_tokens[:, None]]
    ).astype(np.int64)

    # resampler 仍然要求每个 <image> span 都是固定 query_nums；
    # merger 路径则必须按 resize 后的真实 patch grid 动态校验。
    if model_type == "resampler":
        # np.any(空) == False：纯音频样本无 span 可校验，直接通过（原 torch.any 在 CPU 后端会崩）
        if query_nums > 0 and np.any(
            (image_bound[:, 1] - image_bound[:, 0]) != query_nums
        ):
            logger.error(f"image_bound: {image_bound}, query_nums: {query_nums}")
            return False
    else:
        # merger 的实际视觉 token 数取决于 patch_size 和下采样倍数。
        stride = patch_size * vision_patch_multiple
        invalid_bounds = []
        for i, bound in enumerate(image_bound):
            H, W = spatial_hw_from_pixel_values(images[i])
            if H % stride != 0 or W % stride != 0:
                invalid_bounds.append(
                    f"idx={i}, bound={int(bound[1] - bound[0])}, image_hw={H}x{W}, stride={stride}, reason=not_divisible"
                )
                continue

            expected_visual_tokens = W * H // (stride * stride)
            bound_width = int(bound[1] - bound[0])
            if bound_width != expected_visual_tokens:
                invalid_bounds.append(
                    f"idx={i}, bound={bound_width}, expected={expected_visual_tokens}, image_hw={H}x{W}, stride={stride}"
                )

        if invalid_bounds:
            logger.error(
                "dynamic image_bound mismatch for model_type=%s: %s",
                model_type,
                "; ".join(invalid_bounds[:8]),
            )
            return False

    r["pixel_values"] = images[: len(image_start_tokens)]
    # 出口转回 tensor：collator 依赖 .dim()/torch.vstack。from_numpy 零拷贝、不经算子派发。
    r["image_bound"] = torch.from_numpy(image_bound)

    return True


def reshape_image_by_patch_and_get_tgt_sizes(r, patch_size, model_type="resampler"):
    cur_images = r["pixel_values"]
    tgt_sizes = []
    if model_type == "qwen35_native":
        for image in cur_images:
            H, W = spatial_hw_from_pixel_values(image)
            tgt_sizes.append([H // patch_size, W // patch_size])
        r["tgt_sizes"] = tgt_sizes
        return r

    reshape_images = []
    for image in cur_images:
        H, W = image.shape[1:]
        reshape_image = reshape_by_patch(image, patch_size)
        reshape_images.append(reshape_image)
        tgt_sizes.append([H // patch_size, W // patch_size])
    r["pixel_values"] = reshape_images
    r["tgt_sizes"] = tgt_sizes
    return r

class BaseAudioItemBuilder:
    def __init__(self, processor, audio_normalize=False):
        # Initialize the base builder with common parameters for processing audio
        self.processor = processor
        self.audio_normalize = audio_normalize
        logger.info(
            "Initialized BaseAudioItemBuilder with parameters: %s", self.__dict__
        )

    def _process_audio(self, audio_buffer, sample_rate, need_trim=True, need_aug=False, call_position=None, max_duration_s=30):
        """
        处理音频，将其加载为指定采样率的波形，并裁剪为最多 `max_duration_s` 秒。

        参数：
        - audio_buffer: bytes 类型的音频数据（WAV 文件二进制内容）。
        - sample_rate: 目标采样率。

        返回：
        - audio_waveform: 裁剪后的波形数据（NumPy 数组）。
        - sample_rate: 采样率。
        """
        if isinstance(audio_buffer, np.ndarray):
            audio_waveform, sr = audio_buffer, sample_rate
        else:
            buffer = io.BytesIO(audio_buffer)
            # (-> audio_features/APM) 与 tts 波形都由它产出。原 librosa.load 的重采样器
            # 随 librosa 版本变（NPU 0.9.0 kaiser_best / GPU 0.11.0 soxr_hq），是跨端
            # 波形差的根因；改走 soundfile+soxr(HQ) 后与 GPU librosa 0.11 的内部路径一致。
            audio_waveform, sr = _omni_load_resample(buffer, sample_rate, omni=getattr(self, "use_qwen_omni_tokens", False))
            buffer.seek(0)
            buffer.close()

        max_samples = max_duration_s * sr

        if len(audio_waveform) > max_samples and need_trim:
            logger.warning(
                f"Audio exceeds 30 seconds. Truncating to 30 seconds. duration: {len(audio_waveform)/sr:.2f}s, call_position: {call_position}"
            )
            audio_waveform = audio_waveform[:max_samples]

        if len(audio_waveform) < 0.1 * sr:
            logger.warning(
                f"Audio is too short. Truncating to 0.1 seconds. duration: {len(audio_waveform)/sr:.2f}s"
            )
            audio_waveform = np.pad(audio_waveform, (0, int(0.1 * sr - len(audio_waveform))), mode='constant')

        if self.audio_normalize and need_aug:
            # logger.info("Normalizing audio waveform...!!!!!!!!!!!!!!!!!!!!!")
            audio_waveform = self._normalize_audio(audio_waveform, sample_rate)
        
        if not need_trim:
            return audio_waveform, len(audio_waveform)/sr
        return audio_waveform

    def _normalize_audio(self, audio_waveform, sample_rate):
        raise NotImplementedError("Subclasses should implement this method")

class MiniCPM3AudioItemBuilder(BaseAudioItemBuilder):
    def __init__(self, 
                 processor : MiniCPM3AudioProcessor, 
                 waveform_llm_token_rate=25, waveform_tts_token_rate=40, max_llm_token_len=4096, 
                 llm_sample_rate=16000, tts_sample_rate=24000,
                 use_spk_emb=True, num_spk_embs=1, spk_emb_position="pre", streaming=False, whisper_streaming=False,
                 streaming_text_reserved_len=300, audio_normalize=False,
                 insert_listen_speak=False, chunk_length=-1.0, pool_step=2,
                 vision_query_num=64, vision_transform=None, patch_size=14, skip_tts_overlength=False,insert_vad=False,
                 add_minicpm4_think=False,
                 log_weight_for_builder=0.0,
                 interleaved=False, interleaved_chunk_size=10, return_html=False, prelook=3,
                 interleaved_online_ctc=False,
                 stable_audio_token_interval_for_duplex=True,
                 use_minicpm4_tokenizer=False,
                 pad_with_listen_id=False,
                 use_ls_handler=True,
                 ls_config=None,
                 ls_fps=1,
                 ls_predict_mode='listen_speak',
                 ls_mode='explicit',
                 ls_stable=False,
                 ls_enable_tts_markers=True,
                 ls_add_ls_think_place=False,
                 model_type="resampler",
                 frame_process_threads=10,  # 新增：帧处理的线程数
                 use_qwen_omni_tokens=None,
                 max_omni_simplex_frame_nums=0,
                 ):
        super().__init__(processor, audio_normalize)

        if interleaved:
            assert prelook > 0, "interleaved prelook must be greater than 0"

        self.insert_vad = insert_vad
        self.pad_with_listen_id = pad_with_listen_id
        self.frame_process_threads = frame_process_threads  # 保存帧处理线程数
        self.max_omni_simplex_frame_nums = int(max_omni_simplex_frame_nums)
        if self.max_omni_simplex_frame_nums < 0:
            raise ValueError("max_omni_simplex_frame_nums must be nonnegative")
        self.waveform_llm_token_rate = waveform_llm_token_rate
        self.waveform_tts_token_rate = waveform_tts_token_rate
        self.max_llm_token_len = max_llm_token_len
        self.llm_sample_rate = llm_sample_rate
        self.tts_sample_rate = tts_sample_rate
        self.use_spk_emb = use_spk_emb
        self.num_spk_embs = num_spk_embs
        self.spk_emb_position = spk_emb_position
        self.streaming = streaming
        self.streaming_text_reserved_len = streaming_text_reserved_len
        self.tokenizer = self.processor.llm_processor.tokenizer
        omni_enabled = os.environ.get("OMNI_DATALOADER") == "1"
        derived_native = omni_enabled and model_type == "qwen35_native"
        if omni_enabled and use_qwen_omni_tokens is not None and bool(use_qwen_omni_tokens) != derived_native:
            raise ValueError(
                "use_qwen_omni_tokens=%r 与 model_type=%r 不自洽："
                "Qwen-Omni 原生 token 契约只由 model_type 决定"
                "（model_type == 'qwen35_native' 时为 True）。"
                "该形参已废弃，只为兼容老调用点保留；请不要显式传值。"
                % (use_qwen_omni_tokens, model_type)
            )
        self.use_qwen_omni_tokens = derived_native if omni_enabled else bool(use_qwen_omni_tokens)
        self.is_qwen35_native = derived_native
        set_contract = getattr(self.tokenizer, "set_qwen_omni_contract", None)
        if self.use_qwen_omni_tokens and not callable(set_contract):
            raise ValueError("Qwen Omni requires a tokenizer with explicit contract support")
        if callable(set_contract):
            set_contract(self.use_qwen_omni_tokens)
        self.insert_listen_speak = insert_listen_speak
        self.chunk_length = chunk_length
        self.skip_tts_overlength = skip_tts_overlength
        self.pool_step = pool_step
        self.vision_query_num = vision_query_num
        # patch_size / model_type 会同时影响 frame slice、placeholder 长度和 image_bound 校验。
        self.patch_size = patch_size
        self.model_type = model_type
        self.vision_patch_multiple = self._get_vision_patch_multiple()
        self.stable_audio_token_interval_for_duplex = stable_audio_token_interval_for_duplex
        self.image_placeholder = get_image_placeholder(
            self.tokenizer, self.vision_query_num, use_im_start_end=True
        )
        self.slice_placeholder = get_slice_image_placeholder(
            self.tokenizer, self.vision_query_num, use_im_start_end=True
        )
        self.vision_transform = vision_transform
        # self.learnable_bos_token_id = self.tokenizer.convert_tokens_to_ids("<|tts_bos|>")
        # self.learnable_eos_token_id = self.tokenizer.tokenizer.convert_tokens_to_ids("<|tts_eos|>")
        # self.transform = self._build_transform()
        self.log_weight_for_builder = log_weight_for_builder
        self.use_ls_handler = use_ls_handler
        
        # 其他配置参数
        self.interleaved = interleaved
        self.interleaved_online_ctc = interleaved_online_ctc

        if interleaved_online_ctc: # online ctc for interleaved tts
            self.ctc = TextAlignSegmentProcessor(model_path='/user/xubokai/SenseVoiceSmall')
        else:
            self.ctc = None
        
        self.interleaved_chunk_size = interleaved_chunk_size
        self.prelook = prelook
        self.return_html = return_html
        self.use_minicpm4_tokenizer = use_minicpm4_tokenizer
               
        # 初始化所有 token IDs（统一管理，避免重复转换）
        self._init_token_ids()
        
        # 初始化 ls_handler 相关配置
        if self.use_ls_handler:
            self._init_ls_handler(ls_config, ls_fps, ls_predict_mode, ls_mode, ls_stable, ls_enable_tts_markers, ls_add_ls_think_place)
        
        logger.info("Initialized MiniCPM3AudioItemBuilder with parameters: %s", self.__dict__)
        # 调试上下文：在深层函数抛错时携带数据集/样本信息
        self._debug_ds_name = None
        self._debug_sample_idx = None
    
    def _init_token_ids(self):
        """统一初始化所有 token IDs，避免重复调用 convert_tokens_to_ids"""
        # 基础对话标记
        self.im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.id_system = self.tokenizer.convert_tokens_to_ids("<|system|>")
        
        # 音频相关标记
        self.id_audio = self.tokenizer.convert_tokens_to_ids("<|audio|>")
        self.audio_start_id = self.tokenizer.convert_tokens_to_ids("<|audio_start|>")
        self.audio_end_id = self.tokenizer.convert_tokens_to_ids("<|audio_end|>")
        self.id_audio_end_old = self.tokenizer.convert_tokens_to_ids("<audio_end>")  # 兼容旧格式
        
        # 图像相关标记
        if self.use_qwen_omni_tokens:
            self.id_audio_pad = self.tokenizer.convert_tokens_to_ids(AUDIO_PAD)
            self.id_image_start = self.tokenizer.convert_tokens_to_ids(VISION_START)
            self.id_image_end = self.tokenizer.convert_tokens_to_ids(VISION_END)
            self.id_image_pad = self.tokenizer.convert_tokens_to_ids(IMAGE_PAD)
            self.id_video_pad = self.tokenizer.convert_tokens_to_ids(VIDEO_PAD)
        else:
            self.id_image_start = self.tokenizer.convert_tokens_to_ids("<image>")
            self.id_image_end = self.tokenizer.convert_tokens_to_ids("</image>")
        
        # Listen/Speak 标记
        self.listen_id = self.tokenizer.convert_tokens_to_ids("<|listen|>")
        self.speak_id = self.tokenizer.convert_tokens_to_ids("<|speak|>")

        # 打断标记 "<|interrupt|>": 151707,
        self.interrupt_id = self.tokenizer.convert_tokens_to_ids("<|interrupt|>")
        self.chunk_eos_id = self.tokenizer.convert_tokens_to_ids("<|chunk_eos|>")
        
        # Unit 标记
        self.id_unit_start = self.tokenizer.convert_tokens_to_ids("<unit>")
        self.id_unit_end = self.tokenizer.convert_tokens_to_ids("</unit>")
        
        # TTS 相关标记
        if self.use_qwen_omni_tokens:
            self.tts_bos_str, self.tts_eos_str, self.tts_pad_str = "<|tts_bos|>", "<|tts_eos|>", TTS_PAD
        else:
            self.tts_bos_str, self.tts_eos_str, self.tts_pad_str = "<|tts_bos|>", "<|tts_eos|>", "<|tts_pad|>"
        self.tts_bos_id = self.tokenizer.convert_tokens_to_ids(self.tts_bos_str)
        self.tts_eos_id = self.tokenizer.convert_tokens_to_ids(self.tts_eos_str)
        self.spk_bos_id = self.tokenizer.convert_tokens_to_ids("<|spk_bos|>")
        self.spk_eos_id = self.tokenizer.convert_tokens_to_ids("<|spk_eos|>")
        
        # Interrupt 相关标记
        self.interrupt_id = self.tokenizer.convert_tokens_to_ids("<|interrupt|>")
        
        # ASR 相关标记
        if self.use_qwen_omni_tokens:
            self.asr_start_str, self.asr_end_str = OBJECT_REF_START, OBJECT_REF_END
        else:
            self.asr_start_str, self.asr_end_str = "<ref>", "</ref>"
        self.asr_start_id = self.tokenizer.convert_tokens_to_ids(self.asr_start_str)
        self.asr_end_id = self.tokenizer.convert_tokens_to_ids(self.asr_end_str)
        
        # 特殊标记
        self.id_unk = self.tokenizer.convert_tokens_to_ids("<unk>")
        # self.dots_id = self.tokenizer.convert_tokens_to_ids("...")
        self.dots_id = -1 # Disable temporarily
        self.useless_token = self.tokenizer.convert_tokens_to_ids("<|vad_start|>")
        
        self.id_underscore = self.tokenizer.encode("_", add_special_tokens=False)[0]  # for replace duplex prefix

        # 模板在无 reasoning 的 assistant 回答前插入的固定空 CoT：
        #   <|im_start|>assistant\n<think>\n\n</think>\n\n{answer}
        # 动态编码，不硬编码 token id（旧实现写死 151667/151668，当前词表 248068/248069 不匹配）。
        self.empty_cot_ids = np.asarray(
            self.tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False),
            dtype=np.int64,
        )
        
        # 用户/助手标记（根据 tokenizer 类型）
        if isinstance(self.tokenizer, Qwen2TokenizerFast):
            self.user_id = self.tokenizer.convert_tokens_to_ids("user")
            self.assistant_id = self.tokenizer.convert_tokens_to_ids("assistant")
        else:
            self.user_id = self.tokenizer.convert_tokens_to_ids("▁user")
            self.assistant_id = self.tokenizer.convert_tokens_to_ids("▁assistant")
        
        # 为了兼容性，保留重复的引用（后续可以逐步清理）
        self.id_audio_start = self.audio_start_id
        self.id_audio_end = self.audio_end_id
        self.id_im_start = self.im_start_id
        self.id_im_end = self.im_end_id
        self.id_listen = self.listen_id
        self.asr_id = self.asr_start_id
        self.spk_id = self.tokenizer.convert_tokens_to_ids("<|spk|>")

        self.chunk_eos_id = self.tokenizer.convert_tokens_to_ids("<|chunk_eos|>")
        # assert self.chunk_eos_id == 151718, "chunk_eos_id is not 151718, please check the tokenizer"
        self.chunk_tts_bos_id = self.speak_id
        self.chunk_tts_eos_id = self.tokenizer.convert_tokens_to_ids("<|chunk_tts_eos|>")
        self.tts_pad_id = self.tokenizer.convert_tokens_to_ids(self.tts_pad_str)
        assert self.tts_pad_id != self.id_unk, "tts_pad_id is the same as id_unk, please check the tokenizer"
        if self.use_qwen_omni_tokens:
            assert self.tts_pad_id == 248072, "tts_pad_id is not the Qwen Omni GPU contract id 248072"
            assert self.id_image_pad != self.id_unk, "image_pad unresolved"
            assert self.id_audio_pad != self.id_unk, "audio_pad unresolved"
        assert self.chunk_tts_eos_id != self.id_unk, "chunk_tts_eos_id is the same as id_unk, please check the tokenizer"

        # 特殊 token 集合（用于过滤等操作）
        self.special = {
            self.id_unit_start,
            self.id_unit_end,
            self.id_unk,
            self.id_image_start,
            self.id_image_end,
            self.audio_start_id,
            self.audio_end_id,
            self.im_start_id,
            self.im_end_id,
            self.listen_id,
            self.interrupt_id,
        }
        if self.use_qwen_omni_tokens:
            self.special.update({self.id_image_pad, self.id_audio_pad})
    
    def _init_ls_handler(self, ls_config, ls_fps, ls_predict_mode, ls_mode, ls_stable, ls_enable_tts_markers, ls_add_ls_think_place):
        """初始化 ls_handler 相关配置"""
        if ls_config is None:
            self.ls_config = LSConfig()
            self.ls_config.fps = ls_fps
            self.ls_config.predict_mode = ls_predict_mode
            self.ls_config.mode = ls_mode
            self.ls_config.stable = ls_stable
            self.ls_config.enable_tts_markers = ls_enable_tts_markers
            self.ls_config.add_ls_think_place = ls_add_ls_think_place
        else:
            self.ls_config = ls_config
        
        # 使用已初始化的 token IDs 创建 LSIds
        self.ls_ids = LSIds(
            audio_id=self.id_audio,
            image_id=self.id_image_start,
            listen_id=self.listen_id,
            speak_id=self.speak_id, # 临时补丁，找一个永远都不会用的token占住speak token
            unit_start_id=self.id_unit_start,
            unit_end_id=self.id_unit_end,
            audio_start_id=self.audio_start_id,
            audio_end_id=self.audio_end_id,
            im_start_id=self.im_start_id,
            im_end_id=self.im_end_id,
            eos_id=self.tokenizer.eos_token_id,
            # dots_id=self.dots_id,
            tts_bos_id=self.tts_bos_id,
            tts_eos_id=self.tts_eos_id,
            image_end_id=self.id_image_end,
            unk_id=self.id_unk,
            audio_pad_id=self.id_audio_pad if self.use_qwen_omni_tokens else -1,
            spk_id=self.spk_id,
            interrupt_id=self.interrupt_id,
            vision_start_id=(
                self.id_image_start if self.use_qwen_omni_tokens else -1
            ),
            vision_end_id=(
                self.id_image_end if self.use_qwen_omni_tokens else -1
            ),
            image_pad_id=self.id_image_pad if self.use_qwen_omni_tokens else -1,
            video_pad_id=self.id_video_pad if self.use_qwen_omni_tokens else -1,
        )
        
    def _should_drop_targets_structural_only(self, targets: torch.Tensor, ds_name: str, raw_msg, conversations) -> bool:
        """
        检查 targets 是否仅包含 -100 或结构性 token。
        如果是，则打印并返回 True（表示需要丢弃）。
        """
        # [numpy 化] 布尔掩码索引 + unique 在 CPU 后端不可靠；这里只做检查、不产出张量，
        # 全程 numpy 即可（targets 可能是 tensor 或 numpy）。
        tgt_np = targets.numpy() if hasattr(targets, "numpy") else np.asarray(targets)

        # 非 -100 的目标
        non_neg100 = tgt_np[tgt_np != -100]

        # 情况1：全部是 -100
        if non_neg100.size == 0:
            logger.error(
                f"targets 全部为 -100: ds={ds_name}, token_len={tgt_np.size}"
            )
            return True
        
        # 情况2：构建结构性 token 集合
        structural_ids = {
            # 基础对话标记
            self.im_start_id,
            self.im_end_id,
            # 音频相关
            self.id_audio,
            self.audio_start_id,
            self.audio_end_id,
            # 图像相关
            self.id_image_start,
            self.id_image_end,
            # Listen/Speak
            self.listen_id,
            self.speak_id,
            # Unit
            self.id_unit_start,
            self.id_unit_end,
            # 特殊标记
            self.id_unk,
            # tts
            self.tts_bos_id,
            self.tts_eos_id,
            # dots
            self.dots_id,
        }
        # 与 GPU 对齐：GPU 的 structural_ids 里还有 image_pad / audio_pad 两个 id。
        # 少了它们会让"非 -100 目标只剩结构性 token"这一判定在两端给出不同答案 =>
        # **同一条样本 GPU 丢、NPU 留**，样本集合静默分叉、日志里看不出来。
        # 这两个属性只在 use_qwen_omni_tokens 分支里定义（legacy 下不存在），
        # 所以条件并入；生产就是 use_qwen_omni_tokens=True。
        if getattr(self, "use_qwen_omni_tokens", False):
            structural_ids |= {self.id_image_pad, self.id_audio_pad}
        
        # 检查是否全部是结构性 token
        uniq_set = set(np.unique(non_neg100).tolist())
        if uniq_set.issubset(structural_ids):
            logger.error(
                f"targets 仅包含结构性 token: ds={ds_name}, token_len={tgt_np.size}, tokens={uniq_set}"
            )
            return True
        
        return False


    # ============ 以下旧函数已废弃，由 align_ctc_to_tokens 替代 ============
    # align_ctc_texts_with_minicpm4_tokenizer - 已删除
    # _align_ctc_texts_core - 已删除  
    # align_ctc_texts_with_tokenizer - 已删除
    # ====================================================================

    def _get_vision_patch_multiple(self):
        # 这里把不同视觉结构的下采样倍数显式化，避免上游仍按普通 patch_size 切图。
        if self.model_type in ["uhd_mlp", "whole_mlp", "qwen35_native"]:
            return 2
        if self.model_type in [
            "uhd_mlp_4_4",
            "whole_mlp_4_4",
            "whole_mlp_vit_insert_mlp_4_4",
            "whole_mlp_vit_insert_cross_attn_4_4",
            "uhd_mlp_insert_window_attention_ViTmlp_4_4",
            "uhd_window_attn_insert_window_attention_ViTmlp_4_4",
        ]:
            return 4
        return 1

    def _get_visual_tokens_for_image_size(self, image_size):
        # merger 路径下，一个 <image> span 的长度由 resize 后的实际图像尺寸决定，而不是固定 64。
        if self.model_type == "resampler":
            return self.vision_query_num

        width, height = image_size
        patch_multiple = self.patch_size * self.vision_patch_multiple
        if width % patch_multiple != 0 or height % patch_multiple != 0:
            raise ValueError(
                f"image size {width}x{height} is not divisible by patch multiple "
                f"{patch_multiple} (patch_size={self.patch_size}, model_type={self.model_type})"
            )

        return width * height // (
            self.patch_size
            * self.patch_size
            * self.vision_patch_multiple
            * self.vision_patch_multiple
        )

    def _build_frame_placeholder(
        self,
        grid,
        source_visual_tokens,
        slice_visual_tokens=None,
        use_temp_marker=False,
    ):
        # 统一在这里构造单帧 placeholder，这样普通 frame、omni 和 duplex HD_SLICE 都走同一套规则。
        image_placeholder = get_image_placeholder(
            self.tokenizer, source_visual_tokens, use_im_start_end=True
        )
        if grid is None:
            return image_placeholder

        cols, rows = grid
        slice_tokens = (
            slice_visual_tokens
            if slice_visual_tokens is not None
            else source_visual_tokens
        )
        slice_image_placeholder = get_image_placeholder(
            self.tokenizer, slice_tokens, use_im_start_end=True
        )
        if use_temp_marker:
            slice_image_placeholder = slice_image_placeholder.replace(
                "<image>", "__SLICE_IMG_START__"
            ).replace("</image>", "__SLICE_IMG_END__")

        slices = []
        for _ in range(rows):
            lines = []
            for _ in range(cols):
                lines.append(slice_image_placeholder)
            slices.append("".join(lines))

        slice_grid_placeholder = (
            self.tokenizer.slice_start
            + "\n".join(slices)
            + self.tokenizer.slice_end
        )
        return image_placeholder + slice_grid_placeholder

    def _replace_image_tags_with_frame_placeholders(self, raw_msg, frame_placeholder_list):
        # 先把原始 <image> 打成带索引占位，再替换成真正内容，避免重复 replace 误伤已替换片段。
        num_original_images = raw_msg.count("<image>")
        if num_original_images == 0:
            return raw_msg
        if self.model_type == "qwen35_native":
            return self._replace_image_tags_qwen35_grouped(
                raw_msg, frame_placeholder_list
            )
        if len(frame_placeholder_list) < num_original_images:
            raise ValueError(
                f"frame placeholder count {len(frame_placeholder_list)} is smaller "
                f"than image tag count {num_original_images}"
            )

        new_raw_msg = raw_msg
        for i in range(num_original_images - 1, -1, -1):
            pos = -1
            for _ in range(i + 1):
                pos = new_raw_msg.find("<image>", pos + 1)
            new_raw_msg = (
                new_raw_msg[:pos]
                + f"__FRAME_{i}__"
                + new_raw_msg[pos + len("<image>"):]
            )

        for i, frame_placeholder in enumerate(frame_placeholder_list[:num_original_images]):
            new_raw_msg = new_raw_msg.replace(f"__FRAME_{i}__", frame_placeholder)

        return new_raw_msg

    def _replace_image_tags_qwen35_grouped(self, raw_msg, frame_placeholder_list):
        """merge <image> tags into visual placeholders (qwen35).

        - with ``<unit>``: merge consecutive <image> only inside each unit;
          no fake <image> padding on the label line.
        - without ``<unit>``: global merge by temporal_patch_size (omni video).
        """
        num_original_images = raw_msg.count("<image>")
        unit_group_sizes = plan_unit_temporal_group_sizes(
            raw_msg, QWEN35_TEMPORAL_PATCH_SIZE
        )
        if unit_group_sizes is not None:
            expected_groups = len(unit_group_sizes)
            group_spans = []
            cursor = 0
            for size in unit_group_sizes:
                group_spans.append((cursor, cursor + size))
                cursor += size
        else:
            expected_groups = math.ceil(
                num_original_images / QWEN35_TEMPORAL_PATCH_SIZE
            )
            group_spans = []
            for group_idx in range(expected_groups):
                start = group_idx * QWEN35_TEMPORAL_PATCH_SIZE
                end = min(start + QWEN35_TEMPORAL_PATCH_SIZE, num_original_images)
                group_spans.append((start, end))

        if len(frame_placeholder_list) != expected_groups:
            raise ValueError(
                f"qwen35 grouped placeholder count {len(frame_placeholder_list)} "
                f"!= expected {expected_groups} for {num_original_images} <image> tags "
                f"(unit_groups={unit_group_sizes})"
            )

        new_raw_msg = raw_msg
        for i in range(num_original_images - 1, -1, -1):
            pos = -1
            for _ in range(i + 1):
                pos = new_raw_msg.find("<image>", pos + 1)
            new_raw_msg = (
                new_raw_msg[:pos]
                + f"__FRAME_{i}__"
                + new_raw_msg[pos + len("<image>"):]
            )

        for (start, end), placeholder in zip(group_spans, frame_placeholder_list):
            new_raw_msg = new_raw_msg.replace(f"__FRAME_{start}__", placeholder)
            for i in range(start + 1, end):
                new_raw_msg = new_raw_msg.replace(f"__FRAME_{i}__", "")
        return new_raw_msg

    def _process_frame_list(
        self, frame_list, max_slice_nums=1, scale_resolution=448,
        num_threads=5, raw_msg=None, video_profile="simplex",
    ):
        """
        处理帧列表，支持多线程并行处理
        
        Args:
            frame_list: 帧数据列表，每个 frame 可以是字典格式（包含 'frame' 和可选的 'max_slice_nums'）或直接的数据
            max_slice_nums: 默认最大切片数（当 frame 中没有指定时使用）
            scale_resolution: 缩放分辨率
            num_threads: 并行处理的线程数，默认10
            
        Returns:
            tuple: (处理后的图像列表, grid_list, frame_placeholder_list)
                   - 图像列表：每帧包含 [source_image, patch1, patch2, ...] 展平后的列表
                   - grid_list: 每帧的切片网格列表 [(cols, rows), ...]，无切片的帧为 None
                   - frame_placeholder_list: 每帧对应的动态 placeholder
        """
        if not frame_list:
            raise ValueError("Frame list is empty")

        if self.model_type == "qwen35_native":
            return self._process_frame_list_qwen35(
                frame_list, raw_msg=raw_msg, video_profile=video_profile
            )
        
        processed_images = []
        grid_list = []  # 记录每帧的 grid
        frame_placeholder_list = []
        
        # 定义单帧处理函数
        def process_single_frame(frame):
            """处理单个帧，返回 (images_list, best_grid, frame_placeholder)"""
            # 处理两种数据格式：字典格式和直接的bytes格式
            if isinstance(frame, dict):
                # 如果是字典格式，提取frame字段和max_slice_nums
                frame_content = frame.get("frame", None)
                frame_max_slice_nums = frame.get("max_slice_nums", max_slice_nums)
            else:
                # 其他格式直接使用，使用默认的 max_slice_nums
                frame_content = frame
                frame_max_slice_nums = max_slice_nums
            
            if frame_content is not None:
                image = self._process_frame(frame_content)
                if image:
                    # 这里直接按 merger 的真实 patch 粒度切图，避免上游切出来的网格和下游 merge 规则不一致。
                    slice_patch_size = self.patch_size * self.vision_patch_multiple
                    source_image, patches, best_grid = slice_image_new(
                        image,
                        max_slice_nums=frame_max_slice_nums,
                        scale_resolution=scale_resolution,
                        patch_size=slice_patch_size,
                    )
                    # source/slice 的 placeholder 长度都改成按实际 resize 后尺寸动态计算。
                    source_visual_tokens = self._get_visual_tokens_for_image_size(
                        source_image.size
                    )
                    slice_visual_tokens = None
                    if len(patches) > 0:
                        slice_visual_tokens = self._get_visual_tokens_for_image_size(
                            patches[0][0].size
                        )
                    
                    # 收集该帧的所有图像：原图 + 切片
                    frame_images = [self.vision_transform(source_image)]
                    if len(patches) > 0:
                        for i in range(len(patches)):
                            for j in range(len(patches[0])):
                                frame_images.append(self.vision_transform(patches[i][j]))
                    # 每帧在这里就把最终 placeholder 算好，后面不再假设所有帧都是固定 64 token。
                    frame_placeholder = self._build_frame_placeholder(
                        best_grid,
                        source_visual_tokens,
                        slice_visual_tokens,
                    )
                    
                    return (frame_images, best_grid, frame_placeholder)
            raise ValueError(f"Frame processing failed, ds_name: {self._debug_ds_name}, sample_idx: {self._debug_sample_idx}")
        
        if num_threads > 1 and len(frame_list) > 1:
            with ThreadPoolExecutor(max_workers=min(num_threads, len(frame_list))) as executor:
                # 使用map保证顺序 - executor.map保证结果顺序与输入顺序一致
                results = list(executor.map(process_single_frame, frame_list))
                
                # 检查是否有失败（如果需要全成功或全失败）
                if None in results:
                    raise ValueError(f"Frame processing failed: {results.count(None)} frames failed")
                
                # 展平结果并记录 grid
                for frame_images, best_grid, frame_placeholder in results:
                    processed_images.extend(frame_images)
                    grid_list.append(best_grid)
                    frame_placeholder_list.append(frame_placeholder)
        else:
            # 单线程处理（num_threads=1 或帧数太少）
            for frame in frame_list:
                result = process_single_frame(frame)
                if result is None:
                    raise ValueError(f"Frame processing failed at index {len(processed_images)}")
                frame_images, best_grid, frame_placeholder = result
                processed_images.extend(frame_images)
                grid_list.append(best_grid)
                frame_placeholder_list.append(frame_placeholder)
        
        return processed_images, grid_list, frame_placeholder_list
    
    def _process_frame_list_qwen35(
        self, frame_list, raw_msg=None, video_profile="simplex"
    ):
        """Qwen3.5: smart_resize; group by temporal_patch_size into Conv3d.

        If ``raw_msg`` has ``<unit>``: merge consecutive <image> only inside units.
        Data line: a short final group repeats the last frame in pixel space
        (see ``preprocess_qwen35_video_frames``); a singleton group uses the image path.
        Label line: no fake <image> inserted, one placeholder per group.
        """
        # Omni calls this after sampling and dropping unused tail markers.
        # Count real selected frames before temporal padding; never truncate.
        frame_limit = getattr(self, "max_omni_simplex_frame_nums", 0)
        if (video_profile == "simplex" and raw_msg is None
                and frame_limit > 0 and len(frame_list) > frame_limit):
            self._filter_qwen35_source_row(
                "video_frame_limit_exceeded",
                detail=f"sampled_frames={len(frame_list)}, max_frames={frame_limit}",
            )
        pil_frames = []
        for frame in frame_list:
            if isinstance(frame, dict):
                frame_content = frame.get("frame", None)
            else:
                frame_content = frame
            if frame_content is None:
                raise ValueError(
                    f"Frame content is None, ds_name: {self._debug_ds_name}, "
                    f"sample_idx: {self._debug_sample_idx}"
                )
            image = self._process_frame(frame_content)
            if image is None:
                raise ValueError(
                    f"Frame decode failed, ds_name: {self._debug_ds_name}, "
                    f"sample_idx: {self._debug_sample_idx}"
                )
            pil_frames.append(image)

        unit_group_sizes = None
        if raw_msg is not None:
            unit_group_sizes = plan_unit_temporal_group_sizes(
                raw_msg, QWEN35_TEMPORAL_PATCH_SIZE
            )
        if unit_group_sizes is not None:
            if sum(unit_group_sizes) != len(pil_frames):
                raise ValueError(
                    f"unit image tags ({sum(unit_group_sizes)}) != frame_list "
                    f"({len(pil_frames)}), ds_name={self._debug_ds_name}"
                )
            pixel_values_list, _tgt_sizes, n_tokens_list = (
                preprocess_qwen35_frames_by_groups(
                    pil_frames, unit_group_sizes, video_profile=video_profile
                )
            )
        else:
            pixel_values_list, _tgt_sizes, n_tokens_list = preprocess_qwen35_frames(
                pil_frames,
                video_profile=video_profile,
                # A frame_list is a video request even when sampling retained
                # only one physical frame. Its visual plan uses video geometry.
                force_video=raw_msg is None,
            )
        grid_list = [None] * len(pixel_values_list)
        frame_placeholder_list = [
            get_image_placeholder(self.tokenizer, n_tokens, use_im_start_end=True)
            for n_tokens in n_tokens_list
        ]
        return pixel_values_list, grid_list, frame_placeholder_list

    def _qwen35_omni_step_sec(self, original_frame_len, placeholder_len, step_sec):
        """Scale step_sec after temporal grouping to keep audio/video time axis aligned."""
        if original_frame_len <= 0 or placeholder_len <= 0:
            return step_sec
        if placeholder_len == original_frame_len:
            return step_sec
        return step_sec * (original_frame_len / placeholder_len)

    def _add_hd_slice_to_duplex_frames(self, frame_list, remaining_tokens, fps=1.0):
        """
        为双工数据的帧动态添加 HD slice
        
        Args:
            frame_list: 原始帧列表
            remaining_tokens: 剩余可用的 token 数量
            fps: 帧率，1.0 表示 1fps，2.0 表示 2fps（stack 模式）
            
        Returns:
            list: 带有 max_slice_nums 字段的帧列表
        """
        # 每个 2-slice 增加的 token 数：1 个额外的 image_placeholder（64 unk + 标签）
        # slice 格式：<slice><image>...</image><image>...</image></slice>
        # 约 128 个 token（64*2 unk + slice 标签）
        TOKENS_PER_HD_SLICE = 128
        
        # 计算可以添加多少个 HD 帧
        max_hd_frames = max(0, remaining_tokens // TOKENS_PER_HD_SLICE)
        
        if max_hd_frames == 0:
            # 没有剩余空间，返回原始帧
            return self._add_slice_info_to_frames_duplex(frame_list, max_slice_nums=1)
        
        # 确定哪些帧可以被选中
        if fps >= 2.0:
            # 2fps (stack) 模式：只有偶数索引帧（ori 帧）可以被选中
            candidate_indices = [i for i in range(len(frame_list)) if i % 2 == 0]
        else:
            # 1fps 模式：所有帧都可以被选中
            candidate_indices = list(range(len(frame_list)))
        
        # 随机选择要添加 HD 的帧（不超过可用数量和候选帧数量）
        num_hd_frames = min(max_hd_frames, len(candidate_indices))
        hd_indices = set(random.sample(candidate_indices, num_hd_frames))
        
        # 为帧添加 max_slice_nums 字段
        frames_with_slice = []
        for i, frame in enumerate(frame_list):
            max_slice_nums = 2 if i in hd_indices else 1
            if isinstance(frame, dict):
                frame_copy = frame.copy()
                frame_copy['max_slice_nums'] = max_slice_nums
                frames_with_slice.append(frame_copy)
            else:
                frames_with_slice.append({'frame': frame, 'max_slice_nums': max_slice_nums})
        
        return frames_with_slice
    
    def _add_slice_info_to_frames_duplex(self, frame_list, max_slice_nums=1):
        """为双工数据帧添加 max_slice_nums 字段（统一值）"""
        frames_with_slice = []
        for frame in frame_list:
            if isinstance(frame, dict):
                frame_copy = frame.copy()
                frame_copy['max_slice_nums'] = max_slice_nums
                frames_with_slice.append(frame_copy)
            else:
                frames_with_slice.append({'frame': frame, 'max_slice_nums': max_slice_nums})
        return frames_with_slice
    
    def _collect_frame_stats(
        self,
        images: list,
        tgt_sizes: list,
        conversations: list,
        duplex_frame_info: dict = None,
    ) -> dict:
        """
        收集帧处理的统计信息
        
        Args:
            images: 处理后的图像列表
            tgt_sizes: 目标尺寸列表
            conversations: 对话数据
            duplex_frame_info: 双工帧信息
            
        Returns:
            统计信息字典
        """
        stats = {}
        
        # 总图像数
        stats['num_images'] = len(images) if images else 0
        
        # 是否双工
        is_duplex = conversations[1].get("duplex", False) if len(conversations) > 1 else False
        stats['is_duplex'] = is_duplex
        
        # 从 duplex_frame_info 获取帧信息
        if duplex_frame_info:
            stats['num_frames'] = len(duplex_frame_info.get('frame_list', []))
            stats['fps'] = duplex_frame_info.get('fps', 1.0)
            stats['hd_slice_enabled'] = duplex_frame_info.get('enable_hd_slice', False)
        else:
            # 非双工数据，尝试从 tgt_sizes 推断
            stats['num_frames'] = 0
            stats['fps'] = 1.0
            stats['hd_slice_enabled'] = False
        
        # 计算 HD slice 统计
        # tgt_sizes 中，原图通常是 [H, W]，切片也是 [h, w]
        # 如果图像数 > 帧数，说明有切片
        if tgt_sizes and stats['num_frames'] > 0:
            # 估算每帧的图像数
            images_per_frame = len(tgt_sizes) / stats['num_frames'] if stats['num_frames'] > 0 else 1
            
            # 如果平均每帧超过1张图，说明有 HD slice
            if images_per_frame > 1:
                stats['num_hd_slices'] = len(tgt_sizes) - stats['num_frames']
                stats['avg_images_per_frame'] = round(images_per_frame, 2)
            else:
                stats['num_hd_slices'] = 0
                stats['avg_images_per_frame'] = 1.0
        else:
            stats['num_hd_slices'] = 0
            stats['avg_images_per_frame'] = 1.0
        
        # 尝试获取 step_sec
        try:
            if conversations and len(conversations) > 0:
                msg_content = conversations[0].get("msg", {})
                if isinstance(msg_content, dict):
                    content = msg_content.get("content", {})
                    if isinstance(content, dict):
                        stats['step_sec'] = content.get("step_sec")
        except Exception:
            pass
        
        return stats
    
    def _process_frame(self, frame_data: Union[str, Image.Image, "torch.Tensor", np.ndarray]) -> Optional[Image.Image]:
        """
        Processes a single frame, which can be a PIL Image, base64 string, torch tensor, or numpy array.
        Returns a PIL Image object, or None if processing fails.
        """
        image = None
        if isinstance(frame_data, str):
            # It's a base64 string, decode it
            try:
                decoded_bytes = base64.b64decode(frame_data)
                image = Image.open(io.BytesIO(decoded_bytes))
            except Exception as e:
                logger.warning(f"Failed to decode base64 image: {e}")
                return None
        elif isinstance(frame_data, Image.Image):
            # It's already a PIL image
            image = frame_data
        elif isinstance(frame_data, torch.Tensor):
            # It's a torch tensor
            # 假设 tensor 形状是 (C, H, W) 且值域在 [0, 1]
            try:
                # 转换为 numpy array
                arr = frame_data.cpu().numpy()
                
                # 处理形状
                if arr.ndim == 3:
                    if arr.shape[0] in [1, 3, 4]:  # (C, H, W)
                        arr = np.transpose(arr, (1, 2, 0))  # -> (H, W, C)
                    # 如果已经是 (H, W, C) 就不变
                elif arr.ndim == 2:  # (H, W) 灰度图
                    arr = arr[:, :, np.newaxis]  # -> (H, W, 1)
                
                # 处理值域
                if arr.max() <= 1.0:
                    arr = (arr * 255).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8)
                
                # 转换为 PIL Image
                if arr.shape[2] == 1:
                    # 灰度图
                    image = Image.fromarray(arr.squeeze(2), mode='L')
                else:
                    image = Image.fromarray(arr)
            except Exception as e:
                logger.warning(f"Failed to convert tensor to image: {e}")
                return None
        elif isinstance(frame_data, bytes):
            # It's raw image bytes
            try:
                image = Image.open(io.BytesIO(frame_data))
            except Exception as e:
                logger.warning(f"Failed to load image from bytes: {e}")
                return None
        else:
            # Unknown format, log and skip
            logger.warning(f"Unknown frame data type: {type(frame_data)}")
            return None
        
        if self.is_qwen35_native and image.mode == "RGB":
            image.load()
            return image
        return image.convert("RGB")

    def _build_transform(self):
        pass
        # return tfm.Compose([
        #     tfm.GlobalVolumeNorm(prob=1.0, db=("const", -20)),
        #     tfm.SpectralDenoising(prob=1.0)
        # ])

    def _build_streaming_mask(self, tts_tokens_len):
        # tts_sequence_full_length = (
        #     1
        #     + self.num_spk_embs * self.use_spk_emb
        #     + self.streaming_text_reserved_len
        #     + 1
        # )
        # streaming_attention_mask = torch.zeros(
        #     tts_sequence_full_length, dtype=torch.int8
        # )
        # streaming_attention_mask[0 : 1 + 1 + tts_tokens_len + 1] = 1 # seq_bos, spk_emb, text, text eos
        # streaming_attention_mask[-1] = 1
        # return streaming_attention_mask
        raise NotImplementedError("Streaming mask is not implemented for MiniCPMTTS")
        return

    def _prepare_tts_text(self, text):
        tts_tokens = self.processor.tts_processor.text_tokenizer.encode(
            text, add_special_tokens=False
        )
        tts_tokens_len = len(tts_tokens)
        # if self.streaming:
        #     if tts_tokens_len < self.streaming_text_reserved_len:
        #         num_pad_tokens = self.streaming_text_reserved_len - tts_tokens_len

        #         pad_str = "[Etts]" + "[PAD]" * (num_pad_tokens - 1)
        #     else:
        #         if (
        #             tts_tokens_len > self.streaming_text_reserved_len * 1.1
        #             and self.skip_tts_overlength
        #         ):
        #             return "", 0
        #         tts_tokens = tts_tokens[0 : self.streaming_text_reserved_len]
        #         tts_tokens_len = len(tts_tokens)

        #         text = self.processor.tts_processor.text_tokenizer.decode(
        #             tts_tokens, add_special_tokens=False
        #         )
        #         pad_str = ""

        # else:
        # pad_str = ""
        
        # if self.use_spk_emb:
        #     spk_emb_placeholder_tts = "[spk_emb]" * self.num_spk_embs
        # else:
        #     spk_emb_placeholder_tts = ""

        # new_text_tts = f"[Stts]{spk_emb_placeholder_tts}{text}{pad_str}[Ptts]"
        
        return text, tts_tokens_len
    
    def get_ctc_result(self, audio_bytes, text):
        """
        使用 SenseVoice 强制对齐 + CTC-DP 对齐（assign_punc_to_ctc_char_v2 + ctc_align）
        将原始文本对齐到带时间戳的 CTC 结果，返回:
            [{'start': float, 'end': float, 'text': str}, ...]
        其中 text 与原始文本严格对齐（含标点），用于后续 align_ctc_to_tokens。
        """
        # 1. 统一到 16k 单声道 WAV bytes
        original_audio_buffer = io.BytesIO(audio_bytes)
        # 版本无关的 soundfile+soxr，而非随 env 漂移的 librosa 重采样器。
        audio_np, sr = _omni_load_resample(original_audio_buffer, 16000, omni=getattr(self, "use_qwen_omni_tokens", False))
        original_audio_buffer.close()

        transformed_audio_buffer = io.BytesIO()
        sf.write(transformed_audio_buffer, audio_np, 16000, format="WAV")
        transformed_audio_buffer.seek(0)
        audio_bytes_16k = transformed_audio_buffer.read()
        transformed_audio_buffer.close()

        # 去除 text 开头空格，和离线流程保持一致
        text = text.lstrip()

        # 2. 调用 SenseVoice 段级对齐，拿到 forced_align + metadata
        align_input = TextAlignSegmentInput(audio_bytes=audio_bytes_16k, text=text)
        result = self.ctc(align_input)
        content = result.content
        print("result", result)

        if content is None or content.forced_align.content is None:
            print("content is None or forced_align missing")
            return []

        metadata = content.metadata
        forced_align_content = content.forced_align.content

        # 3. 构造 CTC token 序列（带起止时间）——对应 assign_punc_to_ctc_char_v2.py:145-156
        result_dict = forced_align_content.result_dict  # {frame_idx: char}
        n_frames = metadata.n_frames
        second_per_frame = float(metadata.second_per_frame)

        # 注意：result_dict 的插入顺序已经是时间顺序，这里保持原顺序
        ctc_chars = []
        ks = list(result_dict.keys())
        for local_idx, (k, v) in enumerate(result_dict.items()):
            start_time = float(k) * second_per_frame
            if local_idx != len(ks) - 1:
                end_frame = float(ks[local_idx + 1])
            else:
                end_frame = float(n_frames)
            end_time = end_frame * second_per_frame
            ctc_chars.append(
                {
                    "char": v,
                    "start": start_time,
                    "end": end_time,
                }
            )

        if not ctc_chars:
            logger.warning("get_ctc_result: empty ctc_chars from forced_align")
            return []

        # 4. 调用 DP 对齐，将 CTC token 严格对齐到带标点文本 —— 对应 ctc_align.align_tokens_to_asr
        asr_with_punc_orig = (text or "").strip(" ")
        asr_for_dp = asr_with_punc_orig.lower()

        dp_tokens = [
            {
                "char": (t["char"].lower() if isinstance(t["char"], str) else str(t["char"])),
                "start": t["start"],
                "end": t["end"],
            }
            for t in ctc_chars
        ]

        dp_res = align_tokens_to_asr(
            asr_text=asr_for_dp,
            ctc_tokens=dp_tokens,
            max_insert=2,
            delete_cost=1,
        )

        # 5. 根据 DP 结果重建“保留”的 CTC token，并用原始 ASR 文本片段替换 char
        new_ctc_chars = []
        for rec in dp_res.get("aligned", []) or []:
            if rec.get("action") != "match":
                continue
            ts = rec.get("text_start")
            te = rec.get("text_end")
            if not (isinstance(ts, int) and isinstance(te, int)):
                continue
            span_text = asr_with_punc_orig[ts:te]
            new_ctc_chars.append(
                {
                    "char": span_text,
                    "start": rec.get("start"),
                    "end": rec.get("end"),
                }
            )

        # 校验重建文本是否与原始文本一致（严格约束）
        reconstructed = "".join(t.get("char", "") for t in new_ctc_chars)
        if reconstructed != asr_with_punc_orig:
            logger.warning(
                f"get_ctc_result DP reconstructed mismatch: `{reconstructed}` != `{asr_with_punc_orig}`"
            )
            return []

        # 6. 合并“纯标点”token 到前一个 token 上 —— 对应 assign_punc_to_ctc_char_v2.py 中的逻辑
        merged_ctc_chars = []
        for tok in new_ctc_chars:
            ch = tok.get("char", "")
            if merged_ctc_chars and ch in PUNCTUATION_TOKENS:
                merged_ctc_chars[-1]["char"] = merged_ctc_chars[-1]["char"] + ch
                merged_ctc_chars[-1]["end"] = tok.get("end", merged_ctc_chars[-1]["end"])
            else:
                merged_ctc_chars.append(tok)

        if not merged_ctc_chars:
            logger.warning("get_ctc_result: merged_ctc_chars is empty after DP alignment")
            return []

        # 7. 转换为 text_with_time 结构，供 align_ctc_to_tokens 使用
        text_with_time = []
        for tok in merged_ctc_chars:
            start = tok.get("start")
            end = tok.get("end")
            ch = tok.get("char", "")
            if start is None or end is None or not isinstance(ch, str) or ch == "":
                continue
            text_with_time.append(
                {
                    "start": float(start),
                    "end": float(end),
                    "text": ch,
                }
            )

        # 最终安全检查：拼接后的文本必须与原始文本一致
        if "".join(i["text"] for i in text_with_time) != asr_with_punc_orig:
            logger.warning(
                "get_ctc_result: final text_with_time concat mismatch with original text"
            )
            return []

        return text_with_time
    
    def align_ctc_to_tokens(self, text, ctc_result, tokenizer):
        """
        【重构后的新方案】以LLM tokenizer为准，把CTC时间戳对齐到每个token上
        
        思路：
        1. 先用tokenizer整体encode文本，得到token列表
        2. 把CTC结果按字符展开，每个字符有对应的时间
        3. 按字符位置把时间映射到每个token上
        
        Args:
            text: 原始文本
            ctc_result: CTC对齐结果 [{'start': float, 'end': float, 'text': str}, ...]
            tokenizer: LLM tokenizer
        
        Returns:
            token_times: [{'text': str, 'start': float, 'end': float}, ...] 每个token对应的时间区间
            如果对齐失败返回 None
        """
        if not ctc_result:
            return None
        
        # Step 1: 整体encode，得到token列表
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            return None
        
        # Step 2: 把CTC结果按字符展开，构建字符级时间映射
        # 每个字符有对应的时间区间
        char_times = []  # [(char, start, end), ...]
        for ctc_item in ctc_result:
            ctc_text = ctc_item['text']
            ctc_start = ctc_item['start']
            ctc_end = ctc_item['end']
            
            if not ctc_text:
                continue
            
            # 按字符数均分CTC片段的时间
            char_count = len(ctc_text)
            time_per_char = (ctc_end - ctc_start) / char_count if char_count > 0 else 0
            
            for i, char in enumerate(ctc_text):
                char_start = ctc_start + i * time_per_char
                char_end = ctc_start + (i + 1) * time_per_char
                char_times.append((char, char_start, char_end))
        
        if not char_times:
            return None
        
        # Step 3: 把字符时间映射到token上
        # 需要知道每个token对应原文中的哪些字符
        token_times = []
        char_idx = 0
        cumulative_text = ""
        
        for token_id in token_ids:
            # 解码单个token得到文本
            token_text = tokenizer.decode([token_id], skip_special_tokens=False)
            
            # 计算这个token在原文中对应多少个字符
            # 通过累加对比来确定
            old_len = len(cumulative_text)
            cumulative_text = tokenizer.decode(token_ids[:len(token_times) + 1], skip_special_tokens=False)
            token_char_count = len(cumulative_text) - old_len
            
            # 获取这个token的时间区间
            if char_idx < len(char_times):
                token_start = char_times[char_idx][1]
                
                # 消耗对应数量的字符
                chars_to_consume = token_char_count
                while chars_to_consume > 0 and char_idx < len(char_times):
                    char_idx += 1
                    chars_to_consume -= 1
                
                token_end = char_times[min(char_idx, len(char_times)) - 1][2] if char_idx > 0 else token_start
            else:
                # 没有更多CTC数据，使用上一个的结束时间
                token_start = token_times[-1]['end'] if token_times else 0
                token_end = token_start
            
            token_times.append({
                'text': token_text,
                'start': token_start,
                'end': token_end
            })
        
        return token_times
    
    def _prepare_interleaved_tts_text_v2(self, token_times, duration):
        """
        【重构后的简化版本】按token数分chunk
        
        每个token_times元素就是1个token，直接按chunk_size切片即可
        
        Args:
            token_times: [{'text': str, 'start': float, 'end': float}, ...] 每个token的时间
            duration: 音频总时长
        
        Returns:
            split_text: [[token_texts], ...] 每个chunk的token文本列表
            split_time: [end_time, ...] 每个chunk的结束时间（相对于总时长的比例）
            split_lens: [num_tokens, ...] 每个chunk的token数
        """
        if not token_times:
            return [], [], []
        
        split_text = []
        split_time = []
        split_lens = []
        
        chunk_size = self.interleaved_chunk_size
        total_tokens = len(token_times)
        
        # 直接按chunk_size切片，每个token就是1个单位
        last_end_time = 0.0  # 跟踪上一个 end_time，确保严格递增
        
        for i in range(0, total_tokens, chunk_size):
            chunk = token_times[i:i + chunk_size]
            is_final_chunk = (i + chunk_size >= total_tokens)
            
            # 提取文本
            texts = [t['text'] for t in chunk]
            
            # 计算结束时间
            if is_final_chunk:
                # 最后一个chunk强制使用1.0，确保音频完整
                end_time = 1.0
            elif len(chunk) > self.prelook:
                end_time = chunk[-(1 + self.prelook)]['end'] / duration
            else:
                end_time = chunk[-1]['end'] / duration
            
            # 检测异常数据：end_time > 1.0 或不递增，直接放弃该样本
            if end_time > 1.0 + 1e-6:
                logger.warning(f"[BAD_SPLIT_TIMES] end_time > 1.0: {end_time}, duration={duration}, chunk_end={chunk[-(1 + self.prelook)]['end'] if len(chunk) > self.prelook else chunk[-1]['end']}, returning empty")
                return [], [], []
            
            if end_time <= last_end_time and not is_final_chunk:
                logger.warning(f"[BAD_SPLIT_TIMES] end_time not increasing: end_time={end_time}, last_end_time={last_end_time}, duration={duration}, returning empty")
                return [], [], []
            
            last_end_time = end_time
            
            split_text.append(texts)
            split_time.append(end_time)
            split_lens.append(len(chunk))
        
        return split_text, split_time, split_lens

    def _process_omni_turn_conversations(self, conversations):
        messages = []
        llm_audios = []
        tts_audios = []
        tts_texts = []
        streaming_tts_text_masks = []
        images = []
        split_times = []
        split_lens = []
        qwen35_omni_plans = []
        _omni_request_index = 0

        for msg in conversations:
            cur_msgs = []
            _omni_pending = []
            flag = False
            # Cache the exact waveform used by the processor. Omni frame-list
            # placeholders and audio features must use this same duration;
            # exported metadata timestamps are not guaranteed to match it.
            _msg_audio_waveforms = {}
            _msg_audio_token_counts = []
            _omni_frame_allocations = {}
            if msg["role"] == "user":
                for _content_idx, _content in enumerate(msg["content"]):
                    if _content.get("audio_buffer", None) is not None:
                        _msg_audio_waveforms[_content_idx] = []
                        for _audio_bytes in slice_audio_per_window(
                            _content["audio_buffer"], window_duration=30
                        ):
                            _waveform = self._process_audio(
                                _audio_bytes,
                                self.llm_sample_rate,
                                need_trim=True,
                            )
                            _msg_audio_waveforms[_content_idx].append(_waveform)
                            if getattr(self, "_qwen_audio_token_count_from_waveform", None):
                                _msg_audio_token_counts.append(
                                    self._qwen_audio_token_count_from_waveform(_waveform)
                                )
                if getattr(self, "_qwen_audio_formula", False) and _msg_audio_token_counts:
                    _frame_specs = [
                        (_content_idx, _content)
                        for _content_idx, _content in enumerate(msg["content"])
                        if "frame_list" in _content and _content.get("frame_list")
                    ]
                    if _frame_specs:
                        _msg_start = float(msg.get("start", 0.0) or 0.0)
                        _total_audio_tokens = sum(_msg_audio_token_counts)
                        _weights = [
                            _omni_frame_weight(_content)
                            for _, _content in _frame_specs
                        ]
                        _token_allocations = _allocate_integer_budget(
                            _total_audio_tokens, _weights
                        )
                        _msg_end = msg.get("end")
                        try:
                            _msg_end = float(_msg_end)
                        except (TypeError, ValueError):
                            _msg_end = None
                        if _msg_end is None or _msg_end <= _msg_start:
                            _msg_end = _msg_start + sum(
                                len(_waveform)
                                for _waveforms in _msg_audio_waveforms.values()
                                for _waveform in _waveforms
                            ) / self.llm_sample_rate

                        _all_explicit_bounds = True
                        _explicit_bounds = []
                        for _, _content in _frame_specs:
                            _content_start = _content.get(
                                "start", _content.get("start_time")
                            )
                            _content_end = _content.get(
                                "end", _content.get("end_time")
                            )
                            try:
                                _content_start = float(_content_start)
                                _content_end = float(_content_end)
                            except (TypeError, ValueError):
                                _all_explicit_bounds = False
                                break
                            if _content_end <= _content_start:
                                _all_explicit_bounds = False
                                break
                            _explicit_bounds.append((_content_start, _content_end))

                        if _all_explicit_bounds:
                            _intervals = _explicit_bounds
                        else:
                            _weight_sum = sum(_weights) or float(len(_weights))
                            _intervals = []
                            _cursor = _msg_start
                            _duration = max(_msg_end - _msg_start, 0.0)
                            for _weight in _weights:
                                _portion = _duration * _weight / _weight_sum
                                _intervals.append((_cursor, _cursor + _portion))
                                _cursor += _portion

                        for (_content_idx, _), _token_count, (_interval_start, _interval_end) in zip(
                            _frame_specs, _token_allocations, _intervals
                        ):
                            _omni_frame_allocations[_content_idx] = (
                                int(_token_count),
                                float(_interval_start),
                                float(_interval_end),
                            )
            if msg["role"] in ["system"]:
                for content in msg["content"]:
                    if content.get("text", ""):
                        cur_msgs.append(content["text"])
                    if content.get("audio_buffer", None) is not None:
                        audio_waveform = self._process_audio(
                            content["audio_buffer"],
                            self.llm_sample_rate,
                            need_trim=True,
                        )
                        if getattr(self, "_qwen_audio_placeholder_for_waveform", None):
                            audio_placeholder = self._qwen_audio_placeholder_for_waveform(
                                audio_waveform, self.insert_listen_speak
                            )
                        else:
                            audio_placeholder = self.get_audio_placeholder(
                                audio_waveform.shape[0], self.insert_listen_speak
                            )
                        cur_msgs.append(audio_placeholder)
                        llm_audios.append(audio_waveform)

            elif msg["role"] in ["user"]:
                for _content_idx, content in enumerate(msg["content"]):

                    if "frame_list" in content:

                        start_time, end_time, frame_list, image_fps = (
                            msg["start"],
                            msg["end"],
                            content["frame_list"],
                            content["fps"]
                        )
                        
                        # 帧堆叠逻辑迁移至 packer 处理
                            
                        if len(frame_list) > 0:
                            # step_sec 由 packer.py 设置，如果没有则默认 1.0
                            step_sec = content.get('step_sec', 1.0)
                            
                            # 先处理帧，获取每帧的 grid_list
                            # max_slice_nums 现在在每个 frame 里，默认值为 1
                            _is_native = getattr(self, "is_qwen35_native", False)
                            if not _is_native:
                                processed_frames, grid_list, frame_placeholder_list = self._process_frame_list(
                                    frame_list, max_slice_nums=1, scale_resolution=448,
                                    num_threads=self.frame_process_threads,
                                )
                                images.extend(processed_frames)

                            # omni 这里直接复用每帧预计算好的 placeholder，避免再次按固定 query_num 重建。
                            if _is_native:
                                from multimodal_common.utils.qwen35_visual_plan import (
                                    qwen35_video_marker as _mk,
                                )
                                _markers = [
                                    _mk(_omni_request_index, _i)
                                    for _i in range(len(frame_list))
                                ]
                                _omni_request_index += 1
                                effective_placeholders = _markers
                                effective_grid_list = [None] * len(_markers)
                            else:
                                effective_placeholders = frame_placeholder_list
                                effective_grid_list = grid_list
                            effective_frame_len = len(effective_placeholders)
                            effective_step_sec = self._qwen35_omni_step_sec(
                                len(frame_list), effective_frame_len, step_sec
                            )
                            _omni_audio_samples = None
                            _omni_audio_token_count = None
                            _omni_interval = None
                            if getattr(self, "_qwen_audio_formula", False) and _msg_audio_token_counts:
                                _omni_audio_token_count, _interval_start, _interval_end = (
                                    _omni_frame_allocations.get(
                                        _content_idx,
                                        (sum(_msg_audio_token_counts), start_time, end_time),
                                    )
                                )
                                _omni_interval = (_interval_start, _interval_end)
                                start_time, _omni_end_time = _omni_interval
                            else:
                                _omni_end_time = end_time
                            omni_placeholder = self.get_omni_placeholder(
                                start_time, _omni_end_time, effective_frame_len,
                                step_sec=effective_step_sec,
                                audio_fps=10,
                                drop_tail=True,
                                grid_list=effective_grid_list,
                                frame_placeholder_list=effective_placeholders,
                                audio_lens_samples=_omni_audio_samples,
                                audio_token_count=_omni_audio_token_count,
                            )
                            if os.environ.get("OMNI_DEBUG_QWEN_ALIGN", "0") == "1":
                                logger.warning(
                                    "[huanyu] omni placeholder inputs: "
                                    f"ds={getattr(self, '_debug_ds_name', None)}, "
                                f"waveforms={sum(len(v) for v in _msg_audio_waveforms.values())}, "
                                f"samples={_omni_audio_samples}, "
                                f"token_count={_omni_audio_token_count}, "
                                    f"marker_pads={omni_placeholder.count(AUDIO_PAD)}"
                                )
                            if _is_native:
                                _keep = [
                                    _i for _i, _m in enumerate(_markers)
                                    if _m in omni_placeholder
                                ]
                                if _keep:
                                    _kept_frames = [frame_list[_i] for _i in _keep]
                                    _kept_pixels, _, _kept_holders = self._process_frame_list(
                                        _kept_frames, max_slice_nums=1, scale_resolution=448,
                                        num_threads=self.frame_process_threads,
                                    )
                                    _plan = self._qwen35_native_video_plan(
                                        _kept_frames, _kept_pixels, _kept_holders,
                                        content, getattr(self, "_debug_ds_name", None),
                                        label="omni",
                                    )
                                    images.extend(_kept_pixels)
                                    _omni_pending.append(
                                        (_plan, [_markers[_i] for _i in _keep])
                                    )
                                else:
                                    _omni_pending.append((None, _markers))
                            cur_msgs.append(omni_placeholder)

                    if content.get("text", ""):
                        cur_msgs.append(content["text"])
                    if content.get("audio_buffer", None) is not None:
                        # 根据 start_time 和 end_time 精确切片音频
                        start_time, end_time = msg.get("start", 0), msg.get("end", None)
                        
                        # if end_time is not None and start_time < end_time:
                        #     # 计算期望的音频长度
                        #     expected_duration = end_time - start_time
                            
                        #     try:
                        #         from modelbest_audio_dataset.utils.audio import get_audio_duration, slice_audio_bytes
                        #         actual_duration = get_audio_duration(content["audio_buffer"])
                                
                        #         # 如果实际长度比期望长度多（比如多0.1s），进行精确切片
                        #         if actual_duration > expected_duration + 0.01:  # 允许0.01s的小误差
                        #             # 从音频开头切片到期望长度
                        #             aligned_audio = slice_audio_bytes(content["audio_buffer"], 0.0, expected_duration)
                                    
                        #             # 验证切片后的长度
                        #             aligned_duration = get_audio_duration(aligned_audio)
                        #             logger.debug(f"Audio alignment: expected={expected_duration:.3f}s, original={actual_duration:.3f}s, aligned={aligned_duration:.3f}s")
                                    
                        #             target_audio = aligned_audio
                        #         else:
                        #             target_audio = content["audio_buffer"]
                                    
                        #     except Exception as e:
                        #         logger.warning(f"Audio duration alignment failed: {e}, using original audio")
                        #         target_audio = content["audio_buffer"]
                        # else:
                        target_audio = content["audio_buffer"]
                        
                        audio_bytes_list = slice_audio_per_window(target_audio, window_duration=30)
                        for audio_bytes in audio_bytes_list:
                            audio_waveform = self._process_audio(
                                audio_bytes,
                                self.llm_sample_rate,
                                need_trim=True,
                            )
                            llm_audios.append(audio_waveform)

            elif msg["role"] == "assistant":
                flag = True
                for content in msg["content"]:  # 处理需要 TTS 的情况
                    if 'frame_list' in content:
                        continue
                    elif content.get("text", ""):
                        asr_response = self.get_omni_response(
                            content["text"], tts_response=False
                        )
                        cur_msgs.append(asr_response)
            # if flag == False:
            #     exit()
            _content_text = "\n".join(cur_msgs)
            for _plan, _markers in _omni_pending:
                _content_text = _qwen35_splice_plan_into_markers(
                    _content_text, _plan, _markers, label="omni",
                )
                qwen35_omni_plans.append(_plan)
            messages.append({"role": msg["role"], "content": _content_text})

        return messages, llm_audios, tts_audios, tts_texts, streaming_tts_text_masks, images, [], [], qwen35_omni_plans
    
    def _process_audio_turn_conversations(self, conversations, ds_name):
        """
        处理对话记录，生成文本消息和处理后的音频数据。

        Args:
            conversations (list): 对话记录列表，每个元素是字典，包含 "role" 和 "content" 字段。
            ds_name (str): 数据集名称，用于判断音频处理方式。

        Returns:
            tuple: 返回一个元组，包含
                - messages: 处理后的文本消息列表，每个元素为字典 { "role": ..., "content": ... }
                - llm_audios: 处理后的 llm 音频数据列表
                - tts_audios: 处理后的 tts 音频数据列表（torch tensor 格式）
                - tts_texts: 对应 tts 文本列表
                - streaming_tts_text_masks: tts 流式处理时生成的 attention mask 列表
        """
        messages = []
        llm_audios = []
        tts_audios = []
        tts_texts = []
        streaming_tts_text_masks = []
        images = []
        qwen35_simplex_plans = []
        all_split_times = []
        all_split_lens = []

        for msg in conversations:
            # import pdb; pdb.set_trace()
            cur_msgs = []
            if msg["role"] in ["system", "user"]:
                for content in msg["content"]:
                    if content.get("text", ""):
                        cur_msgs.append(content["text"])
                    if content.get("audio_buffer", None) is not None:
                        audio_waveform = self._process_audio(
                            content["audio_buffer"],
                            self.llm_sample_rate,
                            need_trim=True,
                        )
                        if getattr(self, "_qwen_audio_placeholder_for_waveform", None):
                            audio_placeholder = self._qwen_audio_placeholder_for_waveform(
                                audio_waveform,
                                self.insert_listen_speak,
                                ds_name=ds_name,
                            )
                        else:
                            audio_placeholder = self.get_audio_placeholder(
                                audio_waveform.shape[0],
                                self.insert_listen_speak,
                                ds_name=ds_name,
                            )
                        cur_msgs.append(audio_placeholder)
                        llm_audios.append(audio_waveform)

                    if content.get("frame_list", None) is not None:
                        frame_list = content.get("frame_list", None)
                        if len(frame_list) > 0:
                            processed_frames, _, frame_placeholder_list = self._process_frame_list(
                                frame_list,
                                max_slice_nums=1,
                                scale_resolution=448,
                                num_threads=self.frame_process_threads
                            )
                            if getattr(self, "is_qwen35_native", False):
                                _fragment, _plan = (
                                    self._qwen35_native_simplex_video_fragment(
                                        frame_list,
                                        processed_frames,
                                        frame_placeholder_list,
                                        content,
                                        ds_name,
                                    )
                                )
                                cur_msgs.append(_fragment)
                                qwen35_simplex_plans.append(_plan)
                            else:
                                # 普通 video 路径也改成直接拼动态 placeholder，而不是重复使用固定 image_placeholder。
                                cur_msgs.append("".join(frame_placeholder_list))
                            images.extend(processed_frames)

                messages.append({"role": msg["role"], "content": "\n".join(cur_msgs)})

            elif msg["role"] == "assistant":
                for content in msg["content"]:  # 处理需要 TTS 的情况
                    have_text = False
                    have_audio = False
                    if content.get("text", ""):
                        have_text = True
                    if content.get("audio_buffer", None) is not None:
                        if self.interleaved:
                            if content.get('text_with_time', None) is not None:  # 如果是interleaved模式，且有ctc对齐结果
                                have_audio = True
                            else:
                                # fix 11.10: previous version prevent data without ctc to enter training process.
                                have_audio = True # also allow data without ctc to enter training process.
                        else:
                            have_audio = True
                    if have_audio and have_text:
                        tts_text, tts_tokens_len = self._prepare_tts_text(
                            content["text"]
                        )
                        if tts_tokens_len == 0:
                            tts_response = self.get_omni_response(
                                content["text"], tts_response=False
                            )
                            cur_msgs.append(tts_response)
                            continue
                        # expected_len = (
                        #     1
                        #     + self.num_spk_embs * self.use_spk_emb
                        #     + self.streaming_text_reserved_len
                        #     + 1
                        # )
                        # actual_len = len(
                        #     self.processor.tts_processor.text_tokenizer.encode(
                        #         tts_text, add_special_tokens=False
                        #     )
                        # )
                        # if expected_len != actual_len:
                        #     logger.error(
                        #         f"tts_tokens_len: {tts_tokens_len}, len(tts_text): {actual_len}-----content: {content['text']} -> {tts_text}"
                        #     )
                        #     return None

                        audio_waveform, duration = self._process_audio(
                            content["audio_buffer"],
                            self.tts_sample_rate,
                            need_trim=False,
                        )

                        # 根据环境变量 RANDOM_SHIFT_S3 对 TTS 音频做随机裁剪
                        # 用法示例：
                        #   export RANDOM_SHIFT_S3=1    # 开启：从最前面随机裁掉 0~40ms
                        #   不设置或设为其他值        # 关闭

                        random_shift_env = os.environ.get("RANDOM_SHIFT_S3", None)
                        if random_shift_env == "1":
                            max_trim_ms = 40.0

                            # 在 [0, max_trim_ms] 之间随机采样一个裁剪量
                            trim_ms = random.uniform(0, max_trim_ms)
                            trim_samples = int(
                                round(trim_ms * 16000 / 1000.0)
                            )

                            if 0 < trim_samples < len(audio_waveform):
                                if random.random() < 0.001:
                                    print(f"s3 tokenizer random trim: trim_samples: {trim_samples}, trim_ms: {trim_ms:.2f}")
                                # 从最前面裁掉 trim_samples 个样本
                                audio_waveform = audio_waveform[trim_samples:]

                            # 按你的要求，这里不再修改 duration，保持不变

                        if self.interleaved:
                            # print("interleaved")
                            # print("----------------------")
                            has_ctc = content.get('text_with_time', content.get('ctc', None)) is not None
                            
                            if has_ctc or self.interleaved_online_ctc:
                                # fix 11.10: previous version is weired.
                                # aligned_text = content['text_with_time']
                                # fix 11.10: found text_with_time schema changed by wangtianran, unexpectedly.
                                # fix 11.10: append prefix_punc and suffix_punc to text in text_with_time.

                                if has_ctc:
                                    # print("has ctc!!")
                                    text_with_time = content.get('text_with_time', content.get('ctc', None))
                                    if self.is_qwen35_native:
                                        aligned_text = _copy_ctc_with_punctuation(text_with_time)
                                    else:
                                        if text_with_time is not None:
                                            for item in text_with_time:
                                                if "prefix_punc" in item and "suffix_punc" in item:
                                                    item["text"] = item["prefix_punc"] + item["text"] + item["suffix_punc"]
                                        aligned_text = text_with_time

                                else: # online ctc
                                    print("no ctc!!")
                                    print("text=", content["text"])
                                    if 'HT' in ds_name or 'ht' in ds_name:
                                        aligned_text = self.get_ctc_result(content["audio_buffer"], content["text"])
                                        print("no ctc, use online ctc")
                                        print("aligned_text", aligned_text)
                                    else:
                                        print("no ctc, skip online ctc")
                                        aligned_text = []
                                
                                # print("aligned_text", aligned_text)

                                # 【重构后】使用新的简化接口：直接把CTC时间戳映射到每个token上
                                ori_text = content["text"].replace("<|interrupt|>", "")  # 对齐时去掉 <|interrupt|>
                                if self.is_qwen35_native and aligned_text and "".join(
                                    str(_it.get("text", "")) for _it in aligned_text
                                ) != ori_text:
                                    logger.warning(
                                        "[ctc-export] CTC concat != encoded text, "
                                        "falling back to non-streaming split: ds=%s", ds_name)
                                    _record_audio_event("ctc_export_concat_mismatch",
                                                        source=ds_name or None)
                                    aligned_text = []
                                token_times = self.align_ctc_to_tokens(
                                    text=ori_text,
                                    ctc_result=aligned_text,
                                    tokenizer=self.processor.llm_processor.tokenizer
                                )
                                
                                if token_times is None:  # 对齐失败
                                    split_times = [1.0]
                                    full_num_tokens = len(self.tokenizer.encode(content['text'], add_special_tokens=False))
                                    split_lens = [full_num_tokens]
                                else:  # 正常对齐
                                    # 每X个token拼成一个chunk
                                    texts, split_times, split_lens = self._prepare_interleaved_tts_text_v2(token_times, duration)
                                    
                                    # 安全检查：split_times 必须满足以下条件
                                    # 1. 非空
                                    # 2. 所有值 <= 1.0 + epsilon
                                    # 3. 严格递增（每个值都大于前一个值）
                                    need_fallback = False
                                    reason = ""
                                    if not split_times:
                                        need_fallback = True
                                        reason = "split_times is empty (token_times may be empty)"
                                    elif any(t > 1.0 + 1e-2 for t in split_times):
                                        need_fallback = True
                                        reason = f"split_times contains value > 1.0: {split_times}"
                                    elif len(split_times) > 1 and not all(split_times[i] < split_times[i+1] for i in range(len(split_times)-1)):
                                        need_fallback = True
                                        reason = f"split_times is not strictly increasing: {split_times}"
                                    
                                    if need_fallback:
                                        logger.warning(f"interleaved tts: {reason}, content: {content['text'][:50]}..., fallback to non-interleaved schema, dataset_name: {ds_name}")
                                        split_times = [1.0]
                                        full_num_tokens = len(self.tokenizer.encode(content['text'], add_special_tokens=False))
                                        split_lens = [full_num_tokens]
                                        
                            else:
                                # fix 11.10: previous version is weired.
                                # now we allow data without ctc to enter training process, using special case to make it align with interleaved tts.
                                split_times = [1.0]
                                # fix 11.10: previous version is weired.
                                full_num_tokens = len(self.tokenizer.encode(content['text'], add_special_tokens=False))
                                split_lens = [full_num_tokens]
                                
                                # raise ValueError("Interleaved mode requires ctc alignment result")
                                # aligned_text = self.get_ctc_result(content["audio_buffer"], content["text"])
                            
                        else:
                            split_times = None
                            split_lens = None
                        
                        tts_response = self.get_omni_response(content['text'], tts_response=True)
                        cur_msgs.append(tts_response)
                        tts_audios.append(torch.from_numpy(audio_waveform))
                        tts_texts.append(tts_text)
                        all_split_times.append(split_times)
                        all_split_lens.append(split_lens)

                        # if self.streaming:
                        #     streaming_attention_mask = self._build_streaming_mask(
                        #         tts_tokens_len
                        #     )
                        #     streaming_tts_text_masks.append(streaming_attention_mask)
                    elif have_text:
                        asr_response = self.get_omni_response(
                            content["text"], tts_response=False
                        )
                        cur_msgs.append(asr_response)
                messages.append({"role": msg["role"], "content": "\n".join(cur_msgs)})
        if self.return_html:
            html = self.generate_html(conversations, ds_name)
            # 保存html到文件
            # import time
            header = f"{time.strftime('%Y%m%d_%H%M%S')}"
            if not os.path.exists("./output"):
                os.makedirs("./output")
            with open(f"./output/{header}.html", "w") as f:
                f.write(html)
        # import pdb; pdb.set_trace()
        # print("完成对话处理")
        return messages, llm_audios, tts_audios, tts_texts, streaming_tts_text_masks, all_split_times, all_split_lens, images, qwen35_simplex_plans
    
    def generate_html(self, conv,dataset_name='test') -> str:
        html_content = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Audio-Text DataViewer</title>
            <style>
                body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
                .message { border: 1px solid #ddd; margin-bottom: 20px; padding: 10px; }
                .role { font-weight: bold; }
                .text { margin: 10px 0; }
                audio { width: 100%; }
            </style>
        </head>
        """
        html_content+=f"""
        <body>
            <h1>Audio-Text: {dataset_name}</h1>
        """

        cnt = 0

        html_content +="""<div class="message">"""
        html_content+=f"""
        <body>
            <h2>{cnt}</h2>
        """
        cnt += 1
        # assert conv[0]['role'] == 'system'
        # import pdb; pdb.set_trace()
        for msg in conv:
            role = msg['role']
            if role != 'assistant':
                continue
            content = msg['content'][0]
            # import pdb; pdb.set_trace()
            html_content += f"""            
                <div class="message">
                <div class="role">Role: {role}</div>
            """
            audio_waveform, duration = self._process_audio(content["audio_buffer"], self.tts_sample_rate, need_trim=False)
            aligned_text = content['ctc']
            # 【重构后】使用新的简化接口
            ori_text = content["text"].replace("<|interrupt|>", "")  # 对齐时去掉 <|interrupt|>
            token_times = self.align_ctc_to_tokens(
                text=ori_text,
                ctc_result=aligned_text,
                tokenizer=self.processor.llm_processor.tokenizer
            )
            if token_times is None:
                # 对齐失败，回退到非流式
                full_num_tokens = len(self.tokenizer.encode(content['text'], add_special_tokens=False))
                texts = [[ori_text]]
                split_times = [1.0]
                split_lens = [full_num_tokens]
            else:
                texts, split_times, split_lens = self._prepare_interleaved_tts_text_v2(token_times, duration)
                # 安全检查：split_times为空时 fallback
                if not split_times:
                    logger.warning(f"generate_html: split_times is empty (token_times may be empty), content: {content['text'][:50]}..., fallback to non-interleaved schema")
                    full_num_tokens = len(self.tokenizer.encode(content['text'], add_special_tokens=False))
                    texts = [[ori_text]]
                    split_times = [1.0]
                    split_lens = [full_num_tokens]
            mp3_bytes = convert_to_mp3_bytes(content["audio_buffer"])
            # 按照split_times分割音频（split_times是每个chunk的结束时间相对于总时间的比值）
            audio_buffer = io.BytesIO(mp3_bytes)
            audio = _omni_decode_mp3_to_segment(audio_buffer, omni=getattr(self, "use_qwen_omni_tokens", False))
            audio_buffer.close()
            # 计算每个chunk的开始和结束时间
            # import pdb; pdb.set_trace()
            split_times[-1] = 1.0
            split_times = [0] + split_times
            split_times = [int(x * len(audio)) for x in split_times]
            # 计算每个chunk的音频数据
            split_audios = []
            for i in range(len(split_times)-1):
                start_time = split_times[i]
                end_time = split_times[i+1]
                split_audios.append(audio[start_time:end_time])
            for i,item in enumerate(zip(texts, split_audios)):
                text = item[0]
                split_audio = item[1]
                html_content += f"""<div class="text">Text: {text}</div>"""
                # 将音频数据转换为base64编码
                audio_buffer = io.BytesIO()
                split_audio.export(audio_buffer, format="mp3")
                audio_base64 = base64.b64encode(audio_buffer.getvalue()).decode('utf-8')
                audio_buffer.close()
                # 在HTML中嵌入音频
                html_content += f"""
                    <audio controls>
                        <source src="data:audio/mpeg;base64,{audio_base64}" type="audio/mpeg">
                        Your browser does not support the audio element.
                    </audio>
                    """

            html_content += """
            </div>"""
        html_content += """
            </div>"""
        html_content += """
        </body>
        </html>
        """

        return html_content
    
    
    def get_audio_placeholder(self, audio_lens, insert_listen_speak=False, ds_name=None):
        feature_lens = math.ceil(audio_lens / self.processor.llm_processor.feature_extractor.hop_length)

        feature_lens = (feature_lens - 1) // 2 + 1
        output_lens = (feature_lens - self.pool_step) // self.pool_step + 1

        pad = AUDIO_PAD if self.use_qwen_omni_tokens else "<unk>"
        audio_placeholder = "<|audio_start|>" + pad * output_lens + "<|audio_end|>"

        return audio_placeholder

    def _get_frame_placeholder(self, grid, use_temp_marker=False):
        """
        根据 grid 生成单帧的 placeholder
        
        Args:
            grid: 切片网格 (cols, rows)，None 表示无切片
            use_temp_marker: 是否在 slice 内使用临时标记（避免替换时误匹配）
            
        Returns:
            str: 该帧的 placeholder 字符串
        """
        # 保留旧接口，底层统一委托到新的动态 placeholder 构造函数。
        return self._build_frame_placeholder(
            grid,
            self.vision_query_num,
            self.vision_query_num,
            use_temp_marker=use_temp_marker,
        )

    def get_omni_placeholder(
        self,
        start_time,
        end_time,
        frame_len,
        step_sec=1.0,
        audio_fps=10,
        drop_tail=True,
        grid_list=None,
        frame_placeholder_list=None,
        audio_lens_samples=None,
        audio_token_count=None,
    ):
        """
        2025-12-10 重构说明：
        - 使用 step_sec 替代原来的 omni_interleave_fps/image_fps/high_fps_mode
        - step_sec: 每帧时间间隔（秒），由 packer.py 的动态 FPS 调整逻辑确定；
          Huanyu native 路径的音频 span 单独使用模型 unit_duration
          - step_sec >= 1.0: 低帧率模式（1fps 或更低）
          - step_sec = 0.5: 高帧率 stack 模式（origin + stack，image_fps=2）
        - 交错方式：先 image 后 audio
        - fbank_feat_in_chunk = int(step_sec * 100)，例如 step_sec=1.2 时为 120

        参数说明：
        - start_time, end_time: 音频时间范围（秒）
        - frame_len: 帧数量（已经过 packer.py 采样和 stacking）
        - step_sec: 每帧时间间隔（秒）
        - audio_fps: 音频帧率（固定为 10）
        - drop_tail: 是否丢弃最后一个 <|audio_end|> 之后的占位符
        - grid_list: 每帧的切片网格列表 [(cols, rows), ...]，None 表示所有帧都无切片
        - frame_placeholder_list: 预计算好的动态 frame placeholder 列表
        """
        # Video cadence and audio span duration are independent. Preserve the
        # exact online cadence while retaining the existing audio allocation.
        if getattr(self, "_qwen_audio_formula", False) and self.is_qwen35_native:
            # Online Huanyu video sampling uses 0.96s; do not round it to 1s.
            step_sec = float(step_sec)
        else:
            step_sec = round(step_sec, 1)
        if not math.isfinite(step_sec) or step_sec <= 0:
            raise ValueError(f"video step_sec must be positive and finite: {step_sec}")
        
        # 如果 grid_list 为 None，创建一个全 None 的列表
        if grid_list is None:
            grid_list = [None] * frame_len
        if frame_placeholder_list is not None and len(frame_placeholder_list) < frame_len:
            raise ValueError(
                f"frame_placeholder_list length {len(frame_placeholder_list)} is smaller than frame_len {frame_len}"
            )

        def get_frame_placeholder(frame_idx):
            # 如果前面已经按每帧真实尺寸算好了 placeholder，就优先复用这一份结果。
            if frame_placeholder_list is not None:
                return frame_placeholder_list[frame_idx]
            return self._get_frame_placeholder(grid_list[frame_idx])
        
        placeholders = ""
        
        # interleave_interval（每个 audio bucket 的时间间隔）：
        # - Huanyu native 使用模型 unit_duration，视频仍使用 step_sec 排期
        # - step_sec >= 1.0 时，直接使用 step_sec
        # - step_sec < 1.0 时，只支持 step_sec = 0.5（2fps stack 模式）
        #   此时 interleave_fps = 1，image_fps = 2
        #   交错顺序：[origin_image] → [audio 1s] → [stack_image]
        _qwen_formula = getattr(self, "_qwen_audio_formula", False)
        _native_frame_schedule = (
            self.use_qwen_omni_tokens
            and os.environ.get("OMNI_ALIGN_OMNI_FRAME_SCHED_GPU", "1")
            in ("1", "true", "True", "TRUE")
        )
        if _qwen_formula and _native_frame_schedule:
            interleave_interval = float(
                getattr(self, "_qwen_audio_unit_duration", self.chunk_length)
            )
            if interleave_interval <= 0:
                raise ValueError(
                    "Huanyu audio unit duration must be positive, got "
                    f"{interleave_interval}"
                )
            image_per_bucket = 1
        elif step_sec >= 1.0:
            interleave_interval = step_sec
            image_per_bucket = 1
        else:
            if self.is_qwen35_native:
                interleave_interval = 1.0
                image_per_bucket = 1
            else:
                # 目前只支持 step_sec = 0.5 的 stack 模式
                assert abs(step_sec - 0.5) < 1e-6, f"step_sec < 1.0 时只支持 0.5（2fps stack 模式），当前 step_sec={step_sec}"
                interleave_interval = 1.0  # 音频按 1 秒交错
                image_per_bucket = 2  # 每个 1 秒 bucket 内有 2 张图：origin + stack
        first_interleave_boundary = math.ceil(start_time / interleave_interval) * interleave_interval
        
        # Omni 的时间戳来自样本 metadata，但 Huanyu encoder 实际看到的是
        # 解码后的 waveform。两者在导出数据中可能相差数百毫秒；placeholder
        # 必须以同一 waveform 长度计算，否则 frame-list 样本会多出整段 audio
        # token。Whisper 调用方不传该参数，保持原 metadata 公式。
        if audio_lens_samples is None:
            audio_lens = (end_time - start_time) * self.llm_sample_rate
        else:
            audio_lens = max(int(audio_lens_samples), 0)
        # huanyu 前端长度语义与 whisper 不同：fbank -> VGG/4 ->
        # projector/downsample。flag 由 qwen_audio_placeholder_patch 设置，
        # 默认 False -> 保持原 whisper 公式逐字节不变。
        if _qwen_formula:
            _n_fft = int(getattr(self, "_qwen_n_fft", 400))
            _hop = int(getattr(self, "_qwen_hop", 160))
            _down = max(int(getattr(self, "_qwen_downsample", 2)), 1)

        if _qwen_formula and audio_token_count is not None:
            output_lens = max(int(audio_token_count), 0)
        elif _qwen_formula:
            _fbank_frames = max((int(audio_lens) - _n_fft) // _hop + 1, 0)
            output_lens = max(((_fbank_frames + 3) // 4) // _down, 0)
        else:
            feature_lens = math.ceil(
                audio_lens / self.processor.llm_processor.feature_extractor.hop_length
            )
            feature_lens = (feature_lens - 1) // 2 + 1
            output_lens = (feature_lens - self.pool_step) // self.pool_step + 1
        
        # fbank_feat_in_chunk 是每个 audio chunk (1/audio_fps 秒) 的 fbank 特征数
        # audio_fps=10 时，每个 chunk 是 0.1 秒，fbank_feat_in_chunk = 10
        assert audio_fps == 10, f"audio_fps 暂时只支持 10, 但是输入的 audio_fps 是 {audio_fps}"
        if _qwen_formula:
            _chunk_samples = int(0.1 * self.llm_sample_rate)
            _chunk_fbank = max((_chunk_samples - _n_fft) // _hop + 1, 0)
            audio_embeds_in_chunk = max(((_chunk_fbank + 3) // 4) // _down, 1)
        else:
            fbank_feat_in_chunk = int(100 / audio_fps)  # = 10
            cnn_feat_in_chunk = (fbank_feat_in_chunk - 1) // 2 + 1
            audio_embeds_in_chunk = (
                cnn_feat_in_chunk - self.pool_step
            ) // self.pool_step + 1
        
        end_time_calc = start_time + audio_lens / self.llm_sample_rate

        segments = []  # 第一个分段：从 start_time 到下一个帧边界
        first_audio_seg = min(
            first_interleave_boundary - start_time, audio_lens / self.llm_sample_rate
        )
        segments.append(first_audio_seg)
        current_time = start_time + first_audio_seg

        while (
            current_time < end_time_calc
        ):  # 后续分段，每段时长为 frame_interval（不足一帧也作为一段）
            seg_duration = min(interleave_interval, end_time_calc - current_time)
            segments.append(seg_duration)
            current_time += seg_duration
        total_duration = sum(segments)
        assert total_duration > 0
        if _qwen_formula:
            # huanyu：用 floor（int）而非 round。浮点会让
            # 1.0/524.4*6555 = 12.500000000000002 被 round 成 13，导致占位符比
            # 特征多 0.5 tok/s（omni 对齐问题）。floor 后余量均摊到非零时长的
            # segment 上，避免 segment[0]（可能 0 时长）被补成负值后
            # build_audio_placeholder_in_bucket 静默产出 0 pad、总占位偏多。
            segment_tokens = [int(seg / total_duration * output_lens) for seg in segments]
            diff = output_lens - sum(segment_tokens)
            if diff > 0:
                non_zero = [i for i, s in enumerate(segments) if s > 0]
                for k in range(diff):
                    segment_tokens[non_zero[k % len(non_zero)]] += 1
        else:
            segment_tokens = [
                max(1, int(round(seg / total_duration * output_lens)))
                for seg in segments
            ]
            diff = output_lens - sum(segment_tokens)
            if diff != 0:
                segment_tokens[0] += diff  # 将差值补在第一段上
        if _native_frame_schedule:
            count_frame = 0
            elapsed = 0.0
            for seg_duration, tokens in zip(segments, segment_tokens):
                segment_end = start_time + elapsed + seg_duration
                while count_frame < frame_len:
                    frame_time = start_time + count_frame * step_sec
                    if frame_time >= segment_end - 1e-8:
                        break
                    placeholders += get_frame_placeholder(count_frame)
                    count_frame += 1
                if tokens != 0:
                    placeholders += self.build_audio_placeholder_in_bucket(
                        tokens,
                        audio_embeds_in_chunk,
                    )
                elapsed += seg_duration
            if drop_tail:
                last_audio_end_pos = placeholders.rfind("<|audio_end|>")
                if last_audio_end_pos != -1:
                    placeholders = placeholders[
                        : last_audio_end_pos + len("<|audio_end|>")
                    ]
            return placeholders
        # 交错方式：先 image 后 audio
        # 第一个 bucket 之前可能有部分帧（start_time 不在边界上）
        count_frame = 0
        first_bucket_images = int((first_interleave_boundary - start_time) / step_sec * image_per_bucket)
        for _ in range(first_bucket_images):
            if count_frame < frame_len:
                placeholders += get_frame_placeholder(count_frame)
                count_frame += 1

        # 第一段音频（如果有）
        if segment_tokens[0] != 0:
            placeholders += self.build_audio_placeholder_in_bucket(segment_tokens[0], audio_embeds_in_chunk)

        for i, tokens in enumerate(segment_tokens):
            if i == 0:
                continue
            # 先放 image，再放 audio
            if count_frame >= frame_len:
                err_ctx_ds = getattr(self, "_debug_ds_name", None)
                err_ctx_idx = getattr(self, "_debug_sample_idx", None)
                raise ValueError(
                    f"frame_len 数量不足 | ds={err_ctx_ds} | sample_idx={err_ctx_idx}, "
                    f"frame_len: {frame_len}, start_time: {start_time}, end_time: {end_time}, end_time_calc: {end_time_calc}, "
                    f"step_sec: {step_sec}"
                )
            placeholders += get_frame_placeholder(count_frame)
            count_frame += 1
            
            placeholders += self.build_audio_placeholder_in_bucket(tokens, audio_embeds_in_chunk)

            # 如果是高帧率模式（image_per_bucket > 1），放额外的图像
            for _ in range(image_per_bucket - 1):
                if count_frame < frame_len:
                    placeholders += get_frame_placeholder(count_frame)
                    count_frame += 1
        # import pdb; pdb.set_trace()
        if drop_tail:
            # 如果 drop_tail，则去掉最后一个 <|audio_end|> 之后的所有占位符
            last_audio_end_pos = placeholders.rfind("<|audio_end|>")
            if last_audio_end_pos != -1:
                placeholders = placeholders[:last_audio_end_pos + len("<|audio_end|>")]
        # import pdb; pdb.set_trace()
        return placeholders

    def build_audio_placeholder_in_bucket(self, tokens: int, audio_embeds_in_chunk: int) -> str:
        """
        根据给定的 token 数量与每个音频 chunk 的容量，构造一段音频占位符串：
        <|audio_start|><|audio_pad|>...<|audio_pad|><|audio_end|>
        要求 tokens 必须能被 audio_embeds_in_chunk 整除（与原逻辑一致）。
        """
        segment = "<|audio_start|>"
        total_unk_len = 0
        num_audio_chunks = (tokens + audio_embeds_in_chunk - 1) // audio_embeds_in_chunk
        for _ in range(num_audio_chunks):
            unk_len = min(audio_embeds_in_chunk, tokens - total_unk_len)
            # whisper 时 audio_embeds_in_chunk 恒为 1，原断言恒真；huanyu（down>1）
            # 时最后一个 chunk 可能不满，允许 remainder。
            assert unk_len == audio_embeds_in_chunk or total_unk_len + unk_len == tokens
            segment += (AUDIO_PAD if self.use_qwen_omni_tokens else "<unk>") * unk_len
            total_unk_len += unk_len
        segment += "<|audio_end|>"
        return segment

        
    def get_video_placeholder(self, frame_len, hz=0):
        """
        构造好的占位符字符串
        """
        placeholders = ""

        for i in range(frame_len):
            placeholders += self.image_placeholder  # 一张图片

        return placeholders

    def get_omni_response(self, text, tts_response=True):
        # text = text.lstrip()
        if self.use_spk_emb:
            spk_emb_placeholder = (
                "<|spk_bos|>" + "<|spk|>" * self.num_spk_embs + "<|spk_eos|>"
            )
        else:
            spk_emb_placeholder = ""

        if tts_response:
            if text.endswith("<|interrupt|>"):
                return f"{spk_emb_placeholder}{self.tts_bos_str}{text}"  # ends with <|interrupt|>
            return f"{spk_emb_placeholder}{self.tts_bos_str}{text}{self.tts_eos_str}"
        else:
            if text.endswith("<|interrupt|>"):
                return f"{spk_emb_placeholder}{self.asr_start_str}{text}"  # ends with <|interrupt|>
            # <asr> 只是方便替换, 最终统一到 <|tts_bos|> / <|tts_eos|>
            # if self.add_minicpm4_think:
            #     return f"{self.think_placeholder}{spk_emb_placeholder}{self.asr_start_str}{text}{self.asr_end_str}"
            # else:
            return f"{spk_emb_placeholder}{self.asr_start_str}{text}{self.asr_end_str}"

    def _mask_empty_cot_predictions(self, ids, tgt):
        """屏蔽“预测空 CoT 结构 token”的 label 位置。

        tgt[i] 预测 ids[i+1]。空 CoT 占 ids[s : s+k]（k=4），因此需要屏蔽的
        label 位置是 [s-1, s+k-1)。注意不能写成旧实现的 [s-1, s+k)，否则会
        多屏蔽第一个真实答案 token。
        """
        cot = self.empty_cot_ids.astype(ids.dtype, copy=False)
        k = cot.shape[0]
        if ids.shape[0] < k:
            return
        windows = np.lib.stride_tricks.sliding_window_view(ids, k)
        starts = np.where((windows == cot).all(axis=1))[0]
        for start in starts:
            tgt[max(int(start) - 1, 0) : int(start) + k - 1] = -100

    def build_target(self, input_ids):
        input_ids = input_ids[0].numpy()
        tgt = np.full(input_ids.shape, -100, dtype=np.int32)

        start_idxs = np.where(
            input_ids == self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        )[0]
        assistant_idxs = np.where(input_ids == self.assistant_id)[0]
        end_idxs = np.where(
            input_ids == self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        )[0]
        spk_start_idxs = np.where(
            input_ids == self.tokenizer.convert_tokens_to_ids("<|spk_bos|>")
        )[0]
        spk_end_idxs = np.where(
            input_ids == self.tokenizer.convert_tokens_to_ids("<|spk_eos|>")
        )[0]

        for assistant_idx in assistant_idxs:
            if assistant_idx - 1 in set(start_idxs):
                st = assistant_idx + 1  # <|im_start|>assistant\n
                for end_idx in end_idxs:
                    if end_idx > st:
                        tgt[st:end_idx] = input_ids[st + 1 : end_idx + 1]  # set target
                        break

        for st, end in zip(spk_start_idxs, spk_end_idxs):
            tgt[st - 1 : end] = -100

        ttsbos_idxs = np.where(
            input_ids == self.tts_bos_id
        )[0]
        tgt[ttsbos_idxs - 1] = -100

        # interrupt_id 不预测，也不能被预测
        interrupt_idxs = np.where(input_ids == self.interrupt_id)[0]
        tgt[interrupt_idxs] = -100
        tgt[tgt == self.interrupt_id] = -100

        # 模板插入的空 CoT 不应进入 loss；仅屏蔽其 4 个结构 token 的预测位置
        self._mask_empty_cot_predictions(input_ids, tgt)

        tgt = torch.from_numpy(tgt).unsqueeze(0)
        return tgt

    def build_target_duplex(self, input_ids):
        # [numpy 化] 全双工 target 构造。masked_fill_ / torch.isin / torch.roll / full_like
        # 在 msadapter CPU 后端均不可靠（InplaceMaskedFillScalar 未注册等），改走 numpy：
        #   masked_fill_(mask, v) -> tgt[mask] = v（布尔索引原地赋值，空 mask 时是 no-op）
        #   torch.isin(a, tensor(list(s))) -> np.isin(a, np.array(list(s)))
        # 出口 torch.from_numpy 转回。
        # ⚠ 未经运行验证：当前 stage1 数据 duplex=False，此路径取数循环里触发不到，
        #   等 duplex=True 且含 <|interrupt|> 的数据到位后需重新验证。
        device = input_ids.device
        ids = input_ids[0]
        ids = ids.numpy() if hasattr(ids, "numpy") else np.asarray(ids)
        # dtype 跟随 ids（int64），对应源版 :2219 `torch.full_like(input_ids, -100)`。
        # ⚠ 不要"顺手"改成 np.int32 去对齐 caterpillar.py:47 的 `NDArray[np.int32]` 声明 ——
        #   源版四条 target 分支的 dtype **本来就不一致**（build_target 是 int32，
        #   duplex/old/:2454 三条走 full_like 是 int64），那个声明名义上没被全部遵守。
        #   源版靠 dataloader_audio.py:321 `torch.concatenate` 的**自动类型提升**兜住，
        #   最终又被 int32 的 f_tgt 缓冲收敛回 int32。改成 int32 结果虽等价，但走的是
        #   源版没走过的路径。msadapter 的 Concat 不做提升，故在**那一处**显式 .long()。
        tgt = np.full_like(ids, -100)  # (L,)
        tgt[:-1] = ids[1:]  # 默认 NTP

        nxt = np.roll(ids, -1)
        nxt[-1] = self.tokenizer.eos_token_id  # 最后一个永远 -100

        # 检查是否有 audio token
        has_audio = bool((ids == self.id_audio).any())

        if has_audio:
            # 原有的 audio 逻辑
            # masks
            is_audio = ids == self.id_audio
            is_special = np.isin(ids, np.array(list(self.special)))
            nxt_is_audio_special = np.isin(
                nxt, np.array(list(self.special | {self.id_audio}))
            )

            # 规则 2：特殊 token label=-100
            tgt[is_special] = -100

            # 规则 3：audio->listen (下一个仍 audio 或 special)
            if not self.use_ls_handler:
                tgt[is_audio & nxt_is_audio_special] = self.id_listen
            else:
                tgt[is_audio & nxt_is_audio_special] = -100

            # 规则 4：非-audio 且下一位是 special/audio → listen
            mask_listen_before_special = (
                (~is_audio) & (~is_special) & nxt_is_audio_special
            )
            if not self.stable_audio_token_interval_for_duplex:
                tgt[mask_listen_before_special] = self.id_listen
            else:
                tgt[mask_listen_before_special] = -100
        else:
            # 没有 audio token 时，使用 </image> token 作为触发标记
            # masks
            is_image_end = ids == self.id_image_end
            special_no_image_end = self.special - {self.id_image_end}
            is_special = np.isin(ids, np.array(list(special_no_image_end)))
            nxt_is_special = np.isin(nxt, np.array(list(special_no_image_end)))

            # 规则 2：特殊 token label=-100
            tgt[is_special] = -100

            # 规则 3：</image>->listen (下一个是 special)
            tgt[is_image_end & nxt_is_special] = self.id_listen

            # 规则 4：非-</image> 且下一位是 special → listen
            mask_listen_before_special = (
                (~is_image_end) & (~is_special) & nxt_is_special
            )
            if not self.stable_audio_token_interval_for_duplex:
                tgt[mask_listen_before_special] = self.id_listen
            else:
                tgt[mask_listen_before_special] = self.id_listen

        # 规则 5：<|im_start|> 和 <|im_end|> 之间的内容，label=-100
        im_start_idxs = np.where(ids == self.id_im_start)[0]
        im_end_idxs = np.where(ids == self.id_im_end)[0]
        for im_start_idx, im_end_idx in zip(im_start_idxs, im_end_idxs):
            tgt[im_start_idx + 1 : im_end_idx] = -100

        # interrupt_id 不能被预测
        tgt[tgt == self.interrupt_id] = -100

        # 出口转回 tensor：下游按 [1, L] tensor 消费（对应原 .unsqueeze(0)）
        return torch.from_numpy(tgt).to(device)[None, :]

    def audio_build_target_old(self, input_ids):
        """[numpy 化] 中间计算全走 numpy，出口转回 tensor（下游契约不变）。

        为什么改 numpy（见 docs/MiniCPM-O音频取数静默hang之fork与tqdm死锁.md §5）：
          build_item 已挪进 device_target=CPU 的 fork worker（方案②-B）。本函数有多处
          「空索引 setitem」——`tgt[interrupt_idxs - 1] = -100`（无打断样本）、
          `tgt[tts_bos_idxs - 1] = -100`（无 TTS 段样本）。空索引赋值在 torch/numpy 里
          都是标准的 no-op 语义，但 mindspore **CPU 后端**的 setitem 走 numpy.select，
          `np.select([], [])` 抛 `select with an empty condition list is not possible`
          （Ascend 后端不走这条路径，故原代码在 NPU 上一直正常）。
          实测 65/70 条样本栽在 :2358 —— stage1 音频语料绝大多数不含 <|interrupt|>。

        出口契约：返回 2-D tensor（下游 collator 与 loss 都按 tensor 消费）。
        """
        input_ids_t = input_ids[0]  # shape: (seq_len,)
        device = input_ids_t.device
        # 统一转 numpy：后续所有索引/掩码运算脱离 mindspore 算子派发
        ids = (
            input_ids_t.numpy() if hasattr(input_ids_t, "numpy") else np.asarray(input_ids_t)
        )
        seq_len = ids.shape[0]

        # dtype 跟随 ids（int64），对应源版 :2292 `torch.full_like(input_ids, -100)`。
        # 理由同 build_target_duplex 里那段注释：源版分支间 dtype 本就不一致，靠
        # concatenate 的自动提升兜住；修在 dataloader_audio.py 的 cat 处，不改这里。
        tgt = np.full(seq_len, -100, dtype=ids.dtype)

        token_positions = {
            "im_start": (ids == self.tokenizer.convert_tokens_to_ids("<|im_start|>")),
            "assistant": (ids == self.assistant_id),
            "im_end": (ids == self.tokenizer.convert_tokens_to_ids("<|im_end|>")),
            "spk_bos": (ids == self.tokenizer.convert_tokens_to_ids("<|spk_bos|>")),
            "spk_eos": (ids == self.tokenizer.convert_tokens_to_ids("<|spk_eos|>")),
        }

        # for name, mask in token_positions.items():
        # print(f"{name} positions: {np.where(mask)[0].tolist()}")

        # 5. 设置assistant回答部分的target
        for idx in np.where(token_positions["assistant"])[0]:
            if token_positions["im_start"][idx - 1]:
                st = idx + 1
                for end_idx in np.where(token_positions["im_end"])[0]:
                    if end_idx > st:
                        tgt[st:end_idx] = ids[st + 1 : end_idx + 1]
                        break

        for st_idx, end_idx in zip(
            np.where(token_positions["spk_bos"])[0],
            np.where(token_positions["spk_eos"])[0],
        ):
            tgt[st_idx - 1 : end_idx] = -100

        tts_bos_idxs = np.where(
            ids == self.tts_bos_id
        )[0]
        # 空索引赋值：numpy 原生 no-op（原 torch 写法在 CPU 后端会抛 empty condition list）
        tgt[tts_bos_idxs - 1] = -100

        # 1118 feat: 不学习生成 <|interrupt|>
        interrupt_idxs = np.where(ids == self.interrupt_id)[0]
        tgt[interrupt_idxs - 1] = -100

        # 7. 处理音频相关的mask
        tgt = tgt[None, :]  # Add batch dimension（原 unsqueeze(0)）
        audio_end_mask = (ids == self.audio_end_id)[None, :]
        im_end_mask = (ids == self.im_end_id)[None, :]

        # 8. 创建speak/listen mask
        asr_speak_mask = np.zeros_like(audio_end_mask, dtype=bool)
        asr_speak_mask[:, :-1] = im_end_mask[:, 1:] & audio_end_mask[:, :-1]

        # 9. 创建user range mask
        user_range_mask = np.zeros_like(audio_end_mask, dtype=bool)
        user_idxs = np.where(ids == self.user_id)[0]
        im_end_idxs = np.where(ids == self.im_end_id)[0]

        audio_start_idxs = np.where(ids == self.audio_start_id)[0]
        audio_end_idxs = np.where(ids == self.audio_end_id)[0]

        for user_id in user_idxs:
            if ids[user_id - 1] == self.im_start_id:
                for end_idx in im_end_idxs:
                    if end_idx > user_id:
                        user_range_mask[0, user_id - 1 : end_idx + 1] = True
                        break

        # 10. 最终mask计算
        audio_end_mask = audio_end_mask & user_range_mask
        assistant_mask = (ids == self.assistant_id)[None, :]
        conversation_speak_mask = np.zeros_like(audio_end_mask, dtype=bool)
        conversation_speak_mask[:, :-4] = assistant_mask[:, 4:] & audio_end_mask[:, :-4]
        conversation_speak_mask = conversation_speak_mask & asr_speak_mask

        # # 11. 打印mask信息
        # print("\n=== Masks Info ===")
        # for name, mask in {
        #     'audio_end_mask': audio_end_mask,
        #     'asr_speak_mask': asr_speak_mask,
        #     'user_range_mask': user_range_mask,
        #     'conversation_speak_mask': conversation_speak_mask,
        #     'assistant_mask': assistant_mask,
        #     'im_end_mask': im_end_mask,
        # }.items():
        #     print(f"{name} positions: {torch.where(mask[0])[0].tolist()}")

        # 12. 设置最终的target
        if self.insert_listen_speak:
            for user_id in user_idxs:
                for end_idx in im_end_idxs:
                    if end_idx > user_id:
                        for audio_start_idx, audio_end_idx in zip(
                            audio_start_idxs, audio_end_idxs
                        ):
                            if (
                                audio_end_idx > audio_start_idx > user_id
                                and audio_end_idx < end_idx
                            ):
                                tgt[:, audio_start_idx + 1 : audio_end_idx - 1] = (
                                    self.listen_id
                                )
                                tgt[:, audio_end_idx - 1] = self.speak_id
                                break
                        break
        # else:
        #     tgt[audio_end_mask] = self.listen_id
        #     tgt[conversation_speak_mask] = self.speak_id

        # print(f"speak positions: {torch.where(tgt[0] == self.speak_id)[0].tolist()}")
        # # 13. 找到audio_end后不是imend的位置，设为-100
        # audio_end_followed_by_imend = torch.zeros_like(audio_end_mask, dtype=torch.bool)
        # audio_end_followed_by_imend[:, :-1] = audio_end_mask[:, :-1] & (input_ids == self.im_end_id).unsqueeze(0)[:, 1:]
        # audio_end_not_imend = audio_end_mask & ~audio_end_followed_by_imend
        # tgt[audio_end_not_imend] = -100
        # has_listen = (tgt == self.listen_id).any()
        # has_speak = (tgt == self.speak_id).any()
        # if not (has_listen and has_speak):
        #     raise ValueError(
        #         f"Only one type of label found: has_listen={has_listen}, has_speak={has_speak}"
        #     )
        #     # print("\n=== Only one type of label found after processing, resetting all targets ===")
        #     tgt[audio_end_mask] = -100
        #     tgt[conversation_speak_mask] = -100

        # ADD Think Mask for Qwen3：动态匹配空 CoT（不要硬编码 token id，
        # 旧实现写死 151667/151668 且切片 [s-1, s+k) 多屏蔽了第一个答案 token）。
        self._mask_empty_cot_predictions(ids, tgt[0])

        # interrupt_id 不预测，也不能被预测
        interrupt_idxs = np.where(ids == self.interrupt_id)[0]
        tgt[:, interrupt_idxs] = -100
        tgt[tgt == self.interrupt_id] = -100

        # 出口转回 tensor：from_numpy 零拷贝、不经算子派发；.to(device) 保持原语义
        return torch.from_numpy(tgt).to(device)

    def audio_build_target(
        self, input_ids, final_audio_end_type="speak", is_noisy=False
    ):
        # 1. 初始化和打印输入信息
        # print("\n=== Input Sequence ===")
        # print(self.tokenizer.decode(input_ids[0]))

        # 2. 转换为torch tensor并保持在同一设备上
        input_ids = input_ids[0]  # shape: (seq_len,)
        device = input_ids.device

        # 3. 初始化目标tensor
        tgt = torch.full_like(input_ids, -100)

        # 4. 获取所有特殊token的位置
        # print("\n=== Special Token Positions ===")
        token_positions = {
            "im_start": (
                input_ids == self.tokenizer.convert_tokens_to_ids("<|im_start|>")
            ),
            "assistant": (input_ids == self.assistant_id),
            "im_end": (input_ids == self.tokenizer.convert_tokens_to_ids("<|im_end|>")),
            "spk_bos": (
                input_ids == self.tokenizer.convert_tokens_to_ids("<|spk_bos|>")
            ),
            "spk_eos": (
                input_ids == self.tokenizer.convert_tokens_to_ids("<|spk_eos|>")
            ),
        }

        # for name, mask in token_positions.items():
        # print(f"{name} positions: {torch.where(mask)[0].tolist()}")

        # 5. 设置assistant回答部分的target
        for idx in torch.where(token_positions["assistant"])[0]:
            if token_positions["im_start"][idx - 1]:
                st = idx + 1
                for end_idx in torch.where(token_positions["im_end"])[0]:
                    if end_idx > st:
                        tgt[st:end_idx] = (
                            input_ids[st + 1 : end_idx + 1] if not is_noisy else -100
                        )
                        break

        # 6. 设置特殊token的mask
        for st_idx, end_idx in zip(
            torch.where(token_positions["spk_bos"])[0],
            torch.where(token_positions["spk_eos"])[0],
        ):
            tgt[st_idx - 1 : end_idx] = -100

        tts_bos_idxs = torch.where(
            input_ids == self.tts_bos_id
        )[0]
        tgt[tts_bos_idxs - 1] = -100
        
        # 1118 feat: 不学习生成 <|interrupt|>
        interrupt_idxs = torch.where(input_ids == self.interrupt_id)[0]
        tgt[interrupt_idxs - 1] = -100

        # 7. 处理音频相关的mask
        tgt = tgt.unsqueeze(0)  # Add batch dimension
        audio_end_mask = (input_ids == self.audio_end_id).unsqueeze(0)

        # 9. 创建user range mask
        user_range_mask = torch.zeros_like(audio_end_mask, dtype=torch.bool)
        user_idxs = torch.where(input_ids == self.user_id)[0]
        im_end_idxs = torch.where(input_ids == self.im_end_id)[0]

        for user_id in user_idxs:
            if input_ids[user_id - 1] == self.im_start_id:
                for end_idx in im_end_idxs:
                    if end_idx > user_id:
                        user_range_mask[0, user_id - 1 : end_idx + 1] = True
                        break

        # 10. 最终mask计算
        audio_end_mask = audio_end_mask & user_range_mask
        assistant_mask = (input_ids == self.assistant_id).unsqueeze(0)
        conversation_speak_mask = torch.zeros_like(audio_end_mask, dtype=torch.bool)
        conversation_speak_mask[:, :-5] = assistant_mask[:, 5:] & audio_end_mask[:, :-5]

        # tgt[audio_end_mask] = self.listen_id
        if final_audio_end_type != "no_target":
            tgt[audio_end_mask] = self.listen_id
            tgt[conversation_speak_mask] = (
                self.speak_id if final_audio_end_type == "speak" else self.listen_id
            )

        # interrupt_id 不预测，也不能被预测
        interrupt_idxs = torch.where(input_ids == self.interrupt_id)[0]
        tgt[:, interrupt_idxs] = -100
        tgt[tgt == self.interrupt_id] = -100

        return tgt.to(device)

    def check_is_omni_data(self, batch):
        conversations = batch[0]
        has_vision = batch[1].get(
            "has_vision_input", False
        )  # 0417 xbk fix, 之前是 batch[1]["has_vision_input"]
        has_audio = batch[1].get(
            "has_audio_input", False
        )  # 0417 xbk fix, 之前是 batch[1]["has_audio_input"]
        if has_vision and has_audio:
            return True, conversations
        return False, conversations

    def aug_image_size(self, image):
        h, w = image.size
        ratio = h * w / 448 / 448
        ratio_ceil = min(math.ceil(ratio), 7)

        if ratio_ceil == 1:
            cand = list(range(2, 4))
        else:
            cand = list(range(1, min(2 * ratio_ceil, 6)))

        if random.random() < 0.5:
            # 保持不变
            return image
        else:
            r = math.sqrt(random.choice(cand) * 448 * 448 / h / w)
            fix_h = int(h * r)
            fix_w = int(w * r)

            image = image.resize((fix_h, fix_w), Image.Resampling.BICUBIC)
            return image

    def parse_to_messages(self, raw_text):
        """
        输入 raw_text（包含 <unit>, <bos>, <eos> 等标签），
        返回 messages 列表，格式：
        [{"role": "user",      "content": "..."},
        {"role": "assistant", "content": "..."},
        ...]
        """
        messages = []

        # 1. 处理连续的 user_audio 标签，在两端加上 audio_start 和 audio_end
        # 先找到所有连续的 user_audio 标签
        pattern = r"((?:<user_audio>)+)"
        raw_text = re.sub(pattern, r"<|audio_start|>\1<|audio_end|>", raw_text)

        # 2. 处理 <text> 标签，只保留中间的文字内容
        text_pattern = re.compile(r"<text[^>]*>(.*?)</text>")
        raw_text = text_pattern.sub(r"\1", raw_text)
        raw_text = raw_text.replace("<user_audio>", "<unk>")
        # 3. 移除所有的 <unit> 和 </unit> 标签
        raw_text = re.sub(r"</?unit>", "", raw_text)

        # 4. 按 <bos>...<eos> 分割文本
        segments = re.split(r"(<bos>.*?<eos>)", raw_text, flags=re.DOTALL)

        # 5. 处理每个分割后的部分
        for segment in segments:
            segment = segment.strip()
            if not segment:
                continue

            if segment.startswith("<bos>") and segment.endswith("<eos>"):
                # 处理 assistant 的回复
                content = segment[5:-5].strip()  # 移除 <bos> 和 <eos>
                content = self.get_omni_response(content, tts_response=False)
                if "<unk>" in content:
                    return None
                messages.append({"role": "assistant", "content": content})
            else:
                # 处理 user 的内容
                if "<eos>" in segment:
                    return None
                messages.append({"role": "user", "content": segment})

        return messages

    def parse_to_messages_duplex(self, raw_text):
        # print(f"raw_text:::::: {raw_text}")
        text_pattern = re.compile(r'<text[^>]*>(.*?)</text>')
        raw_text = text_pattern.sub(r'\1', raw_text)
        # text_pattern = re.compile(r'\s*<text[^>]*>\s*(.*?)\s*</text>\s*', re.S)
        # raw_text = text_pattern.sub(lambda m: m.group(1).strip(), raw_text)
        return raw_text
        # pattern = re.compile(r'\s*<text[^>]*>\s*(.*?)\s*</text>\s*', re.S)
        # return pattern.sub(lambda m: m.group(1).strip(), raw_text)

    def _process_qwen_duplex_audio(self, audio_buffer):
        """Split on whole units and zero-pad only the final waveform unit."""
        unit_duration = float(self._qwen_audio_unit_duration)
        if not math.isfinite(unit_duration) or unit_duration <= 0:
            raise ValueError(f"invalid Huanyu duplex unit_duration: {unit_duration}")
        unit_samples = round(unit_duration * self.llm_sample_rate)
        max_samples = 30 * self.llm_sample_rate
        if unit_samples < 1 or unit_samples > max_samples:
            raise ValueError(f"invalid Huanyu duplex unit samples: {unit_samples}")
        # Decode/resample once so chunk boundaries use integer sample indices.
        # 30s is not divisible by 0.96s: use 31 units (29.76s) per full row,
        # avoiding inserted silence between rows and the processor's 30s cap.
        if isinstance(audio_buffer, AudioSegment):
            with io.BytesIO() as buffer:
                audio_buffer.export(buffer, format="wav")
                audio_buffer = buffer.getvalue()
        waveform, _ = self._process_audio(
            audio_buffer, self.llm_sample_rate, need_trim=False,
            call_position="process_input_audio_list",
        )
        window_samples = (max_samples // unit_samples) * unit_samples
        chunks = []
        for start in range(0, len(waveform), window_samples):
            chunk = waveform[start:start + window_samples]
            pad_samples = (-len(chunk)) % unit_samples
            if pad_samples:
                chunk = np.pad(chunk, (0, pad_samples), mode="constant")
            chunks.append(chunk)
        return chunks

    def _qwen_duplex_audio_span_lengths(self, waveforms, explicit_count,
                                       feature_token_counts=None):
        """Keep system rows separate and assign a fixed token budget per unit."""
        if not 0 <= explicit_count <= len(waveforms):
            raise ValueError("invalid Huanyu duplex system audio row count")
        unit_samples = round(self._qwen_audio_unit_duration * self.llm_sample_rate)
        tokens_per_unit = self._qwen_audio_tokens_per_unit
        if unit_samples <= 0 or tokens_per_unit <= 0:
            raise ValueError("invalid Huanyu duplex unit budget")
        if feature_token_counts is None:
            feature_token_counts = [
                self._qwen_audio_token_count_from_waveform(w) for w in waveforms
            ]
        if len(feature_token_counts) != len(waveforms):
            raise ValueError(
                "Huanyu duplex feature/waveform row mismatch: "
                f"features={len(feature_token_counts)}, waveforms={len(waveforms)}"
            )
        spans = []
        for index, (waveform, tokens) in enumerate(zip(waveforms, feature_token_counts)):
            samples = len(waveform)
            tokens = int(tokens)
            if index < explicit_count:
                if tokens < 1:
                    raise ValueError("Huanyu system audio produced no tokens")
                spans.append(tokens)
                continue
            units, remainder = divmod(samples, unit_samples)
            if remainder or units < 1 or tokens != units * tokens_per_unit:
                raise ValueError(
                    "Huanyu duplex waveform/unit token mismatch: "
                    f"row={index}, samples={samples}, unit_samples={unit_samples}, "
                    f"units={units}, tokens={tokens}, tokens_per_unit={tokens_per_unit}"
                )
            spans.extend([tokens_per_unit] * units)
        return spans

    def _replace_qwen_duplex_audio_markers(self, raw_text, llm_audios,
                                          span_lengths=None):
        """Replace each audio-bearing unit with one fixed-size native span."""
        if not getattr(self, "_qwen_audio_formula", False) or not llm_audios:
            return raw_text
        marker = "<|audio|>"
        # Explicit system spans consume only the leading waveform rows.
        explicit_count = raw_text.count("<|audio_start|>")
        if span_lengths is None:
            span_lengths = self._qwen_duplex_audio_span_lengths(
                llm_audios, explicit_count
            )
        unit_lengths = span_lengths[explicit_count:]
        pattern = re.compile(r"<unit>.*?</unit>", re.DOTALL)
        scopes = [m for m in pattern.finditer(raw_text) if marker in m.group(0)]
        marker_counts = [m.group(0).count(marker) for m in scopes]
        if (len(scopes) != len(unit_lengths)
                or sum(marker_counts) != raw_text.count(marker)
                or marker_counts != unit_lengths):
            raise ValueError(
                "Huanyu duplex timeline/unit mismatch: "
                f"audio_units={len(scopes)}, waveform_units={len(unit_lengths)}, "
                f"marker_counts={marker_counts}, expected={unit_lengths}"
            )
        pad = AUDIO_PAD if self.use_qwen_omni_tokens else "<unk>"
        output = []
        cursor = 0
        for match, tokens in zip(scopes, unit_lengths):
            output.append(raw_text[cursor:match.start()])
            scope = match.group(0)
            first = scope.index(marker)
            span = "<|audio_start|>" + pad * tokens + "<|audio_end|>"
            output.append(scope[:first] + span + scope[first:].replace(marker, ""))
            cursor = match.end()
        output.append(raw_text[cursor:])
        return "".join(output)

    def _validate_qwen_duplex_audio_spans(self, row, expected_lengths):
        """Reject shifted/malformed spans even if the aggregate budget matches."""
        starts = np.flatnonzero(row == int(self.audio_start_id))
        ends = np.flatnonzero(row == int(self.audio_end_id))
        pad_id = getattr(self, "id_audio_pad", None)
        if pad_id is None or len(starts) != len(expected_lengths) or len(ends) != len(starts):
            raise ValueError(
                "Huanyu duplex native span count mismatch: "
                f"starts={len(starts)}, ends={len(ends)}, expected={expected_lengths}"
            )
        for index, (start, end, expected) in enumerate(zip(starts, ends, expected_lengths)):
            if (end - start - 1 != expected
                    or not np.all(row[start + 1:end] == int(pad_id))):
                raise ValueError(
                    "Huanyu duplex native unit span mismatch: "
                    f"span={index}, actual={end - start - 1}, expected={expected}"
                )
        if int(np.count_nonzero(row == int(pad_id))) != sum(expected_lengths):
            raise ValueError("Huanyu duplex audio pads outside native spans")

    def _extract_audio_features(self, all_model_inputs):
        """提取音频特征
        
        Args:
            all_model_inputs: 模型的所有输入
            
        Returns:
            audio_features: 音频特征列表
            audio_feature_lens: 音频特征长度列表
        """
        audio_features = []
        audio_feature_lens = []
        
        audio_feature = all_model_inputs.get("input_features", None)
        actual_lens = all_model_inputs.get("feature_attention_mask", None)
        
        if (self.is_qwen35_native and audio_feature is not None and actual_lens is not None
                and audio_feature.dtype == torch.float32
                and str(audio_feature.device).split(":")[0] == "cpu"
                and str(actual_lens.device).split(":")[0] == "cpu"):
            features = audio_feature.numpy()
            lengths = actual_lens.numpy().sum(axis=1)
            for feature, length in zip(features, lengths):
                audio_features.append(np.array(feature[:, :length], copy=True, order="C"))
                audio_feature_lens.append(length)
            return audio_features, audio_feature_lens

        if actual_lens is not None:
            mask_np = actual_lens.numpy() if hasattr(actual_lens, "numpy") else actual_lens
            actual_lens = np.asarray(mask_np).sum(axis=1)

        if audio_feature is not None and actual_lens is not None:
            features_np = (
                audio_feature.numpy() if hasattr(audio_feature, "numpy") else audio_feature
            )
            for feat, lens in zip(np.asarray(features_np), actual_lens):
                lens = int(lens)
                audio_features.append(torch.from_numpy(np.ascontiguousarray(feat[:, :lens])))
                audio_feature_lens.append(torch.from_numpy(np.asarray(lens, dtype=np.int64)))
        
        return audio_features, audio_feature_lens
    
    def _extract_audio_bounds(self, input_ids):
        """提取音频边界
        
        Args:
            input_ids: 输入的 token ids
            
        Returns:
            audio_bounds: 音频边界 Tensor
        """
        # [numpy 化] 同 _extract_tts_spk_bounds：torch.cat/hstack 的空输入在 CPU 后端不可靠，
        # numpy 侧原生支持，出口再转回 tensor。
        ids = input_ids.numpy() if hasattr(input_ids, "numpy") else np.asarray(input_ids)

        audio_start_idx = np.where(ids == self.id_audio_start)[0]
        audio_end_idx = np.where(ids == self.id_audio_end)[0]

        if len(audio_start_idx) != len(audio_end_idx):
            raise ValueError(
                f"Audio markers not paired! start={len(audio_start_idx)}, "
                f"end={len(audio_end_idx)}"
            )
        if (np.any(audio_start_idx >= audio_end_idx)
                or np.any(audio_start_idx[1:] <= audio_end_idx[:-1])):
            raise ValueError("Audio spans must be ordered, paired, and non-overlapping")

        bounds = []
        for start, end in zip(audio_start_idx, audio_end_idx):
            if (self.use_qwen_omni_tokens
                    and not np.all(ids[start + 1:end] == self.id_audio_pad)):
                raise ValueError(
                    f"Native audio span [{start + 1}, {end}) must contain only audio_pad tokens"
                )
            bounds.append((start + 1, end))

        # Whisper duplex can mix explicit system spans with legacy body slots.
        # Only markers outside explicit spans add bounds; fusion consumes them
        # in sequence order, regardless of which layout produced each interval.
        audio_idx = np.where(ids == self.id_audio)[0]
        if len(audio_start_idx) > 0:
            span_idx = np.searchsorted(audio_start_idx, audio_idx, side="right") - 1
            inside_span = (span_idx >= 0) & (audio_idx < audio_end_idx[span_idx])
            audio_idx = audio_idx[~inside_span]
        bounds.extend((index, index + 1) for index in audio_idx)
        audio_bounds = np.asarray(sorted(bounds), dtype=np.int64).reshape(-1, 2)

        return torch.from_numpy(audio_bounds)
    
    def _extract_tts_spk_bounds(self, input_ids, add_generation_prompt=False):
        """提取 TTS 和 SPK 边界
        
        Args:
            input_ids: 输入的 token ids
            add_generation_prompt: 是否添加生成提示
            
        Returns:
            tts_bounds: TTS 边界 Tensor
            spk_bounds: SPK 边界 Tensor  
            valid_spk_bounds: 有效的 SPK 边界 Tensor
        """
        # [numpy 化] 中间计算全走 numpy，出口转回 tensor（见 docs/MiniCPM-O音频取数静默hang之fork与tqdm死锁.md §5）。
        # 本函数在 CPU worker 里必炸：stage1 纯音频语料没有 TTS/SPK 段，
        # torch.zeros((0,2)) / hstack / vstack / zeros_like(空) 这些空张量构造在
        # mindspore CPU 后端会走 numpy.select 或拒绝 shape 含 0；numpy 侧全部原生支持。
        ids = input_ids.numpy() if hasattr(input_ids, "numpy") else np.asarray(input_ids)

        tts_start_idx = np.where(ids == self.tts_bos_id)[0]
        # 我们允许2类 tts eos：<|tts_eos|> 和 <|interrupt|>
        all_tts_end_idx = np.where((ids == self.tts_eos_id) | (ids == self.interrupt_id))[0]

        # 过滤 tts_end_idx：只保留前面是 tts_bos_id（而不是 asr_start_id）的
        tts_end_idx = []
        for end_pos in all_tts_end_idx:
            # 找到该 end 之前最近的开始标记
            prev_tts_bos = tts_start_idx[tts_start_idx < end_pos]
            prev_asr_start = np.where(ids[:end_pos] == self.asr_start_id)[0]

            if len(prev_tts_bos) > 0:
                last_tts_bos = int(prev_tts_bos[-1])
                last_asr_start = int(prev_asr_start[-1]) if len(prev_asr_start) > 0 else -1

                # 如果最近的开始标记是 tts_bos，保留这个 end
                if last_tts_bos > last_asr_start:
                    tts_end_idx.append(end_pos)

        tts_end_idx = np.array(tts_end_idx, dtype=np.int64) if tts_end_idx else np.zeros(0, dtype=np.int64)

        # 找出所有 chunk_tts_bos 的位置
        all_chunk_tts_start = np.where(ids == self.chunk_tts_bos_id)[0]
        chunk_end_idx = np.where(ids == self.chunk_eos_id)[0]
        chunk_tts_end_idx = np.where(ids == self.chunk_tts_eos_id)[0]

        # 过滤 chunk_tts_start：只保留后面跟着 chunk_tts_eos 的
        chunk_tts_start_idx = []
        for start_pos in all_chunk_tts_start:
            # 找到该 start 之后的第一个结束标记位置
            next_chunk_eos = chunk_end_idx[chunk_end_idx > start_pos]
            next_chunk_tts_eos = chunk_tts_end_idx[chunk_tts_end_idx > start_pos]

            # 确定哪个结束标记先出现
            if len(next_chunk_tts_eos) > 0:
                if len(next_chunk_eos) == 0 or next_chunk_tts_eos[0] < next_chunk_eos[0]:
                    # chunk_tts_eos 先出现，这是我们要的
                    chunk_tts_start_idx.append(start_pos)

        chunk_tts_start_idx = (
            np.array(chunk_tts_start_idx, dtype=np.int64)
            if chunk_tts_start_idx
            else np.zeros(0, dtype=np.int64)
        )

        # SPK bounds
        spk_start_idx = np.where(ids == self.spk_bos_id)[0]
        spk_end_idx = np.where(ids == self.spk_eos_id)[0]

        if len(spk_start_idx) != len(spk_end_idx):
            if self.is_qwen35_native:
                self._filter_qwen35_source_row(
                    "malformed_tts_markers",
                    detail=(
                        f"spk_bos={len(spk_start_idx)}, "
                        f"spk_eos={len(spk_end_idx)}"
                    ),
                )
            assert len(spk_start_idx) == len(spk_end_idx), \
                f"SPK markers not paired! spk_bos={len(spk_start_idx)}, spk_eos={len(spk_end_idx)}"

        spk_bounds = np.hstack(
            [(spk_start_idx + 1)[:, None], spk_end_idx[:, None]]
        ).astype(np.int64) if len(spk_start_idx) > 0 else np.zeros((0, 2), dtype=np.int64)
        
        # TTS bounds 处理
        if not add_generation_prompt:
            if len(tts_start_idx) != len(tts_end_idx):
                if self.is_qwen35_native:
                    self._filter_qwen35_source_row(
                        "malformed_tts_markers",
                        detail=(
                            f"tts_bos={len(tts_start_idx)}, "
                            f"tts_eos={len(tts_end_idx)}"
                        ),
                    )
                assert len(tts_start_idx) == len(tts_end_idx), \
                    f"TTS markers not paired! tts_bos={len(tts_start_idx)}, tts_eos={len(tts_end_idx)}"
            if len(chunk_tts_start_idx) != len(chunk_tts_end_idx):
                if self.is_qwen35_native:
                    self._filter_qwen35_source_row(
                        "malformed_tts_markers",
                        detail=(
                            f"chunk_tts_bos={len(chunk_tts_start_idx)}, "
                            f"chunk_tts_eos={len(chunk_tts_end_idx)}"
                        ),
                    )
                assert len(chunk_tts_start_idx) == len(chunk_tts_end_idx), \
                    f"Filtered chunk TTS markers not paired! chunk_tts_bos={len(chunk_tts_start_idx)}, chunk_tts_eos={len(chunk_tts_end_idx)}"

            # 确保 tts_bounds 和 chunk_tts_bounds 互斥
            assert not (len(tts_start_idx) > 0 and len(chunk_tts_start_idx) > 0), \
                f"Both TTS and chunk TTS markers found! Only one type should exist. tts_markers={len(tts_start_idx)}, chunk_tts_markers={len(chunk_tts_start_idx)}"

            if len(tts_start_idx) > 0:
                tts_bounds = np.hstack(
                    [(tts_start_idx + 1)[:, None], tts_end_idx[:, None]]
                ).astype(np.int64)
            elif len(chunk_tts_start_idx) > 0:
                # 由于 chunk_tts_start_idx 已经过滤过了，直接配对即可
                tts_bounds = np.hstack(
                    [(chunk_tts_start_idx + 1)[:, None], chunk_tts_end_idx[:, None]]
                ).astype(np.int64)
            else:
                tts_bounds = np.zeros((0, 2), dtype=np.int64)
        else:
            tts_bounds = None

        # 找出有效的 SPK bounds (后接 TTS 的 SPK)
        valid_spk_bounds = []
        if len(spk_bounds) > 0:
            # 整合所有 TTS 开始位置（包括普通和 chunk）
            tts_start_positions = []
            if len(tts_start_idx) > 0:
                tts_start_positions.append(tts_start_idx)
            if len(chunk_tts_start_idx) > 0:
                tts_start_positions.append(chunk_tts_start_idx)

            if tts_start_positions:
                all_tts_starts = np.concatenate(tts_start_positions)
                for bounds in spk_bounds:
                    if int(bounds[-1]) + 1 in all_tts_starts:  # 有效 spk 必须后接 tts
                        valid_spk_bounds.append(bounds)

        if valid_spk_bounds:
            valid_spk_bounds = np.vstack(valid_spk_bounds).astype(np.int64)
        else:
            # 如果没有有效的 spk_bounds，返回与 tts_bounds 相同形状的零张量
            valid_spk_bounds = (
                np.zeros_like(tts_bounds)
                if tts_bounds is not None
                else np.zeros((0, 2), dtype=np.int64)
            )

        # 出口转回 tensor：下游 collator/TTS 按 tensor 消费（tts_bounds 在
        # add_generation_prompt=True 时约定为 None，保持不变）
        return (
            torch.from_numpy(tts_bounds) if tts_bounds is not None else None,
            torch.from_numpy(spk_bounds),
            torch.from_numpy(valid_spk_bounds),
        )

    # def _extract_tts_spk_bounds_duplex(self, input_ids, add_generation_prompt=False):
    #     """提取 TTS 和 SPK 边界
        
    #     Args:
    #         input_ids: 输入的 token ids
    #         add_generation_prompt: 是否添加生成提示
            
    #     Returns:
    #         tts_bounds: TTS 边界 Tensor
    #         spk_bounds: SPK 边界 Tensor  
    #         valid_spk_bounds: 有效的 SPK 边界 Tensor
    #     """
    #     tts_start_idx = torch.where(input_ids == self.speak_id)[0]
    #     tts_end_idx = torch.where(input_ids == self.chunk_eos_id)[0]
        
    #     # SPK bounds
    #     spk_start_idx = torch.where(input_ids == self.spk_bos_id)[0]
    #     spk_end_idx = torch.where(input_ids == self.spk_eos_id)[0]
        
    #     assert len(spk_start_idx) == len(spk_end_idx), \
    #         f"SPK markers not paired! spk_bos={len(spk_start_idx)}, spk_eos={len(spk_end_idx)}"
        
    #     spk_bounds = torch.hstack(
    #         [(spk_start_idx + 1).unsqueeze(-1), spk_end_idx.unsqueeze(-1)]
    #     ) if len(spk_start_idx) > 0 else torch.zeros((0, 2), dtype=torch.long)
        
    #     # TTS bounds 处理
    #     if not add_generation_prompt:
    #         assert len(tts_start_idx) == len(tts_end_idx), \
    #             f"TTS markers not paired! speak={len(tts_start_idx)}, chunk_eos={len(tts_end_idx)}"
    #         tts_bounds = torch.hstack(
    #             [(tts_start_idx + 1).unsqueeze(-1), tts_end_idx.unsqueeze(-1)]
    #         ) if len(tts_start_idx) > 0 else torch.zeros((0, 2), dtype=torch.long)
    #     else:
    #         tts_bounds = None
        
    #     # 找出有效的 SPK bounds (后接 TTS 的 SPK)
    #     valid_spk_bounds = []
    #     if len(spk_bounds) > 0 and len(tts_start_idx) > 0:
    #         tts_start_list = tts_start_idx.numpy()
    #         for bounds in spk_bounds:
    #             if bounds[-1].item() + 1 in tts_start_list:  # 有效 spk 必须后接 tts
    #                 valid_spk_bounds.append(bounds)
        
    #     if valid_spk_bounds:
    #         valid_spk_bounds = torch.vstack(valid_spk_bounds)
    #     else:
    #         # 如果没有有效的 spk_bounds，返回与 tts_bounds 相同形状的零张量
    #         valid_spk_bounds = torch.zeros_like(tts_bounds) if tts_bounds is not None else torch.zeros((0, 2), dtype=torch.long)
        
    #     return tts_bounds, spk_bounds, valid_spk_bounds
    
    def _unify_asr_to_tts_schema(self, input_ids, raw_msg):
        """统一 ASR 标记到 TTS 标记的 schema
        
        Args:
            input_ids: 输入的 token ids
            raw_msg: 原始消息文本
            
        Returns:
            final_input_ids: 替换后的 token ids
            raw_msg: 替换后的原始消息
        """
        input_ids_np = input_ids.numpy() if hasattr(input_ids, "numpy") else input_ids
        final_input_ids_np = np.array(input_ids_np, copy=True, order="C")

        # Replacements are sequential: a destination may be a later source token.
        pairs = ((self.asr_start_id, self.tts_bos_id),
                 (self.asr_end_id, self.tts_eos_id),
                 (self.chunk_tts_eos_id, self.chunk_eos_id))
        for source, destination in pairs:
            final_input_ids_np[final_input_ids_np == source] = destination
        final_input_ids = torch.from_numpy(np.ascontiguousarray(final_input_ids_np))

        # 同步更新原始消息文本（如果以 <|interrupt|> 结尾，则不替换 asr_end）
        if raw_msg.endswith("<|interrupt|>"):
            raw_msg = raw_msg.replace(self.asr_start_str, self.tts_bos_str)
        else:
            raw_msg = raw_msg.replace(self.asr_start_str, self.tts_bos_str).replace(
                self.asr_end_str, self.tts_eos_str
            )
        return final_input_ids, raw_msg
    
    def _filter_qwen35_source_row(self, reason, *, detail=""):
        '把「一行源数据自身的确定性缺陷」变成**可提交的类型化过滤**（-D）。'
        record_itembuilder_failed(reason)
        if self.is_qwen35_native and Qwen35AudioSampleFilterError is not None:
            raise Qwen35AudioSampleFilterError(reason, detail=detail)
        return None

    def _process_image_bounds_and_sizes(self, all_model_inputs, images, raw_msg, conversations, ds_name):
        """处理图像边界和尺寸
        
        Args:
            all_model_inputs: 模型的所有输入
            images: 图像列表
            raw_msg: 原始消息（用于错误打印）
            conversations: 对话列表（用于错误打印）
            ds_name: 数据集名称（用于错误打印）
            
        Returns:
            bool: 处理成功返回 True，失败返回 False
        """
        self._last_image_bounds_error = None
        try:
            # image_bound 和后面的 tgt_sizes 必须基于同一套 patch 规则构建，否则会把上游偏差误记成 reshape 问题。
            build_success = build_image_bound(
                self.tokenizer,
                all_model_inputs,
                images,
                query_nums=self.vision_query_num,
                model_type=self.model_type,
                patch_size=self.patch_size,
                vision_patch_multiple=self.vision_patch_multiple,
            )
            if not build_success:
                raise ValueError("build_image_bound failed")

            # 这里同步改成使用真实 patch_size，避免仍然偷偷走老的固定 14。
            reshape_image_by_patch_and_get_tgt_sizes(
                all_model_inputs, patch_size=self.patch_size, model_type=self.model_type
            )
            return True
        except Exception as e:
            self._last_image_bounds_error = "%s: %s" % (
                type(e).__name__, str(e)[:120]
            )
            _debug_print_sample_data(raw_msg, conversations, ds_name, prefix="IMAGE_RESHAPE_ERROR")
            return False
    
    def _qwen35_visual_plan_components(self, visual_plans):
        '把官方 plan 切成**逐时间片**的精确分量（-C）。'
        components = []
        for plan_index, plan in enumerate(tuple(visual_plans)):
            prompt_token_ids = tuple(
                int(token_id) for token_id in plan.prompt_token_ids
            )
            if not prompt_token_ids:
                raise Qwen35NativeVisionError(
                    f"native visual plan {plan_index} has no prompt tokens"
                )
            plan_components = []
            cursor = 0
            for token_index, token_id in enumerate(prompt_token_ids):
                if token_id != self.id_image_end:
                    continue
                component = prompt_token_ids[cursor : token_index + 1]
                if component.count(self.id_image_start) != 1:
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

            grid_thw = tuple(int(value) for value in plan.grid_thw)
            if len(grid_thw) != 3:
                raise Qwen35NativeVisionError(
                    "native visual plan grid must be a single (T,H,W) row, got "
                    f"{grid_thw!r} (plan={plan_index})"
                )

            modality = str(plan.modality)
            if modality == "image":
                expected_components = 1
                expected_pad_id = getattr(self, "id_image_pad", -1)
            elif modality == "video":
                expected_components = grid_thw[0]
                expected_pad_id = getattr(self, "id_video_pad", -1)
                if len(plan.timestamps) != expected_components:
                    raise Qwen35NativeVisionError(
                        "native video timestamp/component count differs: "
                        f"timestamps={len(plan.timestamps)}, "
                        f"components={expected_components}"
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
            if (
                prompt_token_ids.count(expected_pad_id)
                != int(plan.visual_token_count)
            ):
                raise Qwen35NativeVisionError(
                    "native visual plan pad/token count differs: "
                    f"pads={prompt_token_ids.count(expected_pad_id)}, "
                    f"expected={plan.visual_token_count}, plan={plan_index}"
                )
            components.extend(plan_components)
        return tuple(components)

    def _mask_native_visual_targets(
        self,
        final_input_ids,
        targets,
        visual_plans=(),
    ):
        '带官方 plan 的视觉遮蔽（-C）—— 逐条对应 tiny `:4196-4227`。'
        if not self.is_qwen35_native:
            return targets
        visual_plans = tuple(visual_plans)
        input_ids_np = (
            final_input_ids.numpy() if hasattr(final_input_ids, "numpy") else final_input_ids
        )
        input_ids_np = np.asarray(input_ids_np)
        has_visual_span = bool(np.any(input_ids_np == self.id_image_start))
        _record_audio_event("native_visual_wrapper_reached")
        if bool(
            np.any(input_ids_np == getattr(self, "id_image_pad", -1))
            or np.any(input_ids_np == getattr(self, "id_video_pad", -1))
        ):
            _record_audio_event("native_visual_reached_with_visual_content")
        if has_visual_span and not visual_plans:
            _record_audio_event("native_visual_span_without_plans")
            raise Qwen35NativeVisionError(
                "native audio input has visual spans but no official plans"
            )
        if has_visual_span:
            _record_audio_event("native_visual_span_with_plans")
        components = self._qwen35_visual_plan_components(visual_plans)
        try:
            return mask_native_visual_targets(
                final_input_ids,
                targets,
                vision_start_id=self.id_image_start,
                vision_end_id=self.id_image_end,
                image_pad_id=getattr(self, "id_image_pad", -1),
                video_pad_id=getattr(self, "id_video_pad", -1),
                visual_component_token_ids=components,
            )
        except (AssertionError, ValueError) as error:
            raise Qwen35NativeVisionError(
                "native audio visual loss-mask parity failure: "
                f"{error}"
            ) from error

    def _build_targets(self, final_input_ids, conversations, ls_generated_targets=None,
                       qwen35_visual_plans=()):
        if self.use_ls_handler and len(conversations) > 1 and conversations[1].get("duplex", False):
            # targets already generated by ls_process，需要同步执行替换操作
            # 这条路径的 target 由 ls_process 生成，不会经过 build_target_duplex；
            # 因此必须在这里同步执行 empty-CoT 屏蔽。中间转 numpy 也避免
            # msadapter CPU 对布尔索引原地赋值的兼容性问题。
            _target_device = getattr(ls_generated_targets, "device", None)
            _target_np = (
                ls_generated_targets.numpy()
                if hasattr(ls_generated_targets, "numpy")
                else np.asarray(ls_generated_targets)
            ).copy()
            _target_np[_target_np == self.asr_start_id] = self.tts_bos_id
            _target_np[_target_np == self.asr_end_id] = self.tts_eos_id
            _target_np[_target_np == self.chunk_tts_eos_id] = self.chunk_eos_id
            _ids_np = (
                final_input_ids[0].numpy()
                if hasattr(final_input_ids[0], "numpy")
                else np.asarray(final_input_ids[0])
            )
            self._mask_empty_cot_predictions(_ids_np, _target_np[0])
            targets = torch.from_numpy(_target_np)
            if _target_device is not None:
                targets = targets.to(_target_device)
        elif len(conversations) > 1 and conversations[1].get("duplex", False):
            targets = self.build_target_duplex(final_input_ids)
        elif self.id_audio_end_old in final_input_ids:
            targets = self.audio_build_target_old(final_input_ids)
        else:
            targets = self.build_target(final_input_ids)
        return self._mask_native_visual_targets(
            final_input_ids,
            targets,
            qwen35_visual_plans,
        )
    
    def _save_input_ids_for_debug(self, all_model_inputs):
        """保存 input_ids 用于调试 ls_handler（永久函数）"""
        if os.getenv("SAVE_LS_DEBUG", "0") == "1" and "input_ids" in all_model_inputs:
            import json
            import datetime
            
            # 创建 debug 目录（如果不存在）
            debug_dir = "/home/cuijunbo/lib/train/debug_outputs"
            os.makedirs(debug_dir, exist_ok=True)
            
            debug_file = f"{debug_dir}/ls_handler_debug_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            debug_data = {
                "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
                "original_input_ids": all_model_inputs["input_ids"][0].tolist() if hasattr(all_model_inputs["input_ids"][0], 'tolist') else all_model_inputs["input_ids"][0],
                "audio_fps": getattr(self, 'audio_fps', 1),
                "ls_fps": getattr(self.ls_config, 'fps', 1) if self.ls_config else 1,
                "ls_mode": getattr(self.ls_config, 'mode', 'explicit') if self.ls_config else 'explicit',
                "ls_predict_mode": getattr(self.ls_config, 'predict_mode', 'listen_speak') if self.ls_config else 'listen_speak',
                "ls_enable_tts_markers": getattr(self.ls_config, 'enable_tts_markers', False) if self.ls_config else False,
            }
            
            # 如果有 tokenizer，也保存解码后的文本
            if hasattr(self, 'tokenizer'):
                try:
                    debug_data["decoded_text"] = self.tokenizer.decode(
                        all_model_inputs["input_ids"][0], 
                        skip_special_tokens=False
                    )
                except:
                    pass
            
            with open(debug_file, 'w') as f:
                json.dump(debug_data, f, indent=2, ensure_ascii=False)
            
            print(f"[LS_DEBUG] Saved input_ids to {debug_file}")
            exit()

    def _qwen35_native_video_plan(
        self, frame_list, processed_frames, frame_placeholder_list, content,
        ds_name, *, label, video_profile="simplex",
    ):
        '从 content 的  metadata 造官方视觉计划，并做两条 fail-closed 交叉校验。'
        from multimodal_common.utils.qwen35_visual_plan import (
            Qwen35NativeVisionError as _PlanError,
            Qwen35PresampledVideo,
            materialize_video,
        )

        frame_indices = []
        for _fr in frame_list:
            _idx = _fr.get("qwen35_source_frame_index") if isinstance(_fr, dict) else None
            if _idx is None:
                frame_indices = None
                break
            frame_indices.append(int(_idx))
        if frame_indices is None:
            _agg = content.get("qwen35_frame_indices")
            if _agg is not None and len(_agg) == len(frame_list):
                frame_indices = [int(v) for v in _agg]
        if frame_indices is None or len(frame_indices) != len(frame_list):
            raise _PlanError(
                f"qwen35 frame indices unavailable on the {label} path: "
                f"per_frame=None, aggregate="
                f"{None if content.get('qwen35_frame_indices') is None else len(content['qwen35_frame_indices'])}"
                f", frames={len(frame_list)}, ds_name={ds_name}"
            )
        source_fps = content.get("qwen35_source_fps")
        if (
            source_fps is None
            or not math.isfinite(float(source_fps))
            or float(source_fps) <= 0
        ):
            raise _PlanError(
                f"invalid Qwen3.5 source FPS on the {label} path: {source_fps}, "
                f"ds_name={ds_name}"
            )

        first_payload = frame_list[0]
        first_payload = (
            first_payload.get("frame") if isinstance(first_payload, dict) else first_payload
        )
        first_image = self._process_frame(first_payload)
        if first_image is None:
            raise _PlanError(
                f"failed to decode Qwen3.5 {label} video frame 0, ds_name={ds_name}"
            )
        source_width, source_height = first_image.size

        video = Qwen35PresampledVideo(
            frames=None,
            frame_indices=tuple(int(v) for v in frame_indices),
            source_fps=float(source_fps),
            source_total_num_frames=content.get("qwen35_source_total_num_frames"),
            source_width=int(source_width),
            source_height=int(source_height),
            source_duration=content.get("qwen35_source_duration"),
            video_backend=content.get("qwen35_video_backend", "formtrain-v3-presampled"),
        )
        plan = materialize_video(
            video,
            tokenize=lambda text: self.tokenizer.encode(text, add_special_tokens=False),
            height=int(source_height),
            width=int(source_width),
            video_profile=video_profile,
        )

        if len(processed_frames) != int(plan.grid_thw[0]):
            raise _PlanError(
                f"native {label} pixel-group/grid_t mismatch: "
                f"groups={len(processed_frames)}, grid_t={int(plan.grid_thw[0])}, "
                f"frames={len(frame_list)}, ds_name={ds_name}"
            )
        pixel_tokens = sum(holder.count(IMAGE_PAD) for holder in frame_placeholder_list)
        if pixel_tokens != int(plan.visual_token_count):
            raise _PlanError(
                f"native {label} pixel-token/plan mismatch: "
                f"pixels={pixel_tokens}, plan={int(plan.visual_token_count)}, "
                f"grid={tuple(plan.grid_thw)}, ds_name={ds_name}"
            )
        return plan

    def _qwen35_native_simplex_video_fragment(
        self, frame_list, processed_frames, frame_placeholder_list, content, ds_name,
    ):
        'simplex 帧路径（`_process_audio_turn_conversations`）的 native 片段。'
        from multimodal_common.utils.qwen35_visual_plan import qwen35_video_marker

        plan = self._qwen35_native_video_plan(
            frame_list, processed_frames, frame_placeholder_list, content,
            ds_name, label="simplex",
        )
        markers = [qwen35_video_marker(0, index) for index in range(len(frame_list))]
        fragment = _qwen35_splice_plan_into_markers(
            "".join(markers), plan, markers, label="simplex",
        )
        return fragment, plan

    def _prepare_qwen35_native_duplex_video(
        self, conversations, input_frame_list, raw_msg, images, ds_name,
    ):
        """Materialize each duplex unit independently, including temporal padding.

        One video plan per visual unit preserves the existing native schema.
        Neither the audio frontend nor the unit duration affects this grouping.
        """
        from multimodal_common.dataset.qwen35_vision_process import (
            QWEN35_PATCH_SIZE,
            preprocess_qwen35_video_frames,
        )
        from multimodal_common.utils.qwen35_visual_plan import (
            Qwen35NativeVisionError as _PlanError,
            Qwen35PresampledVideo,
            materialize_video,
            qwen35_video_marker,
        )

        frame_list = (
            input_frame_list.get("frame_list")
            if isinstance(input_frame_list, dict)
            else getattr(input_frame_list, "frame_list", None)
        )
        metadata = conversations[0].get("qwen35_video_metadata")
        if not frame_list or metadata is None:
            raise _PlanError(
                "native duplex video requires physical frames and "
                "qwen35_video_metadata from the audio packer"
            )
        image_event_count = raw_msg.count("<image>")
        if image_event_count != len(frame_list):
            raise _PlanError(
                "native duplex image-event/frame mismatch: "
                f"events={image_event_count}, frames={len(frame_list)}"
            )

        frame_indices = metadata.get("frame_indices")
        if frame_indices is None or len(frame_indices) != len(frame_list):
            raise _PlanError(
                "qwen35_frame_indices/frame_list mismatch: "
                f"{None if frame_indices is None else len(frame_indices)} "
                f"!= {len(frame_list)}"
            )
        source_fps = metadata.get("source_fps")
        if source_fps is None or not math.isfinite(float(source_fps)) or float(source_fps) <= 0:
            raise _PlanError(f"invalid Qwen3.5 source FPS: {source_fps}")

        unit_matches = list(re.finditer(r"<unit>.*?</unit>", raw_msg, re.DOTALL))
        unit_counts = [match.group(0).count("<image>") for match in unit_matches]
        if sum(unit_counts) != image_event_count:
            raise _PlanError(
                "native duplex image events must belong to a unit: "
                f"unit_events={sum(unit_counts)}, events={image_event_count}, ds_name={ds_name}"
            )

        plans, unit_images, parts = [], [], []
        frame_cursor = text_cursor = 0
        for unit_index, (match, count) in enumerate(zip(unit_matches, unit_counts)):
            if not count:
                continue
            pil_frames = []
            for frame in frame_list[frame_cursor:frame_cursor + count]:
                payload = frame.get("frame") if isinstance(frame, dict) else frame
                decoded = self._process_frame(payload)
                if decoded is None:
                    raise _PlanError(f"failed to decode duplex frame in unit {unit_index}")
                pil_frames.append(decoded)
            # Even a singleton is a video unit: [F] -> [F,F]. Never combine
            # frames from different units to fill a temporal patch.
            pixels, tgt_sizes, token_counts = preprocess_qwen35_video_frames(
                pil_frames, video_profile="duplex",
            )
            grid_h, grid_w = tgt_sizes[0]
            grid = (len(pixels), grid_h, grid_w)
            expected_shape = (
                3, QWEN35_TEMPORAL_PATCH_SIZE,
                grid_h * QWEN35_PATCH_SIZE, grid_w * QWEN35_PATCH_SIZE,
            )
            if (len(tgt_sizes) != len(pixels) or len(token_counts) != len(pixels)
                    or any(tuple(tgt) != (grid_h, grid_w) for tgt in tgt_sizes)
                    or any(tuple(pixel.shape) != expected_shape for pixel in pixels)):
                raise _PlanError(f"native duplex pixel geometry mismatch in unit {unit_index}")
            video = Qwen35PresampledVideo(
                frames=None,
                frame_indices=tuple(int(v) for v in frame_indices[frame_cursor:frame_cursor + count]),
                source_fps=float(source_fps),
                source_total_num_frames=metadata.get("source_total_num_frames"),
                source_width=pil_frames[0].width,
                source_height=pil_frames[0].height,
                source_duration=metadata.get("source_duration"),
                video_backend=metadata.get("video_backend", "formtrain-duplex-presampled"),
            )
            plan = materialize_video(
                video,
                tokenize=lambda text: self.tokenizer.encode(text, add_special_tokens=False),
                grid=grid,  # Actual pixel geometry is the source of truth.
                prompt_ordinal=len(plans),
                modality_index=len(plans),
                video_profile="duplex",
            )
            if sum(token_counts) != plan.visual_token_count:
                raise _PlanError(f"native duplex pixel-token/plan mismatch in unit {unit_index}")

            markers = [qwen35_video_marker(unit_index, index) for index in range(count)]
            marker_iter = iter(markers)
            unit_text = re.sub(r"<image>", lambda _: next(marker_iter), match.group(0))
            unit_text = _qwen35_splice_plan_into_markers(
                unit_text, plan, markers, label=f"duplex unit {unit_index}",
            )
            parts.extend((raw_msg[text_cursor:match.start()], unit_text))
            text_cursor = match.end()
            frame_cursor += count
            plans.append(plan)
            unit_images.extend(pixels)
        parts.append(raw_msg[text_cursor:])
        images.extend(unit_images)
        return "".join(parts), tuple(plans)

    def _validate_qwen35_duplex_visual_units(self, row, unit_frame_counts, plans):
        """Check per-unit visual ownership after tokenization and LS processing."""
        row = np.asarray(row)
        starts = np.flatnonzero(row == self.id_unit_start)
        ends = np.flatnonzero(row == self.id_unit_end)
        if len(starts) != len(unit_frame_counts) or len(ends) != len(starts):
            raise ValueError("native duplex unit boundary count changed after processor/LS")
        if (np.any(ends <= starts)
                or (len(starts) > 1 and np.any(starts[1:] <= ends[:-1]))):
            raise ValueError("native duplex unit boundaries overlap after processor/LS")
        if len(plans) != sum(count > 0 for count in unit_frame_counts):
            raise ValueError("native duplex visual unit/plan count mismatch")
        plan_iter = iter(plans)
        total_components = 0
        for unit_index, (start, end, frame_count) in enumerate(zip(starts, ends, unit_frame_counts)):
            unit = row[start + 1:end]
            components = (
                self._qwen35_visual_plan_components((next(plan_iter),))
                if frame_count else ()
            )
            visual_starts = np.flatnonzero(unit == self.id_image_start)
            visual_ends = np.flatnonzero(unit == self.id_image_end)
            if len(visual_starts) != len(components) or len(visual_ends) != len(components):
                raise ValueError(f"native duplex visual ownership changed in unit {unit_index}")
            cursor = 0
            for visual_end, component in zip(visual_ends, components):
                component_start = int(visual_end) + 1 - len(component)
                if (component_start < cursor
                        or tuple(unit[component_start:visual_end + 1]) != component):
                    raise ValueError(f"native duplex visual component changed in unit {unit_index}")
                cursor = int(visual_end) + 1
            total_components += len(components)
        if (np.count_nonzero(row == self.id_image_start) != total_components
                or np.count_nonzero(row == self.id_image_end) != total_components):
            raise ValueError("native duplex visual component outside units")

    def build_item(self,
                conversations,
                ds_name=None,
                add_generation_prompt=False,
                return_llm_audio=False,
                return_metadata=False,
                ):
        messages, llm_audios, tts_audios, tts_texts, streaming_tts_text_masks, targets,images,all_tts_split_lens,all_tts_split_times,is_first_turn = [], [], [], [], [], [], [], [], [], []
        ds_name = conversations[1].get("sample_idx", {}).get("dataset_info_name", ds_name)
        
        # ItemBuilder IO 统计：记录输入
        record_itembuilder_input(ds_name if ds_name else "unknown")
        
        # 缓存调试信息，供深层调用在抛错时附带打印
        try:
            self._debug_ds_name = ds_name
            self._debug_sample_idx = conversations[1].get("sample_idx", {})
        except Exception:
            pass
        
        # 最外层异常兜底：捕获所有未处理的异常
        try:
            return self._build_item_internal(
                conversations, ds_name, add_generation_prompt, 
                return_llm_audio, return_metadata,
                messages, llm_audios, tts_audios, tts_texts, 
                streaming_tts_text_masks, targets, images, 
                all_tts_split_lens, all_tts_split_times, is_first_turn
            )
        except _TYPED_FILTER_PASSTHROUGH:
            raise
        except Exception as e:
            import traceback
            exc_name = type(e).__name__
            logger.error(f"[build_item] 未处理异常: ds={ds_name}, {exc_name}: {e}")
            traceback.print_exc()
            _record_audio_failure(f"unhandled_{exc_name}", source=str(e)[:120])
            return None
    
    def _build_item_internal(self,
                conversations,
                ds_name,
                add_generation_prompt,
                return_llm_audio,
                return_metadata,
                messages, llm_audios, tts_audios, tts_texts,
                streaming_tts_text_masks, targets, images,
                all_tts_split_lens, all_tts_split_times, is_first_turn
                ):
        """build_item 的内部实现，被外层异常兜底包裹"""
        qwen35_visual_plans = []
        duplex_visual_frame_counts = None
        duplex_audio_span_lengths = None
        duplex_system_audio_count = 0
        # 提前兜一个 raw_msg，保证深层异常打印时至少能带出原始样本文本。
        raw_msg = ""
        if isinstance(conversations, (list, tuple)) and len(conversations) > 0:
            first_conversation = conversations[0]
            if isinstance(first_conversation, dict):
                raw_msg = first_conversation.get("msg", "")
        if conversations[1].get("duplex", False):
            if not self.is_qwen35_native and conversations[1].get("has_audio_output", False):
                ai_output_audio = conversations[0].get("ai_output_audio") or []
                ai_turn_duration = conversations[0].get("ai_turn_duration")
                max_tts_samples = _get_s3tokenizer_max_audio_samples()
                (
                    duration_ok,
                    duration_reason,
                    duration_index,
                    duration_seconds,
                    predicted_samples,
                ) = _precheck_duplex_tts_durations(
                    ai_turn_duration,
                    len(ai_output_audio),
                    self.tts_sample_rate,
                    max_tts_samples,
                )
                if not duration_ok:
                    sample_idx = conversations[1].get("sample_idx")
                    logger.warning(
                        "[S3_LENGTH_GUARD_EARLY] drop duplex item before decode: "
                        f"reason={duration_reason}, dataset={ds_name}, "
                        f"sample_idx={sample_idx}, turn_index={duration_index}, "
                        f"duration={duration_seconds}, "
                        f"predicted_samples={predicted_samples}, "
                        f"limit={max_tts_samples}, "
                        f"sample_rate={self.tts_sample_rate}"
                    )
                    if ITEMBUILDER_STATS_AVAILABLE:
                        record_itembuilder_failed(
                            f"tts_audio_early_{duration_reason}"
                        )
                    return None

            input_frame_list = conversations[0]["input_frame_list"]
            # 记录是否需要 HD_SLICE 二次处理
            # 通过环境变量 DUPLEX_HD_SLICE_PROB 控制概率，默认 0（关闭）
            # 如果 train_unit 设置了 skip_hd_slice，则跳过 HD slice
            if self.model_type == "qwen35_native" or conversations[1].get('skip_hd_slice', False):
                enable_duplex_hd_slice = False
            else:
                duplex_hd_slice_prob = float(os.environ.get('DUPLEX_HD_SLICE_PROB', '0'))
                enable_duplex_hd_slice = random.random() < duplex_hd_slice_prob
            
            if input_frame_list is not None:
                raw_msg = (
                    conversations[0]["msg"]
                    .replace("<audio>", "<|audio|>")
                )
                if self.is_qwen35_native:
                    duplex_visual_frame_counts = [
                        unit.count("<image>")
                        for unit in re.findall(r"<unit>.*?</unit>", raw_msg, re.DOTALL)
                    ]
                    raw_msg, _native_plans = self._prepare_qwen35_native_duplex_video(
                        conversations, input_frame_list, raw_msg, images, ds_name,
                    )
                    qwen35_visual_plans.extend(_native_plans)
                    frame_placeholder_list = []
                else:
                    processed_frames, grid_list, frame_placeholder_list = self._process_frame_list(
                        input_frame_list.frame_list,
                        max_slice_nums=1,
                        scale_resolution=448,
                        num_threads=self.frame_process_threads,
                        raw_msg=raw_msg,
                    )
                    images.extend(processed_frames)
                    raw_msg = self._replace_image_tags_with_frame_placeholders(
                        raw_msg, frame_placeholder_list
                    )
                
                # 保存帧信息用于可能的 HD_SLICE 二次处理
                # fps 必须由 input_frame_list 提供，不使用默认值
                if not hasattr(input_frame_list, 'fps'):
                    raise ValueError(f"input_frame_list 必须包含 fps 属性，ds_name: {ds_name}")
                duplex_frame_info = {
                    'frame_list': input_frame_list.frame_list,
                    'fps': input_frame_list.fps,
                    'original_placeholder': self.image_placeholder,
                    # HD_SLICE 二次重建时也复用这一份动态 placeholder 元信息。
                    'frame_placeholder_list': frame_placeholder_list,
                    'enable_hd_slice': enable_duplex_hd_slice,
                }
            else:
                raw_msg = (
                    conversations[0]["msg"]
                    .replace("<image>", "")
                    .replace("<audio>", "<|audio|>")
                )
                duplex_frame_info = None  # 没有帧时设为 None
            raw_msg = self.parse_to_messages_duplex(raw_msg)
            
            # print(f"raw_msg: {raw_msg}")
            
            lang = detect_lang(raw_msg)
            if conversations[0]["sys_prompt_audio"] is not None:
                audio_waveform = self._process_audio(
                    conversations[0]["sys_prompt_audio"],
                    self.llm_sample_rate,
                    need_trim=True,
                )
                llm_audios.append(audio_waveform)
                if getattr(self, "_qwen_audio_placeholder_for_waveform", None):
                    audio_placeholder = self._qwen_audio_placeholder_for_waveform(audio_waveform)
                else:
                    audio_placeholder = self.get_audio_placeholder(audio_waveform.shape[0])
                raw_msg = '<|im_start|>system\n' + conversations[0]['sys_prompt_text'] + conversations[0]['prefix_query'] + '\n' + audio_placeholder + '<|im_end|>' + raw_msg
            else:
                raw_msg = '<|im_start|>system\n' + conversations[0]['sys_prompt_text'] + conversations[0]['prefix_query'] + '<|im_end|>' + raw_msg

            if (conversations[0]['input_audio_list'] is not None
                    and getattr(self, "_qwen_audio_formula", False)):
                llm_audios.extend(self._process_qwen_duplex_audio(
                    conversations[0]['input_audio_list'].audio_buffer
                ))
            elif conversations[0]['input_audio_list'] is not None:
                for audio in slice_audio_per_window(conversations[0]['input_audio_list'].audio_buffer, window_duration=30):
                    buffer_duration = get_audio_duration(audio)
                    
                    # 检查音频时长是否为整数
                    if not buffer_duration.is_integer():
                        if random.random() < 0.01: # 1%概率打印
                            logger.warning(f"Audio duration must be an integer, but got {buffer_duration} in dataset: {ds_name}")
                        target_duration = math.ceil(buffer_duration)
                        audio = pad_audio_to_1s(audio_bytes=audio, target_duration=target_duration, target_sample_rate=self.llm_sample_rate)
                    llm_audios.append(self._process_audio(audio, self.llm_sample_rate, need_trim=True, call_position="process_input_audio_list"))
            else:
                raw_msg = raw_msg.replace("<|audio|>", "")
            if conversations[0]['input_audio_list'] is None and conversations[0]['sys_prompt_audio'] is not None:
                logger.warning(f"WARNING: input_audio_list is None, raw_msg: {raw_msg} but sys_prompt_audio is not None")
            if getattr(self, "_qwen_audio_formula", False) and llm_audios:
                duplex_system_audio_count = raw_msg.count("<|audio_start|>")
                try:
                    duplex_audio_span_lengths = self._qwen_duplex_audio_span_lengths(
                        llm_audios, duplex_system_audio_count
                    )
                    raw_msg = self._replace_qwen_duplex_audio_markers(
                        raw_msg, llm_audios, span_lengths=duplex_audio_span_lengths
                    )
                except ValueError as exc:
                    return self._filter_qwen35_source_row(
                        "duplex_audio_unit_mismatch", detail=f"dataset={ds_name}, {exc}"
                    )
            if lang == LangType.ZH_EN:
                if isinstance(self.tokenizer, Qwen2TokenizerFast):
                    if self.use_qwen_omni_tokens:
                        raw_msg = raw_msg.replace("<|vision_end|> ", "<|vision_end|>").replace(" </unit>", "</unit>").replace("<|audio|> ", "<|audio|>").replace(" <|audio|>", "<|audio|>").replace("<|audio|>", "<|audio|>").replace("<|vision_end|>", "<|vision_end|>")
                    else:
                        raw_msg = raw_msg.replace("</image> ", "</image>").replace(" </unit>", "</unit>").replace("<|audio|> ", "<|audio|>").replace(" <|audio|>", "<|audio|>").replace("<|audio|>", "<|audio|>").replace("</image>", "</image>")
            elif lang == LangType.EN:
                if isinstance(self.tokenizer, Qwen2TokenizerFast):
                    if self.use_qwen_omni_tokens:
                        raw_msg = raw_msg.replace("<|vision_end|> ", "<|vision_end|>").replace(" </unit>", "</unit>").replace("<|audio|> ", "<|audio|>").replace(" <|audio|>", "<|audio|>").replace("<|audio|>", "<|audio|> ").replace("<|vision_end|>", "<|vision_end|> ").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("<|vision_end|> <|audio|>", "<|vision_end|><|audio|>").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("<|vision_end|> <|audio|>", "<|vision_end|><|audio|>").replace("<|vision_end|> </unit>", "<|vision_end|></unit>").replace(" <tts_text_bos>", "<tts_text_bos>").replace("<tts_text_bos> ", "<tts_text_bos>").replace("<tts_text_bos>", "<tts_text_bos> ").replace(" <|listen|>", "<|listen|>").replace(" <|turn_eos|>", "<|turn_eos|>").replace(" <|spk|>", "<|spk|>").replace(" <|speak|>", "<|speak|>").replace(" <|turn_bos|>", "<|turn_bos|>")
                    else:
                        raw_msg = raw_msg.replace("</image> ", "</image>").replace(" </unit>", "</unit>").replace("<|audio|> ", "<|audio|>").replace(" <|audio|>", "<|audio|>").replace("<|audio|>", "<|audio|> ").replace("</image>", "</image> ").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("</image> <|audio|>", "</image><|audio|>").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("</image> <|audio|>", "</image><|audio|>").replace("</image> </unit>", "</image></unit>").replace(" <|tts_bos|>", "<|tts_bos|>").replace("<|tts_bos|> ", "<|tts_bos|>").replace("<|tts_bos|>", "<|tts_bos|> ").replace(" <|listen|>", "<|listen|>").replace(" <|turn_eos|>", "<|turn_eos|>").replace(" <|spk|>", "<|spk|>").replace(" <|speak|>", "<|speak|>").replace(" <|turn_bos|>", "<|turn_bos|>")
            else:
                if os.environ.get("DEBUG_AUDIO_BUILDER", "0") == "1":
                    logger.warning(f"WARNING: Unsupported language: {lang}, raw_msg: {raw_msg.replace('<|audio|>', '').replace('<unit>', '').replace('<unk>', '').replace('<image>', '').replace('</image>', '')}")
                # if isinstance(self.tokenizer, Qwen2TokenizerFast):
                #     raw_msg = raw_msg.replace("</image> ", "</image>").replace(" </unit>", "</unit>").replace("<|audio|> ", "<|audio|>").replace(" <|audio|>", "<|audio|>").replace("<|audio|>", "<|audio|> ").replace("</image>", "</image> ").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("</image> <|audio|>", "</image><|audio|>").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("</image> <|audio|>", "</image><|audio|>").replace("</image> </unit>", "</image></unit>")
                return self._filter_qwen35_source_row(
                    "unsupported_lang",
                    detail=f"dataset={ds_name}, language={lang}",
                )
            if self.use_qwen_omni_tokens:
                raw_msg = raw_msg.replace(" <|listen|>", "<|listen|>").replace(" <|turn_eos|>", "<|turn_eos|>").replace(" <|spk|>", "<|spk|>").replace(" <|speak|>", "<|speak|>").replace(" <|turn_bos|>", "<|turn_bos|>").replace(" <tts_pad>", "<tts_pad>").replace(" <|interrupt|>", "<|interrupt|>").replace(" <|chunk_eos|>", "<|chunk_eos|>").replace(" <|chunk_tts_eos|>", "<|chunk_tts_eos|>").replace("<|vision_end|> <|vision_start|>","<|vision_end|><|vision_start|>")
            else:
                raw_msg = raw_msg.replace(" <|listen|>", "<|listen|>").replace(" <|turn_eos|>", "<|turn_eos|>").replace(" <|spk|>", "<|spk|>").replace(" <|speak|>", "<|speak|>").replace(" <|turn_bos|>", "<|turn_bos|>").replace(" <|tts_pad|>", "<|tts_pad|>").replace(" <|interrupt|>", "<|interrupt|>").replace(" <|chunk_eos|>", "<|chunk_eos|>").replace(" <|chunk_tts_eos|>", "<|chunk_tts_eos|>").replace("</image> <image>","</image><image>")
        else:
            # 单工数据没有 duplex_frame_info
            duplex_frame_info = None
            
            is_omni_data, convs = self.check_is_omni_data(conversations)

            
            if is_omni_data:
                (
                    messages,
                    llm_audios,
                    tts_audios,
                    tts_texts,
                    streaming_tts_text_masks,
                    images,
                    all_tts_split_times,
                    all_tts_split_lens,
                    _omni_plans,
                ) = self._process_omni_turn_conversations(convs)
                qwen35_visual_plans.extend(_omni_plans)
            else:
                (
                    messages, 
                    llm_audios, 
                    tts_audios, 
                    tts_texts, 
                    streaming_tts_text_masks, 
                    all_tts_split_times, 
                    all_tts_split_lens, 
                    images,
                    _simplex_plans,
                ) = self._process_audio_turn_conversations(convs, ds_name)
                qwen35_visual_plans.extend(_simplex_plans)

            try:
                if len(messages) == 0:
                    logger.warning(f"EMPTY_MESSAGES: ds_name: {ds_name}")
                    record_itembuilder_failed("empty_messages")
                    return None

                raw_msg = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=add_generation_prompt,
                    tokenize=False,
                    enable_thinking=False,  # 这是 qwen3 的参数
                )
            except Exception as e:
                _debug_print_sample_data(raw_msg, conversations, ds_name, prefix="CHAT_TEMPLATE_ERROR")
                record_itembuilder_failed("chat_template_error")
                return None
        
        # 11.10 temperal hard code: disable multiturn
        # is_first_turn = [False] * len(all_tts_split_times)
        is_first_turn = [True] * len(all_tts_split_times)
        if len(all_tts_split_times) > 0:
            is_first_turn[0] = True
        
        # logger.info(f"llm_audios: {llm_audios}")
        
        # 用于存储 ls_handler 生成的 targets
        ls_generated_targets = None

        try:
            # print("raw msg 2:", raw_msg) # 这里已经不正常了
            if self.use_qwen_omni_tokens:
                raw_msg = normalize_tts_pad_tag(raw_msg)
                _validate_audio_prompt_markers(raw_msg, self.use_qwen_omni_tokens)
            all_model_inputs = self.processor(
                    llm_text_merged=raw_msg,
                    llm_audio_list=llm_audios if llm_audios else None,
                    tts_text_list=tts_texts,
                    tts_audio_list=tts_audios,
                    llm_sample_rate=self.llm_sample_rate,
                )

            # The native FBank extractor owns the frame boundary.  Reconcile
            # token ids after feature extraction so WAV resampling,
            # 30-second splitting, omni timing, and duplex timing all share
            # exactly the same token count.  Editing the raw string here is
            # unsafe: `<|audio|>` is a control marker, while `<|audio_pad|>`
            # is a context slot and the tokenizer expands them differently.
            if getattr(self, "_qwen_audio_formula", False) and llm_audios:
                _feature_mask = all_model_inputs.get("feature_attention_mask")
                _input_features = all_model_inputs.get("input_features")
                _features_for_alignment = []
                if _feature_mask is not None and _input_features is not None:
                    _feature_mask_np = (
                        _feature_mask.numpy()
                        if hasattr(_feature_mask, "numpy") else _feature_mask
                    )
                    _input_features_np = (
                        _input_features.numpy()
                        if hasattr(_input_features, "numpy") else _input_features
                    )
                    for _feature, _mask in zip(
                        np.asarray(_input_features_np), np.asarray(_feature_mask_np)
                    ):
                        _frames = int(_mask.sum())
                        _features_for_alignment.append(_feature[:, :_frames])
                _expected_audio_tokens, _expected_per_tokens = _compute_total_tokens_from_features(
                    _features_for_alignment, self.pool_step
                )

                _input_ids = all_model_inputs.get("input_ids")
                _input_ids_np = (
                    _input_ids.numpy()
                    if hasattr(_input_ids, "numpy")
                    else np.asarray(_input_ids)
                )
                _row = np.asarray(_input_ids_np[0])
                _audio_start_id = int(self.audio_start_id)
                _audio_end_id = int(self.audio_end_id)
                _audio_pad_id = getattr(self, "id_audio_pad", None)
                _audio_pad_id = int(_audio_pad_id) if _audio_pad_id is not None else None
                _starts = np.flatnonzero(_row == _audio_start_id)
                _ends = np.flatnonzero(_row == _audio_end_id)
                if duplex_audio_span_lengths is not None:
                    _actual_duplex_lengths = self._qwen_duplex_audio_span_lengths(
                        llm_audios, duplex_system_audio_count, _expected_per_tokens
                    )
                    if _actual_duplex_lengths != duplex_audio_span_lengths:
                        raise ValueError(
                            "Huanyu duplex feature token budget changed after processor: "
                            f"expected={duplex_audio_span_lengths}, "
                            f"actual={_actual_duplex_lengths}"
                        )
                    self._validate_qwen_duplex_audio_spans(_row, _actual_duplex_lengths)
                if _audio_pad_id is not None and len(_starts) > 0:
                    if len(_starts) != len(_ends):
                        raise ValueError(
                            "Huanyu audio span markers are unbalanced after "
                            f"processor: starts={len(_starts)}, ends={len(_ends)}"
                        )

                    # A duplex timeline has one native span per audio event,
                    # while the processor has one feature row per waveform.
                    # They are different axes.  Only the aggregate number of
                    # audio_pad slots must equal the flattened Huanyu output.
                    _span_lengths = []
                    _span_valid = True
                    for _span_idx, (_start, _end) in enumerate(zip(_starts, _ends)):
                        if _end <= _start:
                            raise ValueError(
                                "invalid Huanyu audio span after processor: "
                                f"span={_span_idx}, start={_start}, end={_end}"
                            )
                        _interior = _row[_start + 1 : _end]
                        _span_lengths.append(int(len(_interior)))
                        _span_valid &= bool(
                            len(_interior) > 0
                            and np.all(_interior == _audio_pad_id)
                        )

                    _actual_audio_tokens = int(sum(_span_lengths))
                    _needs_rebuild = (
                        not _span_valid
                        or _actual_audio_tokens != int(_expected_audio_tokens)
                    )
                    if _needs_rebuild:
                        # Duplex spans were strictly validated above. Only
                        # non-duplex paths may use proportional reconciliation.
                        _span_count = len(_starts)
                        if int(_expected_audio_tokens) < _span_count:
                            raise ValueError(
                                "Huanyu audio timeline has more native spans "
                                "than encoder tokens: "
                                f"spans={_span_count}, "
                                f"tokens={_expected_audio_tokens}"
                            )

                        # Preserve the existing temporal distribution when it
                        # is available, while guaranteeing at least one pad in
                        # every LS event.  The largest-remainder allocation is
                        # deterministic and handles partial final units.
                        _span_weights = np.asarray(
                            [max(length, 1) for length in _span_lengths],
                            dtype=np.float64,
                        )
                        _target_span_lengths = np.ones(_span_count, dtype=np.int64)
                        _remaining = int(_expected_audio_tokens) - _span_count
                        if _remaining > 0:
                            _quotas = (
                                _remaining
                                * _span_weights
                                / float(_span_weights.sum())
                            )
                            _extra = np.floor(_quotas).astype(np.int64)
                            _target_span_lengths += _extra
                            _left = _remaining - int(_extra.sum())
                            if _left > 0:
                                _fractional_order = np.argsort(
                                    -( _quotas - _extra), kind="stable"
                                )
                                for _idx in _fractional_order[:_left]:
                                    _target_span_lengths[int(_idx)] += 1
                    else:
                        _target_span_lengths = np.asarray(
                            _span_lengths, dtype=np.int64
                        )

                    # Rebuild every span independently.  A global token delta
                    # is incorrect for duplex timelines because each timeline
                    # event has its own audio_start/audio_end bounds.
                    _new_parts = []
                    _mask_parts = []
                    _cursor = 0
                    _mask_np = None
                    _attention_mask = all_model_inputs.get("attention_mask")
                    if _attention_mask is not None:
                        _mask_np = _attention_mask.numpy()
                    _changed = False
                    for _span_idx, (_start, _end) in enumerate(zip(_starts, _ends)):
                        _expected = int(_target_span_lengths[_span_idx])
                        _actual = int(_end - _start - 1)
                        _new_parts.extend(
                            (_row[_cursor : _start + 1],
                             np.full(_expected, _audio_pad_id, dtype=_row.dtype),
                             _row[_end : _end + 1])
                        )
                        if _mask_np is not None:
                            _mask_parts.extend(
                                (_mask_np[:, _cursor : _start + 1],
                                 np.ones(
                                     (_mask_np.shape[0], _expected),
                                     dtype=_mask_np.dtype,
                                 ),
                                 _mask_np[:, _end : _end + 1])
                            )
                        _cursor = int(_end + 1)
                        _changed |= _actual != _expected or not _span_valid
                    _new_parts.append(_row[_cursor:])
                    if _mask_np is not None:
                        _mask_parts.append(_mask_np[:, _cursor:])
                    if _changed:
                        _new_row = np.concatenate(_new_parts)
                        _new_ids_np = np.asarray([_new_row], dtype=_input_ids_np.dtype)
                        all_model_inputs["input_ids"] = torch.from_numpy(
                            _new_ids_np
                        ).to(dtype=_input_ids.dtype, device=_input_ids.device)
                        if _mask_np is not None:
                            _new_mask_np = np.concatenate(_mask_parts, axis=1)
                            all_model_inputs["attention_mask"] = torch.from_numpy(
                                _new_mask_np
                            ).to(
                                dtype=_attention_mask.dtype,
                                device=_attention_mask.device,
                            )
                        raw_msg = self.tokenizer.decode(
                            all_model_inputs["input_ids"][0],
                            skip_special_tokens=False,
                        )
                        if os.environ.get("OMNI_DEBUG_QWEN_ALIGN", "0") == "1":
                            logger.warning(
                                "[huanyu] reconciled audio spans from features: "
                                f"actual={_actual_audio_tokens}, "
                                f"expected={_expected_audio_tokens}, "
                                f"spans={len(_starts)}, ds={ds_name}"
                            )
                elif os.environ.get("OMNI_DEBUG_QWEN_ALIGN", "0") == "1":
                    _actual_audio_tokens = (
                        int(np.count_nonzero(_row == _audio_pad_id))
                        if _audio_pad_id is not None
                        else -1
                    )
                    if _actual_audio_tokens == _expected_audio_tokens:
                        logger.info(
                            "[huanyu] verified aggregate audio spans: "
                            f"feature_rows={len(_expected_per_tokens)}, "
                            f"audio_spans={len(_starts)}, "
                            f"audio_tokens={_actual_audio_tokens}, ds={ds_name}"
                        )
                    else:
                        logger.warning(
                            "[huanyu] cannot reconcile audio spans: "
                            f"feature_rows={len(_expected_per_tokens)}, "
                            f"audio_start={len(_starts)}, audio_end={len(_ends)}, "
                            f"actual_tokens={_actual_audio_tokens}, "
                            f"expected_tokens={_expected_audio_tokens}, ds={ds_name}"
                        )
            if qwen35_visual_plans:
                all_model_inputs["qwen35_visual_plans"] = tuple(qwen35_visual_plans)
            
            # 保存 input_ids 用于调试（永久函数）
            self._save_input_ids_for_debug(all_model_inputs)
            if self.use_ls_handler and conversations[1].get("duplex", False):
                input_ids, ls_generated_targets = ls_process(all_model_inputs["input_ids"], self.ls_ids, self.ls_config)
                all_model_inputs["input_ids"] = input_ids
                raw_msg = self.tokenizer.decode(all_model_inputs["input_ids"][0], skip_special_tokens=False)
            if duplex_visual_frame_counts is not None:
                _duplex_row = all_model_inputs["input_ids"][0]
                _duplex_row = (
                    _duplex_row.numpy() if hasattr(_duplex_row, "numpy")
                    else np.asarray(_duplex_row)
                )
                self._validate_qwen35_duplex_visual_units(
                    _duplex_row, duplex_visual_frame_counts, qwen35_visual_plans,
                )
                if duplex_audio_span_lengths is not None:
                    self._validate_qwen_duplex_audio_spans(_duplex_row, duplex_audio_span_lengths)
        except Exception as e:
            import traceback
            traceback.print_exc()
            _debug_print_sample_data(raw_msg, conversations, ds_name, prefix=f"PROCESSOR_ERROR{e}")
            record_itembuilder_failed("processor_error")
            return None
        # _debug_print_sample_data(raw_msg, conversations, ds_name, prefix="PROCESSOR_ERROR")
        allow_overlength_materialization = bool(
            conversations[1].get(
                "_qwen35_allow_overlength_materialization",
                False,
            )
        )
        if (
            len(all_model_inputs["input_ids"][0]) > self.max_llm_token_len
            and not (
                self.is_qwen35_native
                and allow_overlength_materialization
            )
        ):
            if random.random() < 0.1 or os.environ.get("DEBUG_AUDIO_BUILDER", "0") == "1":
                _debug_print_sample_data(raw_msg, conversations, ds_name, prefix=f"INPUT_TOO_LONG_{len(all_model_inputs['input_ids'][0])}")
            return self._filter_qwen35_source_row(
                "input_too_long",
                detail=(
                    f"dataset={ds_name}, length={len(all_model_inputs['input_ids'][0])}, "
                    f"limit={self.max_llm_token_len}"
                ),
            )

        # 双工数据 HD_SLICE 二次处理：如果有剩余空间，添加高清帧
        if (conversations[1].get("duplex", False) and 
            duplex_frame_info is not None and 
            duplex_frame_info.get('enable_hd_slice', False)):
            
            current_len = len(all_model_inputs["input_ids"][0])
            remaining_tokens = self.max_llm_token_len - current_len
            
            # 每个 2-slice 增加约 128 个 token，留出 buffer 避免超长
            TOKENS_PER_HD_SLICE = 128
            HD_SLICE_BUFFER = 200  # 安全余量
            effective_remaining = max(0, remaining_tokens - HD_SLICE_BUFFER)
            max_hd_frames = effective_remaining // TOKENS_PER_HD_SLICE
            
            # 保存原始数据用于回退
            original_all_model_inputs = all_model_inputs
            original_images = images.copy()
            original_raw_msg = raw_msg
            original_ls_generated_targets = ls_generated_targets
            
            if max_hd_frames > 0:
                frame_list = duplex_frame_info['frame_list']
                fps = duplex_frame_info['fps']
                
                # 确定哪些帧可以被选中
                if fps >= 2.0:
                    # 2fps (stack) 模式：只有偶数索引帧（ori 帧）可以被选中
                    candidate_indices = [i for i in range(len(frame_list)) if i % 2 == 0]
                else:
                    # 1fps 模式：所有帧都可以被选中
                    candidate_indices = list(range(len(frame_list)))
                
                # 随机选择要添加 HD 的帧
                num_hd_frames = min(max_hd_frames, len(candidate_indices))
                if num_hd_frames > 0:
                    hd_indices = set(random.sample(candidate_indices, num_hd_frames))
                    
                    # 为帧添加 max_slice_nums 字段
                    frames_with_hd = []
                    for i, frame in enumerate(frame_list):
                        max_slice_nums = 2 if i in hd_indices else 1
                        if isinstance(frame, dict):
                            frame_copy = frame.copy()
                            frame_copy['max_slice_nums'] = max_slice_nums
                            frames_with_hd.append(frame_copy)
                        else:
                            frames_with_hd.append({'frame': frame, 'max_slice_nums': max_slice_nums})
                    
                    # 重新处理帧
                    new_processed_frames, new_grid_list, new_frame_placeholder_list = self._process_frame_list(
                        frames_with_hd,
                        max_slice_nums=1,  # 默认值，实际值从每个 frame 读取
                        scale_resolution=448,
                        num_threads=self.frame_process_threads
                    )
                    
                    # 生成新的 placeholder：两阶段替换避免嵌套替换问题
                    # 阶段1：先用带索引的临时占位符标记原始 msg 中的所有 <image>
                    new_raw_msg = conversations[0]["msg"].replace("<audio>", "<|audio|>")
                    num_original_images = new_raw_msg.count("<image>")
                    
                    # 检查数量：frame_list 长度 >= <image> 数量即可
                    if len(new_grid_list) < num_original_images:
                        logger.warning(f"[HD_SLICE] frame_list 长度 ({len(new_grid_list)}) 小于原始 msg 中 <image> 数量 ({num_original_images})，跳过 HD_SLICE")
                    else:
                        # 只处理前 num_original_images 个帧（与 <image> 数量匹配）
                        effective_grid_list = new_grid_list[:num_original_images]
                        effective_processed_frames = []
                        frame_idx = 0
                        for i in range(num_original_images):
                            grid = effective_grid_list[i]
                            if grid is None:
                                # 无 slice，只有 1 个图像
                                effective_processed_frames.append(new_processed_frames[frame_idx])
                                frame_idx += 1
                            else:
                                # 有 slice，原图 + patches
                                cols, rows = grid
                                num_images = 1 + cols * rows
                                effective_processed_frames.extend(new_processed_frames[frame_idx:frame_idx + num_images])
                                frame_idx += num_images
                        
                        # HD_SLICE 分支继续复用统一 helper，避免这里和主路径各自维护一套 <image> 替换逻辑。
                        effective_frame_placeholder_list = new_frame_placeholder_list[:num_original_images]
                        new_raw_msg = self._replace_image_tags_with_frame_placeholders(
                            new_raw_msg, effective_frame_placeholder_list
                        )
                    
                        # 更新 images（清空旧的，添加新的）
                        images.clear()
                        images.extend(effective_processed_frames)
                    
                        # 重新处理 raw_msg
                        new_raw_msg = self.parse_to_messages_duplex(new_raw_msg)
                        
                        # 处理语言相关的格式化
                        lang = detect_lang(new_raw_msg)
                        if conversations[0]["sys_prompt_audio"] is not None:
                            if llm_audios and getattr(self, "_qwen_audio_placeholder_for_waveform", None):
                                audio_placeholder = self._qwen_audio_placeholder_for_waveform(llm_audios[0])
                            else:
                                audio_placeholder = self.get_audio_placeholder(llm_audios[0].shape[0]) if llm_audios else ""
                            new_raw_msg = '<|im_start|>system\n' + conversations[0]['sys_prompt_text'] + conversations[0]['prefix_query'] + '\n' + audio_placeholder + '<|im_end|>' + new_raw_msg
                        else:
                            new_raw_msg = '<|im_start|>system\n' + conversations[0]['sys_prompt_text'] + conversations[0]['prefix_query'] + '<|im_end|>' + new_raw_msg
                        
                        if lang == LangType.ZH_EN:
                            if isinstance(self.tokenizer, Qwen2TokenizerFast):
                                if self.use_qwen_omni_tokens:
                                    new_raw_msg = new_raw_msg.replace("<|vision_end|> ", "<|vision_end|>").replace(" </unit>", "</unit>").replace("<|audio|> ", "<|audio|>").replace(" <|audio|>", "<|audio|>").replace("<|audio|>", "<|audio|>").replace("<|vision_end|>", "<|vision_end|>")
                                else:
                                    new_raw_msg = new_raw_msg.replace("</image> ", "</image>").replace(" </unit>", "</unit>").replace("<|audio|> ", "<|audio|>").replace(" <|audio|>", "<|audio|>").replace("<|audio|>", "<|audio|>").replace("</image>", "</image>")
                        elif lang == LangType.EN:
                            if isinstance(self.tokenizer, Qwen2TokenizerFast):
                                if self.use_qwen_omni_tokens:
                                    new_raw_msg = new_raw_msg.replace("<|vision_end|> ", "<|vision_end|>").replace(" </unit>", "</unit>").replace("<|audio|> ", "<|audio|>").replace(" <|audio|>", "<|audio|>").replace("<|audio|>", "<|audio|> ").replace("<|vision_end|>", "<|vision_end|> ").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("<|vision_end|> <|audio|>", "<|vision_end|><|audio|>").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("<|vision_end|> <|audio|>", "<|vision_end|><|audio|>").replace("<|vision_end|> </unit>", "<|vision_end|></unit>").replace(" <tts_text_bos>", "<tts_text_bos>").replace("<tts_text_bos> ", "<tts_text_bos>").replace("<tts_text_bos>", "<tts_text_bos> ").replace(" <|listen|>", "<|listen|>").replace(" <|turn_eos|>", "<|turn_eos|>").replace(" <|spk|>", "<|spk|>").replace(" <|speak|>", "<|speak|>").replace(" <|turn_bos|>", "<|turn_bos|>")
                                else:
                                    new_raw_msg = new_raw_msg.replace("</image> ", "</image>").replace(" </unit>", "</unit>").replace("<|audio|> ", "<|audio|>").replace(" <|audio|>", "<|audio|>").replace("<|audio|>", "<|audio|> ").replace("</image>", "</image> ").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("</image> <|audio|>", "</image><|audio|>").replace("<|audio|> <|audio|>", "<|audio|><|audio|>").replace("<|audio|> </unit>","<|audio|></unit>").replace("</image> <|audio|>", "</image><|audio|>").replace("</image> </unit>", "</image></unit>").replace(" <|tts_bos|>", "<|tts_bos|>").replace("<|tts_bos|> ", "<|tts_bos|>").replace("<|tts_bos|>", "<|tts_bos|> ").replace(" <|listen|>", "<|listen|>").replace(" <|turn_eos|>", "<|turn_eos|>").replace(" <|spk|>", "<|spk|>").replace(" <|speak|>", "<|speak|>").replace(" <|turn_bos|>", "<|turn_bos|>")
                        
                        if self.use_qwen_omni_tokens:
                            new_raw_msg = new_raw_msg.replace(" <|listen|>", "<|listen|>").replace(" <|turn_eos|>", "<|turn_eos|>").replace(" <|spk|>", "<|spk|>").replace(" <|speak|>", "<|speak|>").replace(" <|turn_bos|>", "<|turn_bos|>").replace(" <tts_pad>", "<tts_pad>").replace(" <|interrupt|>", "<|interrupt|>").replace(" <|chunk_eos|>", "<|chunk_eos|>").replace(" <|chunk_tts_eos|>", "<|chunk_tts_eos|>").replace("<|vision_end|> <|vision_start|>","<|vision_end|><|vision_start|>").replace(" <slice>", "<slice>").replace(" </slice>", "</slice>")
                        else:
                            new_raw_msg = new_raw_msg.replace(" <|listen|>", "<|listen|>").replace(" <|turn_eos|>", "<|turn_eos|>").replace(" <|spk|>", "<|spk|>").replace(" <|speak|>", "<|speak|>").replace(" <|turn_bos|>", "<|turn_bos|>").replace(" <|tts_pad|>", "<|tts_pad|>").replace(" <|interrupt|>", "<|interrupt|>").replace(" <|chunk_eos|>", "<|chunk_eos|>").replace(" <|chunk_tts_eos|>", "<|chunk_tts_eos|>").replace("</image> <image>","</image><image>").replace(" <slice>", "<slice>").replace(" </slice>", "</slice>")
                        
                        # 重新调用 processor
                        try:
                            if self.use_qwen_omni_tokens:
                                new_raw_msg = normalize_tts_pad_tag(new_raw_msg)
                                _validate_audio_prompt_markers(
                                    new_raw_msg, self.use_qwen_omni_tokens)
                            all_model_inputs = self.processor(
                                llm_text_merged=new_raw_msg,
                                llm_audio_list=llm_audios if llm_audios else None,
                                tts_text_list=tts_texts,
                                tts_audio_list=tts_audios,
                                llm_sample_rate=self.llm_sample_rate,
                            )
                            
                            if self.use_ls_handler:
                                input_ids, ls_generated_targets = ls_process(all_model_inputs["input_ids"], self.ls_ids, self.ls_config)
                                all_model_inputs["input_ids"] = input_ids
                            
                            # 从 ls_process 处理后的 input_ids 解码，以包含 <|speak|> 和 <|listen|> 等标签
                            raw_msg = self.tokenizer.decode(all_model_inputs["input_ids"][0], skip_special_tokens=False)
                            
                            # 再次检查长度（HD_SLICE 后可能超长）
                            if len(all_model_inputs["input_ids"][0]) > self.max_llm_token_len:
                                # 回退到原始结果而不是丢弃数据
                                if random.random() < 0.1 or os.environ.get("DEBUG_AUDIO_BUILDER", "0") == "1":
                                    logger.warning(f"[HD_SLICE] 处理后超长 ({len(all_model_inputs['input_ids'][0])} > {self.max_llm_token_len})，回退到原始结果")
                                all_model_inputs = original_all_model_inputs
                                images.clear()
                                images.extend(original_images)
                                raw_msg = original_raw_msg
                                ls_generated_targets = original_ls_generated_targets
                        except Exception as e:
                            # HD_SLICE 处理失败，使用原始结果
                            if os.environ.get("DEBUG_AUDIO_BUILDER", "0") == "1":
                                logger.warning(f"HD_SLICE processing failed: {e}, using original result")
                            all_model_inputs = original_all_model_inputs
                            images.clear()
                            images.extend(original_images)
                            raw_msg = original_raw_msg
                            ls_generated_targets = original_ls_generated_targets

        # _debug_print_sample_data(raw_msg, conversations, ds_name, prefix="AFTER_PROCESSOR")
        # import pdb; pdb.set_trace()
        
        # 处理图像边界和尺寸
        if not self._process_image_bounds_and_sizes(all_model_inputs, images, raw_msg, conversations, ds_name):
            _record_audio_failure(
                "image_bounds_error",
                source=getattr(self, "_last_image_bounds_error", None),
            )
            return None

        # 提取音频特征
        audio_features, audio_feature_lens = self._extract_audio_features(all_model_inputs)

        # 提取音频边界
        audio_bounds = self._extract_audio_bounds(all_model_inputs["input_ids"][0])

        # 提取 TTS 和 SPK 边界（每个2维）
        tts_bounds, spk_bounds, valid_spk_bounds = self._extract_tts_spk_bounds(
            all_model_inputs["input_ids"][0], add_generation_prompt
        )
        
        # TTS 输入特征
        tts_input_ids_varlen = all_model_inputs["tts_input_ids_varlen"]  # list
        tts_input_features_varlen = all_model_inputs["tts_input_features_varlen"]  # list
        
        # 构建 tts_positions_varlen (TTS统一单工双工的格式), all_tts_split_lens, all_tts_split_times (interleave tts 的输入)
        if conversations[1].get("duplex", False): # 双工
            if conversations[1].get("has_audio_output", False) and BUILD_DUPLEX_TTS: # 如果是双工且带生成的数据， tts_input_features_varlen 需要从 ai_turns 中提取
                
                # -> 改为使用 tts_generate_positions，弃用 tts_bounds
                ## 正确性检查 ##
                
                # 1. 确保 unit_to_turn_mapping_all 存在
                unit_to_turn_mapping_original = conversations[0].get("unit_to_turn_mapping", None)
                assert unit_to_turn_mapping_original is not None, "unit_to_turn_mapping is required"
                # 2. 确保 ai_turn_duration 存在
                ai_turn_duration = conversations[0].get("ai_turn_duration", None)
                assert ai_turn_duration is not None, "ai_turn_duration is required"
                
                # 3. 过滤出非 None 的映射（只有被 turn 覆盖的 units）
                unit_to_turn_mapping = []
                for m in unit_to_turn_mapping_original:
                    if m is not None:
                        unit_to_turn_mapping.append(m)
                
                # 4. 按照设计，len(tts_bounds) == len(unit_to_turn_mapping) 代表有音频的 units 数量应该等于 tts_bounds 的数量
                assert len(tts_bounds) == len(unit_to_turn_mapping), \
                    "在序列中提取的 tts_bounds 的数量应该等于有音频的 units 数量, " + \
                    f"实际tts_bounds数量: {len(tts_bounds)}, 实际 unit_to_turn_mapping 数量: {len(unit_to_turn_mapping)}" + \
                    f"tts_bounds: {tts_bounds}, unit_to_turn_mapping: {unit_to_turn_mapping}, " + \
                    f"ai_turn_duration: {ai_turn_duration}, " + \
                    f"input ids: {self.tokenizer.decode(all_model_inputs['input_ids'][0], skip_special_tokens=False)}" + \
                    "一个潜在的原因是 ls_enable_tts_markers 被设为 True 或其他 processor 处理，导致序列被意外改变"
                
                turn_to_unit_mapping = conversations[0].get("turn_to_unit_mapping", None)
                assert turn_to_unit_mapping is not None, "turn_to_unit_mapping is required"
                
                ## 正式处理 ##
                # 替换原来的 tts_input_features_varlen
                tts_input_features_varlen = []
                for ai_output_audio_i in conversations[0]["ai_output_audio"]:
                    # audio bytes 转换成numpy，这里指定了采样率现场解码
                    ai_output_audio_i_np, duration = self._process_audio(ai_output_audio_i, self.tts_sample_rate, need_trim=False, call_position="process_ai_output_audio") # AI 输出可以允许任意长音频，不裁剪
                    ai_output_audio_i_tensor = torch.from_numpy(ai_output_audio_i_np)
                    tts_input_features_varlen.append(ai_output_audio_i_tensor)
                
                tts_positions_varlen = [] # 每个 ai turn 占有其中一个元素
                all_tts_split_lens = [] # 每个 ai turn 占有其中一个元素
                all_tts_split_times = [] # 每个 ai turn 占有其中一个元素
                
                # 为每个 turn 构造 interleave tts 所需的 tts_positions_varlen, tts_split_lens, tts_split_times
                tts_bound_offset = 0
                for turn_index, turn_to_unit_mapping_i in enumerate(turn_to_unit_mapping):
                    # 任务1: 对于每个 ai turn，都构建这个 turn 所包含的所有 tts positions
                    tts_positions_turn = []
                    for idx, unit_index in enumerate(turn_to_unit_mapping_i):
                        tts_bound_i = tts_bounds[tts_bound_offset+idx]
                        tts_positions_unit = list(range(tts_bound_i[0], tts_bound_i[1]))
                        tts_positions_turn.extend(tts_positions_unit)
                    
                    tts_positions_turn_tensor = torch.tensor(tts_positions_turn, dtype=torch.long)
                    tts_positions_varlen.append(tts_positions_turn_tensor)
                
                    # 任务2: 准备 interleave tts 所需的 split_lens (token split), split_times (time split)
                    tts_split_lens = []
                    for idx, unit_index in enumerate(turn_to_unit_mapping_i):
                        tts_bound_i = tts_bounds[tts_bound_offset+idx]
                        tts_positions_unit = list(range(tts_bound_i[0], tts_bound_i[1]))
                        tts_split_lens.append(len(tts_positions_unit))
                    all_tts_split_lens.append(tts_split_lens)
                    
                    # 任务3: 准备 interleave tts 所需的 split_times (time split)
                    tts_split_times = []
                    cumulative_duration = 0.0
                    tts_split_times_abs = []
                    threshold = 1 + 1e-5
                    
                    turn_total_duration = ai_turn_duration[turn_index]
                    # print("turn_index: ", turn_index, "turn_to_unit_mapping_i: ", turn_to_unit_mapping_i)
                    for idx, unit_index in enumerate(turn_to_unit_mapping_i):
                        turn_mapping = unit_to_turn_mapping[tts_bound_offset+idx]
                        this_duration = turn_mapping.end_time_in_turn - turn_mapping.start_time_in_turn
                        # print(f"turn_index: {turn_index}, idx: {idx}, unit_index: {unit_index}, this_duration: {this_duration}, start_time_in_turn: {turn_mapping.start_time_in_turn}, end_time_in_turn: {turn_mapping.end_time_in_turn}")
                        cumulative_duration += this_duration
                        tts_split_times_abs.append(this_duration)
                        tts_split_time_unit = cumulative_duration / turn_total_duration
                        tts_split_times.append(tts_split_time_unit) # By design 进行归一化
                        
                    if tts_split_times[-1] > threshold: # 这是完全不合法的数据
                        
                        # raw_train_unit = conversations[1]['train_unit']
                        # identifier = str(uuid.uuid4())
                        # torch.save(conversations, f"/user/xubokai/debug/raw_train_unit_duplex_ttssplittime_bug_{identifier}.pt")
                        
                        logger.error(f"tts_split_time_unit is too large, tts_split_times: {tts_split_times}, turn_total_duration: {turn_total_duration}, cumulative_duration: {cumulative_duration}, tts_split_times_abs: {tts_split_times_abs}")
                        return self._filter_qwen35_source_row(
                            "tts_split_time_invalid",
                            detail=f"dataset={ds_name}",
                        )
                        
                    all_tts_split_times.append(tts_split_times)
                    
                    # 任务4: 更新 tts_bound_count
                    tts_bound_offset += len(turn_to_unit_mapping_i)
                
                # 表示是否是第一轮对话，用于 interleave tts modeling
                is_first_turn = [False] * len(turn_to_unit_mapping)
                if len(turn_to_unit_mapping) > 0:
                    is_first_turn[0] = True # 第一轮是True
            else:
                tts_positions_varlen = []
                all_tts_split_lens = []
                all_tts_split_times = []
        
        else: # 单工
            # 如果是单工数据，也需要转换tts_bounds到tts_positions_varlen
            tts_positions_varlen = []
            for tts_bound in tts_bounds:
                tts_positions = list(range(tts_bound[0], tts_bound[1]))
                tts_positions_tensor = torch.tensor(tts_positions, dtype=torch.long)
                tts_positions_varlen.append(tts_positions_tensor)
            
            # 单工下前面逻辑已经按需构造了 all_tts_split_lens, all_tts_split_times 无需再次构建


        if not self.is_qwen35_native:
            # S3Tokenizer v2 has 2048 RoPE positions after two stride-2
            # convolutions. With a 160-sample STFT hop, each encoder position
            # represents 640 waveform samples. Keep a 48-token safety margin and
            # reject the whole item before collation so every model rank follows
            # the same forward path.
            max_tts_samples = _get_s3tokenizer_max_audio_samples()

            for audio_index, audio in enumerate(tts_input_features_varlen):
                audio_numel = audio.numel() if torch.is_tensor(audio) else np.asarray(audio).size
                if audio_numel > max_tts_samples:
                    logger.warning(
                        "[S3_LENGTH_GUARD_FINAL] drop item before collation: "
                        f"dataset={ds_name}, audio_index={audio_index}, "
                        f"audio_samples={audio_numel}, limit={max_tts_samples}"
                    )
                    if ITEMBUILDER_STATS_AVAILABLE:
                        record_itembuilder_failed("tts_audio_over_s3_limit")
                    return None

        # 统一 schema (ASR => TTS markers)
        final_input_ids, raw_msg = self._unify_asr_to_tts_schema(
            all_model_inputs["input_ids"], raw_msg
        )
        
        # print(f"final_input_ids.shape: {final_input_ids.shape}")
        
        # 构建 targets
        targets = self._build_targets(
            final_input_ids,
            conversations,
            ls_generated_targets,
            qwen35_visual_plans=all_model_inputs.get("qwen35_visual_plans", ()),
        )

        res_data = {
            "input_ids": final_input_ids,  # Tensor, (1, num_tokens)
            #'context': context,                       # Tensor, (1, num_tokens)
            'target': targets,                        # Tensor, (1, num_tokens)
            'audio_features': audio_features,         # List[Tensor], (80,len)  
            'audio_feature_lens': audio_feature_lens, # List(int), lens
            'audio_bounds': audio_bounds,             # Tensor, (num_audio_segs, 2)
            
            'tts_input_features_varlen': tts_input_features_varlen, # List[Tensor]      In use
            'tts_positions': tts_positions_varlen,           # List[Tensor]      Newly added, unifying simplex and duplex speech generation
            
            'tts_bounds': tts_bounds,                 # Tensor, (num_tts_audios, 2)     Depreciated, only used for legacy models, converted to tts_positions
            'spk_bounds': valid_spk_bounds,           # Tensor, (num_tts_audios, 2)     Depreciated, only used for legacy models
            'tts_input_ids_varlen': tts_input_ids_varlen,           # List[Tensor]      Depreciated, only used for ChatTTS, TTSProcessor
            'streaming_tts_text_masks': streaming_tts_text_masks,   # List[Tensor]      Depreciated, only used for MiniCPM-o 2.6
            
            'pixel_values': all_model_inputs['pixel_values'],       # List[Tensor], [3, 14, 14*patches]
            'image_bound': all_model_inputs['image_bound'],         # Tensor, (num_imges, 2)
            'tgt_sizes': all_model_inputs['tgt_sizes'],             # List[List[int]], (num_imgs, 2)
            'raw_data': raw_msg,
            'image_list': images,
            'spk_forgenbound': spk_bounds,
            'reference_audio': llm_audios[0] if llm_audios else None,
            
            'tts_split_lens': all_tts_split_lens,     # Interleave tts 所需的 split_lens (token split)
            'tts_split_times': all_tts_split_times,   # Interleave tts 所需的 split_times (time split)
            
            'is_first_turn': is_first_turn, # List[bool], 是否是第一轮对话
            
            'llm_audio_list': llm_audios if return_llm_audio else None,
        }
        
        # print(res_data['image_bound'])
        # 检查audio_feature_lens和audio_bounds的一致性
        if conversations[1].get("sample_idx", False):
            ds_name = conversations[1]["sample_idx"]["dataset_info_name"]
        else:
            ds_name = ds_name
        check = _should_check_audio_alignment(
            is_qwen35_native=self.is_qwen35_native,
            dataset_name=ds_name,
        )
        
        if check:
            if not _strict_check_audio_alignment(audio_features, audio_bounds, self.pool_step, ds_name, prefix_tag="main"):
                _debug_print_sample_data(raw_msg, conversations, ds_name, prefix="ALIGNMENT_FAILED")
                return self._filter_qwen35_source_row(
                    "audio_alignment_failed",
                    detail=f"dataset={ds_name}",
                )
            
            # 检查 image_bound 和 tgt_sizes 的数量是否一致
            if not self.is_qwen35_native and len(all_model_inputs.get('image_bound', [])) != len(all_model_inputs.get('tgt_sizes', [])):
                logger.error(
                    f"图像边界与目标尺寸数量不匹配: ds={ds_name}, "
                    f"image_bound数量={len(all_model_inputs.get('image_bound', []))}, "
                    f"tgt_sizes数量={len(all_model_inputs.get('tgt_sizes', []))}"
                )
                _debug_print_sample_data(raw_msg, conversations, ds_name, prefix="IMAGE_DIMENSION_MISMATCH")
                record_itembuilder_failed("image_dim_mismatch")
                return None
            
            # 检查 targets：仅结构性 token 则丢弃
            if self._should_drop_targets_structural_only(targets, ds_name, raw_msg, conversations):
                # print("raw_msg:", raw_msg)
                #print("conversations:", conversations)
                _debug_print_sample_data(raw_msg, conversations, ds_name, prefix="ONLY_STRUCTURAL_TARGETS")
                record_itembuilder_failed("structural_targets_only")
                return None
            
        # _debug_print_sample_data(raw_msg, conversations, ds_name, prefix="AFTER_CHECK")
        # import pdb; pdb.set_trace()
        if random.random() < self.log_weight_for_builder:
            print_token_info = random.random() < self.log_weight_for_builder
            _debug_print_sample_data(
                raw_msg, conversations, ds_name, 
                print_tokens=print_token_info,
                final_input_ids=final_input_ids,
                targets=targets,
                tokenizer=self.tokenizer,
                log_weight=1.0  # 已经通过了概率检查，这里设为1.0
            )

        if return_metadata:
            res_data['metadata'] = conversations[1]
        
        # 环境变量控制的帧可视化保存
        # DEBUG_SAVE_FRAMES=1 DEBUG_SAVE_FRAMES_PATH=/path/to/dir 启用
        if DEBUG_SAVE_FRAMES:
            frame_stats = self._collect_frame_stats(
                images=images,
                tgt_sizes=all_model_inputs.get('tgt_sizes', []),
                conversations=conversations,
                duplex_frame_info=duplex_frame_info,
            )
            maybe_save_frame_visualization(res_data, sample_id=ds_name, tokenizer=self.tokenizer, stats=frame_stats)
        
        # 记录成功输出
        record_itembuilder_output()
        return res_data


# 流式全双工 BEGIN
class MiniCPM3AudioDuplexItemBuilder(BaseAudioItemBuilder):
    def __init__(
        self,
        processor: MiniCPM3AudioProcessor,
        waveform_llm_token_rate=25,
        waveform_tts_token_rate=40,
        max_llm_token_len=4096,
        llm_sample_rate=16000,
        tts_sample_rate=24000,
        use_spk_emb=True,
        num_spk_embs=1,
        spk_emb_position="pre",
        streaming=False,
        whisper_streaming=False,
        streaming_text_reserved_len=300,
        audio_normalize=False,
        insert_listen_speak=False,
        chunk_length=-1.0,
        pool_step=2,
        vision_query_num=64,
        vision_transform=None,
        skip_tts_overlength=False,
        insert_vad=False,
        use_fewer_listen=True,
        duplex_frequency_seconds=0.1,
        duplex_listen_explicit=False,
        duplex_enable_generation=False,
    ):
        super().__init__(processor, audio_normalize)

        self.insert_vad = insert_vad
        self.waveform_llm_token_rate = waveform_llm_token_rate
        self.waveform_tts_token_rate = waveform_tts_token_rate
        self.max_llm_token_len = max_llm_token_len
        self.llm_sample_rate = llm_sample_rate
        self.tts_sample_rate = tts_sample_rate
        self.use_spk_emb = use_spk_emb
        self.num_spk_embs = num_spk_embs
        self.spk_emb_position = spk_emb_position
        self.streaming = streaming
        self.streaming_text_reserved_len = streaming_text_reserved_len
        self.tokenizer = self.processor.llm_processor.tokenizer
        self.insert_listen_speak = insert_listen_speak
        self.chunk_length = chunk_length
        self.skip_tts_overlength = skip_tts_overlength
        self.pool_step = pool_step
        self.im_start_user = "<|im_start|>user\n"
        self.im_start_assist = "<|im_start|>assistant\n"
        self.im_end_st_user = "<|im_end|>\n<|im_start|>user\n"
        self.im_end_st_assist = "<|im_end|>\n<|im_start|>assistant\n"
        self.vision_query_num = vision_query_num
        self.image_placeholder = get_image_placeholder(
            self.tokenizer, self.vision_query_num, use_im_start_end=True
        )
        self.vision_transform = vision_transform
        # self.learnable_bos_token_id = self.tokenizer.convert_tokens_to_ids("<|tts_bos|>")
        # self.learnable_eos_token_id = self.tokenizer.tokenizer.convert_tokens_to_ids("<|tts_eos|>")
        # self.transform = self._build_transform()
        logger.info(
            "Initialized MiniCPM3AudioItemBuilder with parameters: %s", self.__dict__
        )

        self.listen_id = self.tokenizer.convert_tokens_to_ids("<|listen|>")
        self.speak_id = self.tokenizer.convert_tokens_to_ids("<|speak|>")
        self.im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.audio_end_id = self.tokenizer.convert_tokens_to_ids("<|audio_end|>")

        if isinstance(self.tokenizer, Qwen2TokenizerFast):
            self.user_id = self.tokenizer.convert_tokens_to_ids("user")
            self.assistant_id = self.tokenizer.convert_tokens_to_ids("assistant")
        else:
            self.user_id = self.tokenizer.convert_tokens_to_ids("▁user")
            self.assistant_id = self.tokenizer.convert_tokens_to_ids("▁assistant")
        # '''
        # "<reserved_46>": 135,
        # "<reserved_45>": 134,
        # '''
        self.audio_clip_start = "<|vad_start|>"
        self.audio_clip_end = "<|vad_end|>"
        self.audio_clip_end_id = self.tokenizer.convert_tokens_to_ids(
            self.audio_clip_end
        )
        # assert self.audio_clip_end_id == 135, "special token <|vad_start|> and <|vad_end|> are added into the llm tokenizer for listen/speak prediction. new tokenizer at /mnt/data/user/tc_agi/wanghaoyu/tokenizers/omni/tokenzier_4b_init/"
        # self.modify_logits = modify_logits
        # self.avg_range = avg_range
        # self.streaming_only = streaming_only

        # duplex
        self.use_fewer_listen = use_fewer_listen  # 没用了
        self.duplex_frequency_seconds = duplex_frequency_seconds  # 流式全双工的频率
        self.duplex_listen_explicit = (
            duplex_listen_explicit  # 显式插入<|listen|>到模型的input_ids中
        )
        self.duplex_enable_generation = (
            duplex_enable_generation  # 是否启用流式全双工生成
        )

    # def _build_transform(self):
    #     return tfm.Compose([
    #         tfm.GlobalVolumeNorm(prob=1.0, db=("const", -20)),
    #         tfm.SpectralDenoising(prob=1.0)
    #     ])

    def get_audio_placeholder(
        self, audio_lens, insert_listen_speak=False, ds_name=None
    ):
        feature_lens = math.ceil(
            audio_lens / self.processor.llm_processor.feature_extractor.hop_length
        )

        feature_lens = (feature_lens - 1) // 2 + 1
        output_lens = (feature_lens - self.pool_step) // self.pool_step + 1

        if insert_listen_speak:
            fbank_feat_in_chunk = int(self.chunk_length * 100)
            cnn_feat_in_chunk = (fbank_feat_in_chunk - 1) // 2 + 1
            audio_embeds_in_chunk = (
                cnn_feat_in_chunk - self.pool_step
            ) // self.pool_step + 1
            num_audio_chunks = (
                output_lens + audio_embeds_in_chunk - 1
            ) // audio_embeds_in_chunk

        if insert_listen_speak:
            raise NotImplementedError("listen_speak not implemented")
            # place_holders = ""
            # total_unk_len = 0
            # for _ in range(num_audio_chunks):
            #     unk_len =  min(audio_embeds_in_chunk, output_lens-total_unk_len)
            #     place_holders += '<|audio_start|>' + '<unk>' * unk_len + '<|audio_end|>'
            #     total_unk_len += unk_len
            # audio_placeholder = place_holders

        else:
            # 缺时默认 False -> 保持 <unk> 现状；接上后自动走 AUDIO_PAD。
            pad = AUDIO_PAD if getattr(self, "use_qwen_omni_tokens", False) else "<unk>"
            audio_placeholder = (
                "<|audio_start|>" + pad * output_lens + "<|audio_end|>"
            )

        if ds_name is not None and "listen_speak" in ds_name:
            if self.insert_vad:
                audio_placeholder = (
                    self.audio_clip_start + audio_placeholder + self.audio_clip_end
                )

        return audio_placeholder

    def build_duplex_target(self, input_ids):
        """
        流式全双工target.
        # 1. 将输入序列中的<|audio_end|>后面的token作为target
        # 2. 如果<|audio_end|>后面是<|audio_start|>,则target为<|listen|>
        # 3. 如果<|audio_end|>后面是其他token,则target为该token
        # 4. 其他位置的target都为-100
        # 5. 最后一个<|audio_end|>不需要target
        """
        input_ids = input_ids[0].numpy()

        tgt = np.full(input_ids.shape, -100, dtype=np.int32)

        audio_end_idxs = np.where(
            input_ids == self.tokenizer.convert_tokens_to_ids("<|audio_end|>")
        )[0]

        # last_valid_text_token_id = None
        for audio_end_idx in audio_end_idxs:
            if audio_end_idx + 1 >= len(input_ids):  # 最后一个audio_end_idx
                break
            # if next token is <|audio_start|>, then make it <|listen|>
            if input_ids[audio_end_idx + 1] == self.tokenizer.convert_tokens_to_ids(
                "<|audio_start|>"
            ):
                # if last_valid_text_token_id is not None:
                #     tgt[audio_end_idx] = last_valid_text_token_id
                # else:
                tgt[audio_end_idx] = self.tokenizer.convert_tokens_to_ids("<|listen|>")

            else:  # if next token is not audio start, then use the next token as target
                tgt[audio_end_idx] = input_ids[audio_end_idx + 1]
                # last_valid_text_token_id = input_ids[audio_end_idx + 1]

        return torch.from_numpy(tgt).unsqueeze(0)

    def build_item(self, processed_data, ds_name=None):
        """
        各种模态都被视为stream，每个模态为一个List，多个模态做为多个key被放在一个Dict里。
        2025/4/9:
        第一阶段，考虑音频输入和文本输出（流式ASR / 音频实时理解）。
        输入的音频波形被切割为200ms的chunks，每个chunk被转换为mel频谱特征。得到为长度为 20 (200ms变为mel) 的tensor。
        同时，创建audio placeholder并使用<|audio_start|>和<|audio_end|>包裹。

        2025/5/18:
        第二阶段，考虑音频输入和文本输出+音频输出（流式全双工对话）。
        输入的音频波形被切割为200ms的chunks，每个chunk被转换为mel频谱特征。得到为长度为 20 (200ms变为mel) 的tensor。
        同时，创建audio placeholder并使用<|audio_start|>和<|audio_end|>包裹。
        tts_bos, tts_eos 包裹 ai turns。
        ai_reference_audio_waveform 被切割为多个chunk放入context(需要留意这里，目前duplex modeling不支持长度不同的音频！会报错)
        """

        # video_frames = processed_data['video']
        # audio_chunks = processed_data['audio_in']
        # caption = processed_data['caption']
        # char_timestamps = processed_data['char_timestamps']

        llm_audios = []
        image_tensors = []  # 先不考虑image输入

        # zip all video frames and audio chunks in a single list
        # all_modality = video_frames + audio_chunks + char_timestamps
        # all_modality = sorted(all_modality, key=lambda x: x['timestamp'])

        TEXT_SORT_SHIFT = 0.0001
        AUDIO_SORT_SHIFT = 0.0000

        # processed_data: List[Data, Metadata]

        if "type" in processed_data[0]:
            if processed_data[0]["type"] == "duplex_conversation":  # 双工对话数据
                # print("DuplexItemBuilder: building duplex conversation item")

                # print("DuplexItemBuilder: starting, raw trainable data metadata:", processed_data[0]['metadata'])

                # print("debugpy breakpoint")
                # import debugpy
                # debugpy.breakpoint()

                # 数据中的生成部分是分Turn的，不是一个均质的整体（为了节省计算，空白的生成被去掉了）
                # 我们将针对每个ai turn构建trainable item

                all_modality = []

                # 读取环境audio input stream
                # first  process environment audio , generally like stream asr
                environment_audio = processed_data[0][
                    "environment_audio"
                ]  # pydub.AudioSegment
                environment_audio_waveform = _omni_resample_segment(
                    environment_audio, self.llm_sample_rate
                , omni=getattr(self, "use_qwen_omni_tokens", False)).get_array_of_samples()
                environment_audio_waveform = np.array(environment_audio_waveform)
                environment_audio_waveform = environment_audio_waveform.astype(
                    np.float32
                )
                environment_audio_waveform = environment_audio_waveform / 32768.0

                # 读取AI reference audio
                ai_reference_audio = processed_data[0]["ai_reference_audio"]
                ai_reference_audio_waveform = _omni_resample_segment(
                    ai_reference_audio, self.llm_sample_rate
                , omni=getattr(self, "use_qwen_omni_tokens", False)).get_array_of_samples()
                ai_reference_audio_waveform = np.array(ai_reference_audio_waveform)
                ai_reference_audio_waveform = ai_reference_audio_waveform.astype(
                    np.float32
                )
                ai_reference_audio_waveform = ai_reference_audio_waveform / 32768.0

                # 切分 audio input waveform 为 chunk
                chunk_len = int(self.duplex_frequency_seconds * self.llm_sample_rate)
                num_chunks = len(environment_audio_waveform) // chunk_len
                chunks = []
                for i in range(0, num_chunks):
                    chunks.append(
                        environment_audio_waveform[i * chunk_len : (i + 1) * chunk_len]
                    )

                for i, chunk in enumerate(chunks):
                    all_modality.append(
                        {
                            "type": "audio",
                            "content": chunk,
                            "timestamp": i * self.duplex_frequency_seconds,
                        }
                    )

                # for  ai txt token
                ai_turns_tokens = processed_data[0]["ai_turns_token"]

                # ai_txt_lst = []
                # for token in ai_turns_tokens:
                #     ai_txt_lst.append({
                #         'type': 'text',
                #         'content': token['text'],
                #         'start': token['start'],
                #         'end': token['end'],
                #     })

                # ai_txt_lst = sorted(ai_txt_lst, key=lambda x: x['start']) # 已经排序了

                # # 检查， 100ms最多一个text token ， 不满足的话，将后续的text token 往后推迟
                # for i in range(len(ai_txt_lst)):
                #     if i > 0:
                #         if ai_txt_lst[i]['start'] - ai_txt_lst[i-1]['start'] < 100:
                #             # 将后续的text token 往后推迟
                #             shift_time = 120 - (ai_txt_lst[i]['start'] - ai_txt_lst[i-1]['start'])
                #             for j in range(i, len(ai_txt_lst)):
                #                 ai_txt_lst[j]['start'] = ai_txt_lst[j]['start'] + shift_time
                #                 ai_txt_lst[j]['end'] = ai_txt_lst[j]['end'] + shift_time
                #             # 重新排序
                #             ai_txt_lst = sorted(ai_txt_lst, key=lambda x: x['start'])

                token_end_time = 0
                last_token_end_time = 0
                for token in ai_turns_tokens:
                    # round to self.duplex_frequency_seconds 文本时间戳对齐到chunk中
                    # 如果是TTS任务，应该用token的开始时间作为时间代表+排序依据
                    token_end_time = (
                        math.ceil(token["start"] / self.duplex_frequency_seconds)
                        * self.duplex_frequency_seconds
                    )  # seconds

                    # 如果安排得过来
                    if token_end_time >= (
                        last_token_end_time + self.duplex_frequency_seconds
                    ):
                        last_token_end_time = token_end_time

                    # 如果安排不过来，往后推迟 self.duplex_frequency_seconds 秒

                    else:
                        # 往后推迟 self.duplex_frequency_seconds
                        token_end_time = token_end_time + self.duplex_frequency_seconds
                        last_token_end_time = token_end_time

                    all_modality.append(
                        {
                            "type": "text",
                            "content": token["text"],
                            "timestamp": token_end_time
                            + TEXT_SORT_SHIFT,  # 这里 text 往后shift是为了让同一个chunk内的audio和text，text总是排在audio的后面
                        }
                    )

                # all modality 排序
                all_modality = sorted(all_modality, key=lambda x: x["timestamp"])

                # 同 streaming asr 的构建方式
                # all input ids
                all_input_ids = ""
                total_token_num = 0
                tts_generate_positions_global = []
                tts_generate_tokens_global = []

                # 先把 ai_reference_audio_waveform 和 system_prompt 加入到all_input_ids中(临时解法：把 ai_reference_audio_waveform 放在context最前面)
                # A. 处理 ai_reference_audio_waveform
                # ai_reference_audio_waveform 被切割为多个chunk放入context
                chunk_len = int(self.duplex_frequency_seconds * self.llm_sample_rate)
                num_chunks = len(ai_reference_audio_waveform) // chunk_len
                for i in range(0, num_chunks):
                    chunk_i = ai_reference_audio_waveform[
                        i * chunk_len : (i + 1) * chunk_len
                    ]
                    llm_audios.append(chunk_i)
                    if getattr(self, "_qwen_audio_placeholder_for_waveform", None):
                        audio_placeholder = self._qwen_audio_placeholder_for_waveform(chunk_i)
                    else:
                        audio_placeholder = self.get_audio_placeholder(chunk_i.shape[0])
                    all_input_ids += (
                        audio_placeholder  # each chunk 0.2 = 5 tokens <unk>
                    )
                    total_token_num += len(
                        self.tokenizer.encode(
                            audio_placeholder, add_special_tokens=False
                        )
                    )

                # B. 处理 system_prompt
                system_prompt = processed_data[0]["system_prompt"]
                all_input_ids += system_prompt
                total_token_num += len(
                    self.tokenizer.encode(system_prompt, add_special_tokens=False)
                )
                # import debugpy

                # debugpy.breakpoint()

                # C. 处理 duplex 部分（核心）
                for item_idx, item in enumerate(all_modality):
                    if item["type"] == "video":
                        continue
                    elif item["type"] == "audio":
                        audio_np = item["content"]
                        if len(audio_np) > 0:
                            llm_audios.append(audio_np)
                            if getattr(self, "_qwen_audio_placeholder_for_waveform", None):
                                audio_placeholder = self._qwen_audio_placeholder_for_waveform(audio_np)
                            else:
                                audio_placeholder = self.get_audio_placeholder(audio_np.shape[0])
                            all_input_ids += (
                                audio_placeholder  # each chunk 0.2 = 5 tokens <unk>
                            )

                            total_token_num += len(
                                self.tokenizer.encode(
                                    audio_placeholder, add_special_tokens=False
                                )
                            )

                            assert (
                                self.duplex_listen_explicit
                            ), "duplex_listen_explicit must be True now"

                            if (
                                self.duplex_listen_explicit
                            ):  # 显式插入<|listen|>到模型的input_ids中
                                if item_idx < len(all_modality) - 1:
                                    if (
                                        all_modality[item_idx + 1]["type"] != "text"
                                    ):  # in this chunk, model should listen
                                        all_input_ids += "<|listen|>"

                                        tts_generate_positions_global.append(
                                            total_token_num
                                        )
                                        tokens = self.tokenizer.encode(
                                            "<|listen|>", add_special_tokens=False
                                        )
                                        new_token_num = len(tokens)
                                        if new_token_num != 1:
                                            import debugpy

                                            print(
                                                "duplex itembuilder: listen token should be 1 token"
                                            )
                                            debugpy.breakpoint()
                                        assert (
                                            new_token_num == 1
                                        ), "duplex itembuilder: listen token should be 1 token"
                                        total_token_num += new_token_num
                                        tts_generate_tokens_global.extend(tokens)
                                else:
                                    all_input_ids += "<|listen|>"  # 最后一个chunk，模型一定让他listen

                                    tts_generate_positions_global.append(
                                        total_token_num
                                    )
                                    tokens = self.tokenizer.encode(
                                        "<|listen|>", add_special_tokens=False
                                    )
                                    # print()
                                    new_token_num = len(tokens)
                                    assert (
                                        new_token_num == 1
                                    ), "duplex itembuilder: listen token should be 1 token"
                                    total_token_num += new_token_num
                                    tts_generate_tokens_global.extend(tokens)

                    elif item["type"] == "text":
                        all_input_ids += item["content"]  # tokenizer token

                        tts_generate_positions_global.append(total_token_num)
                        tokens = self.tokenizer.encode(
                            item["content"], add_special_tokens=False
                        )
                        # print(tokens)
                        new_token_num = len(tokens)
                        # if new_token_num != 1:
                        #     import debugpy

                        #     print(
                        #         "duplex itembuilder: normal text token should be 1 token"
                        #     )
                        #     debugpy.breakpoint()
                        if new_token_num != 1:
                            print(tokens)
                            print(new_token_num)
                            print(item["content"])
                        assert (
                            new_token_num == 1
                        ), "duplex itembuilder: normal text token should be 1 token"
                        total_token_num += new_token_num
                        tts_generate_tokens_global.extend(tokens)

                # print("debugpy breakpoint")
                # import debugpy
                # debugpy.breakpoint()

                print(
                    "duplex itembuilder: total_token_num:",
                    total_token_num,
                    "raw trainable data metadata:",
                    processed_data[0]["metadata"],
                )

                all_model_inputs = self.processor(
                    llm_text_merged=all_input_ids,  # 变成long tensor
                    llm_audio_list=(
                        llm_audios if llm_audios else None
                    ),  # 变成[80, 20]的mel
                    tts_text_list=[],
                    tts_audio_list=[],
                    llm_sample_rate=self.llm_sample_rate,
                )

                # print(self.processor.llm_processor.tokenizer.decode(all_model_inputs['input_ids'][0]))

                targets = self.build_duplex_target(all_model_inputs["input_ids"])

                # 仅用于查看数据
                # Replace all 0 elements in targets with the tokenizer's encoding of "|"
                pipe_token_id = self.processor.llm_processor.tokenizer.encode(
                    " *", add_special_tokens=False
                )[0]
                # Create a mask for elements that are 0
                zero_mask = targets == -100
                # Replace 0s with the pipe token ID
                targets_clone = targets.clone()
                targets_clone[zero_mask] = pipe_token_id
                # 打印targets_clone
                # print("targets_clone:", targets_clone)

                decoded_target = self.processor.llm_processor.tokenizer.decode(
                    targets_clone[0].numpy()
                )

                # 处理 audio features
                audio_features = []
                audio_feature = all_model_inputs.get("input_features", None)
                # audio_feature = all_model_inputs['input_features'] # [n, 80, 3000]
                actual_lens = all_model_inputs.get("feature_attention_mask", None)
                if actual_lens is not None:
                    actual_lens = actual_lens.sum(dim=1)
                audio_feature_lens = []
                if audio_feature is not None:
                    for feat, lens in zip(audio_feature, actual_lens):
                        audio_features.append(feat[:, :lens])  # [80: lens]
                        audio_feature_lens.append(lens)

                # 打印每个音频特征的形状
                # for i, feat in enumerate(audio_features):
                #     print(f'audio_features[{i}] shape:', feat.shape)

                ## 计算 audio (input) bound
                audio_start_idx = torch.where(
                    all_model_inputs["input_ids"][0]
                    == self.tokenizer.convert_tokens_to_ids("<|audio_start|>")
                )[0]
                audio_end_idx = torch.where(
                    all_model_inputs["input_ids"][0]
                    == self.tokenizer.convert_tokens_to_ids("<|audio_end|>")
                )[0]

                assert len(audio_start_idx) == len(audio_end_idx)
                audio_bounds = torch.hstack(
                    [(audio_start_idx + 1).unsqueeze(-1), audio_end_idx.unsqueeze(-1)]
                )

                ## 计算 tts generate positions
                ## tts generate positions : tts_bos 和 tts_eos 的之间的位置 ， 然后有多个turn，先找出input——ids中每个tts_bos 和 tts_eos 的位置，这两个位置之间都是tts_generate_positions
                if self.duplex_enable_generation:
                    tts_generate_positions = []

                    # tts_bos_idx = torch.where(all_model_inputs['input_ids'][0] == self.tokenizer.convert_tokens_to_ids('<|tts_bos|>'))[0]
                    # tts_eos_idx = torch.where(all_model_inputs['input_ids'][0] == self.tokenizer.convert_tokens_to_ids('<|tts_eos|>'))[0]
                    # if len(tts_bos_idx) > 0 and len(tts_eos_idx) > 0:
                    #     assert len(tts_bos_idx) == len(tts_eos_idx)
                    #     for i in range(len(tts_bos_idx)):
                    #         # 这里不要做成arange，因为llm的context里还有<unk> 表示 audio input
                    #         all_llm_tokens_between = torch.arange(tts_bos_idx[i], tts_eos_idx[i])

                    #         tts_generate_positions.append(all_llm_tokens_between)

                    # 使用 tts_generate_positions_global 和 tts_generate_tokens_global
                    tts_bos_token_id = self.tokenizer.convert_tokens_to_ids("<|tts_bos|>")
                    tts_eos_token_id = self.tokenizer.convert_tokens_to_ids("<|tts_eos|>")

                    # 找到tts_generate_tokens_global中，所有tts_bos_token_id 和 tts_eos_token_id 的位置
                    tts_bos_positions = []
                    tts_eos_positions = []
                    for position, token in zip(
                        tts_generate_positions_global, tts_generate_tokens_global
                    ):
                        if token == tts_bos_token_id:
                            tts_bos_positions.append(position)
                        if token == tts_eos_token_id:
                            tts_eos_positions.append(position)

                    assert len(tts_bos_positions) == len(tts_eos_positions)
                    assert len(tts_bos_positions) == len(
                        processed_data[0]["ai_turns_audio"]
                    ), "duplex itembuilder: processed tts_bos_positions和数据不对齐"  # 严格检查

                    # 筛选出 tts_generate_positions_global 中被 tts_bos_positions 和 tts_eos_positions 包围的token
                    tts_generate_positions_all_turn = []
                    for bos_pos, eos_pos in zip(tts_bos_positions, tts_eos_positions):
                        # print('bos_pos:', bos_pos)
                        # print('eos_pos:', eos_pos)
                        tts_generate_positions_turn_i = []
                        for position in tts_generate_positions_global:
                            if position >= bos_pos and position <= eos_pos:
                                tts_generate_positions_turn_i.append(position)

                        if len(tts_generate_positions_turn_i) == 0:
                            print(
                                "duplex itembuilder: tts_generate_positions_turn_i is empty, skip this data"
                            )
                            continue

                        # add a tensor to `tts_generate_positions_all_turn`
                        tts_generate_positions_all_turn.append(
                            torch.tensor(tts_generate_positions_turn_i)
                        )

                    tts_generate_positions = tts_generate_positions_all_turn
                else:
                    tts_generate_positions = []

                    # print('decoded_target:', decoded_target)
                    print("duplex itembuilder: all_input_ids:", all_input_ids)
                    # print('tts_generate_positions:', tts_generate_positions)
                random.random()  # Preserve the data RNG sequence.

                # debug 到这里 OK

                # 将 ai_audio 拼成 列表
                assert len(processed_data[0]["ai_turns_audio"]) == len(
                    tts_generate_positions
                ), "ai turns audio的数量必须和tts_generate_positions的数量一致"

                ai_audios = []
                for audio_dict in processed_data[0]["ai_turns_audio"]:
                    audio_segment = audio_dict["audio_seg"]  # AudioSegment
                    # change to tts_sample_rate
                    audio_segment = _omni_resample_segment(audio_segment, self.tts_sample_rate, omni=getattr(self, "use_qwen_omni_tokens", False))
                    # 转换为 numpy
                    audio_waveform = np.array(audio_segment.get_array_of_samples())
                    # 转换为 float32
                    audio_waveform = audio_waveform.astype(np.float32)
                    # 归一化
                    audio_waveform = audio_waveform / 32768.0

                    # 转换成torch tensor
                    audio_waveform = torch.from_numpy(audio_waveform)
                    ai_audios.append(audio_waveform)

                tts_audio_features_varlen = ai_audios

                # 检查坏数据

                print(
                    "duplex itembuilder: built finish sample duplex input_ids context length",
                    all_model_inputs["input_ids"].shape,
                )

                # raise Exception("stop here")

                return {
                    "input_ids": all_model_inputs["input_ids"],
                    "target": targets,
                    "llm_audios": llm_audios,
                    "audio_features": audio_features,
                    "audio_feature_lens": audio_feature_lens,
                    "audio_bounds": audio_bounds,
                    "pixel_values": image_tensors,
                    "raw_data": all_input_ids,
                    "tts_bounds": [],
                    "spk_bounds": [],
                    "tts_generate_positions": tts_generate_positions,  # len(tts_generate_positions) == len(tts_audio_features_varlen))
                    "tts_input_features_varlen": tts_audio_features_varlen,
                }

        else:  # streaming asr data
            data, output_stream_audio = self.streaming_asr_postprocess(processed_data)

            # duplex: 目前输出端 用了 一个单一的输出音轨
            tts_audio_features_varlen = [torch.from_numpy(output_stream_audio)]

            all_input_ids = ""
            for item_idx, item in enumerate(data):
                if item["type"] == "video":
                    continue

                #     image = Image.fromarray(modality['content'])
                #     image, _, _ = slice_image_new(image, max_slice_nums=1, scale_resolution=448)

                #     print("vision_transform", self.vision_transform)
                #     if self.vision_transform:

                #         image = self.vision_transform(image)
                #     image_tensors.append(image)
                #     all_input_ids += self.image_placeholder # 64 tokens <unk>

                elif item["type"] == "audio":
                    audio_np = item["content"]
                    if len(audio_np) > 0:
                        llm_audios.append(audio_np)
                        if getattr(self, "_qwen_audio_placeholder_for_waveform", None):
                            audio_placeholder = self._qwen_audio_placeholder_for_waveform(audio_np)
                        else:
                            audio_placeholder = self.get_audio_placeholder(audio_np.shape[0])
                        all_input_ids += (
                            audio_placeholder  # each chunk 0.2 = 5 tokens <unk>
                        )

                        if (
                            self.duplex_listen_explicit
                        ):  # 显式插入<|listen|>到模型的input_ids中
                            if item_idx < len(data) - 1:
                                if (
                                    data[item_idx + 1]["type"] != "text"
                                ):  # in this chunk, model should listen
                                    all_input_ids += "<|listen|>"
                            else:
                                all_input_ids += (
                                    "<|listen|>"  # 最后一个chunk，模型一定让他listen
                                )

                elif item["type"] == "text":
                    all_input_ids += item["content"]  # qwen tokenizer token

            # for audio processor
            # 重新tokenize成input_ids, 并把音频输入转换为mel feature [bs, 80, n_frames]
            all_model_inputs = self.processor(
                llm_text_merged=all_input_ids,  # 变成long tensor
                llm_audio_list=llm_audios if llm_audios else None,  # 变成[80, 20]的mel
                tts_text_list=[],
                tts_audio_list=[],
                llm_sample_rate=self.llm_sample_rate,
            )

            # print(self.processor.llm_processor.tokenizer.decode(all_model_inputs['input_ids'][0]))

            targets = self.build_duplex_target(all_model_inputs["input_ids"])

            # 仅用于查看数据
            # Replace all 0 elements in targets with the tokenizer's encoding of "|"
            pipe_token_id = self.processor.llm_processor.tokenizer.encode(
                " *", add_special_tokens=False
            )[0]

            # Create a mask for elements that are 0
            zero_mask = targets == -100

            # Replace 0s with the pipe token ID
            targets_clone = targets.clone()
            targets_clone[zero_mask] = pipe_token_id

            # 打印targets_clone
            # print("targets_clone:", targets_clone)

            decoded_target = self.processor.llm_processor.tokenizer.decode(
                targets_clone[0].numpy()
            )

            audio_features = []

            audio_feature = all_model_inputs.get("input_features", None)
            # audio_feature = all_model_inputs['input_features'] # [n, 80, 3000]

            actual_lens = all_model_inputs.get("feature_attention_mask", None)
            if actual_lens is not None:
                actual_lens = actual_lens.sum(dim=1)

            audio_feature_lens = []
            if audio_feature is not None:
                for feat, lens in zip(audio_feature, actual_lens):
                    audio_features.append(feat[:, :lens])  # [80: lens]
                    audio_feature_lens.append(lens)

            # 打印每个音频特征的形状
            # for i, feat in enumerate(audio_features):
            #     print(f'audio_features[{i}] shape:', feat.shape)

            ## 计算 audio bound
            audio_start_idx = torch.where(
                all_model_inputs["input_ids"][0]
                == self.tokenizer.convert_tokens_to_ids("<|audio_start|>")
            )[0]
            audio_end_idx = torch.where(
                all_model_inputs["input_ids"][0]
                == self.tokenizer.convert_tokens_to_ids("<|audio_end|>")
            )[0]

            assert len(audio_start_idx) == len(audio_end_idx)
            audio_bounds = torch.hstack(
                [(audio_start_idx + 1).unsqueeze(-1), audio_end_idx.unsqueeze(-1)]
            )

            # 计算所有<|audio_end|>下一位的位置id，这些positions会传给tts用于生成。# +1是因为是<|audio_end|>的下一位
            if self.duplex_enable_generation:
                tts_generate_positions = (
                    torch.where(
                        all_model_inputs["input_ids"][0]
                        == self.tokenizer.convert_tokens_to_ids("<|audio_end|>")
                    )[0].unsqueeze(0)
                    + 1
                )
                # print('tts_generate_positions:', tts_generate_positions)

            else:
                tts_generate_positions = []

            if random.random() < 0.01:
                print("decoded_target:", decoded_target)
                print("all_input_ids:", all_input_ids)
                print("tts_generate_positions:", tts_generate_positions)

            return {
                "input_ids": all_model_inputs["input_ids"],
                "target": targets,
                "llm_audios": llm_audios,
                "audio_features": audio_features,
                "audio_feature_lens": audio_feature_lens,
                "audio_bounds": audio_bounds,
                "pixel_values": image_tensors,
                "raw_data": all_input_ids,
                "tts_bounds": [],
                "spk_bounds": [],
                "tts_generate_positions": tts_generate_positions,
                "tts_input_features_varlen": tts_audio_features_varlen,
            }


# 流式全双工 END
