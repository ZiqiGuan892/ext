from __future__ import annotations

from typing import Any, Generator, Optional, Tuple, List, Dict
import random
import hashlib
import pickle
import math
import traceback
import io
import re
import librosa
import numpy as np

from multimodal_common.utils.logger import init_logger
logger = init_logger(__name__)

from modelbest_audio_dataset.core.dataloader import UDDWrap
from modelbest_audio_dataset.modelbest_sdk_toolkits import DetailedDoc
from modelbest_audio_dataset.utils.audio import get_audio_duration, slice_audio_bytes, pad_audio_to_1s
from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode, get_language, initialize_conversation, get_prefix_prompt, get_suffix_prompt, get_refaudio, get_prompt
from modelbest_audio_dataset.datasets.mm_sstable.shared.iterators.iter_func import merge_multitrack_convs
from modelbest_audio_dataset.datasets.passage_level import MultiTracksRawConv
from modelbest_audio_dataset.utils.video_clip_ext import ceil_to_chunk
from modelbest_audio_dataset.utils.audio_tensor import AudioTensor

from multimodal_common.utils.audio_aug import AudioAugmentor

from multimodal_common.dataset.utils import concat_images, uniform_sample
from io import BytesIO
import base64
import os
import multiprocessing
from collections import Counter
from .processors import TRAIN_UNIT_PROCESSORS

from multimodal_common.utils.vision_tokens import is_qwen35_native_model_type
from multimodal_common.dataset.audio.qwen35_materialization_contract import (
    ITEM_FIELD_CHILD_INDEX,
    write_fanout_identity,
)

QWEN35_AUDIO_TASK_SEED_SCHEMA = (
    "formtrain.qwen35_audio_task_seed.sha256-prefix64-mod32.v1"
)

try:
    from multimodal_common.utils.drop_stats import record_drop as _m6_record_drop
    from multimodal_common.utils.drop_stats import record_event as _m6_record_event
except Exception:
    def _m6_record_drop(*_a, **_k):
        pass

    def _m6_record_event(*_a, **_k):
        pass


try:
    from multimodal_common.dataset.audio.qwen35_materialization_contract import (
        Qwen35NativeVisionError as _M6Qwen35NativeVisionError,
    )
except Exception:
    class _M6Qwen35NativeVisionError(RuntimeError):
        pass

try:
    from multimodal_common.dataset.audio.qwen35_mock_ref_audio import (
        load_mock_ref_audio as _m6_load_mock_ref_audio,
    )
except Exception:
    _m6_load_mock_ref_audio = None

try:
    from multimodal_common.dataset.audio.qwen35_sample_filter import (
        Qwen35AudioSampleFilterError as _M6Qwen35AudioSampleFilterError,
    )
except Exception:
    _M6Qwen35AudioSampleFilterError = None

_M6_QWEN35_FILTER_ERRORS = (
    (_M6Qwen35AudioSampleFilterError,)
    if _M6Qwen35AudioSampleFilterError is not None
    else ()
)


def _m6_ds_name(doc):
    """尽力取数据集名给 drop_stats 当 source；失败不得影响调用方。"""
    try:
        info = getattr(doc, "dataset_info", None)
        return getattr(info, "path", None) or getattr(info, "name", None) or "-"
    except Exception:
        return "-"
from .utils import (_resample_frames_by_budget, _resample_frames_for_qwen35_native,
                    _apply_frame_stacking, DEFAULT_VISION_TOKEN_RATE)


class MultiTurnMerger:
    """
    多轮对话合并器，负责将多个MultiTracksRawConv按语言和数据源进行智能合并
    
    核心功能：
    1. 按语言分组缓存MultiTracksRawConv
    2. 相同语言、数据源的对话合并到最长150秒
    3. 支持跨train_unit的合并逻辑
    """
    
    def __init__(self):
        # 按语言和数据源分组的多轮缓存 {(language, dataset_key): [train_units...]}
        self._multiturn_caches = {}
        # 最大合并时长（秒）
        self.max_merge_duration = 150.0
        # 目标合并数量
        self.target_merge_count = 3

    def _should_merge(self, train_unit, usage):
        """判断是否需要进行多轮合并"""
        return isinstance(train_unit, MultiTracksRawConv) and \
               (has_usage_mode(usage, 'DUPLEX_Concat') or has_usage_mode(usage, 'Duplex_Multiturn'))

    def _get_cache_key(self, train_unit, doc):
        """生成缓存键：语言 + 数据源名称"""
        language = get_language(train_unit)
        dataset_name = doc.dataset_info.name if doc.dataset_info else "unknown"
        return (language, dataset_name)

    def _should_flush_cache(self, cache_units, new_unit):
        """判断是否应该清空缓存并返回合并结果"""
        if len(cache_units) >= self.target_merge_count:
            return True
            
        # 计算总时长，如果加上新单元会超过限制，则先flush当前缓存
        total_duration = sum(getattr(unit, 'duration', 0) for unit in cache_units)
        new_duration = getattr(new_unit, 'duration', 0)
        
        return (total_duration + new_duration) > self.max_merge_duration

    def _merge_units(self, units):
        """合并多个MultiTracksRawConv单元"""
        if len(units) == 1:
            return units[0]
        
        try:
            merged = units[0]
            for unit in units[1:]:
                merged = merge_multitrack_convs(merged, unit)
            return merged
        except Exception as e:
            logger.error(f"Error merging MultiTracksRawConv units: {e}")
            return units[0]
            
    def _flush_cache_and_yield(self, cache_info):
        """合并缓存中的units"""
        if not cache_info['units']:
            return None, None
            
        merged_unit = self._merge_units(cache_info['units'])
        doc = cache_info['doc']
        if os.environ.get("OMNI_DATALOADER") == "1":
            doc._qwen35_merged_receipt_docs = tuple(cache_info.get("docs", (doc,)))

        return merged_unit, doc

    def add(self, train_unit: Any, doc: DetailedDoc) -> Generator[Tuple[Any, DetailedDoc], None, None]:
        """
        添加train_unit到合并器
        
        对于MultiTracksRawConv：
        1. 按语言和数据源分组缓存
        2. 达到目标数量或时长限制时进行合并并yield
        
        对于其他类型：直接yield
        """
        if not self._should_merge(train_unit, doc.usage):
            yield train_unit, doc
            return
        
        cache_key = self._get_cache_key(train_unit, doc)
        
        if cache_key not in self._multiturn_caches:
            self._multiturn_caches[cache_key] = {
                'units': [],
                'doc': doc,
                'count': 0
            }
        
        cache_info = self._multiturn_caches[cache_key]
        
        if cache_info['units'] and self._should_flush_cache(cache_info['units'], train_unit):
            merged_unit, current_doc = self._flush_cache_and_yield(cache_info)
            cache_info['count'] += 1
            
            cache_info['units'] = [train_unit]
            cache_info['doc'] = doc
            if os.environ.get("OMNI_DATALOADER") == "1":
                cache_info['docs'] = [doc]
            
            yield merged_unit, current_doc
        else:
            cache_info['units'].append(train_unit)
            cache_info['doc'] = doc
            if os.environ.get("OMNI_DATALOADER") == "1":
                cache_info.setdefault('docs', []).append(doc)

    def flush(self) -> Generator[Tuple[Any, DetailedDoc], None, None]:
        """
        清空所有缓存，合并并输出剩余的MultiTracksRawConv
        """
        for _, cache_info in self._multiturn_caches.items():
            merged_unit, doc = self._flush_cache_and_yield(cache_info)
            if merged_unit is not None:
                yield merged_unit, doc
        
        self._multiturn_caches.clear()


def _add_slice_info_to_frames(frame_list, max_slice_nums):
    """
    为每个 frame 添加 max_slice_nums 字段
    
    Args:
        frame_list: 帧数据列表
        max_slice_nums: 最大切片数
        
    Returns:
        list: 带有 max_slice_nums 字段的帧列表
    """
    frames_with_slice = []
    for frame in frame_list:
        if isinstance(frame, dict):
            frame['max_slice_nums'] = max_slice_nums
            frames_with_slice.append(frame)
        else:
            frames_with_slice.append({'frame': frame, 'max_slice_nums': max_slice_nums})
    return frames_with_slice


def _add_slice_info_to_stacked_frames(frame_list, ori_max_slice_nums, stack_max_slice_nums):
    """
    为 stacked frame list 中的帧添加 max_slice_nums 字段
    stack 模式下每秒 2 帧：偶数索引是 ori 帧，奇数索引是 stack 帧
    
    Args:
        frame_list: stacked 帧数据列表
        ori_max_slice_nums: ori 帧的最大切片数
        stack_max_slice_nums: stack 帧的最大切片数
        
    Returns:
        list: 带有 max_slice_nums 字段的帧列表
    """
    frames_with_slice = []
    for i, frame in enumerate(frame_list):
        # 偶数索引是 ori 帧，奇数索引是 stack 帧
        max_slice_nums = ori_max_slice_nums if i % 2 == 0 else stack_max_slice_nums
        if isinstance(frame, dict):
            frame['max_slice_nums'] = max_slice_nums
            frames_with_slice.append(frame)
        else:
            frames_with_slice.append({'frame': frame, 'max_slice_nums': max_slice_nums})
    return frames_with_slice


_QWEN35_AUDIO_ITEM_BUILDER = None
_QWEN35_AUDIO_ITEM_BUILDER_PID = None
_QWEN35_MISSING_BUILDER_WARNED = False

QWEN35_LEN_SAFETY_DEFAULT = 0.61


def configure_qwen35_audio_materializer(item_builder) -> None:
    '在**本进程**注册 v3 packer 用的 exact builder。tiny packer.py:233-248。'
    global _QWEN35_AUDIO_ITEM_BUILDER
    global _QWEN35_AUDIO_ITEM_BUILDER_PID
    if item_builder is None:
        _QWEN35_AUDIO_ITEM_BUILDER = None
        _QWEN35_AUDIO_ITEM_BUILDER_PID = None
        return
    native = bool(getattr(item_builder, "is_qwen35_native", False)) or bool(
        getattr(item_builder, "use_qwen_omni_tokens", False)
    )
    if not native:
        raise ValueError(
            "Qwen3.5 audio materializer must be a qwen35_native item builder"
        )
    _QWEN35_AUDIO_ITEM_BUILDER = item_builder
    _QWEN35_AUDIO_ITEM_BUILDER_PID = os.getpid()


def get_qwen35_audio_materializer():
    """本进程注册的 exact builder；未注册则 None。tiny packer.py:251-252。"""
    return _QWEN35_AUDIO_ITEM_BUILDER


def get_qwen35_audio_materializer_pid():
    '注册发生时的 pid。'
    return _QWEN35_AUDIO_ITEM_BUILDER_PID


class CustomAudioPackerV3:
    def __init__(self, batch_size, max_len, dataset_cnt, my_custom_param, delay=0,
                 **kwargs):
        self.max_len = max_len
        self.llm_tokenizer = kwargs.get("llm_tokenizer")
        self.audio_chunk_lenth = 0.5
        self.merger = MultiTurnMerger()
        self.audio_fps = kwargs.get("audio_fps", 10)
        self.audio_token_rate = kwargs.get("audio_token_rate", 10.0)
        # 双工视频帧率（fps）：None = 沿用 usage 模式；huanyu 配 1（1fps）
        self.video_frame_rate = kwargs.get("video_frame_rate", None)
        # FPS 动态调整参数
        self.vision_token_rate = kwargs.get("vision_token_rate", DEFAULT_VISION_TOKEN_RATE)
        self.model_type = (kwargs.get("model_type") or self._infer_model_type_from_contract()
                           if os.environ.get("OMNI_DATALOADER") == "1" else "resampler")
        self.defer_qwen35_materialization = bool(
            kwargs.get("defer_qwen35_materialization", False)
        )
        self._qwen35_item_builder = (
            _QWEN35_AUDIO_ITEM_BUILDER
            if is_qwen35_native_model_type(self.model_type)
            else None
        )
        self.qwen35_drop_reason_counts = Counter()
        if is_qwen35_native_model_type(self.model_type):
            if self._qwen35_item_builder is not None:
                self.vision_token_rate = None
            else:
                self._warn_or_raise_missing_qwen35_builder()
        self.max_omni_simplex_step_sec = kwargs.get("max_omni_simplex_step_sec", 5.0)  # 最大抽帧间隔（秒），默认 5.0 秒一帧
        # Omni Simplex 时间拉伸参数
        self.max_omni_simplex_duration = kwargs.get("max_omni_simplex_duration", 350)  # 最大时长（秒），None 表示不限制
        self.max_omni_simplex_time_stretch_rate = kwargs.get("max_omni_simplex_time_stretch_rate", 1.6)  # 最大加速比例
        self.audio_fps = kwargs.get("audio_fps", 1)
        self.audio_token_rate = kwargs.get("audio_token_rate", 10)
        self.turn_token_rate = kwargs.get("turn_token_rate", 10)
        self.unit_duration = kwargs.get("unit_duration", 1.0)
        # FULL_CONTEXT_SLIDING 计长使用线性等效口径：
        # Whisper uses 10 token/s; Huanyu uses 12.5 token/s.
        self.fullctx_audio_token_rate = kwargs.get(
            "fullctx_audio_token_rate", self.audio_token_rate
        )
        self.audio_aug_prob_noise = kwargs.get("audio_aug_prob_noise", 0.6)
        self.audio_aug_prob_reverb = kwargs.get("audio_aug_prob_reverb", 0.5)
        logger.info(f"Packer初始化参数: {kwargs}")
        # 统计信息
        self.dataset_stats = {}

        augmentor = AudioAugmentor
        if getattr(self.llm_tokenizer, "qwen_omni_tokens", False):
            from multimodal_common.utils._omni_audio_aug import OmniAudioAugmentor
            augmentor = OmniAudioAugmentor
        self.audio_augmentor = augmentor(
            snr_db_range=(1, 20),
            prob_reverb=self.audio_aug_prob_reverb,
            prob_noise=self.audio_aug_prob_noise,
            prob_real_rir=0.7,
            prob_sim_rir=0.3,
            rir_energy_threshold=0.98,
        )

        if os.environ.get("OMNI_DATALOADER") == "1":
            self._assert_rn4_stage_gate_premise_still_holds()

    @staticmethod
    def collate_fn(batch):
        return batch[0]

    def _encode_text_token_count(self, text: str) -> int:
        if not text or self.llm_tokenizer is None:
            return 0
        try:
            return len(self.llm_tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
        try:
            tokenized = self.llm_tokenizer(text)
            input_ids = tokenized.get("input_ids", []) if isinstance(tokenized, dict) else []
            return len(input_ids)
        except Exception:
            return 0

    def _use_full_context_length_mode(self, *, usage: str) -> bool:
        return has_usage_mode(usage, "FULL_CONTEXT_SLIDING")

    def _estimate_fullctx_audio_placeholder_tokens(
        self,
        audio_buffer: bytes,
        *,
        audio_token_rate: float,
    ) -> int:
        duration = max(get_audio_duration(audio_buffer), 0.0)
        if duration <= 0:
            return 0
        return int(math.ceil(duration * float(audio_token_rate)))

    def _update_stats(self, dataset_name, success=True, error=None):
        """更新统计信息，失败时打印错误率"""
        if dataset_name not in self.dataset_stats:
            self.dataset_stats[dataset_name] = {"pass": 0, "failed": 0}
        
        if success:
            self.dataset_stats[dataset_name]["pass"] += 1
        else:
            self.dataset_stats[dataset_name]["failed"] += 1
            stats = self.dataset_stats[dataset_name]
            error_rate = (stats["failed"] / (stats["pass"] + stats["failed"])) * 100
            # if random.random() < 0.01:
            logger.warning(f"[{dataset_name}] {error}: error_rate: {error_rate:.1f}%")
    
    def __call__(self, doc: Optional[DetailedDoc] = None) -> Generator[Any, None, None]:
        if doc is None:
            for unit, associated_doc in self.merger.flush():
                if os.environ.get("OMNI_DATALOADER") != "1":
                    yield from self._process_and_yield(unit, associated_doc)
                    continue
                _qwen35_py_state = random.getstate()
                _qwen35_np_state = np.random.get_state()
                try:
                    _qwen35_seed = self._qwen35_unit_seed(unit, associated_doc)
                    random.seed(_qwen35_seed)
                    np.random.seed(_qwen35_seed)
                    _qwen35_outputs = tuple(
                        self._process_and_yield(unit, associated_doc)
                    )
                finally:
                    random.setstate(_qwen35_py_state)
                    np.random.set_state(_qwen35_np_state)
                _qwen35_outputs = self._mark_fanout_outputs(
                    _qwen35_outputs, unit, associated_doc)
                yield from _qwen35_outputs
            return

        dataset_name = doc.dataset_info.name if doc.dataset_info else "unknown"
        try:
            if not isinstance(doc.udd, UDDWrap): return
            train_unit = doc.udd.train_unit
            
            for unit, associated_doc in self.merger.add(train_unit, doc):
                if os.environ.get("OMNI_DATALOADER") != "1":
                    yield from self._process_and_yield(unit, associated_doc)
                    continue
                _qwen35_py_state = random.getstate()
                _qwen35_np_state = np.random.get_state()
                try:
                    _qwen35_seed = self._qwen35_unit_seed(unit, associated_doc)
                    random.seed(_qwen35_seed)
                    np.random.seed(_qwen35_seed)
                    _qwen35_outputs = tuple(
                        self._process_and_yield(unit, associated_doc)
                    )
                finally:
                    random.setstate(_qwen35_py_state)
                    np.random.set_state(_qwen35_np_state)
                _qwen35_outputs = self._mark_fanout_outputs(
                    _qwen35_outputs, unit, associated_doc)
                yield from _qwen35_outputs

            self._update_stats(dataset_name, success=True)
        except Exception as e:
            self._update_stats(dataset_name, success=False, error=e)
            _m6_record_drop("native_processor_exception:%s" % type(e).__name__,
                            source=dataset_name)
            # if random.random() < 0.01:
            logger.warning("请使用 traceback.print_exc() 打印完整堆栈信息")
            traceback.print_exc()
            # print(f"Error in __call__: {e}")

    @staticmethod
    def _qwen35_scalar(value):
        """tiny packer.py:1965-1969 逐字：SDK 的时间戳字段有时是长度 1 的序列。"""
        if isinstance(value, (list, tuple, np.ndarray)):
            return value[0] if len(value) else None
        return value

    def _annotate_qwen35_video_metadata(self, convs, train_unit) -> None:
        '把源视频时序带过重采样与打包。逐字移植 tiny packer.py:1978-2092。'
        train_source_fps = getattr(train_unit, "raw_video_fps", None)
        train_duration = getattr(train_unit, "duration", None)
        raw_frame = getattr(train_unit, "raw_frame", None)
        raw_frame_list = getattr(raw_frame, "frame_list", raw_frame)
        source_total_num_frames = (
            len(raw_frame_list)
            if isinstance(raw_frame_list, (list, tuple))
            else None
        )
        explicit_index_keys = (
            "qwen35_source_frame_index",
            "source_frame_index",
            "original_frame_index",
            "frame_index",
        )
        timestamp_keys = (
            "real_timestamps",
            "real_timestamp",
            "source_timestamp",
            "timestamp",
        )

        for conv in convs:
            conv_start = float(conv.get("start", 0.0) or 0.0)
            for entry in conv.get("content", []) or []:
                if entry.get("type") != "frame_list":
                    continue
                frames = list(entry.get("frame_list") or [])
                if not frames:
                    continue
                source_fps = (
                    train_source_fps
                    if train_source_fps is not None
                    else (
                        entry.get("qwen35_source_fps")
                        or entry.get("source_fps")
                        or entry.get("raw_video_fps")
                        or entry.get("fps")
                    )
                )
                if source_fps is None:
                    raise ValueError(
                        "native Qwen3.5 video has no declared source FPS"
                    )
                source_fps = float(source_fps)
                input_fps = float(entry.get("fps", source_fps))
                if (
                    not math.isfinite(source_fps)
                    or source_fps <= 0
                    or not math.isfinite(input_fps)
                    or input_fps <= 0
                ):
                    raise ValueError(
                        f"invalid native video FPS source={source_fps}, "
                        f"input={input_fps}"
                    )

                annotated_frames = []
                for local_index, frame in enumerate(frames):
                    frame_dict = (
                        dict(frame)
                        if isinstance(frame, dict)
                        else {"frame": frame}
                    )
                    source_index = None
                    for key in explicit_index_keys:
                        if frame_dict.get(key) is not None:
                            source_index = frame_dict[key]
                            break
                    if source_index is None:
                        for key in timestamp_keys:
                            if frame_dict.get(key) is not None:
                                timestamp = self._qwen35_scalar(frame_dict[key])
                                source_index = round(
                                    float(timestamp) * source_fps
                                )
                                break
                    if source_index is None:
                        source_time = conv_start + local_index / input_fps
                        source_index = round(source_time * source_fps)
                    frame_dict["qwen35_source_frame_index"] = int(source_index)
                    annotated_frames.append(frame_dict)

                entry["frame_list"] = annotated_frames
                entry["qwen35_source_fps"] = source_fps
                entry["qwen35_frame_indices"] = [
                    int(frame["qwen35_source_frame_index"])
                    for frame in annotated_frames
                ]
                max_source_index = max(
                    frame["qwen35_source_frame_index"]
                    for frame in annotated_frames
                )
                if (
                    source_total_num_frames is not None
                    and source_total_num_frames > max_source_index
                ):
                    entry[
                        "qwen35_source_total_num_frames"
                    ] = int(source_total_num_frames)
                if (
                    train_duration is not None
                    and float(train_duration) + 1e-6
                    >= max_source_index / source_fps
                ):
                    entry["qwen35_source_duration"] = float(train_duration)
                entry["qwen35_video_backend"] = "formtrain-v3-presampled"

    @staticmethod
    def _qwen35_frame_list(value):
        """tiny packer.py:1713。取帧列表，兼容 dict / 对象 / 裸 list。"""
        if value is None:
            return None
        if isinstance(value, dict):
            return value.get("frame_list")
        return getattr(value, "frame_list", value)

    @staticmethod
    def _qwen35_set_frame_list(value, frames):
        """tiny packer.py:1721。整体替换帧列表（**不是删尾**）。"""
        if isinstance(value, dict):
            value["frame_list"] = frames
        else:
            setattr(value, "frame_list", frames)

    @staticmethod
    def _qwen35_frame_fps(value):
        """tiny packer.py:1728。取目标 cadence。"""
        if value is None:
            return None
        if isinstance(value, dict):
            return value.get("fps")
        return getattr(value, "fps", None)

    def _prepare_qwen35_duplex_video(self, data, item):
        '按文本里的 <image> 事件数，从物理原始帧重新索引出恰好那么多帧。'
        msg = data.get("msg") if isinstance(data, dict) else None
        marker_count = str(msg or "").count("<image>")

        frame_holder = data.get("input_frame_list") if isinstance(data, dict) else None
        emitted = self._qwen35_frame_list(frame_holder)

        if frame_holder is None or not emitted:
            if marker_count:
                raise _M6Qwen35NativeVisionError(
                    "native duplex timeline contains <image> events without an "
                    "input_frame_list")
            return
        if marker_count <= 0:
            raise _M6Qwen35NativeVisionError(
                "native duplex input_frame_list exists but the timeline has no "
                "<image> event")

        unit = item.get("train_unit") if isinstance(item, dict) else None
        if unit is None:
            raise _M6Qwen35NativeVisionError(
                "native duplex video requires item['train_unit'] so physical source "
                "frames can replace legacy collages")
        raw_holder = getattr(unit, "raw_frame", None)
        raw_frames = self._qwen35_frame_list(raw_holder)
        if not raw_frames:
            raise _M6Qwen35NativeVisionError(
                "native duplex train_unit has no physical raw_frame list")

        source_fps = getattr(unit, "raw_video_fps", None)
        if source_fps is None:
            raise _M6Qwen35NativeVisionError(
                "native duplex train_unit has no declared raw_video_fps")
        target_fps = self._qwen35_frame_fps(frame_holder)
        if target_fps is None:
            target_fps = item.get("vision_token_rate")
        if target_fps is None:
            raise _M6Qwen35NativeVisionError(
                "native duplex input_frame_list has no target cadence")
        source_fps = float(source_fps)
        target_fps = float(target_fps)
        if not math.isfinite(source_fps) or source_fps <= 0 \
                or not math.isfinite(target_fps) or target_fps <= 0:
            raise _M6Qwen35NativeVisionError(
                "invalid native duplex cadence: "
                f"source_fps={source_fps}, target_fps={target_fps}")

        unit_duration = float(item.get("unit_duration", self.unit_duration))
        if not math.isfinite(unit_duration) or unit_duration <= 0:
            raise _M6Qwen35NativeVisionError(
                f"invalid native duplex unit_duration: {unit_duration}")
        # UnitTimeline.add_image emits round(rate * unit_duration) events per
        # unit. The legacy holder FPS is that rate, not the physical cadence
        # after rounding: one event every 0.96s is 1/0.96 FPS, not 1 FPS.
        frames_per_unit = round(target_fps * unit_duration)
        if frames_per_unit < 1:
            raise _M6Qwen35NativeVisionError(
                "native duplex image events have no per-unit cadence: "
                f"target_fps={target_fps}, unit_duration={unit_duration}")
        frame_interval = unit_duration / frames_per_unit
        effective_target_fps = frames_per_unit / unit_duration

        if getattr(unit, "has_audio", False):
            default_offset = "0" if target_fps == 1 else "0.5"
            farthest_offset = float(
                os.environ.get("FRAME_SAMPLE_OFFSET", default_offset))
        else:
            farthest_offset = 0.0
        first_frame_time = max(0.0, farthest_offset - (target_fps - 1.0) / target_fps)

        physical_frames = []
        selected_indices = []
        last = len(raw_frames) - 1
        for event_index in range(marker_count):
            unit_index, frame_in_unit = divmod(event_index, frames_per_unit)
            timestamp = (
                first_frame_time + unit_index * unit_duration
                + frame_in_unit * frame_interval
            )
            # Avoid selecting the preceding frame at exact source-frame
            # boundaries represented just below an integer in float arithmetic.
            local_index = min(max(math.floor(timestamp * source_fps + 1e-8), 0), last)
            raw = raw_frames[local_index]
            frame = dict(raw) if isinstance(raw, dict) else {"frame": raw}
            prior = frame.get("qwen35_source_frame_index")
            if prior is not None and int(prior) != local_index:
                frame.setdefault("qwen35_original_source_frame_index", int(prior))
            frame["qwen35_source_frame_index"] = int(local_index)
            frame["qwen35_source_timestamp"] = float(local_index / source_fps)
            physical_frames.append(frame)
            selected_indices.append(int(local_index))

        self._qwen35_set_frame_list(frame_holder, physical_frames)

        source_duration = getattr(unit, "duration", None)
        if source_duration is None or not math.isfinite(float(source_duration)) \
                or float(source_duration) <= 0:
            source_duration = len(raw_frames) / source_fps
        data["qwen35_video_metadata"] = {
            "source_fps": source_fps,
            "frame_indices": selected_indices,
            "source_total_num_frames": max(len(raw_frames), max(selected_indices) + 1),
            "source_duration": float(source_duration),
            "video_backend": "formtrain-duplex-presampled",
            "target_fps": effective_target_fps,
            "unit_duration": unit_duration,
            "frames_per_unit": frames_per_unit,
            "sampling_strategy": "unit-cadence-physical-native",
        }
        item["qwen35_video_frame_indices"] = list(selected_indices)
        item["qwen35_video_source_fps"] = source_fps
        item["qwen35_video_target_fps"] = effective_target_fps
        item["qwen35_video_sampling_strategy"] = "unit-cadence-physical-native"

    @staticmethod
    def _qwen35_receipt_docs(doc):
        '本条样本消费了哪些源记录。tiny packer.py:1373-1377 逐字。'
        if os.environ.get("OMNI_DATALOADER") != "1":
            return (doc,)
        return tuple(getattr(doc, "_qwen35_merged_receipt_docs", (doc,)))

    @classmethod
    def _qwen35_sample_idx_for_doc(cls, doc):
        '用**全部** receipt docs 建 sample_idx。tiny packer.py:1379-1392 逐字。'
        receipt_docs = cls._qwen35_receipt_docs(doc)
        return {
            "indexes": [
                (receipt_doc.dataset_idx, receipt_doc.indexes_dict)
                for receipt_doc in receipt_docs
            ],
            "last_sample": {
                receipt_doc.dataset_idx: receipt_doc.last_sample
                for receipt_doc in receipt_docs
            },
            "dataset_info_name": doc.dataset_info.name,
        }

    @classmethod
    def _qwen35_unit_task_id(cls, unit, doc) -> str:
        '一个合并后单元的规范身份。tiny `packer.py:1394-1411` 同源。'
        sample_idx = cls._qwen35_sample_idx_for_doc(doc)
        identity = (
            sample_idx["dataset_info_name"],
            sample_idx["indexes"],
            getattr(unit, "unit_idx", None),
            str(getattr(doc, "usage", "") or ""),
        )
        try:
            encoded = pickle.dumps(identity, protocol=4)
        except Exception as error:
            raise _M6Qwen35NativeVisionError(
                "Qwen3.5 deferred audio receipt is not serializable: "
                f"dataset={sample_idx['dataset_info_name']}, "
                f"unit={type(unit).__name__}"
            ) from error
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def _qwen35_unit_seed(cls, unit, doc) -> int:
        '把单元身份映成 32 bit RNG 种子。tiny `packer.py:105-122` 逐字。'
        normalized = str(cls._qwen35_unit_task_id(unit, doc))
        if (
            len(normalized) != 64
            or any(
                character not in "0123456789abcdef"
                for character in normalized
            )
        ):
            raise ValueError(
                "Qwen3.5 audio task_id must be 64 lowercase hexadecimal "
                f"characters, got {normalized!r}"
            )
        return int(normalized[:16], 16) % (2**32)

    def _infer_model_type_from_contract(self) -> str:
        '没有显式 model_type 时，从 tokenizer 的 Qwen-Omni 契约标志派生。'
        tokenizer = getattr(self, "llm_tokenizer", None)
        if tokenizer is not None and getattr(tokenizer, "audio_pad", None) is not None:
            return "qwen35_native"
        return "resampler"

    @staticmethod
    def _qwen35_env_flag(name: str, default: bool = False) -> bool:
        """tiny packer.py:611-616 逐字。"""
        raw = os.environ.get(name)
        if raw is None:
            return default
        return raw.strip().lower() in {"1", "true", "yes", "on"}

    def _warn_or_raise_missing_qwen35_builder(self) -> None:
        'native 但本进程没有 exact builder 时的处置（有意偏差 D2，见 __init__）。'
        global _QWEN35_MISSING_BUILDER_WARNED
        start_method = multiprocessing.get_start_method(allow_none=True)
        detail = (
            "Qwen3.5 native audio packer was constructed without the "
            "process-local exact item builder. Configure it before dataset "
            "construction. This commonly means the datapipe worker used "
            "spawn instead of inheriting the registered builder "
            f"(pid={os.getpid()}, start_method={start_method!r}, "
            f"registered_pid={_QWEN35_AUDIO_ITEM_BUILDER_PID!r})."
        )
        if self._qwen35_env_flag("QWEN35_REQUIRE_EXACT_BUILDER"):
            raise _M6Qwen35NativeVisionError(detail)
        if not _QWEN35_MISSING_BUILDER_WARNED:
            _QWEN35_MISSING_BUILDER_WARNED = True
            logger.warning(
                "[G052] materialize-first 未接线，退回 legacy 估算器：%s "
                "（置 QWEN35_REQUIRE_EXACT_BUILDER=1 可改为硬失败）",
                detail,
            )
        _m6_record_event("qwen35_exact_builder_unavailable")

    def _record_qwen35_drop_reason(
        self,
        reason: str,
        *,
        item: Optional[Dict[str, Any]] = None,
        detail: Optional[str] = None,
        source: Optional[str] = None,
    ) -> None:
        '记一次机器可读的 native 数据拒收。tiny packer.py:619-644。'
        reason = str(reason)
        self.qwen35_drop_reason_counts[reason] += 1
        count = int(self.qwen35_drop_reason_counts[reason])
        if item is not None:
            item["qwen35_drop_reason"] = reason
            if detail:
                item["qwen35_drop_detail"] = str(detail)
        _m6_record_drop(reason, source=source or None)
        if count == 1 or count & (count - 1) == 0:
            logger.warning(
                "[QWEN35_DROP] reason=%s count=%s detail=%s",
                reason,
                count,
                detail or "",
            )

    def record_qwen35_drop(
        self,
        reason: str,
        *,
        item: Optional[Dict[str, Any]] = None,
        detail: Optional[str] = None,
        source: Optional[str] = None,
    ) -> None:
        '给 native processor 规划侧用的公开包装，不暴露计数器实现。'
        self._record_qwen35_drop_reason(
            reason, item=item, detail=detail, source=source
        )

    def _raise_selected_manifest_drop_if_strict(
        self,
        reason: str,
        *,
        detail: str,
    ) -> None:
        '让"被清单选中的行却被丢掉"在发生点就致命。tiny packer.py:1263-1284 逐字。'
        if not is_qwen35_native_model_type(self.model_type):
            return
        if not self._qwen35_env_flag("QWEN35_STAGE_GATE_STRICT"):
            return
        if not os.environ.get(
            "QWEN35_STAGE_SELECTION_MANIFEST",
            "",
        ).strip():
            return
        raise _M6Qwen35NativeVisionError(
            "selected Qwen3.5 stage-manifest row was dropped: "
            f"reason={reason}; {detail}"
        )

    def _assert_rn4_stage_gate_premise_still_holds(self) -> None:
        '🔴 O22 边界①：钉住「RN-4 的 (b) stage 门在生产链上是死的」这条**前提**。'
        phase = (
            os.environ.get("QWEN35_TRAINING_PHASE")
            or os.environ.get("QWEN35_TRAIN_STAGE")
            or ""
        ).strip().lower()
        configured_stage_mix = self._qwen35_env_flag(
            "QWEN35_USE_CONFIGURED_STAGE_MIX"
        )
        assert not (phase and not configured_stage_mix), (
            "RN-4/O22 的裁定前提已经变了：stage 门不再是死的。"
            f"QWEN35_TRAINING_PHASE={phase!r} 已设，而 "
            "QWEN35_USE_CONFIGURED_STAGE_MIX 不为真 ⇒ 按冻结包 tiny "
            "packer.py:954-968 的语义，(b)「stage 门拒样本」会开始"
            "**真的改变数据组成**；NPU 侧 subtype/stage-gate 模块尚未移植"
            "（owner 裁定不移植），此时两侧的样本集合会静默分叉。"
            "处置：要么撤掉这两个 env（回到 phase 未设，或置 "
            "QWEN35_USE_CONFIGURED_STAGE_MIX=1 走生产的 configured-mix 旁路），"
            "要么先把 RN-4 的 subtype/stage-gate 模块补齐并重新对账切面 4/7。"
        )

    def _packing_length_budget(self) -> float:
        '/ W9 止血：估算器低估 26~33%，故把打包预算按安全系数收紧。'
        if not is_qwen35_native_model_type(self.model_type):
            return float(self.max_len)
        if self.qwen35_materialize_first_ready():
            return float(self.max_len)
        raw = os.environ.get("QWEN35_LEN_SAFETY")
        safety = QWEN35_LEN_SAFETY_DEFAULT if raw is None else float(raw)
        if not math.isfinite(safety) or not (0.0 < safety <= 1.0):
            raise ValueError(
                "QWEN35_LEN_SAFETY must be finite and in (0, 1], got %r" % (raw,)
            )
        return float(self.max_len) * safety

    def qwen35_materialize_first_ready(self) -> bool:
        '本进程**现在**能不能真的物化。**不抛异常**，供路由判断用。'
        if not is_qwen35_native_model_type(self.model_type):
            return False
        if self._qwen35_item_builder is None:
            self._qwen35_item_builder = _QWEN35_AUDIO_ITEM_BUILDER
        return self._qwen35_item_builder is not None

    def _assert_frames_match_image_tags(self, data, *, where=""):
        '进 build_item 前：帧数必须等于 msg 里的 `<image>` 数。'
        try:
            msg = data.get("msg")
            holder = data.get("input_frame_list")
            if not isinstance(msg, str) or holder is None:
                return
            frames = self._qwen35_frame_list(holder)
            if frames is None:
                return
        except Exception:
            return
        tags = msg.count("<image>")
        if len(frames) != tags:
            raise _M6Qwen35NativeVisionError(
                "native duplex frame/image-tag desync before build_item"
                f"({where}): frames={len(frames)}, <image>={tags}. "
                "帧列表是按旧的 marker_count 建的 —— msg 被截短后必须重建帧列表，"
                "见 _prepare_qwen35_duplex_video。"
            )

    def _qwen35_exact_builder(self):
        '取本进程的 exact builder，取不到即硬失败。tiny packer.py:1868-1880 逐字。'
        builder = self._qwen35_item_builder
        if builder is None:
            builder = _QWEN35_AUDIO_ITEM_BUILDER
            self._qwen35_item_builder = builder
        if builder is None:
            raise _M6Qwen35NativeVisionError(
                "Qwen3.5 exact audio materializer is unavailable in worker "
                f"pid={os.getpid()}, registered_pid="
                f"{_QWEN35_AUDIO_ITEM_BUILDER_PID!r}. Use a fork-compatible "
                "worker lifecycle or configure the builder in each worker."
            )
        return builder

    def materialize_qwen35_direct_candidate(
        self,
        result,
        *,
        ds_name: str = "",
        record_drop: bool = False,
    ):
        '物化一个 data 级双工候选并量出**真实**长度。tiny packer.py:1882-1973。'
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or not isinstance(result[0], dict)
            or not isinstance(result[1], dict)
        ):
            raise TypeError(
                "Qwen3.5 direct candidate must be a (data_dict, item_dict) tuple"
            )
        data, item = result
        if not item.get("duplex", False):
            return result, None, True, None
        if "input_ids" in data:
            reason = "native_reject_pretokenized_duplex"
            if record_drop:
                self._record_qwen35_drop_reason(reason, item=item, source=ds_name or None)
            return None, None, False, reason

        cached = item.get("_qwen35_prebuilt_item")
        if cached is not None:
            actual_length = int(cached["input_ids"].shape[1])
            predicted = item.get("qwen35_packer_predicted_length")
            if predicted is None or int(predicted) != actual_length:
                raise _M6Qwen35NativeVisionError(
                    "cached native duplex length contract failed: "
                    f"predicted={predicted}, actual={actual_length}"
                )
            fits = actual_length <= self.max_len
            return (
                result if fits else None,
                actual_length,
                fits,
                None if fits else "native_exact_length_overflow",
            )

        self._prepare_qwen35_duplex_video(data, item)
        self._assert_frames_match_image_tags(data, where="materialize")
        builder = self._qwen35_exact_builder()
        item["_qwen35_allow_overlength_materialization"] = True
        try:
            prebuilt = builder.build_item([data, item], ds_name=ds_name)
        except _M6_QWEN35_FILTER_ERRORS as error:
            reason = getattr(error, "reason", "native_audio_sample_filtered")
            if record_drop:
                self._record_qwen35_drop_reason(
                    reason,
                    item=item,
                    detail=str(error),
                    source=ds_name or None,
                )
            return None, None, False, reason
        finally:
            item.pop("_qwen35_allow_overlength_materialization", None)
        if prebuilt is None:
            raise _M6Qwen35NativeVisionError(
                "native duplex exact builder returned None without a typed "
                "Qwen3.5 source-row rejection"
            )
        if (
            "input_ids" not in prebuilt
            or getattr(prebuilt["input_ids"], "ndim", None) != 2
            or int(prebuilt["input_ids"].shape[0]) != 1
        ):
            raise _M6Qwen35NativeVisionError(
                "native duplex exact builder returned invalid input_ids shape: "
                f"{getattr(prebuilt.get('input_ids'), 'shape', None)}"
            )

        actual_length = int(prebuilt["input_ids"].shape[1])
        item["curr_len"] = actual_length
        item["qwen35_packer_predicted_length"] = actual_length
        item["_qwen35_prebuilt_item"] = prebuilt
        item[
            "packer_length_strategy"
        ] = "qwen35_materialize_first_exact_duplex"
        fits = actual_length <= self.max_len
        reason = None if fits else "native_exact_length_overflow"
        if not fits and record_drop:
            self._record_qwen35_drop_reason(
                reason,
                item=item,
                detail=f"actual={actual_length}, max_len={self.max_len}",
                source=ds_name or None,
            )
        return result if fits else None, actual_length, fits, reason

    def _mark_fanout_outputs(self, outputs, unit, doc):
        """Advance a source receipt only after all materialized children finish."""
        if not outputs or not is_qwen35_native_model_type(self.model_type):
            return outputs
        # The SDK iterator discards empty conversations before issuing receipts.
        outputs = tuple(output for output in outputs if output[0])
        if not outputs:
            return outputs
        group_id = self._qwen35_unit_task_id(unit, doc)
        for child_index, (_, item) in enumerate(outputs):
            # Children may share metadata from the processor. Copy before stamping.
            sample_idx = dict(item["sample_idx"])
            item["sample_idx"] = sample_idx
            write_fanout_identity(
                sample_idx, group_id=group_id, child_index=child_index,
                output_count=len(outputs),
            )
            item[ITEM_FIELD_CHILD_INDEX] = child_index
        return outputs

    def _process_and_yield(self, train_unit, doc):
        processor = TRAIN_UNIT_PROCESSORS.get(type(train_unit))
        if not processor:
            _m6_record_drop("native_unsupported_train_unit", source=_m6_ds_name(doc))
            return

        sample_idx = self._qwen35_sample_idx_for_doc(doc)
        for result in processor.process(train_unit, doc, sample_idx, self):
            # 在这里可以可视化result
            # from multimodal_common.dataset.audio.mb_audio_dataset_v3.visualize_result import quick_visualize
            # quick_visualize(result, doc)
            # import pdb; pdb.set_trace()
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict): # 已经构建好的
                _m6_record_event("native_duplex_direct_yield_unchecked",
                                 source=_m6_ds_name(doc))
                if is_qwen35_native_model_type(self.model_type) and result[1].get("duplex", False):
                    self._prepare_qwen35_duplex_video(result[0], result[1])
                yield result
            elif isinstance(result, list): # 需要统一处理
                if is_qwen35_native_model_type(self.model_type):
                    self._annotate_qwen35_video_metadata(result, train_unit)
                convs_item = self.handle_convs(
                    convs=result,
                    ds_name=doc.dataset_info.path,
                    sample_idx=sample_idx,
                    udd_trace_info=doc.udd.trace_info,
                    usage=doc.usage
                )
                if convs_item and convs_item[0]:
                    yield convs_item
                else:
                    _m6_record_drop("native_processor_no_materialized_output",
                                    source=_m6_ds_name(doc))

    def _ensure_default_user_turn(self, convs: List[Dict[str, Any]], usage: str) -> None:
        """默认补全user轮：system有audio但缺user时，补一条user文本轮。"""
        if not has_usage_mode(usage, "TTS"):
            return

        if any(c.get("role") == "user" for c in convs):
            return

        system_has_audio = False
        for c in convs:
            if c.get("role") != "system":
                continue
            for entry in c.get("content", []) or []:
                if entry.get("type") == "audio" and entry.get("audio_buffer"):
                    system_has_audio = True
                    break
            if system_has_audio:
                break
        if not system_has_audio:
            return

        ai_text: Optional[str] = None
        for c in convs:
            if c.get("role") != "assistant":
                continue
            for entry in c.get("content", []) or []:
                if entry.get("text"):
                    ai_text = entry["text"]
                    break
            if ai_text:
                break
        if not ai_text:
            return

        language = "zh" if get_language(ai_text) == "zh" else "en"
        user_text = f"{get_prompt('TTS', language=language)} {ai_text}".strip()
        user_conv = {"role": "user", "content": [{"type": "text", "text": user_text}]}

        insert_idx = 1 if (convs and convs[0].get("role") == "system") else 0
        convs.insert(insert_idx, user_conv)

    def handle_convs(self, convs, ds_name="", v_token_rate=None, a_token_rate=None, t_token_rate=None, sample_idx=None, udd_trace_info=None, usage="DEFAULT_USAGE"):
        """处理对话：合并、处理内容、验证、截断"""
        if not convs:
            return [], {}
        if v_token_rate is None:
            v_token_rate = self.vision_token_rate
        if a_token_rate is None:
            a_token_rate = self.audio_token_rate
        if t_token_rate is None:
            t_token_rate = self.turn_token_rate
        
        # 1. 合并连续相同角色的对话, 并添加system角色
        merged_convs = self._merge_consecutive_roles(convs)
        
        # 2. audio2omni：为音频数据注入随机视频帧
        audio2omni_injected = False
        if has_usage_mode(usage, "audio2omni"):
            from modelbest_audio_dataset.utils.audio2omni import inject_frames_to_dict_conversations
            inject_frames_to_dict_conversations(merged_convs, fps=1)
            # 检查是否成功注入了帧
            audio2omni_injected = any(
                any(c.get('type') == 'frame_list' for c in conv.get('content', []))
                for conv in merged_convs
            )
        
        # 3. 处理每个对话的内容并计算长度
        curr_len = 0
        truncated_convs = []
        has_vision_input = audio2omni_injected  # audio2omni 注入的帧也算视觉输入
        has_audio_input = False
        
        self._process_system_content(merged_convs, usage, ds_name=ds_name)
        self._ensure_default_user_turn(merged_convs, usage)
        use_full_context_length_mode = self._use_full_context_length_mode(usage=usage)
        length_audio_token_rate = (
            float(self.fullctx_audio_token_rate)
            if use_full_context_length_mode
            else float(a_token_rate)
        )
        length_mode_name = "fullctx" if use_full_context_length_mode else "default"
        if is_qwen35_native_model_type(self.model_type):
            self._annotate_qwen35_video_metadata(merged_convs, None)
        native_materialize_first = self.qwen35_materialize_first_ready()

        for conv in merged_convs:
            # 处理内容
            if conv.get('role') == 'system':
                audio_input, vision_input = self._process_user_content(conv, usage=usage)
                has_audio_input = has_audio_input or audio_input
                has_vision_input = has_vision_input or vision_input 
            elif conv.get('role') in ['user']:
                # 时间拉伸（如果超过 max_duration 且启用 TIME_STRETCH）
                self._time_stretch_content(conv, usage)
                
                # 重计算 start/end 并获取 duration
                duration = self._recompute_start_end(conv)
                
                # 处理用户内容（包括音频切片、帧采样和 stacking）
                try:
                    audio_input, vision_input = self._process_user_content(conv, duration=duration, usage=usage)
                    has_audio_input = has_audio_input or audio_input
                    has_vision_input = has_vision_input or vision_input
                except Exception as _e:
                    raise ValueError(f"处理用户内容时出错: 样本={sample_idx}, 错误={_e}")
                
            elif conv.get('role') == 'assistant':
                self._validate_assistant_content(conv, usage, ds_name, sample_idx)

            # from pdb import set_trace; set_trace()
            # 计算长度
            if not native_materialize_first:
                curr_len += self._calculate_conv_length(
                    conv,
                    audio_token_rate=length_audio_token_rate,
                    vision_token_rate=float(v_token_rate),
                    turn_token_rate=float(t_token_rate),
                    full_context_length_mode=use_full_context_length_mode,
                )


                _budget = self._packing_length_budget()
                if curr_len > _budget:
                    if random.random() < 0.01:
                        logger.error(f"序列超长: curr_len={curr_len}, max_len={self.max_len} in {ds_name}")
                    if _budget < self.max_len:
                        _m6_record_event("qwen35_len_safety_early_break")
                    break
            truncated_convs.append(conv)
        # 如果truncated_convs检测是否有ai轮,直接raise error

        # 3. 截断到最后一个assistant回复
        final_convs = self._truncate_to_assistant_end(truncated_convs)

        # 可视化调试：设置环境变量 DEBUG_VISUALIZE_PACKER=1 启用
        if os.environ.get('DEBUG_VISUALIZE_PACKER'):
            from multimodal_common.dataset.audio.visualization_utils import visualize_packer_convs
            visualize_packer_convs(final_convs, sample_idx)
        
        # 4. 处理 no_audio_caption 模式：强制设置无音频输入
        if has_usage_mode(usage, 'no_audio_caption') or has_usage_mode(usage, 'vision'):
            has_audio_input = False
        
        # 4.5 清理 AI 回复文本：设置环境变量 CLEAN_AI_RESPONSE_TEXT=1 且 usage 包含 oral mode 时启用
        # 功能：去掉除了 ，。！？ 之外的所有标点符号，去掉中文和标点/英文之间的空格
        if os.environ.get('CLEAN_AI_RESPONSE_TEXT') and has_usage_mode(usage, 'oral'):
            final_convs = self._clean_assistant_response_text(final_convs)
        
        _m6_kept_len = curr_len
        if os.environ.get("OMNI_DATALOADER") == "1" and not native_materialize_first:
            _m6_kept_len = 0.0
            try:
                for _c in final_convs:
                    _m6_kept_len += self._calculate_conv_length(
                        _c,
                        audio_token_rate=length_audio_token_rate,
                        vision_token_rate=float(v_token_rate),
                        turn_token_rate=float(t_token_rate),
                        full_context_length_mode=use_full_context_length_mode,
                    )
            except Exception:
                _m6_kept_len = curr_len

        # 5. 返回结果
        item = {
            "sample_idx": sample_idx, 
            "curr_len": _m6_kept_len,
            "has_vision_input": has_vision_input, 
            "has_audio_input": has_audio_input,
            "udd_trace_info": udd_trace_info,
            "packer_length_strategy": length_mode_name,
            "packer_length_audio_token_rate": length_audio_token_rate,
            "packer_length_vision_token_rate": (
                None
                if native_materialize_first
                else float(v_token_rate)
            ),
            "packer_length_turn_token_rate": float(t_token_rate),
        }
        if native_materialize_first:
            builder = self._qwen35_exact_builder()
            assistant_ends = [
                index
                for index, conv in enumerate(final_convs)
                if conv.get("role") == "assistant"
            ]
            selected_convs = None
            selected_prebuilt = None
            selected_item = None
            for assistant_end in reversed(assistant_ends):
                candidate_convs = final_convs[: assistant_end + 1]
                candidate_item = dict(item)
                candidate_item[
                    "_qwen35_allow_overlength_materialization"
                ] = True
                try:
                    prebuilt = builder.build_item(
                        [candidate_convs, candidate_item],
                        ds_name=ds_name,
                    )
                except _M6_QWEN35_FILTER_ERRORS as error:
                    # A sampled-frame limit rejects the source row, not just
                    # its last turn. Do not retry a shorter conversation.
                    self._record_qwen35_drop_reason(
                        error.reason, item=item, detail=error.detail,
                        source=ds_name or None,
                    )
                    return [], item
                if prebuilt is None:
                    raise _M6Qwen35NativeVisionError(
                        "Qwen3.5 exact builder returned None while selecting "
                        "an assistant-ended prefix: "
                        f"assistant_end={assistant_end}, sample={sample_idx}"
                    )
                actual_length = int(prebuilt["input_ids"].shape[1])
                if actual_length <= self.max_len:
                    selected_convs = candidate_convs
                    selected_prebuilt = prebuilt
                    selected_item = candidate_item
                    break
            if selected_convs is None:
                self._record_qwen35_drop_reason(
                    "native_no_assistant_prefix_fit",
                    item=item,
                    detail=(
                        f"max_len={self.max_len}, "
                        f"assistant_prefixes={len(assistant_ends)}, "
                        f"sample={sample_idx}"
                    ),
                    source=ds_name or None,
                )
                logger.warning(
                    "Qwen3.5 materialize-first packing found no valid "
                    "assistant-ended prefix within max_len=%s for %s",
                    self.max_len,
                    sample_idx,
                )
                return [], item

            actual_length = int(selected_prebuilt["input_ids"].shape[1])
            selected_item.pop(
                "_qwen35_allow_overlength_materialization",
                None,
            )
            selected_item["curr_len"] = actual_length
            selected_item["qwen35_packer_predicted_length"] = actual_length
            selected_item["_qwen35_prebuilt_item"] = selected_prebuilt
            selected_item[
                "packer_length_strategy"
            ] = "qwen35_materialize_first_exact"
            final_convs = selected_convs
            item = selected_item
        return final_convs, item

    def _merge_consecutive_roles(self, convs):
        """合并连续相同角色的对话"""
        if not convs:
            return []
        
        merged_convs = []
        current_role = convs[0]['role']
        current_content = []
        current_start_times = []
        current_end_times = []

        for conversation in convs:
            role = conversation['role']
            if role == current_role:
                current_content.extend(conversation['content'])
                if 'start' in conversation: 
                    current_start_times.append(conversation['start'])
                if 'end' in conversation: 
                    current_end_times.append(conversation['end'])
            else:
                # 保存当前accumulated的对话
                if current_content:
                    merged_conv = {'role': current_role, 'content': current_content}
                    if current_start_times: 
                        merged_conv['start'] = min(current_start_times)
                    if current_end_times: 
                        merged_conv['end'] = max(current_end_times)
                    merged_convs.append(merged_conv)
                
                # 开始新角色
                current_role = role
                current_content = conversation['content'][:]
                current_start_times = [conversation['start']] if 'start' in conversation else []
                current_end_times = [conversation['end']] if 'end' in conversation else []

        # 处理最后一组
        if current_role in ['assistant', 'user'] and current_content:
            merged_conv = {'role': current_role, 'content': current_content}
            if current_start_times: 
                merged_conv['start'] = min(current_start_times)
            if current_end_times: 
                merged_conv['end'] = max(current_end_times)
            merged_convs.append(merged_conv)
        
        return merged_convs

    def _recompute_start_end(self, conv) -> float:
        """重计算start和end时间戳，处理音频切片后的时间一致性问题
        
        逻辑简化：
        1. 计算目标duration = end - start
        2. 如果duration为0，直接返回
        3. 计算实际音频总长度
        4. 如果实际音频短了，调整end值
        5. 如果实际音频长了，从头开始保留到目标duration长度
        
        Returns:
            duration: 最终的音频时长（秒），如果没有 start/end 返回 None
        """
        # 如果没有 start 或 end，无需处理
        if conv.get('start') is None or conv.get('end') is None:
            return None
            
        def floor_to_tenth(time_val: float) -> float:
            """将时间下取整到0.1s精度"""
            return int(time_val * 10) / 10.0
        
        # 计算目标duration
        conv['start'] = floor_to_tenth(conv['start'])
        conv['end'] = ceil_to_chunk(conv['end'], 0.1)
        target_duration = conv['end'] - conv['start']
        
        # 如果目标duration为0，无需处理
        if target_duration <= 0:
            return 0.0
            
        # 收集所有音频条目
        audio_entries = []
        for entry in conv.get('content', []):
            if entry.get('type') == 'audio' and 'audio_buffer' in entry:
                duration = get_audio_duration(entry['audio_buffer'])
                ceil_duration = ceil_to_chunk(duration, 0.1)
                # res_type 必须显式传，理由同 _time_stretch_content（本文件另一处 librosa.load）：
                # librosa 0.9.0 默认 kaiser_best、0.10+ 默认 soxr_hq，是**算法**不同。
                # 这条路径对每个带 start/end 的 user turn 无条件执行（omni/duplex 数据都带），
                # 采样点不同）；显式传 soxr_hq 后降到 9.638e-06，改善 14711 倍。
                audio_array, _ = librosa.load(
                    io.BytesIO(entry['audio_buffer']), sr=16000, mono=True,
                        **({"res_type": "soxr_hq"} if getattr(self.llm_tokenizer, "qwen_omni_tokens", False) else {})
                )
                at = AudioTensor.from_array(np.asarray(audio_array, dtype=np.float32)[None, :], 16000)
                audio_buffer = at.pad_to(int(ceil_duration * 16000), unit="samples").to_bytes(format="WAV")
                entry['audio_buffer'] = audio_buffer
                audio_entries.append((entry, ceil_duration))
        
        # 如果没有音频内容，返回目标duration
        if not audio_entries:
            return target_duration
            
        # 计算实际音频总时长
        actual_duration = sum(duration for _, duration in audio_entries)
        # print(f"target_duration: {target_duration}")
        # print(f"actual_duration: {actual_duration}")
        # print(f"abs(actual_duration - target_duration): {abs(actual_duration - target_duration)}")
        
        # 如果时长基本一致（10ms容差），无需调整
        if abs(actual_duration - target_duration) < 0.01:
            return target_duration
            
        # 情况1：实际音频短了，调整end值
        if actual_duration < target_duration:
            conv['end'] = conv['start'] + actual_duration
            return actual_duration
            
        # 情况2：实际音频长了，从头开始保留到目标duration
        remaining_duration = target_duration
        new_audio_content = []
        
        for entry, duration in audio_entries:
            if remaining_duration <= 0:
                break
                
            if duration <= remaining_duration:
                # 整个音频片段都可以保留
                new_audio_content.append(entry)
                remaining_duration -= duration
            else:
                # 需要截取这个音频片段
                audio_buffer = entry['audio_buffer']
                sliced_buffer = slice_audio_bytes(audio_buffer, 0, remaining_duration)
                
                new_entry = entry.copy()
                new_entry['audio_buffer'] = sliced_buffer
                new_audio_content.append(new_entry)
                remaining_duration = 0
        
        # 更新conv的内容：保留非音频条目 + 新的音频条目
        non_audio_content = [entry for entry in conv['content'] if entry.get('type') != 'audio']
        conv['content'] = non_audio_content + new_audio_content
        
        return target_duration

    def _time_stretch_content(self, conv, usage: str) -> bool:
        """对 conv 的音视频内容进行加速，使其符合 max_omni_simplex_duration 限制
        
        仅当 usage 包含 TIME_STRETCH 模式且 duration > max_omni_simplex_duration 时生效
        
        Args:
            conv: 对话内容
            usage: usage mode 字符串
            
        Returns:
            是否进行了加速处理
        """
        # 检查是否需要加速
        if self.max_omni_simplex_duration is None:
            return False
        if not has_usage_mode(usage, 'TIME_STRETCH'):
            return False
            
        # 获取当前 duration
        start_time = conv.get('start', 0)
        end_time = conv.get('end', 0)
        duration = end_time - start_time
        
        if duration <= 0 or duration <= self.max_omni_simplex_duration:
            return False
            
        # 计算加速比例（目标时长在 0.8*max 到 max 之间随机）
        target_duration = random.uniform(0.8 * self.max_omni_simplex_duration, self.max_omni_simplex_duration)
        rate = duration / target_duration
        
        if rate > self.max_omni_simplex_time_stretch_rate:
            raise ValueError(f"Time stretch rate too high: {rate:.2f} > {self.max_omni_simplex_time_stretch_rate}")
        
        # print(f"[TIME_STRETCH] duration={duration:.1f}s -> target={target_duration:.1f}s, rate={rate:.2f}")
        
        new_content = []
        for entry in conv.get('content', []):
            entry_type = entry.get('type')
            
            if entry_type == 'audio' and 'audio_buffer' in entry:
                # 音频加速
                try:
                    audio_buffer = entry['audio_buffer']
                    # Use the Omni resampler only for the explicit token contract.
                    audio_array, sr = librosa.load(
                        io.BytesIO(audio_buffer), sr=16000, mono=True,
                        **({"res_type": "soxr_hq"} if getattr(self.llm_tokenizer, "qwen_omni_tokens", False) else {})
                    )
                    audio_fast = librosa.effects.time_stretch(audio_array, rate=rate)
                    
                    # 转换回 bytes
                    audio_tensor = AudioTensor.from_array(audio_fast.reshape(1, -1), sr)
                    new_entry = entry.copy()
                    new_entry['audio_buffer'] = audio_tensor.to_bytes(format="WAV")
                    new_content.append(new_entry)
                except Exception as e:
                    raise ValueError(f"Audio time stretch failed: {e}")
                    
            elif entry_type == 'frame_list' and 'frame_list' in entry:
                # 视频帧加速：采样到目标帧数
                try:
                    frame_list = entry['frame_list']
                    fps = entry.get('fps', 10.0)
                    target_frames = int(target_duration * fps)
                    
                    if target_frames > 0 and len(frame_list) > 0:
                        # 简单线性重采样
                        indices = np.linspace(0, len(frame_list) - 1, target_frames)
                        new_frames = [frame_list[int(idx)] for idx in indices]
                        
                        new_entry = entry.copy()
                        new_entry['frame_list'] = new_frames
                        new_content.append(new_entry)
                    else:
                        new_content.append(entry)
                except Exception as e:
                    raise ValueError(f"Frame time stretch failed: {e}")
            else:
                # 其他内容（如文本）不变
                new_content.append(entry)
        
        # 更新 conv
        conv['content'] = new_content
        conv['end'] = conv['start'] + target_duration
        
        return True

    def _process_audio_content(self, entry, has_audio_input, usage="", ds_name=""):
        """处理音频内容：切片长音频，填充短音频； 只给user轮使用"""
        MAX_AUDIO_DURATION = 30 # 用于切片的单个切片长度
        MIN_AUDIO_DURATION = 0.2 # 最短音频时长
        MIN_DROP_AUDIO_DURATION = 0.1 # 上游按0.1s网格补齐，必须保留合法的0.1s尾段
        DURATION_EPS = 1e-6 # 避免0.1被浮点运算表示成0.099999...
        UP_AUDIO_DURATION = 600 # 最大总音频时长
        
        if entry.get('type') != 'audio' or 'audio_buffer' not in entry:
            return [entry], has_audio_input
            
        audio_buffer = entry['audio_buffer']
        buffer_duration = get_audio_duration(audio_buffer)
        new_content = []
        
        # 如果是 wavcaps 数据集且超过 300s，则截断到 300s
        if buffer_duration > UP_AUDIO_DURATION:
            if 'wavcaps' in ds_name.lower():
                # 截断音频到 300s
                audio_buffer = slice_audio_bytes(audio_buffer, 0, UP_AUDIO_DURATION)
                buffer_duration = UP_AUDIO_DURATION
            else:
                raise AssertionError(f"Audio duration {buffer_duration}s is greater than {UP_AUDIO_DURATION}s")

        if buffer_duration > MAX_AUDIO_DURATION:    # 切片长音频
            if has_usage_mode(usage, 'audio_aug'):
                audio_buffer = self.audio_augmentor(audio_buffer, return_bytes=True)

            start_time = 0
            while start_time < buffer_duration:
                slice_duration = min(MAX_AUDIO_DURATION, buffer_duration - start_time)
                sliced_audio_buffer = slice_audio_bytes(audio_buffer, start_time, start_time+slice_duration)
                if slice_duration + DURATION_EPS < MIN_DROP_AUDIO_DURATION:
                    break
                
                new_content.append({"type": "audio", "audio_buffer": sliced_audio_buffer})
                start_time += slice_duration
        elif buffer_duration < MIN_AUDIO_DURATION:
            if os.environ.get("OMNI_DATALOADER") == "1" and _M6Qwen35AudioSampleFilterError is not None:
                _m6_record_drop("audio_duration_below_minimum", source=ds_name or None)
                raise _M6Qwen35AudioSampleFilterError(
                    "audio_duration_below_minimum",
                    detail=(f"duration_seconds={buffer_duration}, "
                            f"minimum_seconds={MIN_AUDIO_DURATION}, "
                            f"dataset={ds_name or 'unknown'}"),
                )
            raise AssertionError(f"Audio duration {buffer_duration}s is less than {MIN_AUDIO_DURATION}s")
        else:
            if has_usage_mode(usage, 'audio_aug'):
                entry['audio_buffer'] = self.audio_augmentor(entry['audio_buffer'], return_bytes=True)
                buffer_duration = get_audio_duration(entry['audio_buffer'])

                # 加了 audio_aug 之后，音频时长可能超过 30s，需要切片
                if buffer_duration > MAX_AUDIO_DURATION:
                    start_time = 0
                    while start_time < buffer_duration:
                        slice_duration = min(MAX_AUDIO_DURATION, buffer_duration - start_time)
                        sliced_audio_buffer = slice_audio_bytes(entry['audio_buffer'], start_time, start_time+slice_duration)
                        if slice_duration + DURATION_EPS < MIN_DROP_AUDIO_DURATION:
                            break
                        
                        new_content.append({"type": "audio", "audio_buffer": sliced_audio_buffer})
                        start_time += slice_duration
                else:
                    # aug 后时长 <= 30s，直接添加
                    new_content.append(entry)
            else:
                # 不 aug，直接添加原始 entry
                new_content.append(entry)
            
        return new_content, True

    def _process_user_content(self, conv, duration=None, usage=None, ds_name=""):
        """处理用户角色的内容
        
        Args:
            conv: 对话内容
            duration: 音频时长（秒），用于帧采样
            usage: usage mode 字符串
        """
        new_content = []
        has_audio_input = False
        has_vision_input = False
        
        for entry in conv.get('content', []):
            if entry.get('type') == 'audio':
                audio_entries, has_audio = self._process_audio_content(entry, has_audio_input, usage=usage, ds_name=ds_name)
                new_content.extend(audio_entries)
                has_audio_input = has_audio_input or has_audio
            elif entry.get('type') == 'frame_list':
                has_vision_input = True
                # 动态 FPS 调整和 frame stacking
                if duration is not None and usage is not None:
                    input_fps = entry.get('fps', None)
                    frame_list = entry.get('frame_list') or []
                    
                    if (is_qwen35_native_model_type(self.model_type)
                            and entry.get('step_sec') is not None):
                        # VideoPathConv already selected frames on its online
                        # clock (Huanyu: 0.96s). Keep both cadence and timing.
                        step_sec = float(entry['step_sec'])
                        if not math.isfinite(step_sec) or step_sec <= 0:
                            raise ValueError(f"invalid presampled video step_sec: {step_sec}")
                        if not math.isclose(float(input_fps) * step_sec, 1.0,
                                            rel_tol=0.0, abs_tol=1e-8):
                            raise ValueError(
                                f"presampled video fps/step mismatch: {input_fps}, {step_sec}"
                            )
                        entry['frame_list'] = _add_slice_info_to_frames(frame_list, 1)
                        entry['step_sec'] = step_sec
                    elif input_fps in (10.0, 20.0):
                        # 10fps 或 20fps 输入：需要 resample 和 stacking
                        frame_interval = 1.0 / input_fps  # 0.1s
                        
                        if frame_list:
                            # 补齐帧数（处理四舍五入误差）
                            expected_frames = int(math.ceil(duration / frame_interval))
                            if len(frame_list) < expected_frames:
                                last_frame = frame_list[-1]
                                # print(f"补齐帧数: {expected_frames - len(frame_list)} 帧，duration: {duration}s，原始帧数: {len(frame_list)}")
                                frame_list = frame_list + [last_frame] * (expected_frames - len(frame_list))
                            
                            if is_qwen35_native_model_type(self.model_type):
                                resampled_frames, step_sec = (
                                    _resample_frames_for_qwen35_native(
                                        frame_list=frame_list,
                                        audio_duration=duration,
                                        usage=usage,
                                        input_fps=input_fps,
                                        max_step_sec=self.max_omni_simplex_step_sec,
                                    )
                                )
                            else:
                                # 动态 FPS 调整 - 根据 budget 采样
                                resampled_frames, step_sec = _resample_frames_by_budget(
                                    frame_list=frame_list,
                                    audio_duration=duration,
                                    usage=usage,
                                    max_len=self.max_len,
                                    input_fps=input_fps,
                                    vision_token_rate=self.vision_token_rate,
                                    audio_token_rate=self.audio_token_rate,
                                    max_step_sec=self.max_omni_simplex_step_sec
                                )
                            
                            # 应用 frame stacking
                            apply_stack = has_usage_mode(usage, 'STACK_FRAME')
                            if is_qwen35_native_model_type(self.model_type):
                                stacked_frames = resampled_frames
                                output_step_sec = step_sec
                            else:
                                stacked_frames, output_step_sec = _apply_frame_stacking(
                                    frame_list=resampled_frames,
                                    step_sec=step_sec,
                                    apply_stack=apply_stack,
                                    usage=usage
                                )
                            
                            # 打印 stack 相关信息（设置 DEBUG_FRAME_STACK=1 启用）
                            if os.environ.get('DEBUG_FRAME_STACK'):
                                if apply_stack and output_step_sec == 0.5:
                                    print(f"[STACK_FRAME] duration={duration:.1f}s, "
                                          f"原始帧数={len(frame_list)}, 采样后={len(resampled_frames)}, "
                                          f"step_sec={step_sec}, output_step_sec={output_step_sec}, "
                                          f"最终帧数={len(stacked_frames)}")
                                else:
                                    print(f"[INTERLEAVE_FRAME] duration={duration:.1f}s, "
                                          f"原始帧数={len(frame_list)}, 采样后={len(resampled_frames)}, "
                                          f"step_sec={step_sec}, output_step_sec={output_step_sec}, "
                                          f"最终帧数={len(stacked_frames)}")
                            # 高清 slice 策略，通过环境变量 OMNI_HD_SLICE_PROB 控制概率，默认 0（关闭）
                            omni_hd_slice_prob = float(os.environ.get('OMNI_HD_SLICE_PROB', '0'))
                            if omni_hd_slice_prob > 0 and random.random() < omni_hd_slice_prob:
                                if output_step_sec == 1.0 and duration <= 35:
                                    # step_sec == 1.0 模式：0-15s: 4 slice, 15-35s: 2 slice, >35s: 不使用
                                    max_slice_nums = 4 if duration <= 15 else 2
                                    entry['frame_list'] = _add_slice_info_to_frames(stacked_frames, max_slice_nums)
                                elif output_step_sec == 0.5 and duration <= 20:
                                    # step_sec == 0.5 (stack) 模式：ori 帧 2 slice，stack 帧 1 slice
                                    entry['frame_list'] = _add_slice_info_to_stacked_frames(stacked_frames, ori_max_slice_nums=2, stack_max_slice_nums=1)
                                else:
                                    entry['frame_list'] = _add_slice_info_to_frames(stacked_frames, 1)
                            else:
                                entry['frame_list'] = _add_slice_info_to_frames(stacked_frames, 1)
                            entry['step_sec'] = output_step_sec  # 每帧时间间隔（秒）
                    
                    elif input_fps == 1.0:
                        # 1fps 输入：直接使用，只需补齐帧数
                        output_step_sec = 1.0
                        
                        if frame_list:
                            # 补齐帧数（1fps 情况）
                            expected_frames = int(math.ceil(duration))
                            if len(frame_list) < expected_frames:
                                last_frame = frame_list[-1]
                                # print(f"[1fps] 补齐帧数: {expected_frames - len(frame_list)} 帧，duration: {duration}s，原始帧数: {len(frame_list)}")
                                frame_list = frame_list + [last_frame] * (expected_frames - len(frame_list))
                            
                            # 高清 slice 策略，通过环境变量 OMNI_HD_SLICE_PROB 控制概率，默认 0（关闭）
                            # 0-15s: 4 slice, 15-35s: 2 slice, >35s: 不使用 slice
                            omni_hd_slice_prob = float(os.environ.get('OMNI_HD_SLICE_PROB', '0'))
                            if omni_hd_slice_prob > 0 and output_step_sec == 1.0 and duration <= 35 and random.random() < omni_hd_slice_prob:
                                max_slice_nums = 4 if duration <= 15 else 2
                            else:
                                max_slice_nums = 1
                            
                            entry['frame_list'] = _add_slice_info_to_frames(frame_list, max_slice_nums)
                            entry['step_sec'] = output_step_sec
                    
                    else:
                        raise ValueError(f"不支持的输入帧率: {input_fps}，仅支持 10fps、20fps 或 1fps")
                new_content.append(entry)
            else:
                new_content.append(entry)
                
        conv['content'] = new_content
        return has_audio_input, has_vision_input

    def _process_system_content(self, convs, usage, ds_name=""):
        """处理系统角色的内容 - 原地操作convs
        # 封装后的更新，加入了 一些 触发需要的 usage，增强可控性
        # NO_MODIFY_SYSTEM_PROMPT: 不修改system prompt
        # LESS_SYSTEM_PROMPT: 少量的system prompt， 0.9的概率不加system prompt
        # NO_SYSTEM_PROMPT: 没有system prompt， 1.0的概率不加system prompt
        # LESS_REF_AUDIO: 少量的ref audio， 0.9的概率 system不加ref audio
        # MOCK_REF_AUDIO: 模拟的ref audio， 0.01的概率 system 加模拟的ref audio
        # ASR: 和 NO_SYSTEM_PROMPT 一样

        # @WTR 以后更新建议，目前的 default 行为还是相当于 加prompt，这不是一个很好的default行为，最好首先是 需要有个 ADD_SYSTEM_PROMPT 才加
        """

        # 如果使用者指定不要修改system prompt，直接返回
        if has_usage_mode(usage, 'NO_MODIFY_SYSTEM_PROMPT') and not (has_usage_mode(usage, 'HALF_NO_MODIFY_SYSTEM_PROMPT') and random.random() < 0.5):
            return
            
        # 从所有对话中检测语言和assistant的audio内容
        language = 'en'  # 默认英文
        assistant_audio = False
        existing_ref_audio = None
        existing_system_conv = convs[0] if convs and convs[0].get('role') == 'system' else None
        existing_system_texts = []
        
        for conv in convs:   
            for entry in conv.get('content', []):
                # 检测语言
                if entry.get('type') == 'text' and entry.get('text') and language == 'en':
                    lang = get_language(entry['text'])
                    if lang:
                        language = lang
                # 检查assistant是否有audio
                if conv.get('role') == 'assistant' and entry.get('type') == 'audio':
                    assistant_audio = True
            
            # 从已有的system角色中提取ref_audio
            if conv.get('role') == 'system':
                for entry in conv.get('content', []):
                    if entry.get('type') == 'audio':
                        existing_ref_audio = entry['audio_buffer']
                        break
                if conv is existing_system_conv:
                    existing_system_texts.extend(
                        entry.get('text', '')
                        for entry in conv.get('content', [])
                        if entry.get('type') == 'text' and entry.get('text')
                    )

        # 判断是否需要删除system轮（ASR或没有ref_audio） # 之后再看怎么加吧
        if (has_usage_mode(usage, 'ASR') or 
            (has_usage_mode(usage, 'LESS_SYSTEM_PROMPT') and random.random() < 0.9) or
            (has_usage_mode(usage, 'NO_SYSTEM_PROMPT'))) or (has_usage_mode(usage, 'HALF_SYSTEM_PROMPT') and random.random() < 0.5):
            # 如果第一轮是system，删除它
            if convs and convs[0].get('role') == 'system':
                convs.pop(0)
            return

        preserve_existing_full_context_system = (
            existing_system_conv is not None
            and bool(existing_system_texts)
            and (
                has_usage_mode(usage, 'FULL_CONTEXT_SLIDING')
                or any(
                    marker in text
                    for text in existing_system_texts
                    for marker in ('previous dialogue:', '\n\nprevious:')
                )
            )
        )

        # full-context iter 已经提前拼好了 system prompt + history condition。
        # 这里如果再按 packer 默认逻辑重建 system，会把 previous dialogue 覆盖掉。
        if preserve_existing_full_context_system:
            if existing_ref_audio is None and assistant_audio:
                return
            return

        # 构建新的system内容
        prefix_prompt = None
        suffix_prompt = None
        ref_audio = existing_ref_audio

        if has_usage_mode(usage, 'LESS_REF_AUDIO') and random.random() < 0.9:
            pass
        else:
            if (not ref_audio) and (not assistant_audio) and has_usage_mode(usage, 'MOCK_REF_AUDIO') and random.random() < 0.1:
                if os.environ.get("OMNI_DATALOADER") == "1" and _m6_load_mock_ref_audio is not None:
                    ref_audio = _m6_load_mock_ref_audio(language, source=ds_name or None)
                else:
                    ref_audio = get_refaudio(language)
            
            if (not ref_audio) and has_usage_mode(usage, 'MOCK_HAITIAN_REF_AUDIO_EN') and random.random() < 0.1:
                # ref_audio = get_haitian_refaudio()
                pass
            elif (not ref_audio) and has_usage_mode(usage, 'MOCK_HAITIAN_REF_AUDIO_ZH') and random.random() < 0.1:
                # ref_audio = get_haitian_refaudio(language='zh')
                pass

            if ref_audio:
                prefix_prompt = get_prefix_prompt(usage, language)


        suffix_prompt = get_suffix_prompt(usage, language, (ref_audio is not None))
        
        system_conv = initialize_conversation(prefix_prompt, ref_audio, suffix_prompt, role="system")
        
        if system_conv:
            # 如果第一轮已经是system，替换它；否则在开头插入
            if convs and convs[0].get('role') == 'system':
                convs[0] = system_conv[0]
            else:
                convs.insert(0, system_conv[0])


    def _validate_assistant_content(self, conv, usage, ds_name, sample_idx):
        """验证助手角色的内容"""
        MAX_GENERATE_DURATION = 80
        MIN_GENERATE_DURATION = 0.5
        
        if not conv.get('content'):
            raise AssertionError(f"Assistant turn: empty content in {ds_name} {sample_idx}")
            
        first_content = conv['content'][0]
        
        if has_usage_mode(usage, "understand"):
            # understand模式移除音频
            if first_content.get('audio_buffer'):
                first_content.pop('audio_buffer')
        elif has_usage_mode(usage, "generate"):
            # generate模式验证音频
            if not first_content.get('audio_buffer'):
                raise AssertionError(f"Generate mode: missing audio buffer in {ds_name}")
            buffer_duration = get_audio_duration(first_content['audio_buffer'])
            if buffer_duration > MAX_GENERATE_DURATION or buffer_duration <= MIN_GENERATE_DURATION:
                raise AssertionError(f"Generate mode: audio duration {buffer_duration}s invalid in {ds_name} {sample_idx}")
        else:
            # 其他模式
            if first_content.get('audio_buffer'): # 因 s3tokenizer 适配导致的修复
                buffer_duration = get_audio_duration(first_content['audio_buffer'])
                if buffer_duration > MAX_GENERATE_DURATION or buffer_duration <= MIN_GENERATE_DURATION:
                    first_content.pop('audio_buffer')
        
        # 验证必须有文本
        if 'text' not in first_content or not first_content['text']:
            raise AssertionError(f"Assistant turn: missing text in {ds_name} {sample_idx}")

    def _clean_assistant_response_text(self, convs):
        """清理 AI 回复中的标点符号和多余空格
        
        功能：
        1. 去掉除了 ，。！？ 之外的所有中英文标点符号
        2. 去掉中文和标点之间的空格
        3. 去掉中文和英文之间的空格
        
        通过环境变量 CLEAN_AI_RESPONSE_TEXT=1 启用
        """
        def clean_text(text):
            if not text:
                return text
            
            import unicodedata
            
            # 先将冒号替换为逗号
            # text = text.replace('：', '，')
            # text = text.replace(':', ',')
            
            # 保留的标点符号：中英文的逗号、句号、感叹号、问号
            allowed_punc = {'，', '。', '！', '？', ',', '.', '!', '?'}
            
            # 1. 仅保留指定的标点，其余标点移除（基于 Unicode 类别判断）
            filtered_chars = []
            for ch in text:
                if ch in allowed_punc:
                    filtered_chars.append(ch)
                    continue
                # Unicode 类别以 'P' 开头的为各类标点符号
                if unicodedata.category(ch).startswith('P'):
                    continue
                filtered_chars.append(ch)
            text = ''.join(filtered_chars)
            
            # 2. 去掉中文字符和标点符号之间的空格，以及中文字符和英文字符之间的空格
            # 中文字符范围（包括扩展区）
            cjk_pattern = r'[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]'
            # 英文字符范围
            eng_pattern = r'[a-zA-Z0-9]'
            # 标点符号（保留的标点）
            punc_pattern = r'[，。！？,.!?]'
            
            # 去掉中文字符和标点之间的空格
            text = re.sub(f'({cjk_pattern})\\s+({punc_pattern})', r'\1\2', text)
            text = re.sub(f'({punc_pattern})\\s+({cjk_pattern})', r'\1\2', text)
            
            # 去掉中文字符和英文字符之间的空格
            text = re.sub(f'({cjk_pattern})\\s+({eng_pattern})', r'\1\2', text)
            text = re.sub(f'({eng_pattern})\\s+({cjk_pattern})', r'\1\2', text)
            
            return text
        
        should_log = random.random() < 0.01  # 1% 概率打印
        
        for conv in convs:
            if conv.get('role') == 'assistant':
                for content in conv.get('content', []):
                    if content.get('type') == 'text' and 'text' in content:
                        original_text = content['text']
                        cleaned_text = clean_text(original_text)
                        content['text'] = cleaned_text
                        
                        # 1% 概率打印替换前后效果
                        if should_log and original_text != cleaned_text:
                            logger.info(f"[CLEAN_AI_RESPONSE_TEXT] 替换前: {original_text}")
                            logger.info(f"[CLEAN_AI_RESPONSE_TEXT] 替换后: {cleaned_text}")
        
        return convs

    def _calculate_conv_length(
        self,
        conv: Dict[str, Any],
        *,
        audio_token_rate: float,
        vision_token_rate: float,
        turn_token_rate: float,
        full_context_length_mode: bool = False,
    ) -> float:
        """计算单个对话的token长度"""
        role = str(conv.get("role", "")).strip().lower()
        audio_duration = 0.0
        audio_placeholder_tokens = 0
        text_tokens = 0
        vision_duration = 0

        for item in conv.get("content", []) or []:
            item_type = item.get("type")
            item_text = item.get("text")

            if (
                item_type == "audio"
                and "audio_buffer" in item
                and role in (
                    {"system", "user"} if full_context_length_mode else {"system", "user", "assistant"}
                )
            ):
                if full_context_length_mode:
                    audio_placeholder_tokens += self._estimate_fullctx_audio_placeholder_tokens(
                        item["audio_buffer"],
                        audio_token_rate=audio_token_rate,
                    )
                else:
                    audio_duration += get_audio_duration(item["audio_buffer"])

            if item_text and item_type in (
                {"text", "text_with_time"} if full_context_length_mode else {"text"}
            ):
                text_tokens += self._encode_text_token_count(item_text)
            elif (
                full_context_length_mode
                and item_text
                and item_type == "audio"
                and role == "assistant"
            ):
                text_tokens += self._encode_text_token_count(item_text)

            if item_type == "frame_list":
                vision_duration += len(item.get("frame_list") or [])

        return (
            (
                audio_placeholder_tokens
                if full_context_length_mode
                else audio_duration * audio_token_rate
            )
            + text_tokens
            + int(vision_duration) * vision_token_rate
            + turn_token_rate
        )

    def _truncate_to_assistant_end(self, convs):
        """截断到最后一个assistant回复"""
        for i in range(len(convs) - 1, -1, -1):
            if convs[i]['role'] == 'assistant':
                return convs[:i + 1]
        
        return []
