from __future__ import annotations
import abc
from typing import Any, Generator, Optional, Dict
from modelbest_audio_dataset.datasets.passage_level import AudioASRTrainUnit, TTSTrainUnit, MultiTracksRawConv
from modelbest_audio_dataset.datasets.dialect import DialectAudioASRTrainUnit
from modelbest_audio_dataset.datasets.single_sk import SKRawTrainUnit, SKMimickTrainUnit, SKVoiceCloneTrainUnit
from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import MMConvTurnTrainUnit, MMPairRawTrainUnit, MultiTracksTrainUnit_V2
from modelbest_audio_dataset.datasets.shared.train_units.duplex_type import TurnAwareDuplexTrainUnit

from modelbest_audio_dataset.datasets.omni_duplex.shared.converters import convert_omniChatMessages_to_mmConvTurnTrainUnit, OmniChatMessages
from modelbest_audio_dataset.utils.audio import get_audio_duration, slice_audio_bytes, construct_audio_segment, slice_audio_segment, convert_to_wav, concat_audio_bytes
from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode, get_prompt
from modelbest_audio_dataset.datasets.mm_sstable.shared.iterators.iter_func import merge_multitrack_convs
from modelbest_audio_dataset.datasets.dialect import DialectTTSUnit
from modelbest_audio_dataset.utils.tmp_iter_convs import iterate_duplex_multitrack_data
import random
import os

from modelbest_audio_dataset.datasets.shared.train_units.duplex_type import TurnAwareDuplexTrainUnit
from modelbest_audio_dataset.datasets.shared.train_units.duplex_type import TurnContent, TextWithTimeContent
from modelbest_audio_dataset.datasets.shared.train_units.sliding_window import (
    process_duplex_with_sliding_window,
    sliding_window_duplex_unit,
)
from modelbest_audio_dataset.utils.audio_tensor import load_audio_bytes
from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import AudioContent, FrameContent
import math
from pydub import AudioSegment, silence

from modelbest_audio_dataset.utils.conversation_utils import (
    get_suffix_prompt,
    get_language,
    get_VoiceCloning_Prompt_v2,get_refaudio,get_haitian_refaudio
)

try:
    from multimodal_common.dataset.qwen35_native_vision_processor import (
        Qwen35NativeVisionError,
    )
except Exception:
    class Qwen35NativeVisionError(ValueError):
        """本地占位：与 tiny 同名、同基类（tiny 侧也是 `ValueError` 子类）。"""

try:
    from multimodal_common.utils.drop_stats import record_drop as _record_drop
except Exception:
    def _record_drop(reason, source=None):
        pass

try:
    from multimodal_common.dataset.audio.qwen35_mock_ref_audio import (
        load_mock_ref_audio as _m6_load_mock_ref_audio,
    )
except Exception:
    _m6_load_mock_ref_audio = None


def _haitian_ref_audio_loader(_language=None):
    '把 `get_haitian_refaudio()` 的“资源不可用”信号翻译成  helper 的白名单形状。'
    try:
        return get_haitian_refaudio()
    except ValueError as error:
        if "No wav files found" not in str(error):
            raise
        raise IndexError(str(error)) from error


def _is_qwen35_native_packer(packer) -> bool:
    '判断当前是否 Qwen3.5 原生 token 契约（仓内等价物）。'
    if os.environ.get("OMNI_DATALOADER") != "1":
        return False
    model_type = getattr(packer, "model_type", None)
    if model_type is not None:
        return str(model_type) == "qwen35_native"
    tokenizer = getattr(packer, "llm_tokenizer", None)
    return tokenizer is not None and getattr(tokenizer, "audio_pad", None) is not None


def _qwen35_exact_duplex_ready(packer) -> bool:
    'native **且本进程真能物化** 才走  新路；否则原样走 pt 老路。'
    ready = getattr(packer, "qwen35_materialize_first_ready", None)
    return bool(callable(ready) and ready())


def _select_qwen35_duplex_cadence(usage: str) -> int:
    """Preserve the master's data cadence without treating it as token cost."""
    if has_usage_mode(usage, "DUPLEX_FLEX_FRAME"):
        return random.choice([1, 2, 5])
    if has_usage_mode(usage, "DUPLEX_FLEX_FRAME_2FPS"):
        return random.choices([1, 2], weights=[80, 20])[0]
    if has_usage_mode(usage, "DUPLEX_FLEX_FRAME_5FPS"):
        return random.choice([1, 2, 5])
    return 1


def _qwen35_duplex_cadence_attempts(requested_fps: int) -> tuple[int, ...]:
    'Return the requested master cadence followed by strict lower fallbacks.'

    master_cadences = (1, 2, 5)
    requested_fps = int(requested_fps)
    if requested_fps not in master_cadences:
        raise ValueError(
            "Qwen3.5 duplex cadence must be one of the master cadences "
            f"{master_cadences}, got {requested_fps}"
        )
    requested_index = master_cadences.index(requested_fps)
    return (requested_fps, *reversed(master_cadences[:requested_index]))


def _qwen35_source_cadence_failure(turn_aware_unit, target_fps: int):
    """Describe a cadence rejected by the master frame sampler, if any."""
    if not bool(getattr(turn_aware_unit, "has_video", False)):
        return None
    if getattr(turn_aware_unit, "raw_frame", None) is None:
        return None

    raw_fps = getattr(turn_aware_unit, "raw_video_fps", None)
    try:
        raw_fps = float(raw_fps)
    except (TypeError, ValueError):
        raw_fps = None
    supported_raw_fps = (2.0, 10.0, 20.0)
    incompatible = (
        raw_fps is None
        or not math.isfinite(raw_fps)
        or raw_fps not in supported_raw_fps
        or (raw_fps == 2.0 and int(target_fps) > 2)
    )
    if not incompatible:
        return None
    return {
        "fps": int(target_fps),
        "window_size_sec": None,
        "window_index": None,
        "actual_length": None,
        "reason": "native_source_cadence_incompatible",
        "source_video_fps": raw_fps,
    }


def _qwen35_window_sizes(duration: float) -> list:
    'Return descending temporal candidates, independent of token estimates.'
    policy_max = float(os.environ.get("QWEN35_DUPLEX_MAX_WINDOW_SEC", "90"))
    if not math.isfinite(policy_max) or policy_max <= 0:
        raise ValueError(
            "QWEN35_DUPLEX_MAX_WINDOW_SEC must be finite and positive"
        )
    duration = max(float(duration), 1.0)
    first = min(duration, policy_max)
    sizes = [max(1.0, float(math.floor(first)))]
    minimum = min(sizes[0], 4.0)
    while sizes[-1] > minimum:
        next_size = max(minimum, float(math.floor(sizes[-1] * 0.75)))
        if next_size >= sizes[-1]:
            next_size = sizes[-1] - 1.0
        if next_size < minimum:
            next_size = minimum
        if next_size in sizes:
            break
        sizes.append(next_size)
    return sizes


def _iter_qwen35_exact_duplex_results(
    turn_aware_unit,
    *,
    doc,
    sample_idx,
    packer,
    only_first: bool,
):
    'Plan every duplex window against final native+audio+LS tokenized length.'
    usage = doc.usage
    cfg_fps = getattr(packer, "video_frame_rate", None)
    if cfg_fps is not None:
        # model.json 显式配了双工视频帧率（huanyu: 1），直接用它，不走 usage 的 1/2/5。
        requested_fps = float(cfg_fps)
        cadence_attempts = (requested_fps,)
    else:
        requested_fps = _select_qwen35_duplex_cadence(usage)
        cadence_attempts = _qwen35_duplex_cadence_attempts(requested_fps)
    if not bool(getattr(turn_aware_unit, "has_video", False)):
        cadence_attempts = (requested_fps,)
    keep_prefix = has_usage_mode(usage, "DUPLEX_KEEP_PREFIX")
    if (
        has_usage_mode(usage, "DUPLEX_RANDOM_KEEP_PREFIX")
        and random.random() < 0.5
    ):
        keep_prefix = True
    tail_padding_units = 2 if turn_aware_unit.has_audio else 1
    dataset_path = getattr(getattr(doc, "dataset_info", None), "path", "")

    informative_reason = None
    failed_cadences = []
    attempted_cadences = []
    for target_fps in cadence_attempts:
        attempted_cadences.append(target_fps)
        source_cadence_failure = _qwen35_source_cadence_failure(
            turn_aware_unit,
            target_fps,
        )
        if source_cadence_failure is not None:
            failed_cadences.append(source_cadence_failure)
            informative_reason = source_cadence_failure["reason"]
            continue

        cadence_reason = None
        cadence_failure = None
        for window_size in _qwen35_window_sizes(turn_aware_unit.duration):
            fit_candidates = []
            failed_candidate = None
            saw_window = False
            for window_index, windowed_unit in enumerate(
                sliding_window_duplex_unit(
                    unit=turn_aware_unit,
                    window_size=window_size,
                    unit_duration=packer.unit_duration,
                    tail_padding_units=tail_padding_units,
                    only_first=only_first,
                    tokenizer=packer.llm_tokenizer,
                    keep_prefix=keep_prefix,
                    usage=usage,
                )
            ):
                saw_window = True
                result = windowed_unit.to_duplex_data(
                    usage=usage,
                    sample_idx=sample_idx,
                    audio_fps=packer.audio_fps,
                    audio_token_rate=packer.audio_token_rate,
                    unit_duration=packer.unit_duration,
                    vision_token_rate=target_fps,
                )
                prepared, actual_length, fits, reason = (
                    packer.materialize_qwen35_direct_candidate(
                        result,
                        ds_name=dataset_path,
                        record_drop=False,
                    )
                )
                if fits and prepared is not None:
                    fit_candidates.append(
                        (
                            prepared,
                            windowed_unit,
                            window_index,
                            actual_length,
                            window_size,
                        )
                    )
                else:
                    failed_candidate = (
                        window_index,
                        actual_length,
                        reason,
                    )
                    cadence_reason = (
                        reason or "native_exact_window_materialize_failed"
                    )
                    cadence_failure = {
                        "fps": target_fps,
                        "window_size_sec": window_size,
                        "window_index": window_index,
                        "actual_length": actual_length,
                        "reason": cadence_reason,
                    }
                    informative_reason = cadence_reason
                    break

            if (
                failed_candidate is not None
                and cadence_reason != "native_exact_length_overflow"
            ):
                break
            if not saw_window:
                if cadence_reason is None:
                    cadence_reason = "native_exact_window_no_candidate"
                continue
            if failed_candidate is None and fit_candidates:
                window_count = len(fit_candidates)
                fallback_used = target_fps != requested_fps
                for candidate in fit_candidates:
                    metadata = candidate[0][1]
                    cadence_evidence = {
                        "requested_fps": requested_fps,
                        "chosen_fps": target_fps,
                        "fallback": fallback_used,
                        "attempted_fps": list(attempted_cadences),
                        "failures": list(failed_cadences),
                    }
                    metadata["qwen35_window_size_sec"] = candidate[4]
                    metadata["qwen35_window_count"] = window_count
                    metadata[
                        "qwen35_window_selection"
                    ] = "largest_all_fit_materialized"
                    metadata[
                        "qwen35_requested_video_cadence_fps"
                    ] = requested_fps
                    metadata[
                        "qwen35_chosen_video_cadence_fps"
                    ] = target_fps
                    metadata[
                        "qwen35_video_cadence_fallback"
                    ] = fallback_used
                    metadata[
                        "qwen35_video_cadence_attempts_fps"
                    ] = list(attempted_cadences)
                    metadata[
                        "qwen35_video_cadence_failures"
                    ] = list(failed_cadences)
                    metadata[
                        "qwen35_video_cadence_evidence"
                    ] = cadence_evidence
                    prebuilt = metadata.get("_qwen35_prebuilt_item")
                    if isinstance(prebuilt, dict):
                        prebuilt[
                            "qwen35_video_cadence_evidence"
                        ] = dict(cadence_evidence)
                    yield candidate[0], candidate[1], candidate[2]
                return

        terminal_cadence_failure = cadence_failure or {
            "fps": target_fps,
            "window_size_sec": None,
            "window_index": None,
            "actual_length": None,
            "reason": (
                cadence_reason or "native_exact_window_no_candidate"
            ),
        }
        failed_cadences.append(terminal_cadence_failure)
        if (
            terminal_cadence_failure["reason"]
            != "native_exact_length_overflow"
        ):
            break

    final_reason = informative_reason or "native_exact_window_no_candidate"
    packer.record_qwen35_drop(
        final_reason,
        detail=(
            f"sample={sample_idx}, duration={turn_aware_unit.duration}, "
            f"requested_fps={requested_fps}, "
            f"attempted_fps={attempted_cadences}, "
            f"failures={failed_cadences}"
        ),
    )


# Import from utils - use absolute import instead of relative import
from multimodal_common.dataset.audio.mb_audio_dataset_v3.utils import (
    tts_split_by_duration, 
    recover_ctc_texts_simplex,
    recover_ctc_texts_skraw,
    construct_vc,
    CONV_ITER_SYSTEM_PROMPTS,
    SIMPLEX_CONV_MERGE_CHAR_GAP,
    SIMPLEX_CONV_MERGE_AI_TURN_GAP,
    SIMPLEX_CONV_MIN_TURN,
    _collect_chars,
    _merge_chars,
    _gap_has_user,
    _merge_adjacent_ai,
    _reassign_overlap_by_turn,
    AR_PROMPTS,
    enforce_prefix_alignment_on_twt_content,
    validate_text_with_time_content,
    MultiTracksRawConv2TurnAwareDuplexTrainUnit,
    MultiTracksRawConv2MMConvTurnTrainUnit_conv,
    MultiTracksRawConv2MMConvTurnTrainUnit_cap,
    TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_conv,
    TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_cap,
    compare_conversion_paths,
    _maybe_save_conv_result,
    _maybe_save_conv_as_chatml,
    _maybe_save_duplex_folder,
    _maybe_save_windowed_folder,
)

# 处理器注册表
TRAIN_UNIT_PROCESSORS: Dict[type, "BaseTrainUnitProcessor"] = {}

def register_processor(train_unit_cls: type):
    def decorator(processor_cls: "BaseTrainUnitProcessor"):
        TRAIN_UNIT_PROCESSORS[train_unit_cls] = processor_cls()
        return processor_cls
    return decorator


def _resolve_vision_token_rate(usage: str, default: int = 1) -> int:
    usage = usage or ""
    for part in usage.split(","):
        part = part.strip()
        if part.startswith("vision_token_rate="):
            try:
                return int(float(part.split("=", 1)[1]))
            except ValueError:
                return default
    if has_usage_mode(usage, "DUPLEX_FLEX_FRAME_2FPS"):
        return 2
    if has_usage_mode(usage, "DUPLEX_FLEX_FRAME_5FPS"):
        return 5
    return default


def _duplex_vision_token_rate(packer, usage: str) -> float:
    """Resolve duplex video cadence from the active audio contract.

    Huanyu supplies this value from model.json through ``packer``.  Only the
    legacy Whisper path should fall back to usage-specific 1/2/5 FPS rules.
    """
    configured = getattr(packer, "video_frame_rate", None)
    if configured is not None:
        return float(configured)
    return float(_resolve_vision_token_rate(usage))


class BaseTrainUnitProcessor(abc.ABC):
    @abc.abstractmethod
    def process(self, train_unit: Any, doc: Optional[Any], sample_idx: Optional[Any], packer: Optional[Any]) -> Generator[Any, None, None]:
        raise NotImplementedError

# ---------------------------------------------------------------------------
# V3: PROCESSOR IMPLEMENTATIONS (Updated)
# ---------------------------------------------------------------------------

@register_processor(AudioASRTrainUnit)
class AudioASRTrainUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: AudioASRTrainUnit, doc: Optional[Any], sample_idx: Optional[Any], packer: Optional[Any]) -> Generator[Any, None, None]:
        yield train_unit.to_convs(doc.usage)

@register_processor(DialectAudioASRTrainUnit)
class DialectAudioASRTrainUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: DialectAudioASRTrainUnit, doc: Optional[Any], sample_idx: Optional[Any], packer: Optional[Any]) -> Generator[Any, None, None]:
        yield train_unit.to_convs(doc.usage)

@register_processor(TTSTrainUnit)
class TTSTrainUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: TTSTrainUnit, doc: Optional[Any], sample_idx: Optional[Any], packer: Optional[Any]) -> Generator[Any, None, None]:
        try:
            processed_segments = []
            for segment in train_unit.segments:
                duration = segment.end - segment.start
                ctc_results = [{"text":t.text, "start":t.start_time, "end":t.end_time} for t in segment.ctc_units]
                ctc_results, first_start_time = recover_ctc_texts_simplex(segment.text, ctc_results)
                if len(ctc_results) == 0:
                    continue
                if duration > 40:
                    split_ctc_results = tts_split_by_duration(ctc_results, min_len=20, max_len=30)
                    for split_ctc_result in split_ctc_results:
                        split_audio_buffer = slice_audio_bytes(segment.audio_bytes, split_ctc_result[0]['start']-ctc_results[0]['start'], split_ctc_result[-1]['end']-ctc_results[0]['start'])
                        processed_segments.append({
                            "text": ''.join([i['text'] for i in split_ctc_result]),
                            "audio_buffer": split_audio_buffer,
                            'ctc': split_ctc_result,
                        })
                elif duration < 3:
                    continue
                else:
                    processed_segments.append({
                        "text": segment.text,
                        "audio_buffer": segment.audio_bytes,
                        'ctc': ctc_results,
                    })
            
            if len(processed_segments) == 0:
                return
            
            # 完全分支：DUPLEX_Understand -> Mimic；否则沿用原 VC 逻辑
            if has_usage_mode(doc.usage, "DUPLEX_Understand"):
                for seg in processed_segments:
                    recovered_text, first_start_time = recover_ctc_texts_simplex(seg["text"], seg['ctc'])
                    if len(recovered_text) == 0:
                        continue
                    conv = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "audio", "text": get_prompt('Mimic')},
                                {"type": "audio", "audio_buffer": seg["audio_buffer"]},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "audio",
                                    "text": seg["text"],
                                    "audio_buffer": seg["audio_buffer"],
                                    "ctc": recovered_text,
                                }
                            ],
                        },
                    ]
                    yield conv
                return

            reference_index = random.choice(range(len(processed_segments)))
            
            for idx, segment in enumerate(processed_segments):
                if idx == reference_index:
                    continue
                recovered_text, first_start_time = recover_ctc_texts_simplex(segment["text"], segment['ctc'])
                if len(recovered_text) == 0:
                    continue
                convs = [
                    {
                        "role": "user", 
                        "content": [
                            {"type": "text", "text": get_prompt("VC")},
                            {"type": "audio", "audio_buffer": processed_segments[reference_index]["audio_buffer"]},
                            {"type": "audio", "text": "读出下列文本内容。 " + segment["text"]}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "audio",
                                "audio_buffer": segment["audio_buffer"],
                                "text": segment["text"],
                                "ctc": recovered_text,
                            }
                        ]
                    }
                ]
                
                yield convs # Yield raw convs for each segment
        
        except Exception as e:
            import traceback
            print(f"Error in tts_iter: {e}")
            traceback.print_exc()
            try:
                print(f"Dirty data in tts_iter: {doc.udd.trace_info}")
            except Exception as e_print_trace:
                print(f"print udd.trace_info error: {e_print_trace}")
            return


# MultiTracksRawConv 支持的 usage mode 列表
MULTI_TRACKS_RAW_CONV_SUPPORTED_MODES = [
    "DUPLEX_Understand", "AITurn_Duplex_Understand", "MM_CONV_SIMPLEX", 
    "MM_CONV_CAP", "SIMPLEX_Understand", "RAW_UNIT", "SIMPLEX_CONV"
]

@register_processor(MultiTracksRawConv)
class MultiTracksRawConvProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: MultiTracksRawConv, doc: Optional[Any], sample_idx: Optional[Any], packer: Optional[Any]) -> Generator[Any, None, None]:
        # 检查 usage 是否支持
        if not any(has_usage_mode(doc.usage, mode) for mode in MULTI_TRACKS_RAW_CONV_SUPPORTED_MODES) and doc.usage != "SIMPLEX_CONV":
            raise ValueError(f"Unsupported usage mode: {doc.usage}")
        
        if has_usage_mode(doc.usage, "DUPLEX_Understand"):
            for text_track in train_unit.text_tracks_with_spk:
                for twc in text_track.text_with_time_list:
                    if len(twc.text_with_time) == 0:
                        continue
                    if not validate_text_with_time_content(twc):
                        return
            # for text_track in train_unit.text_tracks_with_spk:
            #     for twc in text_track.text_with_time_list:
            #         if len(twc.text_with_time) == 0:
            #             continue
            #         fixed_ok = enforce_prefix_alignment_on_twt_content(twc)
            #         if not fixed_ok:
            #             print(f"Fixed failed - text: {twc.text}")
            #             if hasattr(twc, 'text_with_time') and twc.text_with_time:
            #                 for idx, twt in enumerate(twc.text_with_time):
            #                     print(f"  [{idx}] pre: '{twt.prefix_punc}', text: '{twt.text}', suffix: '{twt.suffix_punc}'")
            #             return
            yield train_unit.to_duplex_data(
                usage=doc.usage,
                sample_idx=sample_idx,
                audio_fps=packer.audio_fps,
                audio_token_rate=packer.audio_token_rate,
                unit_duration=packer.unit_duration,
                vision_token_rate=_duplex_vision_token_rate(packer, doc.usage),
            )
            # train_unit.save_as_mkv(save_path=f"/user/cuijunbo/train/train_file/test/test.mkv")
            # exit()
        if has_usage_mode(doc.usage, "AITurn_Duplex_Understand"):
            # MultiTracksRawConv2TurnAwareDuplexTrainUnit
            turn_aware_unit = MultiTracksRawConv2TurnAwareDuplexTrainUnit(train_unit, sample_idx, doc.usage)

            dataset_name = doc.dataset_info.name
            _maybe_save_duplex_folder(turn_aware_unit, sample_idx, train_unit.unit_idx, dataset_name=dataset_name)
            
            # 判断是否需要 sliding 
            if has_usage_mode(doc.usage, "DUPLEX_SLIDING_WINDOW"):
                if (_is_qwen35_native_packer(packer)
                        and _qwen35_exact_duplex_ready(packer)):
                    for result, windowed_unit, window_idx in (
                        _iter_qwen35_exact_duplex_results(
                            turn_aware_unit,
                            doc=doc,
                            sample_idx=sample_idx,
                            packer=packer,
                            only_first=has_usage_mode(
                            doc.usage,
                            "DUPLEX_STREAMING_TRUNCATION",
                        ),
                        )
                    ):
                        _maybe_save_windowed_folder(
                            windowed_unit,
                            sample_idx,
                            window_idx,
                            dataset_name=dataset_name,
                        )
                        yield result
                else:
                    for windowed_unit, window_idx, unit_duration, vision_token_rate in process_duplex_with_sliding_window(
                        turn_aware_unit=turn_aware_unit,
                        usage=doc.usage,
                        sample_idx=sample_idx,
                        max_len=packer.max_len,
                        audio_fps=packer.audio_fps,
                        audio_token_rate=packer.audio_token_rate,
                        unit_duration=packer.unit_duration,
                        video_frame_rate=packer.video_frame_rate,
                    ):
                        _maybe_save_windowed_folder(windowed_unit, sample_idx, window_idx, dataset_name=dataset_name)
                        yield windowed_unit.to_duplex_data(
                            usage=doc.usage,
                            sample_idx=sample_idx,
                            audio_fps=packer.audio_fps,
                            audio_token_rate=packer.audio_token_rate,
                            unit_duration=unit_duration,
                            vision_token_rate=vision_token_rate
                        )
            else:
                yield turn_aware_unit.to_duplex_data(
                    usage=doc.usage,
                    sample_idx=sample_idx,
                    audio_fps=packer.audio_fps,
                    audio_token_rate=packer.audio_token_rate,
                    unit_duration=packer.unit_duration,
                    vision_token_rate=_duplex_vision_token_rate(packer, doc.usage),
                )
        if has_usage_mode(doc.usage, "MM_CONV_SIMPLEX"):
            # 需要 has_multi_speakers=True 才能使用直接转换路径
            if not train_unit.has_multi_speakers:
                raise ValueError(f"MM_CONV_SIMPLEX requires has_multi_speakers=True for sample_idx: {sample_idx}")
            
            # 路径A (直接): MultiTracksRawConv -> MMConvTurnTrainUnit
            mm_conv_unit = MultiTracksRawConv2MMConvTurnTrainUnit_conv(train_unit, sample_idx, doc.usage)
            
            # # 路径B (间接): MultiTracksRawConv -> TurnAwareDuplexTrainUnit -> MMConvTurnTrainUnit
            # # 同时执行两种路径，然后对比结果
            # turn_aware_unit = MultiTracksRawConv2TurnAwareDuplexTrainUnit(train_unit, sample_idx, doc.usage)
            # mm_conv_unit_via_duplex = TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_conv(turn_aware_unit, sample_idx)
            
            # # 精度对比验证：对比两种路径的结果是否等价
            # is_equal, diff_details = compare_conversion_paths(train_unit, sample_idx, doc.usage)
            # if not is_equal:
            #     print(f"[WARN] Conversion paths differ for sample {sample_idx}:")
            #     for diff in diff_details.get('differences', []):
            #         print(f"  - {diff}")
            
            if mm_conv_unit:
                # 可视化保存（通过环境变量 DEBUG_SAVE_VIDEO 控制）
                _maybe_save_conv_result(mm_conv_unit, sample_idx, train_unit.unit_idx, "mmconv")
                yield mm_conv_unit.to_convs()
        if has_usage_mode(doc.usage, "MM_CONV_CAP"):
            # 根据 usage 选择 conv 模式还是 cap 模式
            mm_conv_unit = MultiTracksRawConv2MMConvTurnTrainUnit_cap(train_unit, sample_idx, doc.usage)
            if mm_conv_unit:
                # 可视化保存（通过环境变量 DEBUG_SAVE_VIDEO 控制）
                _maybe_save_conv_result(mm_conv_unit, sample_idx, train_unit.unit_idx, "mmconv")
                yield mm_conv_unit.to_convs()
        if has_usage_mode(doc.usage, "SIMPLEX_Understand"):
            convs = train_unit.to_conv_turn_unit(ai_speaker_id="AI")
            if convs:
                yield convs.to_convs()
        if has_usage_mode(doc.usage, "RAW_UNIT"):
            item = {"sample_idx": sample_idx, "curr_len": 0, "has_vision_input": False, "has_audio_input": True}
            yield [train_unit], item
        if doc.usage == "SIMPLEX_CONV":
            yield from self._process_simplex_conv(train_unit, doc, sample_idx, packer)

    def _process_simplex_conv(self, train_unit, doc, sample_idx, packer):
        try:
            # 1. 重叠字符重新分配
            ai_chars = _collect_chars(train_unit, "ai")
            user_chars = _collect_chars(train_unit, "user")
            user_turns0 = _merge_chars(user_chars, gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP, speaker="user", max_dur=1e3)
            ai_turns0   = _merge_chars(ai_chars,   gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP, speaker="ai",   max_dur=random.uniform(30, 40))
            ai_chars1, user_chars1 = _reassign_overlap_by_turn(ai_turns0, user_turns0)

            # 2. 合并字符成 turn
            user_turns = _merge_chars(user_chars1, gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP, speaker="user", max_dur=1e3)
            ai_turns   = _merge_chars(ai_chars1,   gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP, speaker="ai",   max_dur=random.uniform(30, 40))

            # 3. 合并相邻的 AI turn
            ai_turns   = _merge_adjacent_ai(ai_turns, user_turns, ai_gap_th=SIMPLEX_CONV_MERGE_AI_TURN_GAP, max_dur=40)
            
            # 4. 过滤掉过短的 turn
            ai_turns   = [t for t in ai_turns if t["duration"] >= SIMPLEX_CONV_MIN_TURN]
            user_turns = [t for t in user_turns if t["duration"] >= SIMPLEX_CONV_MIN_TURN]
            
            # 5. 合并并排序所有 turn
            user_ai_turns = sorted(user_turns + ai_turns, key=lambda t: t['start'])
            
            # 6. 计算质量得分并过滤
            for turn in ai_turns:
                if not turn.get('chars'): continue
                avg_asr_loss = sum(c.asr_loss for c in turn['chars']) / len(turn['chars']) if turn['chars'] else 0
                avg_ctc_prob = sum(c.ctc_prob for c in turn['chars']) / len(turn['chars']) if turn['chars'] else 0
                turn['avg_asr_loss'] = avg_asr_loss
                turn['avg_ctc_prob'] = avg_ctc_prob
                if avg_asr_loss > 0.15 or avg_ctc_prob < 0.50: return

            ai_turn_duration = sum(t['duration'] for t in ai_turns)
            total_duration = sum(t['duration'] for t in user_ai_turns)
            if not total_duration or (ai_turn_duration / total_duration) < 0.2: return

            # 7. 构造对话
            raw_audio_segment = construct_audio_segment(train_unit.raw_audio.audio_buffer)
            vocal_audio_segment = construct_audio_segment(train_unit.vocal_tracks_with_spk[0].audio_buffer)
            
            convs = []
            sys_prompt_audio = next((ref.audio_buffer for ref in train_unit.ref_audio_list if ref.speaker_id == train_unit.ai_speaker_id), None)
            
            if sys_prompt_audio is None: return

            convs.append({
                "role": "user", 
                "content": [
                    {"type": "text", "text": get_prompt("VC")},
                    {"type": "audio", "audio_buffer": sys_prompt_audio},
                    {"type": "text", "text": random.choice(CONV_ITER_SYSTEM_PROMPTS)}
                ]
            })
            
            for turn in user_ai_turns:
                start, end, speaker = turn['start'], turn['end'], turn['speaker']
                
                if speaker == "user":
                    if len(convs) == 1 and (end - start) < 3.0: continue
                    audio_segment = slice_audio_segment(raw_audio_segment, start, end)
                    convs.append({"role": "user", "content": [{"type": "audio", "audio_buffer": audio_segment, "chars": turn['chars']}], "start": start, "end": end})
                
                elif speaker == "ai":
                    if len(convs) == 1: continue
                    audio_segment = slice_audio_segment(vocal_audio_segment, start, end)
                    final_text = "".join(c.prefix_punc + c.text + c.suffix_punc for c in turn['chars'])
                    aligned_result = [{'text': c.prefix_punc + c.text + c.suffix_punc, 'start': c.start, 'end': c.end} for c in turn['chars']]
                    
                    recovered_text, first_start_time = recover_ctc_texts_simplex(final_text, aligned_result, 0)
                    if not recovered_text or abs(first_start_time - start) > 0.01: return

                    convs.append({
                        "role": "assistant",
                        "content": [{"type": "audio", "audio_buffer": audio_segment, "text": final_text, "ctc": recovered_text,
                                        "avg_asr_loss": turn.get('avg_asr_loss'), "avg_ctc_prob": turn.get('avg_ctc_prob'), "start": start,"end": end}]
                    })
            
            if len(convs) <= 2: return
            
            convs[0]['raw'] = train_unit
            convs[0]['turns_metadata'] = user_ai_turns
            
            # Instead of yielding, it calls the packer's handle_convs
            convs_item = packer.handle_convs(
                convs, ds_name=doc.dataset_info.path, sample_idx=sample_idx, 
                udd_trace_info=doc.udd.trace_info, usage=doc.usage
            )
            if convs_item and convs_item[0]:
                yield convs_item
                
        except Exception as e:
            print(f"Error in simplex_conv_iter: {e}")
            import traceback
            traceback.print_exc()

@register_processor(MMConvTurnTrainUnit)
class MMConvTurnTrainUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: MMConvTurnTrainUnit, doc, sample_idx, packer):
        if has_usage_mode(doc.usage, "interleaved"):
            convs, ctc_missing = train_unit.to_convs_with_ctc()
            if not ctc_missing:
                yield convs
        else:
            yield train_unit.to_convs()

@register_processor(OmniChatMessages)
class OmniChatMessagesProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: OmniChatMessages, doc, sample_idx, packer):
        mm_conv_unit = convert_omniChatMessages_to_mmConvTurnTrainUnit(train_unit)
        yield mm_conv_unit.to_convs()

@register_processor(MMPairRawTrainUnit)
class MMPairRawTrainUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: MMPairRawTrainUnit, doc, sample_idx, packer):
        if has_usage_mode(doc.usage, "DEFAULT_USAGE"):
            yield train_unit.asr_to_conv().dict()["conversations"]
        elif has_usage_mode(doc.usage, "DUPLEX"):
            # Duplex mode yields already-packaged data, so we pass it through.
            if _is_qwen35_native_packer(packer):
                _record_drop("native_reject_pretokenized_duplex",
                             source=f"unit=MMPairRawTrainUnit, sample={sample_idx}")
                raise Qwen35NativeVisionError(
                    "Qwen3.5 native cannot consume MMPairRawTrainUnit DUPLEX "
                    "samples that already contain legacy token IDs; route "
                    "data-level TurnAwareDuplexTrainUnit instead"
                )
            train_unit_dict = train_unit.dict()
            for data in iterate_duplex_multitrack_data(batch=train_unit_dict):
                item = { "sample_idx": sample_idx, "curr_len": data["metadata"]["num_tokens"], "has_vision_input": False, "has_audio_input": True }
                yield data, item
        else:
            yield train_unit.QA_to_conv(doc.usage).dict()["conversations"]

@register_processor(SKRawTrainUnit)
class SKRawTrainUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: SKRawTrainUnit, doc, sample_idx, packer):
        if doc.usage == "AR":
            yield from self._iter_ar(train_unit, doc, sample_idx, packer)
        elif doc.usage == "VC":
            yield from self._iter_multiturn_vc(train_unit, doc, sample_idx, packer)
        elif doc.usage == "Mimic":
            yield from self._iter_single_mimic(train_unit, doc, sample_idx, packer)
        elif "Duplex_VC" in doc.usage:
            yield from self._iter_duplex_vc(train_unit, doc, sample_idx, packer)
        elif "Duplex_AR" in doc.usage:
            yield from self._iter_duplex_ar(train_unit, doc, sample_idx, packer)
        else: # Default is single turn VC
            yield from self._iter_single_vc(train_unit, doc, sample_idx, packer)
    
    def _iter_single_vc(self, train_unit, doc, sample_idx, packer):
        """迭代单轮对话的语音克隆数据"""
        if len(train_unit.audio_text_pairs) <= 1:
            return
        reference_audio_buffer = train_unit.audio_text_pairs[0].audio_bytes
        
        for i in range(1, len(train_unit.audio_text_pairs)):
            audio = train_unit.audio_text_pairs[i].audio_bytes
            text = train_unit.audio_text_pairs[i].text
            duration = get_audio_duration(audio)
            aligned_result = train_unit.audio_text_pairs[i].text_with_time.text_with_time
            recovered_text = recover_ctc_texts_skraw(text, aligned_result, 0)
            
            if duration < 0.5 or len(recovered_text) == 0:
                continue
                
            conv = [
                {
                    "role": "user",
                    "content": [{
                        "type": "text",
                        "text": get_prompt('VC')
                    }, {
                        "type": "audio",
                        "audio_buffer": reference_audio_buffer
                    }, {
                        "type": "text",
                        "text": get_prompt('TTS') + ' ' + text
                    }]
                },
                {
                    "role": "assistant",
                    "content": [{
                        "type": "audio",
                        "text": text,
                        "audio_buffer": audio,
                        "ctc": recovered_text
                    }]
                }
            ]
            convs_item = packer.handle_convs(conv, ds_name=doc.dataset_info.path, sample_idx=sample_idx, usage=doc.usage)
            if convs_item and len(convs_item[0]) > 0:
                yield convs_item
    
    def _iter_single_mimic(self, train_unit, doc, sample_idx, packer):
        """迭代单轮对话的 Mimic 数据"""
        for i in range(len(train_unit.audio_text_pairs)):
            audio = train_unit.audio_text_pairs[i].audio_bytes
            text = train_unit.audio_text_pairs[i].text
            aligned_result = train_unit.audio_text_pairs[i].text_with_time.text_with_time
            recovered_text = recover_ctc_texts_skraw(text, aligned_result, 0)
            
            if len(recovered_text) == 0:
                continue
                
            conv = [
                {
                    "role": "user",
                    "content": [{
                        "type": "audio",
                        "text": get_prompt('Mimic')
                    }, {
                        "type": "audio",
                        "audio_buffer": audio
                    }]
                },
                {
                    "role": "assistant",
                    "content": [{
                        "type": "audio",
                        "text": text,
                        "audio_buffer": audio,
                        "ctc": recovered_text
                    }]
                }
            ]
            convs_item = packer.handle_convs(conv, ds_name=doc.dataset_info.path, sample_idx=sample_idx, usage=doc.usage)
            if convs_item and len(convs_item[0]) > 0:
                yield convs_item

    def _iter_multiturn_vc(self, train_unit, doc, sample_idx, packer):
        """迭代多轮对话的语音克隆数据"""
        if len(train_unit.audio_text_pairs) <= 1:
            return
        reference_audio_buffer = train_unit.audio_text_pairs[0].audio_bytes
        
        for i in range(1, len(train_unit.audio_text_pairs)):
            audio = train_unit.audio_text_pairs[i].audio_bytes
            text = train_unit.audio_text_pairs[i].text
            aligned_result = train_unit.audio_text_pairs[i].text_with_time.text_with_time
            recovered_text = recover_ctc_texts_skraw(text, aligned_result, 0)
            
            if len(recovered_text) == 0:
                continue
                
            conv = construct_vc([audio], reference_audio_buffer, text, recovered_text, 0)
            convs_item = packer.handle_convs(conv, ds_name=doc.dataset_info.path, sample_idx=sample_idx, usage=doc.usage)
            if convs_item and len(convs_item[0]) > 0:
                yield convs_item

    def _iter_ar(self, train_unit, doc, sample_idx, packer):
        """文本+音频 自回归"""
        if len(train_unit.audio_text_pairs) <= 1:
            print("Audio AR: audio num < 1, dropped")
            return
        else:
            print(f"Audio AR: audio num = {len(train_unit.audio_text_pairs)}, used.")
        
        min_bs = 2
        max_bs = 10
        
        # 拿最后一条作 ref-audio，其余作为可分批的数据
        ref_audio = train_unit.audio_text_pairs[-1]
        remain = train_unit.audio_text_pairs[:-1]
        idx = 0

        while idx < len(remain):
            # 保证最后一批不会比 min_bs 还少
            upper = min(max_bs, len(remain) - idx)
            lower = min(min_bs, upper)
            bs = random.randint(lower, upper)

            batch_pairs = remain[idx : idx + bs]
            idx += bs

            # 组装对话
            conv = [
                {   # system / user prompt
                    "role": "user",
                    "content": [
                        {"type": "text", "text": get_prompt("VC")},
                        {"type": "audio", "audio_buffer": ref_audio.audio_bytes},
                        {"type": "text", "text": random.choice(AR_PROMPTS)},
                    ],
                }
            ]

            for p in batch_pairs:
                aligned_result = p.text_with_time.text_with_time
                recovered_text = recover_ctc_texts_skraw(p.text, aligned_result, 0)
                if len(recovered_text) == 0:
                    continue
                conv.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "audio",
                                "audio_buffer": p.audio_bytes,
                                "text": p.text,
                                "ctc": recovered_text
                            }
                        ],
                    }
                )
            # 交给下游处理并 yield
            convs_item = packer.handle_convs(conv, ds_name=doc.dataset_info.path, sample_idx=sample_idx, usage=doc.usage)
            if convs_item and len(convs_item[0]) > 0:
                yield convs_item

    def _iter_duplex_vc(self, train_unit, doc, sample_idx, packer):
        """
        迭代双工的语音克隆数据，将 SkRawTrainUnit 转换为 TurnAwareDuplexTrainUnit，然后变为最终数据给到 Itembuilder。
        """
        if len(train_unit.audio_text_pairs) <= 1:
            return

        reference_audio_buffer = train_unit.audio_text_pairs[0].audio_bytes

        for i in range(1, len(train_unit.audio_text_pairs)):
            # print(f"iter duplex vc: {i}/{len(train_unit.audio_text_pairs)}")
            audio = train_unit.audio_text_pairs[i].audio_bytes
            text = train_unit.audio_text_pairs[i].text
            duration = get_audio_duration(audio)
            aligned_result = train_unit.audio_text_pairs[i].text_with_time.text_with_time
            
            recovered_text = recover_ctc_texts_skraw(text, aligned_result, 0)
            # recovered_text = aligned_result
            
            ref_audio = AudioContent(type='audio', audio_buffer=reference_audio_buffer)
            # ref_audio_np, _ = load_audio_bytes(reference_audio_buffer)
            # construct silence numpy array
            # conv = [
            #     {
            #         "role": "user",
            #         "content": [{
            #             "type": "text",
            #             "text": get_prompt('VC')
            #         }, {
            #             "type": "audio",
            #             "audio_buffer": reference_audio_buffer
            #         }, {
            #             "type": "text",
            #             "text": get_prompt('TTS') + ' ' + text
            #         }]
            #     },
            #     {
            #         "role": "assistant",
            #         "content": [{
            #             "type": "audio",
            #             "text": text,
            #             "audio_buffer": audio,
            #             "ctc": recovered_text
            #         }]
            #     }
            # ]
            audio = AudioContent(type='audio', audio_buffer=audio)
            
            # 对于双工TTS任务，模拟不是最开始就说话。
            # RANDOM_RIGHT_SHIFT: 随机把 turn 往后移动 0~1s
            random_shift_seconds = 0.0
            if has_usage_mode(doc.usage, 'RANDOM_RIGHT_SHIFT'):
                if random.random() < 0.8: # 80% 概率往后移动，20% 概率不移动
                    random_shift_seconds = random.uniform(0, 1)  # 0~1 之间的随机小数
                else:
                    random_shift_seconds = 0
            
            ai_turn = TurnContent(
                start=0 + random_shift_seconds,
                end=duration + random_shift_seconds,
                text_with_time=TextWithTimeContent(type='text_with_time', text=text, text_with_time=recovered_text),
                audio=audio,
                text=text
            )
            
            # text_with_time 中的时间也要加上 shift
            if random_shift_seconds > 0 and ai_turn.text_with_time and ai_turn.text_with_time.text_with_time:
                for text_item in ai_turn.text_with_time.text_with_time:
                    text_item.start = text_item.start + random_shift_seconds
                    text_item.end = text_item.end + random_shift_seconds
            
            # 创建一个空白的音频作为输入，并且pad到 1000ms 的整数倍
            
            # input_audio_duration_ms_pad_1s = max(math.ceil(duration) * 1000, 20 * 1000)
            # duration_padded = max(math.ceil(duration), 20)
            
            input_audio_duration_ms_pad_1s = math.ceil(duration + 1 + random_shift_seconds) * 1000 # pad extra 1s + shift
            duration_padded = math.ceil(duration + 1 + random_shift_seconds) # pad extra 1s + shift
            
            
            input_audio = AudioContent(type='audio', audio_buffer=AudioSegment.silent(duration=input_audio_duration_ms_pad_1s, frame_rate=16000)) 
            
            language = get_language(text)
            
            # build turn aware duplex train unit
            turn_aware_duplex_train_unit = TurnAwareDuplexTrainUnit(
                unit_idx=train_unit.unit_idx,
                ai_turns=[ai_turn],
                ref_audio=ref_audio,
                duration=duration_padded,
                raw_audio=input_audio,
                # sys_prompt_text='Streaming Voice Clone. ',
                sys_prompt_text=get_VoiceCloning_Prompt_v2(language),
                prefix_query='Please read the following text: ' + text,
                debug=False,
                has_audio=True, 
                start_time=0,
                end_time=duration_padded,
            )
            
            # audio2omni_duplex: 为纯音频双工数据注入随机视频帧（10fps）
            if has_usage_mode(doc.usage, 'audio2omni_duplex'):
                from modelbest_audio_dataset.utils.audio2omni import inject_frames_to_duplex_unit
                turn_aware_duplex_train_unit = inject_frames_to_duplex_unit(turn_aware_duplex_train_unit, fps=10)
            
            result = turn_aware_duplex_train_unit.to_duplex_data(usage=doc.usage, sample_idx=sample_idx, audio_fps=packer.audio_fps, audio_token_rate=packer.audio_token_rate, unit_duration=packer.unit_duration)
            
            yield result

    def _iter_duplex_ar(self, train_unit, doc, sample_idx, packer):
        """
        Duplex AR 任务：每次一轮，使用最后一条音频作为 ref-audio，
        不给模型需要说的文本，让模型自由发挥。
        """
        if len(train_unit.audio_text_pairs) <= 1:
            print("Duplex AR: audio num < 1, dropped")
            return
        else:
            print(f"Duplex AR: audio num = {len(train_unit.audio_text_pairs)}, used.")
        
        # 使用最后一条作为 ref-audio（像 _iter_ar 那样）
        ref_audio_pair = train_unit.audio_text_pairs[-1]
        reference_audio_buffer = ref_audio_pair.audio_bytes
        remain = train_unit.audio_text_pairs[:-1]
        
        for i, pair in enumerate(remain):
            audio = pair.audio_bytes
            text = pair.text
            duration = get_audio_duration(audio)
            aligned_result = pair.text_with_time.text_with_time
            
            recovered_text = recover_ctc_texts_skraw(text, aligned_result, 0)
            if len(recovered_text) == 0:
                continue
            
            ref_audio = AudioContent(type='audio', audio_buffer=reference_audio_buffer)
            audio_content = AudioContent(type='audio', audio_buffer=audio)
            
            ai_turn = TurnContent(
                start=0,
                end=duration,
                text_with_time=TextWithTimeContent(type='text_with_time', text=text, text_with_time=recovered_text),
                audio=audio_content,
                text=text
            )
            
            # 创建一个空白的音频作为输入，并且 pad 到 (duration + 1) 秒
            input_audio_duration_ms_pad_1s = math.ceil(duration + 1) * 1000
            duration_padded = math.ceil(duration + 1)
            
            input_audio = AudioContent(type='audio', audio_buffer=AudioSegment.silent(duration=input_audio_duration_ms_pad_1s, frame_rate=16000))
            
            # 构建 TurnAwareDuplexTrainUnit
            turn_aware_duplex_train_unit = TurnAwareDuplexTrainUnit(
                unit_idx=train_unit.unit_idx,
                ai_turns=[ai_turn],
                ref_audio=ref_audio,
                duration=duration_padded,
                raw_audio=input_audio,
                sys_prompt_text='Please feel free to talk about something. You are in duplex mode.',
                prefix_query='',  # 不给文本提示，让模型自由发挥
                debug=False,
                has_audio=True,
                start_time=0,
                end_time=duration_padded,
            )
            
            # audio2omni_duplex: 为纯音频双工数据注入随机视频帧（10fps）
            if has_usage_mode(doc.usage, 'audio2omni_duplex'):
                from modelbest_audio_dataset.utils.audio2omni import inject_frames_to_duplex_unit
                turn_aware_duplex_train_unit = inject_frames_to_duplex_unit(turn_aware_duplex_train_unit, fps=10)
            
            result = turn_aware_duplex_train_unit.to_duplex_data(usage=doc.usage, sample_idx=sample_idx, audio_fps=packer.audio_fps, audio_token_rate=packer.audio_token_rate, unit_duration=packer.unit_duration)
            
            yield result


@register_processor(SKMimickTrainUnit)
class SKMimickTrainUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: SKMimickTrainUnit, doc, sample_idx, packer):
        yield train_unit.data

@register_processor(SKVoiceCloneTrainUnit)
class SKVoiceCloneTrainUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: SKVoiceCloneTrainUnit, doc, sample_idx, packer):
        yield train_unit.data

@register_processor(MultiTracksTrainUnit_V2)
class MultiTracksTrainUnit_V2Processor(BaseTrainUnitProcessor):
    def process(self, train_unit: MultiTracksTrainUnit_V2, doc, sample_idx, packer):
        yield train_unit.to_duplex_data(usage=doc.usage, sample_idx=sample_idx, audio_fps=packer.audio_fps, audio_token_rate=packer.audio_token_rate, unit_duration=packer.unit_duration)


@register_processor(TurnAwareDuplexTrainUnit)
class TurnAwareDuplexTrainUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: TurnAwareDuplexTrainUnit, doc, sample_idx, packer):
        # audio2omni_duplex: 为纯音频双工数据注入随机视频帧（10fps）
        if has_usage_mode(doc.usage, 'audio2omni_duplex'):
            from modelbest_audio_dataset.utils.audio2omni import inject_frames_to_duplex_unit
            train_unit = inject_frames_to_duplex_unit(train_unit, fps=10)
        
        # mock ht ref audio
        if (not train_unit.ref_audio) and has_usage_mode(doc.usage, 'MOCK_HAITIAN_REF_AUDIO_ZH') and random.random() < 0.1:
            if os.environ.get("OMNI_DATALOADER") == "1" and _m6_load_mock_ref_audio is not None:
                ref_audio_bytes = _m6_load_mock_ref_audio(
                    None,
                    loader=_haitian_ref_audio_loader,
                    source=getattr(
                        getattr(doc, "dataset_info", None), "name", None
                    ),
                )
            else:
                ref_audio_bytes = get_haitian_refaudio()
            if os.environ.get("OMNI_DATALOADER") != "1" or ref_audio_bytes:
                train_unit.ref_audio = AudioContent(
                    type='audio', audio_buffer=ref_audio_bytes
                )

        if (has_usage_mode(doc.usage, 'HALF_OMNI_DUP_DEMO') and random.random() < 0.5) or (has_usage_mode(doc.usage, 'LESS_OMNI_DUP_DEMO') and random.random() < 0.05) or (has_usage_mode(doc.usage, 'LESSest_OMNI_DUP_DEMO') and random.random() < 0.01) or (has_usage_mode(doc.usage, 'OMNI_DUP_DEMO')):
            original_sys = train_unit.sys_prompt_text or ''
            sys_prompt = "You, MiniCPM o, the helpful omni full-duplex little powerhouse~"
            # 50% 概率保留 your prompt 部分
            if 'your prompt:' in original_sys and random.random() < 0.5:
                import re
                match = re.search(r'your prompt:[^\n]*', original_sys)
                if match:
                    sys_prompt += '\n' + match.group(0)
            # 50% 概率保留 your personality 部分
            if 'your personality:' in original_sys and random.random() < 0.5:
                import re
                match = re.search(r'your personality:[^\n]*', original_sys)
                if match:
                    sys_prompt += '\n' + match.group(0)
            train_unit.sys_prompt_text = sys_prompt
            if (not train_unit.ref_audio) and (not train_unit.has_ai_audio) and has_usage_mode(doc.usage, 'MOCK_REF_AUDIO') and random.random() < 0.5:
                if os.environ.get("OMNI_DATALOADER") == "1" and _m6_load_mock_ref_audio is not None:
                    ref_audio_bytes = _m6_load_mock_ref_audio(
                        get_language(train_unit.ai_turns[0].text),
                        source=getattr(
                            getattr(doc, "dataset_info", None), "name", None
                        ),
                    )
                else:
                    ref_audio_bytes = get_refaudio(
                        get_language(train_unit.ai_turns[0].text)
                    )
                if os.environ.get("OMNI_DATALOADER") != "1" or ref_audio_bytes:
                    train_unit.ref_audio = AudioContent(
                        type='audio', audio_buffer=ref_audio_bytes
                    )

        if has_usage_mode(doc.usage, 'MOCK_OMNI_CONV_SYS') and random.random() < 0.5:
            train_unit.sys_prompt_text = "Streaming Omni Conversation." 
            if random.random() < 0.9:
                train_unit.sys_prompt_text = "You, MiniCPM o, the helpful omni full-duplex little powerhouse~"
                # 如果有 prompt_conviter_mb，50% 概率 mock personality
                if has_usage_mode(doc.usage, 'prompt_conviter_mb') and random.random() < 0.5:
                    mock_personality = "your personality: extraversion: 4.3, agreeableness: 4.5, conscientiousness: 4.0, neuroticism: 1.0, openness: 3.3"
                    train_unit.sys_prompt_text += '\n' + mock_personality

        if has_usage_mode(doc.usage, 'NO_AI_AUDIO'):
            train_unit.has_ai_audio = False
            for ai_turn in train_unit.ai_turns:
                ai_turn.audio = None

        if has_usage_mode(doc.usage, "MM_CONV_SIMPLEX"):
            mm_conv_unit = TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_conv(train_unit, sample_idx, doc.usage)
            if mm_conv_unit:
                _maybe_save_conv_result(mm_conv_unit, sample_idx, train_unit.unit_idx, "mmconv")
                # 保存为 ChatML 格式（设置环境变量 DEBUG_SAVE_CHATML 启用）
                _maybe_save_conv_as_chatml(mm_conv_unit, sample_idx, train_unit.unit_idx, "mmconv")
                yield mm_conv_unit.to_convs()
            if os.environ.get("OMNI_DATALOADER") == "1":
                return
        if has_usage_mode(doc.usage, "MM_CONV_CAP"):
            mm_conv_unit = TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_cap(train_unit, sample_idx)
            if mm_conv_unit:
                _maybe_save_conv_result(mm_conv_unit, sample_idx, train_unit.unit_idx, "mmconv")
                yield mm_conv_unit.to_convs()
            if os.environ.get("OMNI_DATALOADER") == "1":
                return
        else:
            _maybe_save_conv_result(train_unit, sample_idx, train_unit.unit_idx, "duplex")
            dataset_name = doc.dataset_info.name
            _maybe_save_duplex_folder(train_unit, sample_idx, train_unit.unit_idx, dataset_name=dataset_name)
            
            # 判断是否需要 sliding window
            if has_usage_mode(doc.usage, "DUPLEX_SLIDING_WINDOW"):
                if (_is_qwen35_native_packer(packer)
                        and _qwen35_exact_duplex_ready(packer)):
                    for result, windowed_unit, window_idx in (
                        _iter_qwen35_exact_duplex_results(
                            train_unit,
                            doc=doc,
                            sample_idx=sample_idx,
                            packer=packer,
                            only_first=has_usage_mode(
                            doc.usage,
                            "DUPLEX_STREAMING_TRUNCATION",
                        ),
                        )
                    ):
                        _maybe_save_windowed_folder(
                            windowed_unit,
                            sample_idx,
                            window_idx,
                            dataset_name=dataset_name,
                        )
                        yield result
                else:
                    for windowed_unit, window_idx, unit_duration, vision_token_rate in process_duplex_with_sliding_window(
                        turn_aware_unit=train_unit,
                        usage=doc.usage,
                        sample_idx=sample_idx,
                        max_len=packer.max_len,
                        audio_fps=packer.audio_fps,
                        audio_token_rate=packer.audio_token_rate,
                        tokenizer=packer.llm_tokenizer,
                        unit_duration=packer.unit_duration,
                        video_frame_rate=packer.video_frame_rate,
                    ):
                        _maybe_save_windowed_folder(windowed_unit, sample_idx, window_idx, dataset_name=dataset_name)
                        yield windowed_unit.to_duplex_data(
                            usage=doc.usage,
                            sample_idx=sample_idx,
                            audio_fps=packer.audio_fps,
                            audio_token_rate=packer.audio_token_rate,
                            unit_duration=unit_duration,
                            vision_token_rate=vision_token_rate
                        )
            # streaming 模式：启用截断
            elif has_usage_mode(doc.usage, "DUPLEX_STREAMING_TRUNCATION"):
                if (_is_qwen35_native_packer(packer)
                        and _qwen35_exact_duplex_ready(packer)):
                    for result, windowed_unit, window_idx in (
                        _iter_qwen35_exact_duplex_results(
                            train_unit,
                            doc=doc,
                            sample_idx=sample_idx,
                            packer=packer,
                            only_first=True,
                        )
                    ):
                        _maybe_save_windowed_folder(
                            windowed_unit,
                            sample_idx,
                            window_idx,
                            dataset_name=dataset_name,
                        )
                        yield result
                else:
                    yield train_unit.to_duplex_data_with_truncation(
                        usage=doc.usage, sample_idx=sample_idx,
                        audio_fps=packer.audio_fps, audio_token_rate=packer.audio_token_rate,
                        unit_duration=packer.unit_duration,
                        vision_token_rate=_duplex_vision_token_rate(packer, doc.usage),
                        max_len=packer.max_len
                    )
            else:
                yield train_unit.to_duplex_data(
                    usage=doc.usage,
                    sample_idx=sample_idx,
                    audio_fps=packer.audio_fps,
                    audio_token_rate=packer.audio_token_rate,
                    unit_duration=packer.unit_duration,
                    vision_token_rate=_duplex_vision_token_rate(packer, doc.usage),
                )

@register_processor(DialectTTSUnit)
class DialectTTSUnitProcessor(BaseTrainUnitProcessor):
    def process(self, train_unit: DialectTTSUnit, doc, sample_idx, packer):
        audio_bytes = getattr(train_unit, "audio_bytes", None)
        if not audio_bytes:
            return

        text = (getattr(train_unit, "text", "") or "").strip()
        refaudio_bytes = getattr(train_unit, "refaudio_bytes", b"") or b""
        language = getattr(train_unit, "language", "普通")

        if refaudio_bytes:
            if language != "普通":
                instruction = f"模仿{language}人的说话方式，读出下列文本内容。 "
            else:
                instruction = "读出下列文本内容。 "
            convs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": get_prompt("VC")},
                        {"type": "audio", "audio_buffer": refaudio_bytes},
                        {"type": "audio", "text": instruction + text},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "audio",
                            "audio_buffer": audio_bytes,
                            "text": text,
                        }
                    ],
                },
            ]
        else:
            convs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio_buffer": audio_bytes},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "audio",
                            "audio_buffer": audio_bytes,
                            "text": text,
                        }
                    ],
                },
            ]

        yield convs
