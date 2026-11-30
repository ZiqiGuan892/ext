"""滑动窗口处理模块

对 TurnAwareDuplexTrainUnit 进行滑动窗口切分，生成多个训练样本。

设计说明：
    - 窗口大小：默认 90s
    - 步长：窗口大小的一半，默认 45s
    - 每次滑动生成一个新的 TurnAwareDuplexTrainUnit

不变的部分：
    - sys_prompt_text
    - prefix_query
    - ref_audio
    - ref_frame

需要滑动的部分：
    - raw_audio: 按时间切片
    - raw_frame: 按帧率切片
    - ai_turns: TextWithTime 滑动，重新聚合 text

新增的部分：
    - prefix_response: 被滑走的回复文本（每个新 turn 前加空格）

特殊处理：
    - 如果某个 turn 不完整（部分被滑走），该轮的 ai_audio 要置空
"""
from __future__ import annotations

import copy
import logging
import os
import random
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

from modelbest_audio_dataset.datasets.shared.train_units.duplex_type import (
    TurnAwareDuplexTrainUnit,
    TurnContent,
)
from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
    TextWithTime,
    TextWithTimeContent,
    AudioContent,
    FrameContent,
)
from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode

logger = logging.getLogger(__name__)


def compute_max_window_size(
    max_len: int,
    reserved_tokens: int,
    vision_token_rate: int,
    unit_duration: float,
    has_audio: bool = True,
    has_video: bool = True,
    audio_token_rate: float = 10.0,
) -> float:
    """根据 token 限制计算最大窗口大小
    
    公式：window_size = (max_len - reserved_tokens) / token_rate
    token_rate = 10 (基础) + 10 (audio) + vision_token_rate * 64 (video)
    
    然后向下取整到 unit_duration 可以整除的值。
    
    Args:
        max_len: packer 的最大 token 长度
        reserved_tokens: 预留 token 数量（给 system prompt 等）
        vision_token_rate: 视觉 token 速率（1, 2, 5）
        unit_duration: unit 时长（秒）
        has_audio: 是否有音频
        has_video: 是否有视频
        
    Returns:
        最大窗口大小（秒），向下取整到 unit_duration 可整除
        
    Examples:
        >>> compute_max_window_size(8000, 200, 1, 1.0)  # 1fps
        92.0  # (8000-200) / (10+10+64) ≈ 92.8 → 92
        
        >>> compute_max_window_size(8000, 200, 2, 0.5)  # 2fps
        25.0  # (8000-200) / (10+10+128) ≈ 52.7 → 52.5 → 25 (向下取整到0.5整除)
        
        >>> compute_max_window_size(8000, 200, 5, 0.2)  # 5fps
        21.0  # (8000-200) / (10+10+320) ≈ 22.9 → 21 (向下取整到0.2整除)
    """
    available_len = max_len - reserved_tokens
    
    # 计算 token rate
    token_rate = 10  # 基础
    if has_audio:
        token_rate += float(audio_token_rate)
    if has_video:
        token_rate += vision_token_rate * 64
    
    if token_rate <= 0:
        return float('inf')
    
    # 计算原始窗口大小
    raw_window_size = available_len / token_rate
    
    # 向下取整到 unit_duration 可以整除
    window_size = int(raw_window_size / unit_duration) * unit_duration
    
    return window_size


def process_duplex_with_sliding_window(
    turn_aware_unit: TurnAwareDuplexTrainUnit,
    usage: str,
    sample_idx: Dict[str, Any],
    max_len: int,
    audio_fps: int,
    audio_token_rate: float,
    tokenizer=None,
    # Keep the legacy Whisper default. Huanyu passes its 0.96s unit explicitly
    # from the Huanyu branch through the packer.
    unit_duration: float = 1.0,
    video_frame_rate: float = None,
) -> Generator[Tuple[TurnAwareDuplexTrainUnit, int, float, int], None, None]:
    """处理 duplex unit，支持 sliding window 或 truncation 模式
    
    Args:
        turn_aware_unit: TurnAwareDuplexTrainUnit 实例
        usage: usage 字符串
        sample_idx: 样本索引
        max_len: packer 的最大 token 长度
        audio_fps: 音频帧率
        audio_token_rate: 音频 token 速率
        tokenizer: tokenizer 用于截断 prefix
    
    Yields:
        (windowed_unit, window_idx, unit_duration, vision_token_rate) 元组
        调用方负责：
        1. 可视化保存 windowed_unit
        2. 调用 windowed_unit.to_duplex_data() 转换
    """
    # unit_duration is supplied by the caller. The default remains the legacy
    # Whisper 1s unit; Huanyu passes 0.96 explicitly.
    # vision_token_rate：model.json 显式配了 video_frame_rate 则直接用它（huanyu 1）；
    # 否则按 DUPLEX_FLEX_FRAME 决定（1, 2, 5）。
    if video_frame_rate is not None:
        vision_token_rate = float(video_frame_rate)
    elif has_usage_mode(usage, 'DUPLEX_FLEX_FRAME'):
        vision_token_rate = random.choice([1, 2, 5])
    elif has_usage_mode(usage, 'DUPLEX_FLEX_FRAME_2FPS'):
        vision_token_rate = random.choices([1, 2], weights=[80, 20])[0]  # 1: 80%, 2: 20%
    elif has_usage_mode(usage, 'DUPLEX_FLEX_FRAME_5FPS'):
        vision_token_rate = random.choice([1, 2, 5])
    else:
        vision_token_rate = 1

    only_first = has_usage_mode(usage, "DUPLEX_STREAMING_TRUNCATION")
    keep_prefix = has_usage_mode(usage, "DUPLEX_KEEP_PREFIX")
    random_keep_prefix = has_usage_mode(usage, "DUPLEX_RANDOM_KEEP_PREFIX")
    if random_keep_prefix and random.random() < 0.5 or keep_prefix:
        keep_prefix = True
    
    # 计算窗口大小
    window_size = compute_max_window_size(
        max_len=max_len,
        reserved_tokens=500,
        vision_token_rate=vision_token_rate,
        unit_duration=unit_duration,
        has_audio=turn_aware_unit.has_audio,
        has_video=turn_aware_unit.has_video,
        audio_token_rate=audio_token_rate,
    )
    
    # 如果有 audio 需要预留 2 个 unit 作为 padding，否则不需要
    tail_padding_units = 2 if turn_aware_unit.has_audio else 1
    
    # 使用 sliding_window
    for i, windowed_unit in enumerate(sliding_window_duplex_unit(
        unit=turn_aware_unit,
        window_size=window_size,
        unit_duration=unit_duration,
        tail_padding_units=tail_padding_units,
        only_first=only_first,
        tokenizer=tokenizer,
        keep_prefix=keep_prefix,
        usage=usage,
    )):
        if i >= 3:
            break
        
        # yield windowed_unit 和相关参数，让调用方处理可视化和 to_duplex_data
        yield (windowed_unit, i, unit_duration, vision_token_rate)


def sliding_window_duplex_unit(
    unit: TurnAwareDuplexTrainUnit,
    window_size: float = 90.0,
    step_size: Optional[float] = None,
    unit_duration: float = 1.0,
    tail_padding_units: int = 2,
    only_first: bool = False,
    tokenizer=None,
    keep_prefix: bool = False,
    usage: str = "",
) -> Generator[TurnAwareDuplexTrainUnit, None, None]:
    """对 TurnAwareDuplexTrainUnit 进行滑动窗口切分
    
    Args:
        unit: 原始的 TurnAwareDuplexTrainUnit
        window_size: 窗口大小（秒），默认 90s
        step_size: 步长（秒），默认为 window_size / 2
        unit_duration: unit 时长（秒），默认 1s
        tail_padding_units: 尾部预留的 unit 数量，默认 2 个
            - AI turn 只切到 (window_end - tail_padding_units * unit_duration)
            - 如果窗口本身有足够长度，直接用窗口内容作为 padding
            - 只有最后一个窗口长度不够时，才需要真正 pad
        only_first: 是否只返回第一个窗口（用于 truncation 场景）
        tokenizer: tokenizer 用于截断 prefix
        keep_prefix: 是否保留 prefix（DUPLEX_KEEP_PREFIX），默认 False 不保留
        
    Yields:
        切分后的 TurnAwareDuplexTrainUnit
    """
    if step_size is None:
        step_size = window_size / 2
    
    duration = unit.duration
    
    # 如果总时长小于等于窗口大小，也需要走 _create_windowed_unit 来处理 padding
    if duration <= window_size:
        new_unit = _create_windowed_unit(
            unit=unit,
            window_start=0.0,
            window_end=duration,
            window_idx=0,
            unit_duration=unit_duration,
            tail_padding_units=tail_padding_units,
            is_last_window=True,  # 唯一的窗口就是最后一个
            tokenizer=tokenizer,
            keep_prefix=keep_prefix,
            usage=usage,
            max_window_size=window_size,
        )
        if new_unit is not None:
            yield new_unit
        return
    
    # 计算需要多少个窗口
    # 第一个窗口从 0 开始，后续窗口按步长滑动
    window_start = 0.0
    window_idx = 0
    
    while window_start < duration:
        window_end = min(window_start + window_size, duration)
        
        # 如果剩余时间太短（小于步长的一半），合并到上一个窗口
        if window_idx > 0 and (duration - window_start) < step_size / 2:
            break
        
        # 判断是否是最后一个窗口（需要真正 pad）
        is_last_window = (window_end >= duration)
        
        # 创建新的 unit
        new_unit = _create_windowed_unit(
            unit=unit,
            window_start=window_start,
            window_end=window_end,
            window_idx=window_idx,
            unit_duration=unit_duration,
            tail_padding_units=tail_padding_units,
            is_last_window=is_last_window,
            tokenizer=tokenizer,
            keep_prefix=keep_prefix,
            usage=usage,
            max_window_size=window_size,
        )
        
        if new_unit is not None:
            yield new_unit

        if only_first:
            return
        
        window_start += step_size
        window_idx += 1


def _create_windowed_unit(
    unit: TurnAwareDuplexTrainUnit,
    window_start: float,
    window_end: float,
    window_idx: int,
    unit_duration: float = 1.0,
    tail_padding_units: int = 2,
    is_last_window: bool = False,
    tokenizer=None,
    keep_prefix: bool = False,
    usage: str = "",
    max_window_size: float = None,
) -> Optional[TurnAwareDuplexTrainUnit]:
    """创建一个窗口内的 unit
    
    Args:
        unit: 原始 unit
        window_start: 窗口开始时间（秒）
        window_end: 窗口结束时间（秒）
        window_idx: 窗口索引（0 表示第一个窗口）
        tokenizer: tokenizer 用于截断 prefix（最多 200 token）
        unit_duration: unit 时长（秒）
        tail_padding_units: 尾部预留的 unit 数量
        is_last_window: 是否是最后一个窗口
        keep_prefix: 是否保留 prefix（DUPLEX_KEEP_PREFIX），默认 False 不保留
        usage: usage 字符串
    Returns:
        新的 TurnAwareDuplexTrainUnit，如果窗口无效则返回 None
    """
    tail_padding_seconds = tail_padding_units * unit_duration
    
    # 保存原始的 window_end（用于打印）
    original_window_end = window_end
    
    # max_duration = 窗口最大允许大小
    max_duration = max_window_size if max_window_size is not None else window_end - window_start
    
    # 1. 构建 prefix_response：收集被滑走的文本
    prefix_response = ""
    if window_start > 0:
        prefix_response = _build_prefix_response(unit.ai_turns, window_start)
    
    # 2. 计算 ai_end（参考 truncate_and_pad_for_streaming 的逻辑）
    # 找出窗口内最后一个 turn 的 end（相对于 window_start）
    # 注意：需要检查 turn 是否与窗口有交集，而不是 turn.start 是否在窗口内
    # 这样一个从 0 到 200s 的长 turn 也能与后续窗口匹配
    last_turn_end = 0
    for turn in unit.ai_turns:
        # turn 与窗口有交集：turn.start < window_end 且 turn.end > window_start
        if turn.start < window_end and turn.end > window_start:
            # turn 在当前窗口内的结束位置（相对于 window_start）
            turn_end_in_window = min(turn.end, window_end) - window_start
            last_turn_end = max(last_turn_end, turn_end_in_window)
    
    # 判断是否需要截断：last_turn_end > max_duration - tail_padding
    need_truncate = last_turn_end > max_duration - tail_padding_seconds
    
    # 原始数据在当前窗口内的实际可用时长
    available_duration = unit.duration - window_start
    
    # USE_VIDEO_DURATION_AS_TARGET_DURATION 模式：window_duration 使用完整的可用时长，不根据 ai_end 缩短
    use_video_duration_mode = has_usage_mode(usage, 'USE_VIDEO_DURATION_AS_TARGET_DURATION')
    
    if need_truncate:
        # 需要截断，ai_end = max_duration - tail_padding
        ai_end = window_start + max_duration - tail_padding_seconds
        window_duration = min(max_duration, available_duration)
    else:
        # 不需要截断，ai_end = last_turn_end
        ai_end = window_start + last_turn_end
        if use_video_duration_mode:
            # USE_VIDEO_DURATION 模式：使用完整的可用时长
            window_duration = min(max_duration, available_duration)
        else:
            # 默认模式：window_duration = last_turn_end + tail_padding（但不超过 max_duration 和 available_duration）
            window_duration = min(last_turn_end + tail_padding_seconds, max_duration, available_duration)
    
    # 更新 window_end
    window_end = window_start + window_duration
    
    # 边界检查：如果 window_duration <= 0，说明窗口无效
    if window_duration <= 0:
        logger.warning(f"窗口 {window_idx} 的 duration={window_duration:.2f}s <= 0，跳过 (last_turn_end={last_turn_end:.2f}s, tail_padding={tail_padding_seconds:.2f}s) in 「unit.video_path={unit.video_path}」youj")
        return None
    
    # 3. 切分 ai_turns（只切到 ai_end，预留 tail_padding）
    new_ai_turns, is_truncated_by_end = _slice_ai_turns_with_truncation(
        unit.ai_turns, window_start, ai_end
    )
    
    # 如果没有有效的 ai_turns，返回 None
    if not new_ai_turns:
        logger.error(f"窗口 {window_idx} 没有有效的 ai_turns，跳过，in 「unit.video_path={unit.video_path}」")
        return None
    
    # MIN_2_COMPLETE_TURNS: 每个窗口至少需要有 2 个没有被截断的 AI turn 才能被返回
    if has_usage_mode(usage, 'MIN_2_COMPLETE_TURNS'):
        # 统计没有被截断的 turn 数量
        # 完整 turn 的条件：turn 完全在窗口内（start >= window_start 且 end <= ai_end）
        complete_turn_count = 0
        for turn in unit.ai_turns:
            # turn 在窗口内开始，且在 ai_end 之前结束（没有被截断）
            if turn.start >= window_start and turn.end <= ai_end:
                complete_turn_count += 1
        
        if complete_turn_count < 2:
            logger.error(f"窗口 {window_idx} 只有 {complete_turn_count} 个完整的 ai_turn，需要至少 2 个，跳过，in 「unit.video_path={unit.video_path}」")
            return None
    
    # 4. 切分 raw_audio（切到完整窗口，包含 padding 区域）
    new_raw_audio = _slice_audio(unit.raw_audio, window_start, window_end)
    
    # 6. 切分 raw_frame（切到完整窗口，包含 padding 区域）
    new_raw_frame = _slice_frames(
        unit.raw_frame,
        unit.raw_video_fps,
        window_start,
        window_end,
    )
    
    # 7. 如果是最后一个窗口且长度不够，需要真正 pad
    # 否则窗口本身的后 2 个 unit 时间就作为自然的 padding
    needs_real_padding = is_last_window and (window_duration < tail_padding_seconds)
    if needs_real_padding:
        padding_needed = tail_padding_seconds - window_duration
        new_raw_audio, new_raw_frame = _pad_audio_and_frames(
            new_raw_audio,
            new_raw_frame,
            unit.raw_video_fps,
            padding_needed,
            sample_rate=16000,
        )
        # 更新 window_duration
        window_duration = tail_padding_seconds
    
    # 6. 构建新的 prefix_query（包含 prefix_response）
    # 如果不开启 DUPLEX_KEEP_PREFIX，则不保留任何 prefix
    if not keep_prefix:
        new_prefix_query = None
    else:
        # 收集所有 prefix 内容（去掉 "previous: " 前缀后拼接）
        parts = []
        
        # 原 prefix_query 的内容（去掉 "previous: " 前缀）
        if unit.prefix_query:
            content = unit.prefix_query
            if content.startswith("\n\nprevious:"):
                content = content[len("\n\nprevious:"):].lstrip()
            if content:
                parts.append(content)
        
        # 新的 prefix_response
        if prefix_response:
            parts.append(prefix_response)
        
        # 拼接所有内容
        if parts:
            combined = " ".join(parts)
            
            # 统一截断到 750 token（取后 750 个，保留最近的内容）
            if tokenizer is not None:
                MAX_PREFIX_TOKENS = 750
                tokens = tokenizer.encode(combined, add_special_tokens=False)
                if len(tokens) > MAX_PREFIX_TOKENS:
                    print(f"[SlidingWindow] prefix 截断: {len(tokens)} -> {MAX_PREFIX_TOKENS} tokens (取后 {MAX_PREFIX_TOKENS} 个)")
                    combined = tokenizer.decode(tokens[-MAX_PREFIX_TOKENS:], skip_special_tokens=True)
            
            # 最后统一加上 "previous: " 前缀
            new_prefix_query = f"\n\nprevious: {combined}"
        else:
            # 从第二个窗口起，即使没有任何文本也加上 previous 前缀
            if window_idx > 0:
                new_prefix_query = "\n\nprevious: "
            else:
                new_prefix_query = None
    
    # 7. 判断是否被截断
    # - 或者 AI turn 被 ai_end 截断
    # - 或者原 unit 就是截断的
    is_truncated = is_truncated_by_end or unit.is_truncated
    
    # # 概率打印滑动窗口操作信息（通过环境变量 SLIDING_WINDOW_DEBUG_PROB 控制，默认 0 不打印）
    # import random
    # import os
    # debug_prob = float(os.environ.get("SLIDING_WINDOW_DEBUG_PROB", "0"))
    # if debug_prob > 0 and random.random() < debug_prob:
    #     # 计算实际音频时长（兼容 AudioContent 和 np.ndarray）
    #     try:
    #         if new_raw_audio is None:
    #             audio_duration = 0
    #         elif hasattr(new_raw_audio, 'audio_buffer'):  # AudioContent 类型
    #             buf = new_raw_audio.audio_buffer
    #             if buf is None:
    #                 audio_duration = 0
    #             elif hasattr(buf, 'duration_seconds'):  # AudioSegment
    #                 audio_duration = buf.duration_seconds
    #             elif hasattr(buf, 'duration'):  # AudioTensor
    #                 audio_duration = buf.duration
    #             elif isinstance(buf, bytes):  # WAV bytes, 16-bit mono 16kHz
    #                 audio_duration = len(buf) / 32000  # 2 bytes/sample * 16000 samples/sec
    #             else:
    #                 audio_duration = -1
    #         else:  # np.ndarray 类型
    #             audio_duration = len(new_raw_audio) / 16000 if len(new_raw_audio) > 0 else 0
    #     except:
    #         audio_duration = -1  # 未知
        
    #     # 计算帧数（兼容 FrameContent 和 list）
    #     try:
    #         if new_raw_frame is None:
    #             frame_count = 0
    #         elif hasattr(new_raw_frame, 'frame_list'):  # FrameContent 类型
    #             frame_count = len(new_raw_frame.frame_list) if new_raw_frame.frame_list is not None else 0
    #         else:  # list 类型
    #             frame_count = len(new_raw_frame)
    #     except:
    #         frame_count = -1  # 未知
        
    #     # 收集原始 AI turn 完整信息（切分前）
    #     original_turn_texts = []
    #     for t in unit.ai_turns[:5]:  # 最多取前5个 turn
    #         text_preview = (t.text[:20] + "...") if len(t.text) > 20 else t.text
    #         original_turn_texts.append(f"[{t.start:.1f}-{t.end:.1f}s]{text_preview}")
    #     original_turn_preview = " | ".join(original_turn_texts)
    #     if len(unit.ai_turns) > 5:
    #         original_turn_preview += f" ... (+{len(unit.ai_turns)-5} more)"
        
    #     # 收集切分后的 AI turn 文本预览
    #     turn_texts = []
    #     for t in new_ai_turns[:3]:  # 最多取前3个 turn
    #         text_preview = (t.text[:20] + "...") if len(t.text) > 20 else t.text
    #         turn_texts.append(f"[{t.start:.1f}-{t.end:.1f}s]{text_preview}")
    #     turn_preview = " | ".join(turn_texts)
    #     if len(new_ai_turns) > 3:
    #         turn_preview += f" ... (+{len(new_ai_turns)-3} more)"
        
    #     # 收集截断详细信息
    #     truncation_details = []
    #     if is_truncated_by_end:
    #         # 找出被截断的 turn
    #         for orig_turn in unit.ai_turns:
    #             if orig_turn.start < ai_end < orig_turn.end:
    #                 truncation_details.append(
    #                     f"turn[{orig_turn.start:.1f}-{orig_turn.end:.1f}s] 被截断 "
    #                     f"(ai_end={ai_end:.1f}s, 超出{orig_turn.end - ai_end:.1f}s)"
    #                 )
    #     if unit.is_truncated:
    #         truncation_details.append("原始unit已截断")
        
    #     # prefix 预览
    #     prefix_preview = ""
    #     if new_prefix_query:
    #         prefix_preview = (new_prefix_query[:50] + "...") if len(new_prefix_query) > 50 else new_prefix_query
    #         prefix_preview = prefix_preview.replace("\n", " ")
        
    #     print(f"\n[SlidingWindow] === 窗口 {window_idx} ===")
    #     print(f"  原始unit: duration={unit.duration:.1f}s, ai_turns={len(unit.ai_turns)}")
    #     print(f"  原始AI turns: {original_turn_preview}")
    #     print(f"  窗口范围: [{window_start:.1f}s, {window_end:.1f}s], duration={window_duration:.1f}s")
    #     print(f"  last_turn_end={last_turn_end:.1f}s, need_truncate={need_truncate}")
    #     print(f"  ai_end={ai_end:.1f}s, max_duration={max_duration:.1f}s, tail_padding={tail_padding_seconds:.1f}s")
    #     print(f"  音频时长: {audio_duration:.2f}s, 帧数: {frame_count}")
    #     print(f"  切分后AI turns({len(new_ai_turns)}): {turn_preview}")
    #     if truncation_details:
    #         print(f"  截断详情: {'; '.join(truncation_details)}")
    #     print(f"  截断状态: is_truncated={is_truncated} (by_end={is_truncated_by_end}, orig={unit.is_truncated})")
    #     print(f"  需要真正pad: {needs_real_padding} (is_last={is_last_window}, window_duration={window_duration:.1f}s < tail_padding={tail_padding_seconds:.1f}s)")
    #     print(f"  prefix: {prefix_preview if prefix_preview else '无'}")
    #     print(f"  is_last={is_last_window}, usage={usage[:40] if usage else 'N/A'}")
    
    # 8. 创建新的 unit
    new_unit = TurnAwareDuplexTrainUnit(
        # 不变的部分
        sys_prompt_text=unit.sys_prompt_text,
        ref_audio=unit.ref_audio,
        ref_frame=unit.ref_frame,
        has_video=unit.has_video,
        has_audio=unit.has_audio,
        video_path=unit.video_path,
        raw_video_fps=unit.raw_video_fps,
        has_ai_audio=unit.has_ai_audio,
        debug=unit.debug,
        
        # 更新的部分
        prefix_query=new_prefix_query if new_prefix_query is not None else '',
        ai_turns=new_ai_turns,
        raw_audio=new_raw_audio,
        raw_frame=new_raw_frame,
        bgm_audio=None,
        
        # 时间相关
        start_time=unit.start_time + window_start,
        end_time=unit.start_time + window_start + window_duration,
        duration=window_duration,
        
        # 标记
        is_truncated=is_truncated,
        unit_idx=window_idx,  # 窗口索引作为 unit_idx
    )
    
    return new_unit


def _build_prefix_response(
    ai_turns: List[TurnContent],
    window_start: float,
) -> str:
    """构建被滑走的响应文本
    
    收集所有 start < window_start 的字（twt），与窗口内容按 start 判断归属一致。
    每个新 turn 前加一个空格。
    
    Args:
        ai_turns: AI 回复的 Turn 列表
        window_start: 窗口开始时间
        
    Returns:
        被滑走的响应文本
    """
    if not ai_turns:
        return ""
    
    prefix_parts = []
    
    for turn in ai_turns:
        if turn.end <= window_start:
            # 整个 turn 都被滑走了（所有字的 start 都 < window_start）
            prefix_parts.append(turn.text)
        elif turn.start < window_start:
            # turn 与窗口有交集，但部分字在窗口之前
            # 收集 start < window_start 的字（这些字属于 prefix，不属于窗口）
            slid_texts = []
            for twt in turn.text_with_time.text_with_time:
                if twt.start < window_start:
                    slid_texts.append(twt.get_text())
            if slid_texts:
                prefix_parts.append("".join(slid_texts))
        # 如果 turn.start >= window_start，则这个 turn 的所有字都在窗口内
    
    # 每个 turn 之间用空格连接
    return " ".join(prefix_parts)


def _slice_ai_turns(
    ai_turns: List[TurnContent],
    window_start: float,
    window_end: float,
) -> List[TurnContent]:
    """切分 AI turns
    
    Args:
        ai_turns: 原始的 AI turns
        window_start: 窗口开始时间
        window_end: 窗口结束时间
        
    Returns:
        切分后的 AI turns（时间已归一化到窗口起点）
    """
    turns, _ = _slice_ai_turns_with_truncation(ai_turns, window_start, window_end)
    return turns


def _slice_ai_turns_with_truncation(
    ai_turns: List[TurnContent],
    window_start: float,
    window_end: float,
) -> Tuple[List[TurnContent], bool]:
    """切分 AI turns，并返回是否被 window_end 截断
    
    Args:
        ai_turns: 原始的 AI turns
        window_start: 窗口开始时间
        window_end: 窗口结束时间（AI 有效结束时间，不含 tail_padding）
        
    Returns:
        (切分后的 AI turns, 是否被截断)
        - 是否被截断：最后一个 turn 的 end > window_end
    """
    if not ai_turns:
        return [], False
    
    new_turns = []
    is_truncated = False
    
    for turn in ai_turns:
        # 完全在窗口之前，跳过
        if turn.end <= window_start:
            continue
        
        # 完全在窗口之后，停止
        if turn.start >= window_end:
            break
        
        # 检查是否被 window_end 截断
        if turn.end > window_end:
            is_truncated = True
        
        # 计算新的 turn
        new_turn = _slice_single_turn(turn, window_start, window_end)
        if new_turn is not None:
            new_turns.append(new_turn)
    
    return new_turns, is_truncated


def _slice_single_turn(
    turn: TurnContent,
    window_start: float,
    window_end: float,
) -> Optional[TurnContent]:
    """切分单个 turn
    
    Args:
        turn: 原始 turn
        window_start: 窗口开始时间
        window_end: 窗口结束时间
        
    Returns:
        切分后的 turn（时间已归一化到窗口起点），如果无效则返回 None
    """
    # 过滤 text_with_time，只保留 start 在窗口内的
    # 按 start 判断归属，每个 twt 只属于一个窗口，避免重复
    new_twt_list = []
    is_partial_start = False  # 标记开头是否被滑走
    is_partial_end = False    # 标记结尾是否被截断
    
    for twt in turn.text_with_time.text_with_time:
        # start 在窗口之前，跳过（这个 twt 属于前面的窗口）
        if twt.start < window_start:
            is_partial_start = True
            continue
        
        # start 在窗口之后，停止（这个 twt 属于后面的窗口）
        if twt.start >= window_end:
            is_partial_end = True
            break
        
        # 检查是否结尾被截断（当前 twt 的 end 超过 window_end）
        if twt.end > window_end:
            is_partial_end = True
        
        # start 在窗口内，保留这个 twt
        new_twt = TextWithTime(
            text=twt.text,
            start=max(twt.start - window_start, 0),
            end=min(twt.end - window_start, window_end - window_start),
            prefix_punc=twt.prefix_punc,
            suffix_punc=twt.suffix_punc,
        )
        new_twt_list.append(new_twt)
    
    if not new_twt_list:
        return None
    
    # 重新聚合文本（使用 get_text() 保留 prefix_punc 和 suffix_punc）
    new_text = "".join([twt.get_text() for twt in new_twt_list])
    
    # 创建新的 TextWithTimeContent
    new_text_with_time = TextWithTimeContent(
        type='text_with_time',
        text=new_text,
        text_with_time=new_twt_list,
        avg_asr_loss=turn.text_with_time.avg_asr_loss,
        asr_drop=turn.text_with_time.asr_drop,
        asr_drop_reason=turn.text_with_time.asr_drop_reason,
    )
    
    # 计算新的 turn 时间
    new_start = max(turn.start - window_start, 0)
    new_end = min(turn.end - window_start, window_end - window_start)
    
    # 如果是部分 turn（开头被滑走或结尾被截断），音频要置空
    is_partial = is_partial_start or is_partial_end
    new_audio = None if is_partial else turn.audio
    
    return TurnContent(
        start=new_start,
        end=new_end,
        text_with_time=new_text_with_time,
        audio=new_audio,
        text=new_text,
    )


def _slice_audio(
    audio: Optional[AudioContent],
    window_start: float,
    window_end: float,
) -> Optional[AudioContent]:
    """切分音频（使用 AudioTensor 进行高效切片）
    
    Args:
        audio: 原始音频
        window_start: 窗口开始时间（秒）
        window_end: 窗口结束时间（秒）
        
    Returns:
        切分后的音频
    """
    if audio is None:
        return None
    
    from pydub import AudioSegment
    from modelbest_audio_dataset.utils.audio_tensor import (
        AudioTensor,
        _audiosegment_to_tensor,
    )
    
    # 转换为 AudioTensor
    if isinstance(audio.audio_buffer, bytes):
        at = AudioTensor.from_bytes(audio.audio_buffer, target_sr=None, mono=False, robust=True)
    elif isinstance(audio.audio_buffer, AudioSegment):
        at = _audiosegment_to_tensor(audio.audio_buffer)
    elif isinstance(audio.audio_buffer, AudioTensor):
        at = audio.audio_buffer
    else:
        logger.warning(f"不支持的音频类型: {type(audio.audio_buffer)}")
        return None
    
    # 使用 AudioTensor.slice 进行高效切片（零拷贝）
    sliced = at.slice(window_start, window_end, unit="sec", copy=False)
    
    # 转换为 bytes（AudioContent 只接受 bytes | AudioSegment）
    sliced_bytes = sliced.to_bytes(format="WAV")
    
    return AudioContent(
        type=audio.type,
        audio_buffer=sliced_bytes,
    )


def _slice_frames(
    frames: Optional[FrameContent],
    fps: float,
    window_start: float,
    window_end: float,
) -> Optional[FrameContent]:
    """切分帧
    
    Args:
        frames: 原始帧
        fps: 帧率
        window_start: 窗口开始时间（秒）
        window_end: 窗口结束时间（秒）
        
    Returns:
        切分后的帧
    """
    if frames is None:
        return None
    
    if isinstance(frames, FrameContent):
        frame_list = frames.frame_list
    elif isinstance(frames, list):
        frame_list = frames
    else:
        logger.warning(f"不支持的帧类型: {type(frames)}")
        return None
    
    if not frame_list:
        return None
    
    # 计算帧索引
    start_idx = int(window_start * fps)
    end_idx = int(window_end * fps)
    
    # 确保不超出范围
    start_idx = max(0, min(start_idx, len(frame_list)))
    end_idx = max(start_idx, min(end_idx, len(frame_list)))
    
    sliced_list = frame_list[start_idx:end_idx]
    
    if not sliced_list:
        return None
    
    if isinstance(frames, FrameContent):
        return FrameContent(
            type=frames.type,
            frame_list=sliced_list,
            fps=frames.fps,  # 保留原始帧率
        )
    else:
        return sliced_list


def _pad_audio_and_frames(
    audio: Optional[AudioContent],
    frames: Optional[Union[FrameContent, List]],
    fps: float,
    padding_seconds: float,
    sample_rate: int = 16000,
) -> Tuple[Optional[AudioContent], Optional[Union[FrameContent, List]]]:
    """对音频和帧进行 padding
    
    Args:
        audio: 原始音频
        frames: 原始帧
        fps: 帧率
        padding_seconds: 需要 padding 的时长（秒）
        sample_rate: 采样率
        
    Returns:
        (padding 后的音频, padding 后的帧)
    """
    new_audio = audio
    new_frames = frames
    
    # 1. 处理音频：拼接静音
    if audio is not None and audio.audio_buffer is not None:
        from modelbest_audio_dataset.utils.audio_tensor import AudioTensor, silence
        
        # 转换为 AudioTensor
        if isinstance(audio.audio_buffer, AudioTensor):
            at = audio.audio_buffer
        elif isinstance(audio.audio_buffer, bytes):
            at = AudioTensor.from_bytes(audio.audio_buffer, target_sr=sample_rate, mono=True)
        else:
            at = None
        
        if at is not None:
            # 拼接静音
            silent_audio = silence(padding_seconds, sample_rate)
            padded_at = at.concat(silent_audio)
            new_audio = AudioContent(type=audio.type, audio_buffer=padded_at)
    
    # 2. 处理帧：复制最后一帧
    if frames is not None:
        if isinstance(frames, FrameContent):
            frame_list = frames.frame_list
        elif isinstance(frames, list):
            frame_list = frames
        else:
            frame_list = None
        
        if frame_list:
            n_pad = int(padding_seconds * fps)
            last_frame = frame_list[-1]
            padded_list = frame_list + [last_frame] * n_pad
            
            if isinstance(frames, FrameContent):
                new_frames = FrameContent(type=frames.type, frame_list=padded_list)
            else:
                new_frames = padded_list
    
    return new_audio, new_frames
