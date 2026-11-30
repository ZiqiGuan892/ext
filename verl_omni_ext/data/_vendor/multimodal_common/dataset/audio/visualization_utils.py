"""
可视化工具：将 MMConvTurnTrainUnit 和 TurnAwareDuplexTrainUnit 转换为 MKV 视频文件
用于调试和验证数据结构是否正确

使用方式：
    通过环境变量 DEBUG_SAVE_VIDEO=1 和 DEBUG_SAVE_VIDEO_PATH=/path/to/dir 启用

MMConvTurnTrainUnit 可视化：
    - user 时候：有画面和音频
    - assistant 时候：只有字幕（黑屏）

TurnAwareDuplexTrainUnit 可视化：
    - 一直有画面和音频
    - ai_turns 时候显示字幕
"""
from __future__ import annotations

import os
import io
import math
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, List, Union, Any, Tuple
from PIL import Image
import base64

# 尝试导入相关类型
try:
    from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
        MMConvTurnTrainUnit, MMConvChatItem, FrameContent, AudioContent, TextContent
    )
    from modelbest_audio_dataset.datasets.shared.train_units.duplex_type import (
        TurnAwareDuplexTrainUnit, TurnContent
    )
except ImportError:
    MMConvTurnTrainUnit = None
    TurnAwareDuplexTrainUnit = None

# 输出视频的目标 fps，通过环境变量配置
# 如果 FrameContent 的原始 fps 大于此值，则进行降采样
DEBUG_VIDEO_OUTPUT_FPS = float(os.environ.get('DEBUG_VIDEO_OUTPUT_FPS', '10.0'))
DEBUG_VIDEO_INPUT_FPS = float(os.environ.get('DEBUG_VIDEO_INPUT_FPS', '10.0'))


def _downsample_frames(frames: List[Image.Image], source_fps: float, target_fps: float) -> Tuple[List[Image.Image], float]:
    """
    对帧列表进行降采样
    
    Args:
        frames: 原始帧列表
        source_fps: 原始帧率
        target_fps: 目标帧率
    
    Returns:
        (降采样后的帧列表, 实际使用的 fps)
    """
    if source_fps <= target_fps or source_fps <= 0 or target_fps <= 0:
        # 不需要降采样
        return frames, source_fps
    
    # 计算采样间隔（每隔多少帧取一帧）
    ratio = source_fps / target_fps
    
    # 生成降采样后的帧
    sampled_frames = []
    for i in range(len(frames)):
        # 使用浮点索引判断是否选取该帧
        if i == 0 or int(i / ratio) > int((i - 1) / ratio):
            sampled_frames.append(frames[i])
    
    return sampled_frames, target_fps


def _get_frame_content_fps(frame_content: Any) -> float:
    """
    从 FrameContent 获取原始 fps
    
    Args:
        frame_content: FrameContent 实例或帧列表
    
    Returns:
        帧率，默认返回 10.0
    """
    if frame_content is None:
        return DEBUG_VIDEO_INPUT_FPS
    
    if isinstance(frame_content, FrameContent):
        return frame_content.fps if frame_content.fps > 0 else DEBUG_VIDEO_INPUT_FPS
    
    # 如果是其他类型，尝试获取 fps 属性
    if hasattr(frame_content, 'fps'):
        fps = getattr(frame_content, 'fps')
        return fps if fps > 0 else DEBUG_VIDEO_INPUT_FPS
    
    return DEBUG_VIDEO_INPUT_FPS


def _convert_audio_to_bytes(audio_data: Any) -> Optional[bytes]:
    """将音频数据转换为 bytes"""
    if audio_data is None:
        return None
    if isinstance(audio_data, bytes):
        return audio_data
    try:
        from pydub import AudioSegment
        if isinstance(audio_data, AudioSegment):
            audio_io = io.BytesIO()
            audio_data.export(audio_io, format='wav')
            return audio_io.getvalue()
    except Exception:
        pass
    return None


def _decode_frame(frame_data: Any) -> Optional[Image.Image]:
    """将帧数据解码为 PIL Image"""
    if frame_data is None:
        return None
    if isinstance(frame_data, dict):
        frame_data = frame_data['frame']
    if isinstance(frame_data, Image.Image):
        return frame_data
    if isinstance(frame_data, str):
        # base64 编码的图片
        try:
            img_bytes = base64.b64decode(frame_data)
            return Image.open(io.BytesIO(img_bytes))
        except Exception:
            return None
    if isinstance(frame_data, bytes):
        try:
            return Image.open(io.BytesIO(frame_data))
        except Exception:
            return None
    return None


def _create_black_frame(width: int = 640, height: int = 480) -> Image.Image:
    """创建黑色帧"""
    return Image.new('RGB', (width, height), (0, 0, 0))


def _save_frames_as_video(
    frames: List[Image.Image], 
    output_path: str, 
    fps: float = 10.0
) -> bool:
    """将帧列表保存为视频文件（无音频）"""
    if not frames:
        return False
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # 保存所有帧为图片
        for i, frame in enumerate(frames):
            frame_path = os.path.join(tmpdir, f"frame_{i:06d}.png")
            frame.save(frame_path)
        
        # 使用 ffmpeg 合成视频
        pattern = os.path.join(tmpdir, "frame_%06d.png")
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", pattern,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            output_path
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"ffmpeg error: {e.stderr.decode()}")
            return False


def _generate_srt_subtitles(
    subtitles: List[dict],
    output_path: str
) -> None:
    """
    生成 SRT 字幕文件
    
    subtitles: List[{'start': float, 'end': float, 'text': str, 'role': str}]
    """
    def format_time(seconds: float) -> str:
        """将秒数转换为 SRT 时间格式 HH:MM:SS,mmm"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    lines = []
    for i, sub in enumerate(subtitles, 1):
        start = format_time(sub['start'])
        end = format_time(sub['end'])
        role = "[AI] " if sub.get('role') == 'assistant' else "[User] "
        text = role + sub['text']
        lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def visualize_mmconv_to_mkv(
    unit: 'MMConvTurnTrainUnit',
    output_path: str,
    output_fps: float = None
) -> bool:
    """
    将 MMConvTurnTrainUnit 可视化为 MKV 文件
    
    - user 时候：有画面和音频
    - assistant 时候：只有字幕（黑屏）
    
    Args:
        unit: MMConvTurnTrainUnit 实例
        output_path: 输出 MKV 文件路径
        output_fps: 输出视频帧率，默认从环境变量 DEBUG_VIDEO_OUTPUT_FPS 获取
                   如果 FrameContent 的原始 fps 大于此值，则进行降采样
    
    Returns:
        是否成功
    """
    if unit is None or not unit.conversations:
        return False
    
    # 使用环境变量或参数指定的目标 fps
    target_fps = output_fps if output_fps is not None else DEBUG_VIDEO_OUTPUT_FPS
    
    # 获取原始 fps（从第一个 FrameContent 获取）
    source_fps = DEBUG_VIDEO_INPUT_FPS
    for conv in unit.conversations:
        for content in conv.content:
            if isinstance(content, FrameContent) and content.frame_list:
                source_fps = _get_frame_content_fps(content)
                break
        if source_fps != DEBUG_VIDEO_INPUT_FPS:
            break
    
    # 确定实际使用的 fps（降采样后的）
    actual_fps = min(source_fps, target_fps) if source_fps > 0 else target_fps
    
    duration = unit.duration
    total_frames = int(math.ceil(duration * actual_fps))
    
    # 收集所有帧和音频
    all_frames: List[Image.Image] = []
    all_audio_segments: List[tuple] = []  # (start, end, audio_bytes)
    subtitles: List[dict] = []
    
    # 先获取第一帧的尺寸作为参考
    ref_width, ref_height = 640, 480
    for conv in unit.conversations:
        for content in conv.content:
            if isinstance(content, FrameContent) and content.frame_list:
                first_frame = _decode_frame(content.frame_list[0])
                if first_frame:
                    ref_width, ref_height = first_frame.size
                    break
        if ref_width != 640:
            break
    
    # 降低分辨率到长边 448（可通过环境变量 DEBUG_VIDEO_MAX_SIZE 配置）
    max_size = int(os.environ.get('DEBUG_VIDEO_MAX_SIZE', '448'))
    if max(ref_width, ref_height) > max_size:
        scale = max_size / max(ref_width, ref_height)
        ref_width = int(ref_width * scale)
        ref_height = int(ref_height * scale)
        # 确保宽高是偶数（ffmpeg 要求）
        ref_width = ref_width - (ref_width % 2)
        ref_height = ref_height - (ref_height % 2)
    
    # 初始化全部为黑帧
    for _ in range(total_frames):
        all_frames.append(_create_black_frame(ref_width, ref_height))
    
    # 处理每个对话轮次
    for conv in unit.conversations:
        start_time = conv.start
        end_time = conv.end
        
        if conv.role == 'user':
            # user 轮次：填充帧和音频
            for content in conv.content:
                if isinstance(content, FrameContent) and content.frame_list:
                    # 获取该 FrameContent 的原始 fps
                    content_source_fps = _get_frame_content_fps(content)
                    
                    # 解码所有帧
                    decoded_frames = []
                    for frame_data in content.frame_list:
                        decoded = _decode_frame(frame_data)
                        if decoded:
                            decoded_frames.append(decoded.resize((ref_width, ref_height)))
                    
                    # 降采样帧
                    sampled_frames, _ = _downsample_frames(decoded_frames, content_source_fps, actual_fps)
                    
                    # 填充到 all_frames
                    start_idx = int(start_time * actual_fps)
                    for i, frame in enumerate(sampled_frames):
                        frame_idx = start_idx + i
                        if 0 <= frame_idx < len(all_frames):
                            all_frames[frame_idx] = frame
                
                elif isinstance(content, AudioContent) and content.audio_buffer:
                    audio_bytes = _convert_audio_to_bytes(content.audio_buffer)
                    if audio_bytes:
                        all_audio_segments.append((start_time, end_time, audio_bytes))
        
        elif conv.role == 'assistant':
            # assistant 轮次：只收集字幕
            for content in conv.content:
                if isinstance(content, TextContent) and content.text:
                    subtitles.append({
                        'start': start_time,
                        'end': end_time,
                        'text': content.text,
                        'role': 'assistant'
                    })
    
    # 合成视频
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, "video.mp4")
        audio_path = os.path.join(tmpdir, "audio.wav")
        subtitle_path = os.path.join(tmpdir, "subtitles.srt")
        
        # 1. 保存视频
        if not _save_frames_as_video(all_frames, video_path, actual_fps):
            print("Failed to create video")
            return False
        
        # 2. 合并音频片段
        if all_audio_segments:
            _merge_audio_segments(all_audio_segments, audio_path, duration)
        
        # 3. 生成字幕
        if subtitles:
            _generate_srt_subtitles(subtitles, subtitle_path)
        
        # 4. 使用 ffmpeg 合并所有内容
        cmd = ["ffmpeg", "-y", "-i", video_path]
        
        if all_audio_segments and os.path.exists(audio_path):
            cmd.extend(["-i", audio_path])
        
        filter_complex = []
        if subtitles and os.path.exists(subtitle_path):
            filter_complex.append(f"subtitles={subtitle_path}")
        
        if filter_complex:
            cmd.extend(["-vf", ",".join(filter_complex)])
        
        if all_audio_segments and os.path.exists(audio_path):
            cmd.extend(["-c:a", "aac"])
        
        cmd.extend(["-c:v", "libx264", output_path])
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            # 同时保存 SRT 文件到输出目录
            if subtitles and os.path.exists(subtitle_path):
                import shutil
                srt_output = output_path.rsplit('.', 1)[0] + '.srt'
                shutil.copy(subtitle_path, srt_output)
            print(f"Saved visualization to: {output_path}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"ffmpeg merge error: {e.stderr.decode()}")
            return False


def _merge_audio_segments(
    segments: List[tuple],
    output_path: str,
    total_duration: float
) -> bool:
    """
    合并多个音频片段到指定时间位置
    
    segments: List[(start_time, end_time, audio_bytes)]
    """
    from pydub import AudioSegment
    
    # 创建静音基底
    result = AudioSegment.silent(duration=int(total_duration * 1000), frame_rate=16000)
    
    for start_time, end_time, audio_bytes in segments:
        try:
            # 将 bytes 转换为 AudioSegment
            audio_io = io.BytesIO(audio_bytes)
            segment = AudioSegment.from_file(audio_io)
            
            # 叠加到对应位置
            position_ms = int(start_time * 1000)
            result = result.overlay(segment, position=position_ms)
        except Exception as e:
            print(f"Warning: Failed to merge audio segment at {start_time}s: {e}")
    
    # 导出
    result.export(output_path, format="wav")
    return True


def _build_ai_audio_track(ai_turns: List[Any], total_duration: float, sample_rate: int = 16000) -> Optional[bytes]:
    """
    将 AI turns 的音频拼接成一个完整的音轨
    
    根据每个 turn 的 start/end 时间，在正确位置放置音频，中间用静音填充
    
    Args:
        ai_turns: AI turn 列表，每个 turn 有 start, end, audio 字段
        total_duration: 总时长（秒）
        sample_rate: 采样率
    
    Returns:
        拼接后的音频 bytes (wav 格式)，如果没有 AI 音频则返回 None
    """
    if not ai_turns:
        return None
    
    try:
        from pydub import AudioSegment
    except ImportError:
        print("pydub not installed, cannot build AI audio track")
        return None
    
    # 创建总时长的静音音轨
    total_ms = int(total_duration * 1000)
    ai_track = AudioSegment.silent(duration=total_ms, frame_rate=sample_rate)
    
    has_audio = False
    for turn in ai_turns:
        # 获取 turn 的音频
        turn_audio_bytes = None
        if hasattr(turn, 'audio') and turn.audio is not None:
            if isinstance(turn.audio, AudioContent):
                turn_audio_bytes = _convert_audio_to_bytes(turn.audio.audio_buffer)
            else:
                turn_audio_bytes = _convert_audio_to_bytes(turn.audio)
        
        if turn_audio_bytes is None:
            continue
        
        # 解码 turn 音频
        try:
            turn_segment = AudioSegment.from_file(io.BytesIO(turn_audio_bytes))
        except Exception as e:
            print(f"Failed to decode turn audio: {e}")
            continue
        
        # 计算放置位置（毫秒）
        start_ms = int(turn.start * 1000)
        
        # 确保不超出范围
        if start_ms >= total_ms:
            continue
        
        # 在对应位置叠加（overlay）AI 音频
        ai_track = ai_track.overlay(turn_segment, position=start_ms)
        has_audio = True
    
    if not has_audio:
        return None
    
    # 导出为 wav bytes
    audio_io = io.BytesIO()
    ai_track.export(audio_io, format='wav')
    return audio_io.getvalue()


def _merge_stereo_audio(left_audio_bytes: bytes, right_audio_bytes: bytes, output_path: str) -> bool:
    """
    将两个单声道音频合并为双声道（左声道 + 右声道）
    
    Args:
        left_audio_bytes: 左声道音频 (raw_audio)
        right_audio_bytes: 右声道音频 (AI audio)
        output_path: 输出文件路径
    
    Returns:
        是否成功
    """
    try:
        from pydub import AudioSegment
    except ImportError:
        print("pydub not installed")
        return False
    
    try:
        left = AudioSegment.from_file(io.BytesIO(left_audio_bytes))
        right = AudioSegment.from_file(io.BytesIO(right_audio_bytes))
        
        # 确保两个音轨长度一致（毫秒级）
        max_len = max(len(left), len(right))
        if len(left) < max_len:
            left = left + AudioSegment.silent(duration=max_len - len(left), frame_rate=left.frame_rate)
        if len(right) < max_len:
            right = right + AudioSegment.silent(duration=max_len - len(right), frame_rate=right.frame_rate)
        
        # 确保都是单声道
        left = left.set_channels(1)
        right = right.set_channels(1)
        
        # 确保采样点数完全相同（pydub 的 from_mono_audiosegments 要求严格相等）
        # 获取原始采样数据
        left_samples = left.get_array_of_samples()
        right_samples = right.get_array_of_samples()
        
        # 对齐采样点数
        min_samples = min(len(left_samples), len(right_samples))
        if len(left_samples) != len(right_samples):
            # 截断到相同长度
            left = left[:int(min_samples / left.frame_rate * 1000)]
            right = right[:int(min_samples / right.frame_rate * 1000)]
        
        # 合并为双声道
        stereo = AudioSegment.from_mono_audiosegments(left, right)
        
        stereo.export(output_path, format='wav')
        return True
    except Exception as e:
        print(f"Failed to merge stereo audio: {e}")
        return False


def visualize_turn_aware_duplex_to_mkv(
    unit: 'TurnAwareDuplexTrainUnit',
    output_path: str,
    output_fps: float = None,
    input_frame: 'FrameContent' = None
) -> bool:
    """
    将 TurnAwareDuplexTrainUnit 可视化为 MKV 文件
    
    - 一直有画面和音频
    - 音频为双声道：左声道 raw_audio（用户），右声道 AI 音频
    - ai_turns 字幕单独保存为 SRT 文件（不烧录到视频）
    
    Args:
        unit: TurnAwareDuplexTrainUnit 实例
        output_path: 输出 MKV 文件路径
        output_fps: 输出视频帧率，默认从环境变量 DEBUG_VIDEO_OUTPUT_FPS 获取
                   如果 FrameContent 的原始 fps 大于此值，则进行降采样
        input_frame: 可选，实际采样后的帧（如果提供则使用它，而不是 unit.raw_frame）
    
    Returns:
        是否成功
    """
    if unit is None:
        return False
    
    # 选择使用的帧：优先使用 input_frame（实际采样的帧），否则使用 unit.raw_frame
    frame_source = input_frame if input_frame is not None else unit.raw_frame
        
    # 获取原始 fps（从帧源获取）
    source_fps = _get_frame_content_fps(frame_source)
    
    # 检查是否有 stack pattern（有 stack 时不降采样，避免丢失 stack 帧）
    has_stack = False
    if input_frame is not None and hasattr(input_frame, 'stack_pattern') and input_frame.stack_pattern:
        has_stack = any(x > 1 for x in input_frame.stack_pattern)
    
    # 使用环境变量或参数指定的目标 fps
    target_fps = output_fps if output_fps is not None else DEBUG_VIDEO_OUTPUT_FPS
    if DEBUG_VIDEO_OUTPUT_FPS != 10:
        target_fps = DEBUG_VIDEO_OUTPUT_FPS
        print(f"DEBUG_VIDEO_OUTPUT_FPS: {DEBUG_VIDEO_OUTPUT_FPS}")
    
    # 确定实际使用的 fps（有 stack 时不降采样）
    if has_stack:
        actual_fps = source_fps
        print(f"[DEBUG] 检测到 stack pattern {input_frame.stack_pattern}，保持原始 fps={source_fps}，不降采样")
    else:
        actual_fps = min(source_fps, target_fps) if source_fps > 0 else target_fps
    
    duration = unit.duration
    
    # 1. 获取帧列表
    frames = []
    if frame_source is not None:
        if isinstance(frame_source, FrameContent):
            frame_list = frame_source.frame_list
        else:
            frame_list = frame_source
        
        for frame_data in frame_list:
            decoded = _decode_frame(frame_data)
            if decoded:
                frames.append(decoded)
    
    if not frames:
        print("No frames found in TurnAwareDuplexTrainUnit")
        return False
    
    ref_width, ref_height = frames[0].size
    
    # 调试：打印帧尺寸信息（检查是否有 stack）
    unique_sizes = set((f.size[0], f.size[1]) for f in frames)
    if len(unique_sizes) > 1:
        print(f"[DEBUG] 视频帧有多种尺寸（可能包含 stack）: {unique_sizes}")
    else:
        print(f"[DEBUG] 视频帧尺寸统一: {unique_sizes}, 共 {len(frames)} 帧, source_fps={source_fps}")
    
    # 降采样帧
    frames, actual_fps = _downsample_frames(frames, source_fps, actual_fps)
    
    # 2. 获取 raw_audio（左声道：用户音频）
    raw_audio_bytes = None
    if unit.raw_audio is not None:
        if isinstance(unit.raw_audio, AudioContent):
            raw_audio_bytes = _convert_audio_to_bytes(unit.raw_audio.audio_buffer)
        else:
            raw_audio_bytes = _convert_audio_to_bytes(unit.raw_audio)
    
    # 3. 构建 AI 音轨（右声道：AI 音频）
    ai_audio_bytes = None
    if unit.ai_turns:
        ai_audio_bytes = _build_ai_audio_track(unit.ai_turns, duration)
    
    # 4. 收集 AI turns 字幕
    subtitles = []
    if unit.ai_turns:
        for turn in unit.ai_turns:
            if turn.text:
                subtitles.append({
                    'start': turn.start,
                    'end': turn.end,
                    'text': turn.text,
                    'role': 'assistant'
                })
    
    # 5. 合成视频
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, "video.mp4")
        audio_path = os.path.join(tmpdir, "audio.wav")
        subtitle_path = os.path.join(tmpdir, "subtitles.srt")
        
        # 保存视频
        if not _save_frames_as_video(frames, video_path, actual_fps):
            print("Failed to create video")
            return False
        
        # 保存音频（双声道或单声道）
        has_audio = False
        if raw_audio_bytes and ai_audio_bytes:
            # 双声道：左声道 raw_audio，右声道 AI audio
            if _merge_stereo_audio(raw_audio_bytes, ai_audio_bytes, audio_path):
                has_audio = True
                print("Created stereo audio: left=raw_audio, right=ai_audio")
        elif raw_audio_bytes:
            # 只有 raw_audio，单声道
            with open(audio_path, 'wb') as f:
                f.write(raw_audio_bytes)
            has_audio = True
        elif ai_audio_bytes:
            # 只有 AI audio，单声道
            with open(audio_path, 'wb') as f:
                f.write(ai_audio_bytes)
            has_audio = True
        
        # 生成字幕
        if subtitles:
            _generate_srt_subtitles(subtitles, subtitle_path)
        
        # 使用 ffmpeg 合并（不烧录字幕，字幕单独保存为 SRT 文件）
        cmd = ["ffmpeg", "-y", "-i", video_path]
        
        if has_audio and os.path.exists(audio_path):
            cmd.extend(["-i", audio_path])
            cmd.extend(["-c:a", "aac"])
        
        cmd.extend(["-c:v", "libx264", output_path])
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            # 同时保存 SRT 文件到输出目录
            if subtitles and os.path.exists(subtitle_path):
                import shutil
                srt_output = output_path.rsplit('.', 1)[0] + '.srt'
                shutil.copy(subtitle_path, srt_output)
            print(f"Saved visualization to: {output_path}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"ffmpeg merge error: {e.stderr.decode()}")
            return False


def _generate_chunked_srt(ai_turns: List[Any], output_path: str, chunk_duration: float = 2.0) -> bool:
    """
    生成按固定时长切分的 SRT 字幕文件
    
    根据 text_with_time 中的每个字的时间戳，将字幕切分成每 chunk_duration 秒一段
    
    Args:
        ai_turns: AI turn 列表
        output_path: 输出 SRT 文件路径
        chunk_duration: 每段字幕的时长（秒），默认 2s
    
    Returns:
        是否成功
    """
    if not ai_turns:
        return False
    
    # 收集所有带时间戳的文字
    all_words = []  # [(start_time, end_time, text), ...]
    
    for turn in ai_turns:
        if hasattr(turn, 'text_with_time') and turn.text_with_time is not None:
            twt = turn.text_with_time
            if hasattr(twt, 'text_with_time') and twt.text_with_time:
                for word in twt.text_with_time:
                    if hasattr(word, 'start') and hasattr(word, 'end') and hasattr(word, 'text'):
                        # 使用 get_text() 来包含前缀标点（如空格）
                        text = word.get_text() if hasattr(word, 'get_text') else word.text
                        all_words.append((word.start, word.end, text))
        elif hasattr(turn, 'text') and turn.text:
            # 如果没有 text_with_time，使用 turn 级别的时间
            all_words.append((turn.start, turn.end, turn.text))
    
    if not all_words:
        return False
    
    # 按 chunk_duration 切分
    subtitles = []
    if all_words:
        # 按时间排序
        all_words.sort(key=lambda x: x[0])
        
        current_chunk_start = all_words[0][0]
        current_chunk_end = current_chunk_start + chunk_duration
        current_chunk_texts = []
        
        for start, end, text in all_words:
            if start < current_chunk_end:
                # 还在当前 chunk 内
                current_chunk_texts.append(text)
            else:
                # 保存当前 chunk
                if current_chunk_texts:
                    subtitles.append({
                        'start': current_chunk_start,
                        'end': min(current_chunk_end, end),
                        'text': ''.join(current_chunk_texts),
                        'role': 'assistant'
                    })
                # 开始新 chunk
                current_chunk_start = start
                current_chunk_end = start + chunk_duration
                current_chunk_texts = [text]
        
        # 保存最后一个 chunk
        if current_chunk_texts:
            last_end = all_words[-1][1] if all_words else current_chunk_end
            subtitles.append({
                'start': current_chunk_start,
                'end': last_end,
                'text': ''.join(current_chunk_texts),
                'role': 'assistant'
            })
    
    # 生成 SRT
    _generate_srt_subtitles(subtitles, output_path)
    return True


def save_turn_aware_duplex_to_folder(
    unit: 'TurnAwareDuplexTrainUnit',
    output_dir: str,
    chunk_duration: float = 2.0,
    fps: float = 10.0,
    sample_idx: Any = None,
    video_path: str = None,
    dataset_name: str = None,
    input_frame: 'FrameContent' = None
) -> bool:
    """
    将 TurnAwareDuplexTrainUnit 保存到文件夹
    
    输出结构：
        output_dir/
        ├── video.mkv               # 视频（双声道：左=用户，右=AI）
        ├── raw_audio.wav           # 用户原始音频
        ├── ai_audio.wav            # AI 音频（拼接后）
        ├── subtitles.srt           # 按 chunk_duration 切分的字幕
        ├── metadata.json           # 元信息（sys_prompt_text, prefix_query 等）
        ├── ref_audio.wav           # 参考音频（如果有）
        └── ref_frames/             # 参考帧（如果有）
            ├── frame_0000.jpg
            └── ...
    
    Args:
        unit: TurnAwareDuplexTrainUnit 实例
        output_dir: 输出文件夹路径
        chunk_duration: 字幕切分时长（秒），默认 2s
        fps: 视频帧率，默认 10.0
        sample_idx: 样本索引（可选）
        video_path: 原始视频路径（可选）
        dataset_name: 数据集名称（可选）
        input_frame: 实际采样后的帧，如果提供则用于生成视频（可选）
    
    Returns:
        是否成功
    """
    import json
    
    if unit is None:
        return False
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 保存 raw_audio
    if unit.raw_audio is not None:
        raw_audio_bytes = None
        if isinstance(unit.raw_audio, AudioContent):
            raw_audio_bytes = _convert_audio_to_bytes(unit.raw_audio.audio_buffer)
        else:
            raw_audio_bytes = _convert_audio_to_bytes(unit.raw_audio)
        
        if raw_audio_bytes:
            raw_audio_path = os.path.join(output_dir, "raw_audio.wav")
            with open(raw_audio_path, 'wb') as f:
                f.write(raw_audio_bytes)
            print(f"  Saved: raw_audio.wav")
    
    # 2. 保存 AI 音频（拼接后的全长）
    if unit.ai_turns:
        ai_audio_bytes = _build_ai_audio_track(unit.ai_turns, unit.duration)
        if ai_audio_bytes:
            ai_audio_path = os.path.join(output_dir, "ai_audio.wav")
            with open(ai_audio_path, 'wb') as f:
                f.write(ai_audio_bytes)
            print(f"  Saved: ai_audio.wav")
    
    # 3. 保存字幕（按 chunk_duration 切分）
    if unit.ai_turns:
        subtitle_path = os.path.join(output_dir, "subtitles.srt")
        if _generate_chunked_srt(unit.ai_turns, subtitle_path, chunk_duration):
            print(f"  Saved: subtitles.srt (chunked by {chunk_duration}s)")
    
    # 4. 保存 metadata（sys_prompt_text, prefix_query 等）
    metadata = {}
    
    # 添加 sample_idx、video_path 和 dataset_name（调试追溯用）
    if sample_idx is not None:
        metadata['sample_idx'] = str(sample_idx)
    
    if dataset_name is not None:
        metadata['dataset_name'] = dataset_name
    
    # 优先使用传入的 video_path，否则使用 unit 的 video_path
    source_video_path = video_path if video_path is not None else getattr(unit, 'video_path', None)
    if source_video_path:
        metadata['source_video_path'] = source_video_path
    
    if unit.sys_prompt_text:
        metadata['sys_prompt_text'] = unit.sys_prompt_text
    
    if unit.prefix_query:
        metadata['prefix_query'] = unit.prefix_query
    
    # 添加基本信息
    metadata['duration'] = unit.duration
    metadata['has_video'] = unit.has_video
    metadata['has_audio'] = unit.has_audio
    metadata['has_ai_audio'] = unit.has_ai_audio if hasattr(unit, 'has_ai_audio') else True
    metadata['is_truncated'] = unit.is_truncated if hasattr(unit, 'is_truncated') else False
    metadata['ai_turns_count'] = len(unit.ai_turns) if unit.ai_turns else 0
    
    # 保存 input_frame 的 fps（vision_token_rate）和 stack_pattern
    if input_frame is not None:
        input_fps = _get_frame_content_fps(input_frame)
        metadata['vision_token_rate'] = int(input_fps) if input_fps == int(input_fps) else input_fps
        # 保存 stack_pattern
        if hasattr(input_frame, 'stack_pattern') and input_frame.stack_pattern is not None:
            metadata['stack_pattern'] = input_frame.stack_pattern
    
    # 保存 ai_turns 的文本和时间信息
    if unit.ai_turns:
        turns_info = []
        for i, turn in enumerate(unit.ai_turns):
            turn_info = {
                'index': i,
                'start': turn.start,
                'end': turn.end,
                'text': turn.text if hasattr(turn, 'text') else ''
            }
            # 如果有 text_with_time，保存详细信息
            if hasattr(turn, 'text_with_time') and turn.text_with_time is not None:
                twt = turn.text_with_time
                if hasattr(twt, 'text_with_time') and twt.text_with_time:
                    turn_info['words'] = [
                        {'start': w.start, 'end': w.end, 'text': w.text}
                        for w in twt.text_with_time
                        if hasattr(w, 'start') and hasattr(w, 'end') and hasattr(w, 'text')
                    ]
            turns_info.append(turn_info)
        metadata['ai_turns'] = turns_info
    
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"  Saved: metadata.json")
    
    # 5. 保存 ref_audio（参考音频）
    if unit.ref_audio is not None:
        ref_audio_bytes = None
        if isinstance(unit.ref_audio, AudioContent):
            ref_audio_bytes = _convert_audio_to_bytes(unit.ref_audio.audio_buffer)
        else:
            ref_audio_bytes = _convert_audio_to_bytes(unit.ref_audio)
        
        if ref_audio_bytes:
            ref_audio_path = os.path.join(output_dir, "ref_audio.wav")
            with open(ref_audio_path, 'wb') as f:
                f.write(ref_audio_bytes)
            print(f"  Saved: ref_audio.wav")
    
    # 6. 保存 ref_frame（参考帧）
    if unit.ref_frame is not None:
        ref_frames_dir = os.path.join(output_dir, "ref_frames")
        os.makedirs(ref_frames_dir, exist_ok=True)
        
        frame_list = None
        if isinstance(unit.ref_frame, FrameContent):
            frame_list = unit.ref_frame.frame_list
        else:
            frame_list = unit.ref_frame
        
        if frame_list:
            for i, frame_data in enumerate(frame_list):
                decoded = _decode_frame(frame_data)
                if decoded:
                    frame_path = os.path.join(ref_frames_dir, f"frame_{i:04d}.jpg")
                    decoded.save(frame_path, 'JPEG')
            print(f"  Saved: ref_frames/ ({len(frame_list)} frames)")
    
    # 7. 生成 MKV 视频（双声道：左=用户，右=AI）
    # 如果提供了 input_frame，使用它（实际采样的帧）；否则使用 unit.raw_frame
    mkv_path = os.path.join(output_dir, "video.mkv")
    if visualize_turn_aware_duplex_to_mkv(unit, mkv_path, output_fps=fps, input_frame=input_frame):
        print(f"  Saved: video.mkv")
    
    print(f"Saved TurnAwareDuplexTrainUnit to: {output_dir}")
    return True


def debug_save_turn_aware_duplex_folder(unit: 'TurnAwareDuplexTrainUnit', sample_idx: Any = None) -> None:
    """
    调试用：保存 TurnAwareDuplexTrainUnit 到文件夹
    
    启用方式：
        export DEBUG_SAVE_VIDEO=1
        export DEBUG_SAVE_VIDEO_PATH=/path/to/save
    """
    global _debug_counter
    if not DEBUG_SAVE_VIDEO:
        return
    
    folder_name = f"duplex_{sample_idx}_{_debug_counter}"
    output_dir = os.path.join(DEBUG_SAVE_VIDEO_PATH, folder_name)
    _debug_counter += 1
    
    save_turn_aware_duplex_to_folder(unit, output_dir)


# ============================================================
# 环境变量控制的调试保存功能
# ============================================================

DEBUG_SAVE_VIDEO = os.environ.get('DEBUG_SAVE_VIDEO', '0') == '1'
DEBUG_SAVE_VIDEO_PATH = os.environ.get('DEBUG_SAVE_VIDEO_PATH', '/tmp/debug_videos')
_debug_counter = 0


def debug_save_mmconv(unit: 'MMConvTurnTrainUnit', sample_idx: Any = None) -> None:
    """
    调试用：保存 MMConvTurnTrainUnit 为视频
    
    启用方式：
        export DEBUG_SAVE_VIDEO=1
        export DEBUG_SAVE_VIDEO_PATH=/path/to/save
    """
    global _debug_counter
    if not DEBUG_SAVE_VIDEO:
        return
    
    os.makedirs(DEBUG_SAVE_VIDEO_PATH, exist_ok=True)
    filename = f"mmconv_{sample_idx}_{_debug_counter}.mkv"
    output_path = os.path.join(DEBUG_SAVE_VIDEO_PATH, filename)
    _debug_counter += 1
    
    visualize_mmconv_to_mkv(unit, output_path)


def debug_save_turn_aware_duplex(unit: 'TurnAwareDuplexTrainUnit', sample_idx: Any = None) -> None:
    """
    调试用：保存 TurnAwareDuplexTrainUnit 为视频
    
    启用方式：
        export DEBUG_SAVE_VIDEO=1
        export DEBUG_SAVE_VIDEO_PATH=/path/to/save
    """
    global _debug_counter
    if not DEBUG_SAVE_VIDEO:
        return
    
    os.makedirs(DEBUG_SAVE_VIDEO_PATH, exist_ok=True)
    filename = f"duplex_{sample_idx}_{_debug_counter}.mkv"
    output_path = os.path.join(DEBUG_SAVE_VIDEO_PATH, filename)
    _debug_counter += 1
    
    visualize_turn_aware_duplex_to_mkv(unit, output_path)


_packer_debug_counter = 0

def visualize_packer_convs(
    final_convs: List[dict],
    sample_idx,
    output_dir: str = None
) -> bool:
    """
    可视化 packer 处理后的 final_convs（dict 列表）
    
    Args:
        final_convs: 对话列表，每个元素是 dict 格式
        sample_idx: 样本索引
        output_dir: 输出目录，默认从 DEBUG_VISUALIZE_OUTPUT_DIR 环境变量获取
    
    Returns:
        是否成功
    """
    if not final_convs:
        return False
    
    try:
        from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
            MMConvTurnTrainUnit, MMConvChatItem, FrameContent, AudioContent, TextContent
        )
        
        # 转换 final_convs 为 MMConvTurnTrainUnit
        mm_conversations = []
        total_duration = 0.0
        
        for conv in final_convs:
            role = conv.get('role', 'user')
            content_list = conv.get('content', [])
            start = conv.get('start', 0.0)
            end = conv.get('end', 0.0)
            total_duration = max(total_duration, end)
            
            # 解析 content
            mm_content = []
            for entry in content_list:
                if isinstance(entry, dict):
                    entry_type = entry.get('type', '')
                    if entry_type == 'frame_list':
                        frame_list = entry.get('frame_list', [])
                        fps = 1.0 / entry['step_sec']
                        mm_content.append(FrameContent(
                            type='frame_list',
                            frame_list=frame_list,
                            fps=fps
                        ))
                    elif entry_type == 'audio':
                        mm_content.append(AudioContent(**entry))
                    elif entry_type in ('text', 'text_with_time'):
                        mm_content.append(TextContent(**entry))
            
            if mm_content:
                mm_conversations.append(MMConvChatItem(
                    role=role,
                    start=start,
                    end=end,
                    content=mm_content
                ))
        
        if not mm_conversations:
            return False
        
        unit = MMConvTurnTrainUnit(
            conversations=mm_conversations,
            duration=total_duration,
            unit_idx=0
        )
        
        # 确定输出路径
        out_dir = output_dir or os.environ.get('DEBUG_VISUALIZE_OUTPUT_DIR', '/tmp/packer_debug')
        os.makedirs(out_dir, exist_ok=True)
        
        global _packer_debug_counter
        dataset_name = sample_idx["dataset_info_name"]
        output_path = os.path.join(out_dir, f"packer_{dataset_name}_{_packer_debug_counter}.mkv")
        _packer_debug_counter += 1
        
        return visualize_mmconv_to_mkv(unit, output_path)
        
    except Exception as e:
        print(f"Error visualizing packer convs: {e}")
        return False
