"""
辅助函数模块 - 用于 iter_EnvUserAi_singleturn 的辅助函数
从 /home/cuijunbo/lib/o_d_pipe/o_d_Pipe/utils/converter/duplex_single_turn.py 适配而来
"""
from __future__ import annotations

import os
import logging
logger = logging.getLogger(__name__)
if os.environ.get("MB_ITERATOR_QUIET", "0") == "1":
    logger.setLevel(logging.ERROR)
elif os.environ.get("MB_ITERATOR_DEBUG", "0") == "1":
    logger.setLevel(logging.DEBUG)
import math
import random
import numpy as np
import json
import librosa
from scipy.signal import lfilter
from typing import Union, Optional, List, Tuple, Literal, Dict, Any
from pydantic import BaseModel, field_validator
from modelbest_audio_dataset.modelbest_sdk_toolkits import Audio, Content, DocType, Messages
from modelbest_audio_dataset.utils.audio_tensor import load_audio_bytes, AudioTensor
from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
    TextWithTime,
    TextWithTimeContent,
    AudioContent,
    FrameContent
)
from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode
from modelbest_audio_dataset.datasets.shared.train_units.duplex_type import TurnAwareDuplexTrainUnit, TurnContent

# 简单调试开关
DEBUG_ENABLED = os.environ.get('MB_VIDEO_DEBUG') is not None


# ========== 以下类完全从 o_d_Pipe.datasets.base_dataset 复制 ==========

class timestamp(BaseModel):
    '''
    时间戳格式: 00:00:00.00 - 00:00:00.00 (时:分:秒.毫秒)
    '''
    type: Literal['timestamp'] = 'timestamp'
    start_time_code: str  # 格式: 00:00:00.00
    end_time_code: str    # 格式: 00:00:00.00


class text_with_time(BaseModel):
    text: str
    start: float
    end: float
    prefix_punc: str = ''
    suffix_punc: str = ''

    def get_text(self):
        return f"{self.prefix_punc}{self.text}{self.suffix_punc}"


class textcontent(BaseModel):
    type: Literal['text'] = 'text'
    text: str
    twt: Optional[List[text_with_time]] = None  # 可选的时间戳信息


class videocontent(BaseModel):
    type: Literal['video'] = 'video'
    video_path: str
    clip_start: Optional[float] = None
    clip_end: Optional[float] = None


class audiocontent(BaseModel):
    type: Literal['audio'] = 'audio'
    audio_bytes: Optional[bytes] = None
    
    @field_validator('audio_bytes')
    @classmethod
    def check_audio_16k(cls, v: Optional[bytes]) -> Optional[bytes]:
        """检查音频是否是 16kHz 单声道，允许为 None"""
        if v is None:
            return v
        
        # 检查是否是 WAV 格式并获取采样率和声道数
        try:
            import wave
            import io
            
            with io.BytesIO(v) as audio_io:
                with wave.open(audio_io, 'rb') as wav_file:
                    sample_rate = wav_file.getframerate()
                    channels = wav_file.getnchannels()
                    
                    if sample_rate != 16000:
                        raise ValueError(f"音频必须是 16kHz，当前是 {sample_rate} Hz")
                    
                    if channels != 1:
                        raise ValueError(f"音频必须是单声道，当前是 {channels} 声道")
                        
        except wave.Error as e:
            raise ValueError(f"音频格式错误: {str(e)}")
        
        return v


class metacontent(BaseModel):
    """ENV 消息中的元数据"""
    type: Literal['meta'] = 'meta'
    data: Dict[str, Any] = {}  # meta 的具体内容


class chatmessage_user(BaseModel):
    '''
       用户的每轮输入， 有 文本问题 和 tts 构造出来的 语音问题
    '''
    role: Literal['user']
    timestamp: timestamp
    content: list[textcontent | audiocontent]


class chatmessage_env(BaseModel):
    '''
       整体的背景输入 （包括视频和视频的音频）
    '''
    role: Literal['env']
    timestamp: timestamp  # 背景输入的时间戳 用于 视频抽取用的
    content: list[videocontent | audiocontent | metacontent]


class chatmessage_ai(BaseModel):
    '''
       用户的每轮回答， 有 文本回答 和 tts 构造出来的 语音回答，语音回答还会被进行 CTC
    '''
    role: Literal['assistant']
    timestamp: timestamp
    content: list[textcontent | audiocontent]


class chatmessage_list(BaseModel):
    messages: List[chatmessage_env | chatmessage_user | chatmessage_ai]


def messages_to_chatml(messages: Messages, absolute_text_time: bool = False) -> chatmessage_list:
    """将 Messages 转换回 ChatML"""
    chatml_messages = []
    
    for msg in messages.messages:
        contents = []
        timestamp_dict = json.loads(msg.reserved_column) if msg.reserved_column else None
        
        if msg.role == "env":
            for content in msg.content:
                if content.dtype == DocType.TXT:
                    # 解析 TXT 类型（可能是 video 或 meta）
                    txt_info = json.loads(content.value)
                    if txt_info.get('type') == 'video':
                        contents.append(videocontent(video_path=txt_info['video_path'], clip_start=txt_info.get('clip_start'), clip_end=txt_info.get('clip_end')))
                    elif txt_info.get('type') == 'meta':
                        # 提取 meta 数据（排除 type 字段）
                        meta_data = {k: v for k, v in txt_info.items() if k != 'type'}
                        contents.append(metacontent(data=meta_data))
                elif content.dtype == DocType.AUDIO:
                    contents.append(audiocontent(audio_bytes=content.value.wav))
            
            chatml_messages.append(chatmessage_env(
                role="env",
                timestamp=timestamp(**timestamp_dict) if timestamp_dict else timestamp(start_time_code="00:00:00", end_time_code="00:00:00"),
                content=contents
            ))
            
        elif msg.role == "user":
            for content in msg.content:
                if content.dtype == DocType.TXT:
                    text_info = json.loads(content.value)
                    if text_info.get('type') == 'text':
                        contents.append(textcontent(text=text_info['text']))
                elif content.dtype == DocType.AUDIO:
                    contents.append(audiocontent(audio_bytes=content.value.wav))
            
            chatml_messages.append(chatmessage_user(
                role="user",
                timestamp=timestamp(**timestamp_dict) if timestamp_dict else timestamp(start_time_code="00:00:00", end_time_code="00:00:00"),
                content=contents
            ))
            
        elif msg.role == "assistant":
            start_time_code = timestamp_dict['start_time_code']
            if absolute_text_time:
                start_time = 0
            else:
                start_time = parse_timecode_to_seconds(start_time_code)
            for content in msg.content:
                if content.dtype == DocType.TXT:
                    text_info = json.loads(content.value)
                    if text_info.get('type') == 'text':
                        # 检查是否有 twt 字段
                        twt_list = []
                        if 'twt' in text_info and text_info['twt']:
                            twt_items = text_info['twt']
                            for i, twt_item in enumerate(twt_items):
                                item_start = twt_item['start']
                                item_end = twt_item['end']
                                
                                # 如果 start 或 end 为 None，尝试从前后词推断
                                if item_start is None or item_end is None:
                                    # 获取前一个有效的 end
                                    prev_end = None
                                    for j in range(i - 1, -1, -1):
                                        if twt_items[j]['end'] is not None:
                                            prev_end = twt_items[j]['end']
                                            break
                                    # 获取下一个有效的 start
                                    next_start = None
                                    for j in range(i + 1, len(twt_items)):
                                        if twt_items[j]['start'] is not None:
                                            next_start = twt_items[j]['start']
                                            break
                                    
                                    # 用前一个的 end 和下一个的 start 填充
                                    if item_start is None and prev_end is not None:
                                        item_start = prev_end
                                    if item_end is None and next_start is not None:
                                        item_end = next_start
                                    # 如果只有一边有值，另一边用相同值
                                    if item_start is None and item_end is not None:
                                        item_start = item_end
                                    if item_end is None and item_start is not None:
                                        item_end = item_start
                                
                                # 如果仍为 None，跳过此项
                                if item_start is None or item_end is None:
                                    logger.warning(f"skipping twt_item with None timestamps: {twt_item}")
                                    continue
                                
                                twt = text_with_time(
                                    text=twt_item['text'], 
                                    start=item_start + start_time,
                                    end=item_end + start_time,
                                    prefix_punc=twt_item['prefix_punc'],
                                    suffix_punc=twt_item['suffix_punc']
                                )
                                twt_list.append(twt)
                        
                        contents.append(textcontent(
                            text=text_info['text'],
                            twt=twt_list if twt_list else None
                        ))
                elif content.dtype == DocType.AUDIO:
                    contents.append(audiocontent(audio_bytes=content.value.wav))
            
            chatml_messages.append(chatmessage_ai(
                role="assistant",
                timestamp=timestamp(**timestamp_dict) if timestamp_dict else timestamp(start_time_code="00:00:00", end_time_code="00:00:00"),
                content=contents
            ))
    
    return chatmessage_list(messages=chatml_messages)


def _rbj_peaking(x: np.ndarray, f0: float, Q: float, gain_db: float, sr: int) -> np.ndarray:
    """极浅单频段EQ（RBJ peaking）- 从 o_d_Pipe.utils.audio_mixer 复制"""
    if gain_db == 0.0 or not (10.0 < f0 < sr * 0.49):
        return x
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * max(Q, 1e-6))
    b0 = 1 + alpha * A
    b1 = -2 * np.cos(w0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha / A
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float32)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float32)
    return lfilter(b, a, x)


def generate_pink_noise(num_samples: int) -> np.ndarray:
    """生成粉噪音（1/f 噪声），比白噪音更自然"""
    white = np.random.randn(num_samples)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    return lfilter(b, a, white)


def generate_random_background(num_samples: int, sr: int) -> np.ndarray:
    """
    生成随机背景音频，70%概率使用背景音频文件，30%概率使用噪声。
    
    :param num_samples: int，所需采样点数
    :param sr: int，采样率
    :return: numpy array，背景音频片段
    """
    BACK_NOISE_DIR = '/user/guijiancheng/resources/aug_audio/back_noise'
    SOUND_DIR = '/user/guijiancheng/resources/aug_audio/free-sound'
    AUDIO_EXTENSIONS = ('.wav', '.mp3', '.flac', '.ogg', '.m4a')
    
    if num_samples == 0:
        return np.array([], dtype=np.float32)
    
    # 70% 概率使用背景音频
    if random.random() < 0.7:
        directory = random.choice([BACK_NOISE_DIR, SOUND_DIR])
        try:
            files = [os.path.join(directory, f) for f in os.listdir(directory) 
                     if f.lower().endswith(AUDIO_EXTENSIONS)]
            if files:
                audio, _ = librosa.load(random.choice(files), sr=sr)
                # 截取/填充到所需长度
                if len(audio) >= num_samples:
                    start = random.randint(0, len(audio) - num_samples)
                    clip = audio[start:start + num_samples]
                else:
                    clip = np.tile(audio, (num_samples // len(audio)) + 1)[:num_samples]
                # 降低音量
                return (clip * random.uniform(0.1, 0.3)).astype(np.float32)
        except Exception:
            pass  # 降级到噪声生成
    
    # 30% 或加载失败时生成噪声
    if random.random() < 0.5:
        noise = np.random.randn(num_samples) * random.uniform(0.01, 0.05)
    else:
        noise = generate_pink_noise(num_samples) * random.uniform(0.01, 0.05)
    
    return noise.astype(np.float32)


def mix_preserve_original(
    env: np.ndarray,
    user: np.ndarray,
    sr: int,
    target_snr_db: float = 14.0,
    notch1_f0: float = 1000.0,
    notch1_db: float = -2.0,
    notch2_f0: float = 3000.0,
    notch2_db: float = -4.0,
    notch_Q: float = 1.2,
    ceiling: float = 0.98
) -> np.ndarray:
    """
    既保原味又不喧宾：背景两刀极浅静态EQ（可设为0关闭）+ 一次性能量配比 + 峰值安全缩放
    从 o_d_Pipe.utils.audio_mixer 复制
    
    Args:
        env: 背景音轨，shape=(N,)
        user: 用户音轨，shape=(N,)
        sr: 采样率
        target_snr_db: 用户比背景强多少dB
        notch1_f0, notch1_db: 第一个让位频段
        notch2_f0, notch2_db: 第二个让位频段
        notch_Q: EQ带宽
        ceiling: 峰值限制
    
    Returns:
        混合后的音频，shape=(N,)
    """
    # 1. 背景 EQ 让位
    env_eq = _rbj_peaking(env, notch1_f0, notch_Q, notch1_db, sr)
    env_eq = _rbj_peaking(env_eq, notch2_f0, notch_Q, notch2_db, sr)
    
    # 2. 能量配比
    env_rms = np.sqrt(np.mean(env_eq ** 2))
    user_rms = np.sqrt(np.mean(user ** 2))
    
    target_ratio = 10 ** (target_snr_db / 20.0)
    
    # 避免除零：任一音轨静音时，补充随机背景声
    if env_rms < 1e-9 or user_rms < 1e-9:
        background = generate_random_background(len(env_eq), sr)
        mixed = background + user
    else:
        scale_env = 1.0
        scale_user = target_ratio * env_rms / user_rms  # 保证 SNR 精确为 target_snr_db
        mixed = env_eq * scale_env + user * scale_user
    
    # 4. 峰值安全
    peak = np.abs(mixed).max()
    if peak > ceiling:
        mixed = mixed * (ceiling / peak)
    
    return mixed.astype(np.float32)


def merge_audio_with_overlap_mode(
    video_audio_np: np.ndarray,
    audio_prompt_np: np.ndarray,
    sr: int,
    usage: str = '',
    **mix_kwargs
) -> np.ndarray:
    """
    根据 usage 模式选择不同的音频合并策略
    
    Args:
        video_audio_np: 视频音频 numpy 数组, shape=(N,)
        audio_prompt_np: 音频提示 numpy 数组, shape=(M,)
        sr: 采样率
        usage: 使用模式字符串
        **mix_kwargs: 传递给 mix_preserve_original 的额外参数
    
    Returns:
        混合后的音频 numpy 数组
    
    模式说明：
    - audio_overlap: 只在末尾重叠部分混合（video 前段保持原音）
      video:  [==========原音==========][混合区]
      prompt:                           [XXXXX]
      
    - 默认: 按现有方式全轨道混合
    """

    # 默认模式：按现有方式处理（全轨道混合）
    # 对齐长度
    min_len = min(len(video_audio_np), len(audio_prompt_np))
    video_audio_np = video_audio_np[:min_len]
    audio_prompt_np = audio_prompt_np[:min_len]
    
    if np.any(audio_prompt_np != 0):
        merged_audio = mix_preserve_original(video_audio_np, audio_prompt_np, sr, **mix_kwargs)
    else:
        merged_audio = video_audio_np
    
    return merged_audio


def audio_tensor_to_bytes(audio: AudioTensor) -> bytes:
    """将 AudioTensor 转换为 WAV 字节 - 从 o_d_Pipe.utils.audio_mixer 复制"""
    return audio.to_bytes(format='WAV')


def create_audio_from_chatml(
    chatml_messages,
    env_start_time: float,
    env_end_time: float,
    ai_end_time: float,
    sr: int = 16000,
    usage: str = ''
) -> Tuple[AudioTensor, float]:
    """
    从 ChatML 消息创建混合音频 - 完全从 o_d_Pipe.utils.audio_mixer 复制
    
    重要说明：
    假设 chatml_messages 中的 timestamp 已经是【相对时间】
    (即相对于 env_start_time 的偏移量，而非原始视频的绝对时间戳)
    
    三个步骤：
    1. 提取 ENV 背景音轨
    2. 叠加 USER 音轨（在正确的时间位置）
    3. 根据 AI end 时间延长 ENV（如果需要）
    
    Args:
        chatml_messages: ChatML 消息列表
        env_start_time: ENV 开始时间（仅用于计算 ENV 预期时长）
        env_end_time: ENV 结束时间（仅用于计算 ENV 预期时长）
        ai_end_time: AI 最晚结束时间（相对时间，用于判断是否需要延长）
        sr: 采样率
        usage: 使用模式字符串，支持 'audio_overlap' 模式（只在末尾混合）
    
    Returns:
        (mixed_audio: AudioTensor, actual_duration: float)
    """
    
    # 步骤1: 提取 ENV 背景音轨
    env_audio = None
    for msg in chatml_messages:
        if msg.role == 'env':
            for content in msg.content:
                if content.type == 'audio' and content.audio_bytes:
                    env_audio = AudioTensor.from_bytes(content.audio_bytes, target_sr=sr, mono=True)
                    break
            break
    
    if env_audio is None:
        # 检查 user audio 是否都是 None
        has_user_audio = False
        for msg in chatml_messages:
            if msg.role == 'user':
                for content in msg.content:
                    if content.type == 'audio' and content.audio_bytes:
                        has_user_audio = True
                        break
                if has_user_audio:
                    break
        
        if not has_user_audio and not has_usage_mode(usage, 'ALLOW_NO_ENVUSER_AUDIO'):
            raise ValueError("未找到 ENV 音频，且 USER 音频也都为空，且未开启 ALLOW_NO_ENVUSER_AUDIO 模式")
        
        # 用全零音频代替 ENV 音频（从 env_start 到 env_end）
        env_duration = env_end_time - env_start_time
        env_samples = int(env_duration * sr)
        env_audio = AudioTensor.from_array(np.zeros((1, env_samples), dtype=np.float32), sr)
    
    # 计算实际需要的总时长
    env_duration = env_end_time - env_start_time
    # 注意：ai_end_time 已经是相对时间
    # 如果使用 audio 加速策略，我们不需要 max_user_end_time 来撑大 duration
    actual_duration = max(env_duration, ai_end_time)
    
    # 步骤3: 延长 ENV（如果 AI 超出 ENV 时长）
    if actual_duration > env_audio.duration:
        # 用背景噪声填充（而非静音）
        pad_samples = int((actual_duration - env_audio.duration) * sr)
        noise = AudioTensor.from_array(generate_random_background(pad_samples, sr).reshape(1, -1), sr)
        env_audio = env_audio.concat(noise)
    elif actual_duration < env_audio.duration:
        # 截断
        env_audio = env_audio.slice(0, actual_duration, unit='sec', copy=False)
    
    # 步骤2: 构建 USER 音轨
    # 收集所有 USER 音频及其时间信息
    user_segments = []  # [(AudioTensor, start_time, end_time), ...]
    
    for msg in chatml_messages:
        if msg.role == 'user':
            if not hasattr(msg, 'timestamp') or not msg.timestamp:
                continue
            
            # 解析时间戳
            start_tc = msg.timestamp.start_time_code
            end_tc = msg.timestamp.end_time_code
            
            # 转换为秒 (HH:MM:SS.xxx)
            def tc_to_sec(tc: str) -> float:
                parts = tc.split(':')
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
            
            start_sec = tc_to_sec(start_tc)
            end_sec = tc_to_sec(end_tc)
            
            # 提取音频
            for content in msg.content:
                if content.type == 'audio' and content.audio_bytes:
                    user_audio = AudioTensor.from_bytes(content.audio_bytes, target_sr=sr, mono=True)
                    user_segments.append((user_audio, start_sec, end_sec))
                    break
    
    # 检查是否使用 AUDIO_OVERLAP 模式
    use_audio_overlap = has_usage_mode(usage, 'AUDIO_OVERLAP')
    
    #print(f"use_audio_overlap: {use_audio_overlap}, user_segments: {user_segments}")
    if use_audio_overlap and user_segments:
        #print("use AUDIO_OVERLAP mode")
        # ==================== AUDIO_OVERLAP 模式 ====================
        # 只在 USER 音频实际存在的时间范围内混合，其他区域保持 ENV 原样
        
        # 从 ENV 复制一份作为基础
        mixed_wav = env_audio.wav[0].copy()  # (T,)
        total_samples = len(mixed_wav)
        
        for user_audio, abs_start, abs_end in user_segments:
            # 已经是相对时间，无需转换
            rel_start = abs_start
            rel_end = abs_end
            
            # USER 音频实际时长
            user_duration = user_audio.duration
            
            # 按 end 时间对齐（用户音频在 end 时间结束）
            actual_start = rel_end - user_duration
            
            if actual_start < 0:
                # 需要加速 audio
                target_duration = rel_end
                if target_duration <= 0:
                    # 异常情况：rel_end <= 0，无法加速到负数或零时长
                    trim_duration = -actual_start
                    user_audio = user_audio.slice(trim_duration, user_duration, unit='sec', copy=False)
                    actual_start = 0
                else:
                    current_duration = user_duration
                    rate = current_duration / target_duration
                    
                    wav_data = user_audio.wav[0]  # (T,)
                    
                    try:
                        wav_data_fast = librosa.effects.time_stretch(wav_data, rate=rate)
                        user_audio = AudioTensor.from_array(wav_data_fast.reshape(1, -1), sr)
                        actual_start = 0
                    except Exception as e:
                        logger.warning(f"Time stretch failed: {e}, falling back to trim")
                        trim_duration = -actual_start
                        user_audio = user_audio.slice(trim_duration, user_duration, unit='sec', copy=False)
                        actual_start = 0
            
            # 转换为采样点
            start_sample = int(actual_start * sr)
            user_wav = user_audio.wav[0]  # (C, T) -> (T,)
            end_sample = min(start_sample + len(user_wav), total_samples)
            
            # 只在这个时间段内混合
            # 提取 ENV 在该时间段的片段
            env_slice = mixed_wav[start_sample:end_sample].copy()
            user_slice = user_wav[:end_sample - start_sample]
            
            # 对齐长度（处理浮点精度问题）
            slice_len = min(len(env_slice), len(user_slice))
            env_slice = env_slice[:slice_len]
            user_slice = user_slice[:slice_len]
            
            # 局部混合（只对这个片段做 EQ + SNR 混合）
            mixed_slice = mix_preserve_original(env_slice, user_slice, sr)
            
            # 替换回 mixed_wav 的对应位置
            mixed_wav[start_sample:start_sample + slice_len] = mixed_slice
        
    else:
        # ==================== 默认模式（全轨道混合） ====================
        # 构建完整的 USER 轨道（在 ENV 的相对时间上）
        total_samples = int(actual_duration * sr)
        user_track = np.zeros(total_samples, dtype=np.float32)
        
        for user_audio, abs_start, abs_end in user_segments:
            # 已经是相对时间，无需转换
            rel_start = abs_start
            rel_end = abs_end
            
            # USER 音频实际时长
            user_duration = user_audio.duration
            
            # 按 end 时间对齐（用户音频在 end 时间结束）
            actual_start = rel_end - user_duration
            
            if actual_start < 0:
                # 需要加速 audio
                target_duration = rel_end
                if target_duration <= 0:
                    # 异常情况：rel_end <= 0，无法加速到负数或零时长
                    # 这里做个fallback，直接截断或者跳过
                    trim_duration = -actual_start
                    user_audio = user_audio.slice(trim_duration, user_duration, unit='sec', copy=False)
                    actual_start = 0
                else:
                    current_duration = user_duration
                    rate = current_duration / target_duration
                    
                    wav_data = user_audio.wav[0] # (T,)
                    
                    try:
                        wav_data_fast = librosa.effects.time_stretch(wav_data, rate=rate)
                        user_audio = AudioTensor.from_array(wav_data_fast.reshape(1, -1), sr)
                        actual_start = 0
                    except Exception as e:
                        logger.warning(f"Time stretch failed: {e}, falling back to trim")
                        trim_duration = -actual_start
                        user_audio = user_audio.slice(trim_duration, user_duration, unit='sec', copy=False)
                        actual_start = 0
            
            # 转换为采样点
            start_sample = int(actual_start * sr)
            user_wav = user_audio.wav[0]  # (C, T) -> (T,)
            
            # 叠加到 USER 轨道
            end_sample = min(start_sample + len(user_wav), total_samples)
            user_track[start_sample:end_sample] += user_wav[:end_sample - start_sample]
        
        # 最终混合：根据 usage 模式选择混合策略
        env_track = env_audio.wav[0]  # (C, T) -> (T,)
        
        # 对齐 env_track 和 user_track 长度（浮点精度可能导致差 1-2 个采样点）
        min_len = min(len(env_track), len(user_track))
        env_track = env_track[:min_len]
        user_track = user_track[:min_len]
        
        if np.any(user_track != 0):
            # 有 USER 音频，使用 merge_audio_with_overlap_mode 根据 usage 选择混合策略
            # - 默认模式：全轨道混合
            mixed_wav = merge_audio_with_overlap_mode(env_track, user_track, sr, usage)
        else:
            # 没有 USER 音频
            env_rms = np.sqrt(np.mean(env_track ** 2))
            if env_rms < 1e-9:
                # env 静音，添加随机背景音
                mixed_wav = generate_random_background(len(env_track), sr) + env_track
            else:
                mixed_wav = env_track
    
    # 转换回 AudioTensor
    mixed_audio = AudioTensor.from_array(mixed_wav.reshape(1, -1), sr)
    
    return mixed_audio, actual_duration




def parse_timecode_to_seconds(timecode: str) -> float:
    """将时间码格式转换为秒数
    支持 HH:MM:SS 或 HH:MM:SS.xx 格式
    - 完全从 o_d_Pipe.utils.converter.duplex_single_turn 复制
    """
    parts = timecode.split(':')
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return hours * 3600 + minutes * 60 + seconds


def create_ai_turn(ai_msg, ai_text: str, ai_audio_bytes: Optional[bytes], 
                   ai_twt: Optional[List], ai_start: float, ai_end: float) -> TurnContent:
    """创建 AI Turn 对象（使用 audio_tensor 优化）
    - 完全从 o_d_Pipe.utils.converter.duplex_single_turn 复制
    - ai_audio_bytes 可以是 None（无音频的情况）
    """
    
    # 使用 audio_tensor 快速获取音频时长（如果有音频）
    audio_content = None
    if ai_audio_bytes is not None:
        wav, sr = load_audio_bytes(ai_audio_bytes, target_sr=16000, mono=True)
        audio_duration = wav.shape[1] / sr  # 直接从采样数计算
        
        # 修正 ai_end：如果 timestamp 显示 start == end（如 16-16），使用音频实际时长
        if ai_start == ai_end and audio_duration > 0:
            ai_end = ai_start + audio_duration
        
        # 创建 AudioContent
        audio_content = AudioContent(type='audio', audio_buffer=ai_audio_bytes)
    
    # 创建 TextWithTimeContent
    text_with_time_list = []
    if ai_twt:
        for twt_item in ai_twt:
            # 创建 TextWithTime 对象
            text_with_time = TextWithTime(
                text=twt_item.text,
                start=twt_item.start,
                end=twt_item.end
            )
            if hasattr(twt_item, 'prefix_punc'):
                text_with_time.prefix_punc = twt_item.prefix_punc
            if hasattr(twt_item, 'suffix_punc'):
                text_with_time.suffix_punc = twt_item.suffix_punc
            
            text_with_time_list.append(text_with_time)
    
    # 如果没有时间戳信息，创建一个默认的
    if not text_with_time_list:
        raise ValueError("AI 消息没有 TextWithTime，跳过")
    
    text_with_time_content = TextWithTimeContent(
        type='text_with_time',
        text=ai_text,
        text_with_time=text_with_time_list
    )
    
    # 创建 TurnContent
    turn = TurnContent(
        start=ai_start,
        end=ai_end,
        text_with_time=text_with_time_content,
        audio=audio_content,
        text=ai_text
    )
    
    return turn


def stretch_frames_simple(frames: list, target_frame_count: int) -> list:
    """简单的帧变速：通过重复帧实现 (支持拉伸和采样)
    - 完全从 o_d_Pipe.utils.converter.duplex_single_turn 复制
    """
    if not frames or len(frames) == 0:
        return frames
    
    if target_frame_count <= 0:
        return []

    # 简单的线性重采样
    indices = np.linspace(0, len(frames) - 1, target_frame_count)
    resampled_frames = [frames[int(idx)] for idx in indices]
    
    return resampled_frames


def create_single_turn_unit(env_msg, user_msg, ai_msg, 
                            video_path: str, env_start_time: float, env_end_time: float,
                            video_frames_cache: Optional[List] = None,
                            mixed_audio_tensor: Optional[AudioTensor] = None) -> Optional[TurnAwareDuplexTrainUnit]:
    """创建单轮的 TurnAwareDuplexTrainUnit
    - 完全从 o_d_Pipe.utils.converter.duplex_single_turn 复制
    
    Args:
        video_frames_cache: 预先提取的视频帧（所有 unit 共享）
        mixed_audio_tensor: 预先混合的音频（所有 unit 共享）
    """
    
    # 解析时间戳
    ai_start = parse_timecode_to_seconds(ai_msg.timestamp.start_time_code)
    ai_end = parse_timecode_to_seconds(ai_msg.timestamp.end_time_code)
    
    # 获取 AI 音频和文本
    ai_audio_bytes = None
    ai_text = None
    ai_twt = None
    
    for content in ai_msg.content:
        if content.type == 'audio' and content.audio_bytes:
            ai_audio_bytes = content.audio_bytes
        elif content.type == 'text':
            ai_text = content.text
            if hasattr(content, 'twt') and content.twt:
                ai_twt = content.twt
    
    if not ai_audio_bytes or not ai_text:
        raise ValueError("AI 消息缺少音频或文本，跳过")
    if mixed_audio_tensor is None:
        raise ValueError("未提供混合音频")

    # 创建 AI Turn（可能会修正 ai_end）
    ai_turn = create_ai_turn(ai_msg, ai_text, ai_audio_bytes, ai_twt, ai_start, ai_end)
    
    # 使用 AI Turn 中修正后的时间计算整体时长
    ai_end_corrected = ai_turn.end
    total_duration = max(env_end_time - env_start_time, ai_end_corrected - env_start_time)
    # 使用混合音频（可能需要截取或延长到目标时长）
    final_duration = math.ceil(total_duration)
    if final_duration != mixed_audio_tensor.duration:
        if final_duration > mixed_audio_tensor.duration:
            # 需要延长（补静音）
            raw_audio_tensor = mixed_audio_tensor.pad_to(final_duration, unit='sec', side='right', value=0.0)
        else:
            # 需要截断
            raw_audio_tensor = mixed_audio_tensor.slice(0, final_duration, unit='sec', copy=False)
    else:
        raw_audio_tensor = mixed_audio_tensor
    
    # 使用缓存的视频帧（避免重复提取）
    frame_content = None
    if video_frames_cache:
        target_frame_count = int(10.0 * total_duration)
        env_duration = env_end_time - env_start_time
        
        # 如果 total_duration > env_duration，需要拉伸最后部分
        if total_duration > env_duration:
            ai_extra_duration = total_duration - env_duration
            last_second_frames = min(int(10.0 * 1.0), len(video_frames_cache))
            
            if len(video_frames_cache) > last_second_frames:
                normal_frames = video_frames_cache[:-last_second_frames]
                slow_source_frames = video_frames_cache[-last_second_frames:]
            else:
                normal_frames = []
                slow_source_frames = video_frames_cache
            
            slow_target_duration = 1.0 + ai_extra_duration
            slow_target_frames = int(10.0 * slow_target_duration)
            stretched_slow_frames = stretch_frames_simple(slow_source_frames, slow_target_frames)
            
            final_frames = list(normal_frames) + stretched_slow_frames
        else:
            final_frames = stretch_frames_simple(video_frames_cache, target_frame_count)
        
        frame_content = FrameContent(type='frame_list', frame_list=final_frames, fps=10.0)

    
    # 创建 TurnAwareDuplexTrainUnit
    unit = TurnAwareDuplexTrainUnit(
        unit_idx=0,
        ai_turns=[ai_turn],
        has_ai_audio=False, # 思考
        raw_audio=AudioContent(type='audio', audio_buffer=audio_tensor_to_bytes(raw_audio_tensor)),
        raw_frame=frame_content,
        has_video=bool(frame_content),
        has_audio=True,
        video_path=video_path,
        start_time=env_start_time,
        end_time=env_start_time + final_duration,
        duration=final_duration,
        raw_video_fps=10.0,
        sys_prompt_text='Streaming Omni Conversation.',
    )
    
    return unit
