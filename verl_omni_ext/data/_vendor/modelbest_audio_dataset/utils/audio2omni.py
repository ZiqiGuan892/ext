"""
Audio2Omni 工具模块

功能：为纯音频数据注入随机视频帧，实现 audio-to-omni 的数据增强。

核心函数：
- list_openvid_video_files(): 列出 openvid 目录下的视频文件
- downsample_frames(): 均匀下采样到目标帧数
- extract_openvid_frames(): 从 openvid 视频库中随机抽取一段连续视频帧
- inject_frames_to_dict_conversations(): 为 Dict 格式的对话数据注入视频帧（单工）
- inject_frames_to_mmconv_conversations(): 为 MMConvChatItem 格式的对话数据注入视频帧（单工）
- inject_frames_to_duplex_unit(): 为 TurnAwareDuplexTrainUnit 注入视频帧（双工）

使用方式：
    from modelbest_audio_dataset.utils.audio2omni import (
        inject_frames_to_dict_conversations,
        inject_frames_to_mmconv_conversations,
        inject_frames_to_duplex_unit,
    )
    
    # 对 Dict 格式的对话列表注入视频帧（单工）
    inject_frames_to_dict_conversations(conversations, fps=1)
    
    # 对 MMConvChatItem 格式的对话列表注入视频帧（单工）
    inject_frames_to_mmconv_conversations(conversations, fps=1)
    
    # 对双工训练单元注入视频帧
    inject_frames_to_duplex_unit(train_unit, fps=1)
"""
from __future__ import annotations

import os
import math
import random
import json
from functools import lru_cache
from typing import List, Tuple, Any, Dict, TYPE_CHECKING

from modelbest_audio_dataset.utils.video_clip_ext import extract_frames_fps, ceil_to_chunk

import subprocess
import io
import numpy as np

if TYPE_CHECKING:
    from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import MMConvChatItem
    from modelbest_audio_dataset.datasets.shared.train_units.duplex_type import TurnAwareDuplexTrainUnit


# ============================================================================
# 视频数据集全量统计（保留以供参考）
# ============================================================================
# 数据集                  总数        有音轨    平均时长    时长范围      原抽取比例
# ego4d_wo_speech        13,155      85%       31.7分      4.2~87.8分    40%
# openvid_part1          33,116      75%       5.9s        2.7~23s       20%
# openvid_part2          359,584     0%        2.67s       固定          5%
# panda-ours             630,351     0%        9.7s        3.3~42s       10%
# seamless_wo_speech     9,980       0%        3.7分       1.7~7分       25%
# ============================================================================
# 当前配置：单工和双工均只使用 ego4d_wo_speech 和 seamless_wo_speech
# ============================================================================
VIDEO_LIST_ROOT = "/user/wangtianran/online_training_list"
VIDEO_DATASETS = [
    # (文件名, 抽取比例) - 用于单工和双工 audio2omni（只用 ego4d 和 seamless 长视频）
    ("ego4d_wo_speech.txt", 0.60),
    ("seamless_wo_speech.txt", 0.40),
]

# ============================================================================
# 离线帧开关
# 开启后，双工模式从预抽取的 jpg 目录读取帧，而不是在线抽帧
# ============================================================================
USE_OFFLINE_FRAMES = os.environ.get("USE_OFFLINE_FRAMES", "") == "1"  # USE_OFFLINE_FRAMES=1 启用离线帧，默认在线

# ============================================================================
# Seamless Listen/Speak 模式开关
# ============================================================================
# 开启后，如果按 VIDEO_DATASETS 概率抽到 seamless_wo_speech 且有 ai_turns：
#   - user 说话时间（ai_turns 之外）→ speak 视频
#   - ai 说话时间（ai_turns 内）→ listen 视频
# 关闭时使用原有的 seamless_wo_speech 视频
# 注意：seamless listen/speak 依赖离线帧，仅在 USE_OFFLINE_FRAMES=1 时启用
# ============================================================================
USE_SEAMLESS_LISTEN_SPEAK = USE_OFFLINE_FRAMES  # 跟随离线帧开关
SEAMLESS_LISTEN_SPEAK_JSON = "/user/wangtianran/online_training_list/seamless_listen_speak.json"

# ============================================================================
# 双工数据随机前缀 pad 开关
# 开启后，会在 raw_audio 和 ai_turns 前面随机 pad 0-5 秒的视频和背景音
# 类似单工 audio2omni 的实现
# ============================================================================
DUPLEX_RANDOM_PREFIX_PAD = True
DUPLEX_PREFIX_PAD_MIN = 0.0  # 最小 pad 时长（秒）
DUPLEX_PREFIX_PAD_MAX = 5.0  # 最大 pad 时长（秒）
OFFLINE_FRAMES_DIR = "/user/wangtianran/online_training_list/offline_random_video"  # 离线帧目录
OFFLINE_FRAMES_INDEX = os.path.join(OFFLINE_FRAMES_DIR, "index.json")  # 索引文件
OFFLINE_FRAMES_FPS = 10  # 离线帧的帧率


@lru_cache(maxsize=1)
def _load_offline_index() -> Dict:
    """
    加载离线帧索引文件（带缓存）
    
    返回:
        索引字典，包含 ego4d 和 seamless 列表
    """
    if not os.path.exists(OFFLINE_FRAMES_INDEX):
        return {"ego4d": [], "seamless": []}
    with open(OFFLINE_FRAMES_INDEX, 'r', encoding='utf-8') as f:
        return json.load(f)


def _select_random_offline_ego4d() -> Tuple[str, str]:
    """
    随机选择一个离线 ego4d 视频（带验证和重试）
    
    返回:
        (帧目录路径, 音频路径) 或 ("", "") 如果没有可用的
    """
    index = _load_offline_index()
    ego4d_list = index.get("ego4d", [])
    if not ego4d_list:
        return ("", "")
    
    # 最多重试 10 次，确保选到有效目录
    max_retries = min(10, len(ego4d_list))
    tried = set()
    
    for _ in range(max_retries):
        r = int.from_bytes(os.urandom(4), 'big') % len(ego4d_list)
        if r in tried:
            continue
        tried.add(r)
        
        item = ego4d_list[r]
        path = item.get("path", "")
        jpg_dir = os.path.join(path, "jpg")
        
        # 验证目录存在且有帧文件
        if path and os.path.isdir(jpg_dir):
            return (jpg_dir, os.path.join(path, "audio.wav"))
    
    return ("", "")


def _select_random_offline_seamless() -> Tuple[str, str, str, str]:
    """
    随机选择一个离线 seamless 配对（带验证和重试）
    
    返回:
        (listen_jpg_dir, listen_audio, speak_jpg_dir, speak_audio) 或 全空 如果没有可用的
    """
    index = _load_offline_index()
    seamless_list = index.get("seamless", [])
    if not seamless_list:
        return ("", "", "", "")
    
    # 最多重试 10 次，确保选到有效目录
    max_retries = min(10, len(seamless_list))
    tried = set()
    
    for _ in range(max_retries):
        r = int.from_bytes(os.urandom(4), 'big') % len(seamless_list)
        if r in tried:
            continue
        tried.add(r)
        
        pair = seamless_list[r]
        listen_info = pair.get("listen", {})
        speak_info = pair.get("speak", {})
        
        listen_path = listen_info.get("path", "")
        speak_path = speak_info.get("path", "")
        
        listen_jpg_dir = os.path.join(listen_path, "jpg") if listen_path else ""
        speak_jpg_dir = os.path.join(speak_path, "jpg") if speak_path else ""
        
        # 验证两个目录都存在
        if listen_path and speak_path and os.path.isdir(listen_jpg_dir) and os.path.isdir(speak_jpg_dir):
            return (
                listen_jpg_dir,
                os.path.join(listen_path, "audio.wav"),
                speak_jpg_dir,
                os.path.join(speak_path, "audio.wav"),
            )
    
    return ("", "", "", "")


@lru_cache(maxsize=32)
def _load_offline_frames_from_dir(jpg_dir: str) -> Tuple[str, ...]:
    """
    从 jpg 目录读取帧（带缓存）
    
    参数:
        jpg_dir: jpg 文件目录
        
    返回:
        base64 帧元组
    """
    from pathlib import Path
    import base64
    
    frames = []
    jpg_path = Path(jpg_dir)
    if jpg_path.exists():
        jpg_files = sorted(jpg_path.glob("frame_*.jpg"))
        for f in jpg_files:
            with open(f, 'rb') as fp:
                frame_bytes = fp.read()
            frame_b64 = base64.b64encode(frame_bytes).decode('utf-8')
            frames.append(frame_b64)
    
    return tuple(frames)


@lru_cache(maxsize=32)
def _load_offline_audio(audio_path: str) -> bytes:
    """
    读取离线音频文件（带缓存）
    
    参数:
        audio_path: 音频文件路径
        
    返回:
        音频 bytes
    """
    if os.path.exists(audio_path):
        with open(audio_path, 'rb') as f:
            return f.read()
    return b''


@lru_cache(maxsize=8)
def _load_offline_frames(subdir: str) -> Tuple[Tuple[str, ...], bytes]:
    """
    从离线帧目录读取帧和音频（带缓存）
    
    参数:
        subdir: 子目录名（ego4d, seamless_listen, seamless_speak）
        
    返回:
        (base64 帧元组, 音频 bytes)
        
    注意:
        返回元组而非列表，因为 lru_cache 需要可哈希的返回值
    """
    from pathlib import Path
    import base64
    
    data_dir = Path(OFFLINE_FRAMES_DIR) / subdir
    jpg_dir = data_dir / "jpg"
    audio_path = data_dir / "audio.wav"
    
    # 读取帧
    frames = []
    if jpg_dir.exists():
        jpg_files = sorted(jpg_dir.glob("frame_*.jpg"))
        for jpg_path in jpg_files:
            with open(jpg_path, 'rb') as f:
                frame_bytes = f.read()
            frame_b64 = base64.b64encode(frame_bytes).decode('utf-8')
            frames.append(frame_b64)
    
    # 读取音频
    audio_bytes = b''
    if audio_path.exists():
        with open(audio_path, 'rb') as f:
            audio_bytes = f.read()
    
    # 返回元组以支持缓存
    return tuple(frames), audio_bytes


@lru_cache(maxsize=1)
def _load_seamless_listen_speak_json() -> List[Dict[str, str]]:
    """
    加载 seamless_listen_speak.json（缓存）。
    
    返回:
        [{"listen": "路径", "speak": "路径"}, ...]
    """
    import json
    if not os.path.exists(SEAMLESS_LISTEN_SPEAK_JSON):
        return []
    with open(SEAMLESS_LISTEN_SPEAK_JSON, 'r', encoding='utf-8') as f:
        return json.load(f)


def _select_random_seamless_listen_speak() -> Tuple[str, str]:
    """
    从 seamless_listen_speak.json 中随机选一条视频对。
    
    返回:
        (listen_path, speak_path)
    """
    data = _load_seamless_listen_speak_json()
    if not data:
        return ("", "")
    item = random.choice(data)
    return (item.get("listen", ""), item.get("speak", ""))


@lru_cache(maxsize=1)
def _load_video_list(txt_path: str) -> Tuple[str, ...]:
    """
    从 txt 文件加载视频路径列表（缓存）。
    
    参数:
        txt_path: txt 文件路径
        
    返回:
        视频文件路径的元组
    """
    if not os.path.exists(txt_path):
        return tuple()
    
    files: List[str] = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            path = line.strip()
            if path:
                files.append(path)
    return tuple(files)


def _get_all_video_lists() -> List[Tuple[Tuple[str, ...], float]]:
    """
    获取所有视频列表及其权重（单工 audio2omni 使用）。
    
    返回:
        [(视频列表, 权重), ...]
    """
    result = []
    for filename, weight in VIDEO_DATASETS:
        txt_path = os.path.join(VIDEO_LIST_ROOT, filename)
        files = _load_video_list(txt_path)
        if files:
            result.append((files, weight))
    return result


def _get_duplex_video_lists() -> List[Tuple[Tuple[str, ...], float]]:
    """
    获取双工专用视频列表及其权重（与单工相同，只用 ego4d 和 seamless 长视频）。
    
    返回:
        [(视频列表, 权重), ...]
    """
    result = []
    for filename, weight in VIDEO_DATASETS:
        txt_path = os.path.join(VIDEO_LIST_ROOT, filename)
        files = _load_video_list(txt_path)
        if files:
            result.append((files, weight))
    return result


def _select_random_dataset_index_duplex() -> int:
    """
    按 VIDEO_DATASETS 权重随机选择数据集索引。
    
    返回:
        数据集索引（0=ego4d, 1=seamless）
    """
    video_lists = _get_duplex_video_lists()
    if not video_lists:
        return 0  # 默认返回第一个
    
    total_weight = sum(w for _, w in video_lists)
    if total_weight <= 0:
        return 0
    
    r = _get_true_random_float() * total_weight
    cumsum = 0.0
    for idx, (_, weight) in enumerate(video_lists):
        cumsum += weight
        if r <= cumsum:
            return idx
    return 0


def select_random_video_duplex(dataset_index: int = -1) -> str:
    """
    从双工专用数据集中随机选择一个视频（只用 ego4d 和 seamless）。
    
    使用 os.urandom 作为随机源，不受 dataloader worker 种子影响。
    
    参数:
        dataset_index: 指定数据集索引（-1 表示按权重随机选择）
    
    返回:
        随机选择的视频路径
        
    异常:
        RuntimeError: 如果没有可用的视频
    """
    video_lists = _get_duplex_video_lists()
    if not video_lists:
        raise RuntimeError("audio2omni_duplex: 没有可用的视频数据集")
    
    # 如果指定了数据集索引，直接使用
    if dataset_index >= 0 and dataset_index < len(video_lists):
        selected_list = video_lists[dataset_index][0]
    else:
        # 按权重随机选择数据集
        total_weight = sum(w for _, w in video_lists)
        if total_weight <= 0:
            raise RuntimeError("audio2omni_duplex: 视频数据集权重总和为 0")
        
        r = _get_true_random_float() * total_weight
        cumsum = 0.0
        selected_list = video_lists[0][0]
        for files, weight in video_lists:
            cumsum += weight
            if r <= cumsum:
                selected_list = files
                break
    
    # 从选中的数据集中随机选择一个视频（使用真随机）
    return _get_true_random_choice(selected_list)


def _get_true_random_float() -> float:
    """
    获取真随机浮点数 [0, 1)，不受 dataloader worker 种子影响。
    使用 os.urandom 作为随机源。
    """
    import os
    # 使用 8 字节的随机数
    random_bytes = os.urandom(8)
    random_int = int.from_bytes(random_bytes, byteorder='big')
    # 转换为 [0, 1) 浮点数
    return random_int / (1 << 64)


def _get_true_random_choice(lst: List[Any]) -> Any:
    """
    从列表中真随机选择一个元素，不受 dataloader worker 种子影响。
    """
    import os
    if not lst:
        raise ValueError("列表不能为空")
    random_bytes = os.urandom(8)
    random_int = int.from_bytes(random_bytes, byteorder='big')
    idx = random_int % len(lst)
    return lst[idx]


def select_random_video() -> str:
    """
    按配置的比例从各数据集中随机选择一个视频。
    
    注意：使用 os.urandom 作为随机源，不受 dataloader worker 种子影响，
    确保每个样本都随机选择不同的视频。
    
    返回:
        随机选择的视频路径
        
    异常:
        RuntimeError: 如果没有可用的视频
    """
    video_lists = _get_all_video_lists()
    if not video_lists:
        raise RuntimeError("audio2omni: 没有可用的视频数据集")
    
    # 归一化权重
    total_weight = sum(w for _, w in video_lists)
    if total_weight <= 0:
        raise RuntimeError("audio2omni: 视频数据集权重总和为 0")
    
    # 按权重随机选择数据集（使用真随机）
    r = _get_true_random_float() * total_weight
    cumsum = 0.0
    selected_list = video_lists[0][0]
    for files, weight in video_lists:
        cumsum += weight
        if r <= cumsum:
            selected_list = files
            break
    
    # 从选中的数据集中随机选择一个视频（使用真随机）
    return _get_true_random_choice(selected_list)


def downsample_frames(raw_frames: List[Any], target_count: int) -> List[Any]:
    """
    均匀下采样到 target_count 帧。
    
    参数:
        raw_frames: 原始帧列表（可以是 list 或 tuple）
        target_count: 目标帧数
        
    返回:
        下采样后的帧列表（始终返回 list）
    """
    if target_count <= 0 or not raw_frames:
        return []
    if len(raw_frames) <= target_count:
        return list(raw_frames)  # 确保返回 list
    step = len(raw_frames) / float(target_count)
    indices = [min(len(raw_frames) - 1, int(round(i * step))) for i in range(target_count)]
    return [raw_frames[idx] for idx in indices]


def generate_silence_wav(duration_sec: float, sr: int = 16000) -> bytes:
    """
    生成指定时长的静音 wav 音频。
    
    参数:
        duration_sec: 时长（秒）
        sr: 采样率
        
    返回:
        静音音频（wav 格式 bytes）
    """
    from modelbest_audio_dataset.utils.audio_tensor import silence as at_silence
    
    if duration_sec <= 0:
        return b''
    
    silent_at = at_silence(duration_sec, sr=sr, channels=1, unit="sec")
    return silent_at.to_bytes(format='WAV')


def generate_random_audio_wav(duration_sec: float, sr: int = 16000) -> bytes:
    """
    生成指定时长的随机背景音频（复用 utils.py 的 generate_random_background）。
    70% 概率使用背景音频文件，30% 概率使用噪声。
    
    参数:
        duration_sec: 时长（秒）
        sr: 采样率
        
    返回:
        随机背景音频（wav 格式 bytes）
    """
    from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
    
    if duration_sec <= 0:
        return b''
    
    num_samples = int(duration_sec * sr)
    
    try:
        # 复用 utils.py 中的 generate_random_background
        from modelbest_audio_dataset.datasets.mm_sstable.shared.iterators.utils import generate_random_background
        random_audio = generate_random_background(num_samples, sr)
        # 确保是 float32 范围 [-1, 1]
        if random_audio.dtype != np.float32:
            random_audio = random_audio.astype(np.float32)
        if random_audio.max() > 1.0 or random_audio.min() < -1.0:
            random_audio = np.clip(random_audio, -1.0, 1.0)
    except Exception:
        # fallback: 生成低幅度随机噪声
        random_audio = (np.random.randn(num_samples) * 0.01).astype(np.float32)
    
    # 转为 (C, T) 格式
    wav = random_audio.reshape(1, -1) if random_audio.ndim == 1 else random_audio
    at = AudioTensor.from_array(wav, sr)
    return at.to_bytes(format='WAV')



def pad_audio_front_with_source(
    audio_bytes: bytes, 
    pad_duration_sec: float, 
    source_audio: bytes = None,
    sr: int = 16000
) -> bytes:
    """
    在音频前面 pad 背景音。
    
    参数:
        audio_bytes: 原始音频（wav 格式 bytes）
        pad_duration_sec: 前面 pad 的时长（秒）
        source_audio: 用于 pad 的音频源（如视频音轨），None 则用随机噪声
        sr: 目标采样率
        
    返回:
        pad 后的音频（wav 格式 bytes）
    """
    from modelbest_audio_dataset.utils.audio_tensor import AudioTensor, silence as at_silence
    
    if pad_duration_sec <= 0 or not audio_bytes:
        return audio_bytes
    
    try:
        # 解析原始音频
        orig_at = AudioTensor.from_bytes(audio_bytes, target_sr=sr, mono=True)
        
        # 生成前缀音频：优先使用 source_audio，否则用随机噪声
        if source_audio:
            try:
                src_at = AudioTensor.from_bytes(source_audio, target_sr=sr, mono=True)
                
                # 如果不够长，循环播放
                if src_at.duration < pad_duration_sec:
                    repeat_times = int(pad_duration_sec / src_at.duration) + 1
                    parts = [src_at] * repeat_times
                    src_at = parts[0].concat(*parts[1:])
                
                # 截取到目标时长
                prefix_at = src_at.slice(0, pad_duration_sec, unit="sec")
            except Exception:
                # source_audio 解析失败，用随机噪声
                prefix_audio = generate_random_audio_wav(pad_duration_sec, sr=sr)
                if not prefix_audio:
                    return audio_bytes
                prefix_at = AudioTensor.from_bytes(prefix_audio, target_sr=sr, mono=True)
        else:
            prefix_audio = generate_random_audio_wav(pad_duration_sec, sr=sr)
            if not prefix_audio:
                return audio_bytes
            prefix_at = AudioTensor.from_bytes(prefix_audio, target_sr=sr, mono=True)
        
        # 拼接：前缀 + 原始
        result = prefix_at.concat(orig_at)
        return result.to_bytes(format='WAV')
    except Exception:
        return audio_bytes


def pad_audio_front(audio_bytes: bytes, pad_duration_sec: float, sr: int = 16000) -> bytes:
    """
    在音频前面 pad 随机背景音（兼容旧接口）。
    
    参数:
        audio_bytes: 原始音频（wav 格式 bytes）
        pad_duration_sec: 前面 pad 的时长（秒）
        sr: 目标采样率
        
    返回:
        pad 后的音频（wav 格式 bytes）
    """
    return pad_audio_front_with_source(audio_bytes, pad_duration_sec, source_audio=None, sr=sr)


def extract_video_audio(video_path: str, start_sec: float, end_sec: float, sr: int = 16000) -> bytes:
    """
    从视频中提取音频片段。如果视频没有音频流，返回对应时长的随机背景音。
    
    参数:
        video_path: 视频文件路径
        start_sec: 开始时间（秒）
        end_sec: 结束时间（秒）
        sr: 采样率
        
    返回:
        音频数据（wav 格式 bytes），视频无音频时返回静音
    """
    duration = end_sec - start_sec
    if duration <= 0:
        return b''
    
    try:
        cmd = [
            'ffmpeg', '-y',
            '-ss', str(start_sec),
            '-i', video_path,
            '-t', str(duration),
            '-ar', str(sr),
            '-ac', '1',
            '-f', 'wav',
            '-loglevel', 'error',
            'pipe:1'
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        if result.returncode == 0 and result.stdout:
            return result.stdout
    except Exception:
        pass
    
    # 视频没有音频流，返回随机背景音（而非静音）
    return generate_random_audio_wav(duration, sr)


def get_audio_peak(audio_bytes: bytes) -> float:
    """
    获取音频的峰值（float，范围 0-1）。
    
    参数:
        audio_bytes: wav 格式音频 bytes
        
    返回:
        峰值（float，范围 0-1），如果失败返回 0
    """
    from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
    
    if not audio_bytes:
        return 0.0
    try:
        at = AudioTensor.from_bytes(audio_bytes, target_sr=16000, mono=True)
        return at.get_peak()
    except Exception:
        return 0.0


def mix_speech_bg_lufs(
    speech_bytes: bytes,
    bg_bytes: bytes,
    sr: int = 16000,
    target_snr_db: float = None,
    peak_limit: float = 0.99,
) -> bytes:
    """
    基于 LUFS 的语音-背景混合。保持语音音量不变，调整背景音到目标 SNR。
    
    参数:
        speech_bytes: 语音音频（wav bytes）
        bg_bytes: 背景音频（wav bytes），会被调整音量后叠加
        sr: 采样率（默认 16000）
        target_snr_db: 语音比背景音响多少 dB。None 表示随机 10-15dB
        peak_limit: 混合后峰值限制（默认 0.99，防 clipping）
    
    返回:
        混合后的音频（wav bytes），失败时返回原语音
    """
    import numpy as np
    import pyloudnorm as pyln
    from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
    
    if not speech_bytes:
        return bg_bytes if bg_bytes else b''
    if not bg_bytes:
        return speech_bytes
    
    try:
        # 解码为 numpy
        at_speech = AudioTensor.from_bytes(speech_bytes, target_sr=sr, mono=True)
        at_bg = AudioTensor.from_bytes(bg_bytes, target_sr=sr, mono=True)
        
        speech = at_speech.wav.squeeze().astype(np.float32)
        bg = at_bg.wav.squeeze().astype(np.float32)
        
        # 对齐长度（背景音可能更短，需要循环；更长则截断）
        T = len(speech)
        if len(bg) < T:
            reps = int(np.ceil(T / len(bg)))
            bg = np.tile(bg, reps)
        bg = bg[:T]
        
        # 测 LUFS
        meter = pyln.Meter(sr)
        speech_lufs = meter.integrated_loudness(speech)
        bg_lufs = meter.integrated_loudness(bg)
        
        # LUFS 测量失败（静音或极低电平）
        if not np.isfinite(speech_lufs) or not np.isfinite(bg_lufs):
            print(f"[mix_speech_bg_lufs] LUFS 测量失败: speech={speech_lufs}, bg={bg_lufs}，不加背景声")
            return speech_bytes
        
        # SNR 随机 10-15dB
        if target_snr_db is None:
            target_snr_db = np.random.uniform(10.0, 15.0)
        
        # 计算背景 gain: 目标 bg_lufs_new = speech_lufs - target_snr_db
        gain_db = (speech_lufs - target_snr_db) - bg_lufs
        gain = 10 ** (gain_db / 20)
        bg_scaled = bg * gain
        
        # 混合
        mix = speech + bg_scaled
        
        # 防 clipping
        peak = np.max(np.abs(mix))
        if peak > peak_limit:
            mix = mix * (peak_limit / peak)
        
        # 转回 AudioTensor 并输出 bytes
        mix_wav = mix.reshape(1, -1).astype(np.float32)  # (1, T)
        at_mix = AudioTensor(wav=mix_wav, sr=sr)
        return at_mix.to_bytes(format='WAV')
        
    except Exception as e:
        print(f"[mix_speech_bg_lufs] 混合失败: {e}，不加背景声")
        return speech_bytes


def _mix_audio_direct(audio1: bytes, audio2: bytes) -> bytes:
    """
    [DEPRECATED] 使用 mix_speech_bg_lufs 替代。
    
    基于 LUFS 混合，语音比背景音响 10-15dB（随机）。
    """
    return mix_speech_bg_lufs(audio1, audio2)


def mix_audio_bytes(audio1: bytes, audio2: bytes, sr: int = 16000, volume_ratio: float = 0.3, reference_peak: float = None) -> bytes:
    """
    [DEPRECATED] 使用 mix_speech_bg_lufs 替代。
    
    基于 LUFS 混合，语音比背景音响 10-15dB（随机）。
    volume_ratio 和 reference_peak 参数已废弃。
    """
    return mix_speech_bg_lufs(audio1, audio2, sr=sr)


def concat_audio_bytes(audio1: bytes, audio2: bytes) -> bytes:
    """
    拼接两个音频（audio1 在前，audio2 在后）。
    
    参数:
        audio1: 前段音频（wav bytes）
        audio2: 后段音频（wav bytes）
        
    返回:
        拼接后的音频（wav bytes）
    """
    from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
    
    if not audio1:
        return audio2 if audio2 else b''
    if not audio2:
        return audio1
    
    try:
        # AudioTensor 会自动处理采样率转换和声道对齐
        at1 = AudioTensor.from_bytes(audio1, target_sr=16000, mono=True)
        at2 = AudioTensor.from_bytes(audio2, target_sr=16000, mono=True)
        
        # 拼接
        result = at1.concat(at2)
        return result.to_bytes(format='WAV')
    except Exception:
        return audio1


def extract_openvid_frames_with_audio(
    duration_s: float, 
    fps: int = 1,
    need_audio: bool = False
) -> Tuple[List[Any], bytes, str]:
    """
    从 openvid 选一条视频抽帧，同时可选提取音频。
    
    参数:
        duration_s: 需要的总时长（秒）
        fps: 帧率
        need_audio: 是否需要提取视频音频
        
    返回:
        (视频帧列表, 视频音频 bytes, 视频路径)
    """
    if duration_s <= 0:
        return [], b'', ''
    if fps <= 0:
        return [], b'', ''

    target_count = max(1, int(duration_s * fps))  # 向下取整，如 3.6秒 → 3帧
    src_fps = 10

    # 按配置比例从各数据集随机选择视频
    max_tries = 5
    raw_frames: List[Any] = []
    vpath = ''
    end_sec = max(0.1, ceil_to_chunk(duration_s, 0.1))
    
    for _ in range(max_tries):
        vpath = select_random_video()
        _, _, _, raw_frames = extract_frames_fps(
            vpath=vpath,
            fps=src_fps,
            start_sec=0.0,
            end_sec=end_sec,
            to_base64=True,
            to_pilimg=False,
        )
        if raw_frames:
            break

    if not raw_frames:
        raise RuntimeError("audio2omni: openvid 抽帧失败（连续多次无帧返回）")

    # 计算实际视频时长（基于抽到的帧数）
    # 如果视频短于请求时长，raw_frames 会少于预期
    actual_video_duration = len(raw_frames) / src_fps
    
    # 计算基于实际视频时长的帧数（不是请求时长）
    # 这样每帧才能正确代表 1 秒的视频内容
    actual_frame_count = max(1, int(actual_video_duration * fps))  # 向下取整
    
    # 先从 raw_frames 中抽取正确数量的帧
    seg_frames = downsample_frames(raw_frames, actual_frame_count)
    if not seg_frames:
        raise RuntimeError("audio2omni: openvid 抽帧下采样后为空")

    # 如果视频短于请求时长，循环播放补齐到 target_count
    if len(seg_frames) < target_count:
        repeat = (target_count // len(seg_frames)) + 1
        seg_frames = (seg_frames * repeat)[:target_count]
    else:
        seg_frames = seg_frames[:target_count]

    # 提取视频音频
    video_audio = b''
    if need_audio and vpath:
        video_audio = extract_video_audio(vpath, 0.0, end_sec)
    
    return seg_frames, video_audio, vpath


def extract_openvid_frames(duration_s: float, fps: int = 1) -> List[Any]:
    """
    从 openvid 选一条视频抽帧，不够就循环补齐到 ceil(duration_s*fps)。
    
    参数:
        duration_s: 需要的总时长（秒）
        fps: 帧率
        
    返回:
        视频帧列表（base64 编码）
        
    异常:
        RuntimeError: 如果抽帧失败
    """
    if duration_s <= 0:
        return []
    if fps <= 0:
        return []

    target_count = max(1, int(duration_s * fps))  # 向下取整，如 3.6秒 → 3帧
    src_fps = 10

    # 按配置比例从各数据集随机选择视频
    max_tries = 5
    raw_frames: List[Any] = []
    end_sec = max(0.1, ceil_to_chunk(duration_s, 0.1))
    for _ in range(max_tries):
        vpath = select_random_video()
        _, _, _, raw_frames = extract_frames_fps(
            vpath=vpath,
            fps=src_fps,
            start_sec=0.0,
            end_sec=end_sec,
            to_base64=True,
            to_pilimg=False,
        )
        if raw_frames:
            break

    if not raw_frames:
        raise RuntimeError("audio2omni: openvid 抽帧失败（连续多次无帧返回）")

    # 计算实际视频时长（基于抽到的帧数）
    # 如果视频短于请求时长，raw_frames 会少于预期
    actual_video_duration = len(raw_frames) / src_fps
    
    # 计算基于实际视频时长的帧数（不是请求时长）
    # 这样每帧才能正确代表 1 秒的视频内容
    actual_frame_count = max(1, int(actual_video_duration * fps))  # 向下取整
    
    # 先从 raw_frames 中抽取正确数量的帧
    seg_frames = downsample_frames(raw_frames, actual_frame_count)
    if not seg_frames:
        raise RuntimeError("audio2omni: openvid 抽帧下采样后为空")

    # 如果视频短于请求时长，循环播放补齐到 target_count
    if len(seg_frames) < target_count:
        repeat = (target_count // len(seg_frames)) + 1
        seg_frames = (seg_frames * repeat)[:target_count]
    else:
        seg_frames = seg_frames[:target_count]

    return seg_frames


def inject_frames_to_dict_conversations(
    conversations: List[Dict[str, Any]], 
    fps: int = 1
) -> None:
    """
    为 Dict 格式的对话数据注入随机视频帧。
    
    适用于 SKVoiceCloneIterator 等使用 List[Dict[str, Any]] 格式对话的场景。
    
    参数:
        conversations: 对话列表，格式如：
            [
                {"role": "system", "content": [{"type": "audio", "audio_buffer": ...}]},
                {"role": "user", "content": [{"type": "text", "text": ...}]},
                {"role": "assistant", "content": [{"type": "audio", "audio_buffer": ...}]}
            ]
        fps: 帧率，默认 1
        
    返回:
        无返回值，直接修改传入的 conversations
        
    说明:
        - 仅给含有音频的 user 轮次注入视频帧
        - user 轮开头随机 0-10 秒空白（有视频和视频音频）
        - user audio 开始后，音频是 user audio + 视频音频混合
        - 如果已有视频帧则跳过注入
        - 会设置每轮的 start/end 时间戳
    """
    if not conversations:
        return

    # 若已有视频帧，直接跳过注入（避免破坏原始视频/图像）
    for conv in conversations:
        content_list = conv.get("content", [])
        if any(c.get("type") == "frame_list" for c in content_list):
            return

    def _audio_dur_of_conv(conv: Dict[str, Any]) -> float:
        """计算单轮对话中的音频总时长"""
        from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
        dur = 0.0
        for c in conv.get("content", []):
            if c.get("type") != "audio":
                continue
            audio_buf = c.get("audio_buffer")
            if not audio_buf:
                continue
            try:
                at = AudioTensor.from_bytes(audio_buf, target_sr=16000, mono=True)
                dur += at.duration
            except Exception:
                pass
        return dur
    
    def _get_audio_buffer(conv: Dict[str, Any]) -> bytes:
        """获取对话中的第一个 audio_buffer"""
        for c in conv.get("content", []):
            if c.get("type") == "audio" and c.get("audio_buffer"):
                return c["audio_buffer"]
        return b''
    
    def _set_audio_buffer(conv: Dict[str, Any], new_audio: bytes) -> None:
        """设置对话中第一个 audio 的 audio_buffer"""
        for c in conv.get("content", []):
            if c.get("type") == "audio":
                c["audio_buffer"] = new_audio
                return

    # 计算每一轮的音频时长（只按 audio 计时，system 的 ref audio 不占时间）
    per_conv_audio_dur = [
        0.0 if conv.get("role") == "system" else _audio_dur_of_conv(conv) 
        for conv in conversations
    ]
    
    # 判断哪些轮次需要帧：user 轮都需要帧（assistant 不配视频）
    per_conv_need_frames: List[bool] = []
    # 为每个需要帧的 user 轮生成时长
    # - 有audio：随机0-10秒前缀 + 音频时长
    # - 只有text：随机5-10秒视频
    per_conv_prefix_dur: List[float] = []
    for i, conv in enumerate(conversations):
        role = conv.get("role")
        if role == "system":
            per_conv_need_frames.append(False)
            per_conv_prefix_dur.append(0.0)
            continue
        # user 轮都需要帧
        if role == "user":
            per_conv_need_frames.append(True)
            if per_conv_audio_dur[i] > 0.0:
                # 有audio：随机 0-10 秒前缀
                prefix = random.uniform(0, 10)
            else:
                # 只有text：随机 5-10 秒视频（作为总时长）
                prefix = random.uniform(5, 10)
            per_conv_prefix_dur.append(ceil_to_chunk(prefix, 0.1))
        else:
            per_conv_need_frames.append(False)
            per_conv_prefix_dur.append(0.0)
    
    # 计算每轮的总时长（前缀 + 音频）
    # 注意：不需要帧的轮次（如assistant）仍然需要累加音频时长
    per_conv_total_dur = [
        ceil_to_chunk(per_conv_prefix_dur[i] + per_conv_audio_dur[i], 0.1) if per_conv_need_frames[i] 
        else ceil_to_chunk(per_conv_audio_dur[i], 0.1)
        for i in range(len(conversations))
    ]

    # 设置连续时间轴
    current = 0.0
    for i, conv in enumerate(conversations):
        conv["start"] = float(current)
        current = ceil_to_chunk(current + per_conv_total_dur[i], 0.1)
        conv["end"] = float(current)

    total_duration = current
    if total_duration <= 0:
        return

    # 没有需要注入帧的轮次就直接结束（避免无意义抽帧）
    if not any(per_conv_need_frames):
        return

    # 生成一段连续视频帧和视频音频
    full_frames, video_audio, vpath = extract_openvid_frames_with_audio(
        duration_s=total_duration, fps=fps, need_audio=True
    )

    # 给有音频的 user 轮次注入帧，并混合音频
    for i, (conv, need_frames) in enumerate(zip(conversations, per_conv_need_frames)):
        if not need_frames:
            continue
        
        start_sec = conv.get("start", 0)
        end_sec = conv.get("end", 0)
        prefix_dur = per_conv_prefix_dur[i]
        
        # 注入视频帧（帧数 = 音频长度向下取整）
        start_idx = int(start_sec * fps)
        end_idx = int(end_sec * fps)  # 向下取整，保证视频不超过音频长度
        if end_idx > start_idx:
            frame_slice = full_frames[start_idx:end_idx]
            if frame_slice:
                conv["content"].append({
                    "type": "frame_list", 
                    "frame_list": frame_slice, 
                    "fps": fps
                })
        
        # 处理音频（确保音频和视频等长）
        # 新流程：先 pad 音频，再混合视频音轨，保证时长一致
        user_audio = _get_audio_buffer(conv)
        if user_audio:
            # 获取用户原始音频的峰值（用于 mix 时的音量基准）
            user_audio_peak = get_audio_peak(user_audio)
            
            # 有audio：先 pad，再混合视频音轨
            if prefix_dur > 0:
                # 1. 对 user_audio 前面 pad 随机背景音
                padded_audio = pad_audio_front(user_audio, prefix_dur, sr=16000)
            else:
                padded_audio = user_audio
            
            # 2. 提取整段视频音轨（与 padded_audio 等长）
            total_dur = end_sec - start_sec
            if vpath:
                video_audio = extract_video_audio(vpath, start_sec, end_sec)
            else:
                video_audio = b''
            
            # 3. 混合 padded_audio 和 video_audio
            # 以用户原始音频峰值为基准（而非 padded 后的峰值），确保视频音轨不盖过语音
            if video_audio:
                final_audio = mix_audio_bytes(padded_audio, video_audio, volume_ratio=0.1, reference_peak=user_audio_peak)
            else:
                final_audio = padded_audio
            
            _set_audio_buffer(conv, final_audio)
        else:
            # 只有text：用视频音频作为audio（5-10秒）
            if vpath:
                video_audio_for_text = extract_video_audio(vpath, start_sec, end_sec)
                if video_audio_for_text:
                    # 添加audio content
                    conv["content"].append({
                        "type": "audio",
                        "audio_buffer": video_audio_for_text
                    })


def inject_frames_to_mmconv_conversations(
    conversations: List["MMConvChatItem"], 
    fps: int = 1
) -> None:
    """
    为 MMConvChatItem 格式的对话数据注入随机视频帧。
    
    适用于 iter_func.py 中使用 List[MMConvChatItem] 格式对话的场景。
    
    参数:
        conversations: MMConvChatItem 对话列表
        fps: 帧率，默认 1
        
    返回:
        无返回值，直接修改传入的 conversations
        
    说明:
        - 仅给含有音频的 user 轮次注入视频帧
        - user 轮开头随机 0-10 秒空白（有视频和视频音频）
        - user audio 开始后，音频是 user audio + 视频音频混合
        - 如果已有视频帧则跳过注入
        - 会设置每轮的 start/end 时间戳
    """
    from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import FrameContent

    if not conversations:
        return

    # 若已有视频帧，直接跳过注入（避免破坏原始视频/图像）
    if any(any(getattr(c, "type", None) == "frame_list" for c in conv.content) for conv in conversations):
        return

    def _audio_dur_of_conv(conv: "MMConvChatItem") -> float:
        """计算单轮对话中的音频总时长"""
        from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
        dur = 0.0
        for c in conv.content:
            if getattr(c, "type", None) != "audio":
                continue
            audio_buf = getattr(c, "audio_buffer", None)
            if not audio_buf:
                continue
            try:
                at = AudioTensor.from_bytes(audio_buf, target_sr=16000, mono=True)
                dur += at.duration
            except Exception:
                pass
        return dur
    
    def _get_audio_buffer(conv: "MMConvChatItem") -> bytes:
        """获取对话中的第一个 audio_buffer"""
        for c in conv.content:
            if getattr(c, "type", None) == "audio":
                buf = getattr(c, "audio_buffer", None)
                if buf:
                    return buf
        return b''
    
    def _set_audio_buffer(conv: "MMConvChatItem", new_audio: bytes) -> None:
        """设置对话中第一个 audio 的 audio_buffer"""
        for c in conv.content:
            if getattr(c, "type", None) == "audio":
                c.audio_buffer = new_audio
                return

    # 计算每一轮的音频时长（只按 audio 计时，system 的 ref audio 不占时间）
    per_conv_audio_dur = [
        0.0 if conv.role == "system" else _audio_dur_of_conv(conv) 
        for conv in conversations
    ]
    
    # 判断哪些轮次需要帧：user 轮都需要帧（assistant 不配视频）
    per_conv_need_frames: List[bool] = []
    # 为每个需要帧的 user 轮生成时长
    # - 有audio：随机0-10秒前缀 + 音频时长
    # - 只有text：随机5-10秒视频
    per_conv_prefix_dur: List[float] = []
    for i, conv in enumerate(conversations):
        role = conv.role
        if role == "system":
            per_conv_need_frames.append(False)
            per_conv_prefix_dur.append(0.0)
            continue
        # user 轮都需要帧
        if role == "user":
            per_conv_need_frames.append(True)
            if per_conv_audio_dur[i] > 0.0:
                # 有audio：随机 0-10 秒前缀
                prefix = random.uniform(0, 10)
            else:
                # 只有text：随机 5-10 秒视频（作为总时长）
                prefix = random.uniform(5, 10)
            per_conv_prefix_dur.append(ceil_to_chunk(prefix, 0.1))
        else:
            per_conv_need_frames.append(False)
            per_conv_prefix_dur.append(0.0)
    
    # 计算每轮的总时长（前缀 + 音频）
    # 注意：不需要帧的轮次（如assistant）仍然需要累加音频时长
    per_conv_total_dur = [
        ceil_to_chunk(per_conv_prefix_dur[i] + per_conv_audio_dur[i], 0.1) if per_conv_need_frames[i] 
        else ceil_to_chunk(per_conv_audio_dur[i], 0.1)
        for i in range(len(conversations))
    ]

    # 设置连续时间轴
    current = 0.0
    for i, conv in enumerate(conversations):
        conv.start = float(current)
        current = ceil_to_chunk(current + per_conv_total_dur[i], 0.1)
        conv.end = float(current)

    total_duration = current
    if total_duration <= 0:
        return

    # 没有需要注入帧的轮次就直接结束（避免无意义抽帧）
    if not any(per_conv_need_frames):
        return

    # 生成一段连续视频帧和视频音频
    full_frames, video_audio, vpath = extract_openvid_frames_with_audio(
        duration_s=total_duration, fps=fps, need_audio=True
    )

    # 给有音频的 user 轮次注入帧，并混合音频
    for i, (conv, need_frames) in enumerate(zip(conversations, per_conv_need_frames)):
        if not need_frames:
            continue
        
        start_sec = conv.start
        end_sec = conv.end
        prefix_dur = per_conv_prefix_dur[i]
        
        # 注入视频帧（帧数 = 音频长度向下取整）
        start_idx = int(start_sec * fps)
        end_idx = int(end_sec * fps)  # 向下取整，保证视频不超过音频长度
        if end_idx > start_idx:
            frame_slice = full_frames[start_idx:end_idx]
            if frame_slice:
                conv.content.append(FrameContent(type="frame_list", frame_list=frame_slice, fps=fps))
        
        # 处理音频（确保音频和视频等长）
        # 新流程：先 pad 音频，再混合视频音轨，保证时长一致
        user_audio = _get_audio_buffer(conv)
        if user_audio:
            # 获取用户原始音频的峰值（用于 mix 时的音量基准）
            user_audio_peak = get_audio_peak(user_audio)
            
            # 有audio：先 pad，再混合视频音轨
            if prefix_dur > 0:
                # 1. 对 user_audio 前面 pad 随机背景音
                padded_audio = pad_audio_front(user_audio, prefix_dur, sr=16000)
            else:
                padded_audio = user_audio
            
            # 2. 提取整段视频音轨（与 padded_audio 等长）
            total_dur = end_sec - start_sec
            if vpath:
                video_audio = extract_video_audio(vpath, start_sec, end_sec)
            else:
                video_audio = b''
            
            # 3. 混合 padded_audio 和 video_audio
            # 以用户原始音频峰值为基准（而非 padded 后的峰值），确保视频音轨不盖过语音
            if video_audio:
                final_audio = mix_audio_bytes(padded_audio, video_audio, volume_ratio=0.1, reference_peak=user_audio_peak)
            else:
                final_audio = padded_audio
            
            _set_audio_buffer(conv, final_audio)
        else:
            # 只有text：用视频音频作为audio（5-10秒）
            if vpath:
                from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import AudioContent
                video_audio_for_text = extract_video_audio(vpath, start_sec, end_sec)
                if video_audio_for_text:
                    # 添加audio content
                    conv.content.append(AudioContent(type="audio", audio_buffer=video_audio_for_text))


# ============================================================================
# 双工数据 audio2omni 处理函数
# ============================================================================

def _extract_single_video_segment(
    remaining_duration: float,
    fps: int,
    src_fps: int = 10
) -> Tuple[List[Any], bytes, float]:
    """
    从随机视频中抽取一段帧和音轨。
    
    参数:
        remaining_duration: 还需要的时长（秒）
        fps: 目标帧率
        src_fps: 源视频帧率
        
    返回:
        (帧列表, 音频bytes, 实际抽取的时长秒数)
    """
    max_tries = 5
    raw_frames: List[Any] = []
    vpath = ''
    end_sec = max(0.1, ceil_to_chunk(remaining_duration, 0.1))
    
    for _ in range(max_tries):
        vpath = select_random_video()
        _, _, _, raw_frames = extract_frames_fps(
            vpath=vpath,
            fps=src_fps,
            start_sec=0.0,
            end_sec=end_sec,
            to_base64=True,
            to_pilimg=False,
        )
        if raw_frames:
            break
    
    if not raw_frames:
        return [], b'', 0.0
    
    # 计算实际视频时长
    actual_video_duration = len(raw_frames) / src_fps
    
    # 计算实际帧数
    actual_frame_count = max(1, int(actual_video_duration * fps))
    
    # 下采样
    seg_frames = downsample_frames(raw_frames, actual_frame_count)
    
    # 提取音轨
    video_audio = extract_video_audio(vpath, 0.0, actual_video_duration)
    
    return seg_frames, video_audio, actual_video_duration


def _extract_seamless_listen_speak_frames(
    train_unit: "TurnAwareDuplexTrainUnit",
    fps: int,
    target_frame_count: int,
    duration: float,
) -> Tuple[List[Any], bytes]:
    """
    根据 ai_turns 从 seamless listen/speak 视频对中拼接帧。
    
    规则：
    - ai_turns 期间 → listen 视频
    - 其余时间 → speak 视频
    
    参数:
        train_unit: TurnAwareDuplexTrainUnit 实例（需要有 ai_turns）
        fps: 目标帧率
        target_frame_count: 目标帧数
        duration: 总时长（秒）
        
    返回:
        (拼接后的帧列表, 视频音轨) 或 ([], b"") 如果失败
    """
    # 1. 随机选一对 listen/speak 视频
    listen_path, speak_path = _select_random_seamless_listen_speak()
    if not listen_path or not speak_path:
        return ([], b"")
    
    if not os.path.exists(listen_path) or not os.path.exists(speak_path):
        return ([], b"")
    
    # 2. 计算时间段
    # 规则：ai_turns 期间 → listen 视频，其余时间 → speak 视频
    ai_turns = train_unit.ai_turns or []
    
    # 构建时间段列表：[(start, end, is_speak), ...]
    # is_speak=True → speak 视频（非 AI 说话时间）
    # is_speak=False → listen 视频（AI 说话时间）
    segments = []
    current_time = 0.0
    
    for turn in ai_turns:
        turn_start = turn.start
        turn_end = turn.end
        
        # 非 AI 说话时间 → speak
        if turn_start > current_time:
            segments.append((current_time, turn_start, True))  # speak
        
        # AI 说话时间 → listen
        if turn_end > turn_start:
            segments.append((turn_start, turn_end, False))  # listen
        
        current_time = max(current_time, turn_end)
    
    # 最后的非 AI 时间 → speak
    if current_time < duration:
        segments.append((current_time, duration, True))  # speak
    
    # 如果没有时间段，返回空
    if not segments:
        return ([], b"")
    
    # 3. 从各视频抽取对应时间段的帧
    src_fps = 10  # 与单工一致，避免抽帧过多
    max_extract_duration = min(duration * 1.2, 90.0)
    
    # 缓存视频帧（避免重复抽取）
    listen_frames_cache: List[Any] = []
    speak_frames_cache: List[Any] = []
    
    # 抽取 listen 视频帧
    _, _, _, listen_frames_cache = extract_frames_fps(
        vpath=listen_path,
        fps=src_fps,
        start_sec=0.0,
        end_sec=max_extract_duration,
        to_base64=True,
        to_pilimg=False,
    )
    
    # 抽取 speak 视频帧
    _, _, _, speak_frames_cache = extract_frames_fps(
        vpath=speak_path,
        fps=src_fps,
        start_sec=0.0,
        end_sec=max_extract_duration,
        to_base64=True,
        to_pilimg=False,
    )
    
    if not listen_frames_cache and not speak_frames_cache:
        return ([], b"")
    
    # 4. 按时间段拼接帧
    combined_frames = []
    
    for seg_start, seg_end, is_speak in segments:
        # 计算这个时间段需要的帧数
        seg_duration = seg_end - seg_start
        seg_frame_count = max(1, int(seg_duration * fps))
        
        # 选择视频源
        source_frames = speak_frames_cache if is_speak else listen_frames_cache
        
        if not source_frames:
            # 没有帧，用另一个视频的帧替代
            source_frames = listen_frames_cache if is_speak else speak_frames_cache
        
        if not source_frames:
            continue
        
        # 计算在源视频中的位置（使用 seg_start 作为偏移）
        # 为了视觉连续性，从视频开头开始取帧，然后循环
        start_frame_idx = int(seg_start * src_fps) % len(source_frames)
        
        # 下采样到目标帧率
        source_video_duration = len(source_frames) / src_fps
        source_frame_count = max(1, int(source_video_duration * fps))
        downsampled = downsample_frames(source_frames, source_frame_count)
        
        # 从 downsampled 中取帧（同类型视频内循环，保持 speak/listen 语义且无静止帧）
        for i in range(seg_frame_count):
            idx = i % len(downsampled)  # 在同类型视频内循环
            combined_frames.append(downsampled[idx])
    
    # 5. 确保帧数正确（用最后时间段对应的视频循环填充，保持语义且无静止帧）
    if len(combined_frames) < target_frame_count:
        # 确定最后一个时间段是 speak 还是 listen
        last_is_speak = segments[-1][2] if segments else True
        fill_frames = speak_frames_cache if last_is_speak else listen_frames_cache
        if not fill_frames:
            fill_frames = listen_frames_cache if last_is_speak else speak_frames_cache
        
        if fill_frames:
            # 下采样 fill_frames 到目标帧率
            fill_video_duration = len(fill_frames) / src_fps
            fill_frame_count = max(1, int(fill_video_duration * fps))
            fill_downsampled = downsample_frames(fill_frames, fill_frame_count)
            
            # 循环填充
            fill_idx = 0
            while len(combined_frames) < target_frame_count:
                combined_frames.append(fill_downsampled[fill_idx % len(fill_downsampled)])
                fill_idx += 1
    elif len(combined_frames) > target_frame_count:
        combined_frames = combined_frames[:target_frame_count]
    
    # 6. 提取视频音轨（只用 speak 视频的音轨作为背景音）
    video_audio = extract_video_audio(speak_path, 0.0, duration)
    
    return (combined_frames, video_audio or b"")


def _extract_seamless_listen_speak_frames_offline(
    train_unit: "TurnAwareDuplexTrainUnit",
    fps: int,
    target_frame_count: int,
    duration: float,
) -> Tuple[List[Any], bytes]:
    """
    离线帧版本：根据 ai_turns 从预抽取的 seamless listen/speak 帧中拼接。
    
    使用 offline_random_video/seamless/ 目录下的预抽帧结果。
    
    参数:
        train_unit: TurnAwareDuplexTrainUnit 实例
        fps: 目标帧率
        target_frame_count: 目标帧数
        duration: 总时长（秒）
        
    返回:
        (拼接后的帧列表, 视频音轨) 或 ([], b"") 如果失败
    """
    # 1. 随机选择一个 seamless 配对，加载离线帧
    listen_jpg_dir, listen_audio_path, speak_jpg_dir, speak_audio_path = _select_random_offline_seamless()
    
    if not listen_jpg_dir or not speak_jpg_dir:
        # 没有有效的离线帧，返回空
        return ([], b"")
    
    listen_frames_cache = _load_offline_frames_from_dir(listen_jpg_dir)
    speak_frames_cache = _load_offline_frames_from_dir(speak_jpg_dir)
    listen_audio = _load_offline_audio(listen_audio_path)
    speak_audio = _load_offline_audio(speak_audio_path)
    
    if not listen_frames_cache and not speak_frames_cache:
        return ([], b"")
    
    src_fps = OFFLINE_FRAMES_FPS
    
    # 2. 计算时间段（与原函数相同）
    ai_turns = train_unit.ai_turns or []
    segments = []
    current_time = 0.0
    
    for turn in ai_turns:
        turn_start = turn.start
        turn_end = turn.end
        
        if turn_start > current_time:
            segments.append((current_time, turn_start, True))  # speak
        
        if turn_end > turn_start:
            segments.append((turn_start, turn_end, False))  # listen
        
        current_time = max(current_time, turn_end)
    
    if current_time < duration:
        segments.append((current_time, duration, True))  # speak
    
    if not segments:
        return ([], b"")
    
    # 3. 按时间段拼接帧（与原函数相同）
    combined_frames = []
    
    for seg_start, seg_end, is_speak in segments:
        seg_duration = seg_end - seg_start
        seg_frame_count = max(1, int(seg_duration * fps))
        
        source_frames = speak_frames_cache if is_speak else listen_frames_cache
        
        if not source_frames:
            source_frames = listen_frames_cache if is_speak else speak_frames_cache
        
        if not source_frames:
            continue
        
        start_frame_idx = int(seg_start * src_fps) % len(source_frames)
        source_video_duration = len(source_frames) / src_fps
        source_frame_count = max(1, int(source_video_duration * fps))
        downsampled = downsample_frames(source_frames, source_frame_count)
        
        for i in range(seg_frame_count):
            idx = i % len(downsampled)
            combined_frames.append(downsampled[idx])
    
    # 4. 确保帧数正确
    if len(combined_frames) < target_frame_count:
        last_is_speak = segments[-1][2] if segments else True
        fill_frames = speak_frames_cache if last_is_speak else listen_frames_cache
        if not fill_frames:
            fill_frames = listen_frames_cache if last_is_speak else speak_frames_cache
        
        if fill_frames:
            fill_video_duration = len(fill_frames) / src_fps
            fill_frame_count = max(1, int(fill_video_duration * fps))
            fill_downsampled = downsample_frames(fill_frames, fill_frame_count)
            
            fill_idx = 0
            while len(combined_frames) < target_frame_count:
                combined_frames.append(fill_downsampled[fill_idx % len(fill_downsampled)])
                fill_idx += 1
    elif len(combined_frames) > target_frame_count:
        combined_frames = combined_frames[:target_frame_count]
    
    # 5. 使用离线音轨（speak 视频的音轨）
    video_audio = speak_audio
    
    return (combined_frames, video_audio or b"")


def inject_frames_to_duplex_unit(
    train_unit: "TurnAwareDuplexTrainUnit",
    fps: int = 10,
) -> "TurnAwareDuplexTrainUnit":
    """
    为双工训练单元处理视频帧和背景音（audio2omni_duplex）。
    
    - has_video=False：注入随机视频帧 + 混合背景音
    - has_video=True：提取已有视频的音轨并混合到 raw_audio
    
    只使用 ego4d_wo_speech 和 seamless_wo_speech 两个长视频数据集。
    时长不足时循环播放同一视频。
    背景音混合到 raw_audio（跟单工 audio2omni 一样）。
    
    参数:
        train_unit: TurnAwareDuplexTrainUnit 实例
        fps: 帧率（默认 10fps，每秒 10 帧）
        
    返回:
        处理后的 train_unit（原地修改并返回）
        
    处理逻辑:
        A) has_video=False:
            1. 从 ego4d/seamless 中随机选一条视频
            2. 抽取该视频的所有帧，时长不足则循环播放
            3. 提取视频音轨作为背景音，没有则生成随机背景音
            4. 背景音 mix 到 raw_audio
            5. 设置 raw_frame 和 has_video=True
        B) has_video=True:
            1. 从 video_path 提取音轨
            2. 背景音 mix 到 raw_audio
    """
    from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
        AudioContent, FrameContent
    )
    from modelbest_audio_dataset.utils.audio_tensor import AudioTensor, silence as at_silence
    from pydub import AudioSegment as PydubAudioSegment  # 仅用于兼容检查
    
    duration = train_unit.duration
    if duration <= 0:
        return train_unit
    
    # 如果 raw_audio 为 None，自动生成静音音频（用于 VC 等场景）
    if train_unit.raw_audio is None:
        silent_at = at_silence(duration, sr=16000, channels=1, unit="sec")
        train_unit.raw_audio = AudioContent(
            type="audio",
            audio_buffer=silent_at.to_bytes(format='WAV')
        )
    
    # 获取 raw_audio 的实际时长（bgm 需要与 raw_audio 等长）
    raw_audio_bytes = train_unit.raw_audio.audio_buffer
    
    # 如果 audio_buffer 是 AudioSegment 类型（来自 processors.py），转换为 bytes
    if isinstance(raw_audio_bytes, PydubAudioSegment):
        from modelbest_audio_dataset.utils.audio_tensor import _audiosegment_to_tensor
        at = _audiosegment_to_tensor(raw_audio_bytes)
        raw_audio_bytes = at.to_bytes(format='WAV')
        train_unit.raw_audio = AudioContent(
            type="audio",
            audio_buffer=raw_audio_bytes
        )
    
    # 用 AudioTensor 获取时长
    try:
        raw_audio_at = AudioTensor.from_bytes(raw_audio_bytes, target_sr=16000, mono=True)
        raw_audio_duration = raw_audio_at.duration
    except Exception:
        raw_audio_duration = duration
    target_bgm_duration = raw_audio_duration
    
    # ========== 计算随机前缀 pad 时长 ==========
    # 先计算 prefix_dur，然后更新 duration 和 ai_turns（在选视频之前）
    # 这样视频提取时就使用新的 duration，pad 部分的视频和音频是连续的
    prefix_dur = 0.0
    if DUPLEX_RANDOM_PREFIX_PAD and not train_unit.has_video:
        prefix_dur = random.uniform(DUPLEX_PREFIX_PAD_MIN, DUPLEX_PREFIX_PAD_MAX)
        prefix_dur = round(prefix_dur, 1)  # 保留一位小数
        
        if prefix_dur > 0:
            # 更新 duration（视频提取时会使用新的 duration）
            train_unit.duration = duration + prefix_dur
            duration = train_unit.duration
            target_bgm_duration = duration  # 背景音也要用新的 duration
            
            # 偏移 ai_turns 的所有时间（加上 prefix_dur）
            if train_unit.ai_turns:
                for turn in train_unit.ai_turns:
                    turn._apply_time_offset(prefix_dur)  # 包括词级时间戳
            
            # 偏移 start_time 和 end_time
            if train_unit.start_time is not None:
                train_unit.start_time += prefix_dur
            if train_unit.end_time is not None:
                train_unit.end_time += prefix_dur
    
    # ========== A) has_video=True: 只提取已有视频的音轨并混合 ==========
    if train_unit.has_video:
        vpath = train_unit.video_path
        
        if not vpath or not os.path.exists(vpath):
            # 没有视频路径，生成随机背景音
            bgm_audio = generate_random_audio_wav(target_bgm_duration)
            if bgm_audio and raw_audio_bytes:
                raw_audio_peak = get_audio_peak(raw_audio_bytes)
                mixed_audio = mix_audio_bytes(raw_audio_bytes, bgm_audio, volume_ratio=0.1, reference_peak=raw_audio_peak)
                train_unit.raw_audio = AudioContent(
                    type="audio",
                    audio_buffer=mixed_audio
                )
            return train_unit
        
        # 提取视频音轨（使用 start_time 和 raw_audio_duration）
        video_audio = extract_video_audio(vpath, train_unit.start_time, train_unit.start_time + raw_audio_duration)
        
        if video_audio:
            from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
            
            # 用 AudioTensor 处理：一次解码，循环拼接用 numpy，最后才转 bytes
            at = AudioTensor.from_bytes(video_audio, target_sr=16000, mono=True)
            
            # 如果音轨短于目标时长，计算需要重复多少次，一次性拼接
            if at.duration < target_bgm_duration:
                repeat_times = int(target_bgm_duration / at.duration) + 1
                parts = [at] * repeat_times
                at = parts[0].concat(*parts[1:])
            
            # 截断到目标时长
            at = at.slice(0, target_bgm_duration, unit="sec")
            bgm_audio = at.to_bytes(format='WAV')
            
            # 有视频音轨：直接叠加（保持原始音量，不压制）
            if raw_audio_bytes:
                mixed_audio = _mix_audio_direct(raw_audio_bytes, bgm_audio)
                train_unit.raw_audio = AudioContent(
                    type="audio",
                    audio_buffer=mixed_audio
                )
        else:
            # 视频没有音轨，生成随机背景音
            bgm_audio = generate_random_audio_wav(target_bgm_duration)
            if bgm_audio and raw_audio_bytes:
                raw_audio_peak = get_audio_peak(raw_audio_bytes)
                mixed_audio = mix_audio_bytes(raw_audio_bytes, bgm_audio, volume_ratio=0.1, reference_peak=raw_audio_peak)
                train_unit.raw_audio = AudioContent(
                    type="audio",
                    audio_buffer=mixed_audio
                )
        
        return train_unit
    
    # ========== B) has_video=False: 注入随机视频帧 + 混合背景音 ==========
    # 计算需要的帧数（向下取整）
    target_frame_count = max(1, int(duration * fps))
    
    # ========== B.0) 按 VIDEO_DATASETS 权重选择数据集 ==========
    # 0=ego4d (60%), 1=seamless (40%)
    dataset_index = _select_random_dataset_index_duplex()
    
    # ========== B.1) 如果选中 seamless 且开启 listen/speak 模式 ==========
    # 条件：选中 seamless (index=1) 且 USE_SEAMLESS_LISTEN_SPEAK=True 且有 ai_turns
    use_seamless_listen_speak = (
        dataset_index == 1  # 选中 seamless
        and USE_SEAMLESS_LISTEN_SPEAK 
        and train_unit.ai_turns
    )
    if use_seamless_listen_speak:
        # 实验：使用离线帧
        if USE_OFFLINE_FRAMES:
            seg_frames, video_audio = _extract_seamless_listen_speak_frames_offline(
                train_unit=train_unit,
                fps=fps,
                target_frame_count=target_frame_count,
                duration=duration,
            )
        else:
            seg_frames, video_audio = _extract_seamless_listen_speak_frames(
                train_unit=train_unit,
                fps=fps,
                target_frame_count=target_frame_count,
                duration=duration,
            )
        
        if seg_frames:
            # 设置 raw_frame
            train_unit.raw_frame = FrameContent(
                type="frame_list",
                frame_list=seg_frames,
                fps=fps
            )
            train_unit.has_video = True
            train_unit.raw_video_fps = fps
            
            # 先 pad raw_audio（用静音占位，后面一次性混合视频音轨）
            if prefix_dur > 0 and raw_audio_bytes:
                raw_audio_bytes = pad_audio_front_with_source(
                    raw_audio_bytes, prefix_dur, source_audio=None, sr=16000  # 用静音 pad
                )
                train_unit.raw_audio = AudioContent(
                    type="audio",
                    audio_buffer=raw_audio_bytes
                )
            
            # 混合背景音（视频音轨 [0, total_duration) 一次性混合，保持连续）
            if video_audio:
                from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
                
                # 用 AudioTensor 处理
                at = AudioTensor.from_bytes(video_audio, target_sr=16000, mono=True)
                
                # 如果音轨短于目标时长，计算需要重复多少次，一次性拼接
                if at.duration < target_bgm_duration:
                    repeat_times = int(target_bgm_duration / at.duration) + 1
                    parts = [at] * repeat_times
                    at = parts[0].concat(*parts[1:])
                
                # 截断到目标时长
                at = at.slice(0, target_bgm_duration, unit="sec")
                bgm_audio = at.to_bytes(format='WAV')
                
                # 有视频音轨：直接叠加
                if raw_audio_bytes:
                    mixed_audio = _mix_audio_direct(raw_audio_bytes, bgm_audio)
                    train_unit.raw_audio = AudioContent(
                        type="audio",
                        audio_buffer=mixed_audio
                    )
            else:
                # 没有视频音轨，生成随机背景音
                bgm_audio = generate_random_audio_wav(target_bgm_duration)
                if bgm_audio and raw_audio_bytes:
                    raw_audio_peak = get_audio_peak(raw_audio_bytes)
                    mixed_audio = mix_audio_bytes(raw_audio_bytes, bgm_audio, volume_ratio=0.1, reference_peak=raw_audio_peak)
                    train_unit.raw_audio = AudioContent(
                        type="audio",
                        audio_buffer=mixed_audio
                    )
            
            return train_unit
    
    # ========== B.2) 使用选中的数据集视频（ego4d 或 seamless_wo_speech）==========
    
    # 使用离线帧
    if USE_OFFLINE_FRAMES:
        # 根据 dataset_index 选择离线帧
        if dataset_index == 0:
            # ego4d
            jpg_dir, audio_path = _select_random_offline_ego4d()
            if not jpg_dir:
                # 没有有效的离线帧，返回原 train_unit
                return train_unit
            raw_frames = _load_offline_frames_from_dir(jpg_dir)
            video_audio_offline = _load_offline_audio(audio_path)
        else:
            # seamless（非 listen/speak 模式，只用一个视频）
            listen_jpg_dir, listen_audio_path, _, _ = _select_random_offline_seamless()
            if not listen_jpg_dir:
                # 没有有效的离线帧，返回原 train_unit
                return train_unit
            raw_frames = _load_offline_frames_from_dir(listen_jpg_dir)
            video_audio_offline = _load_offline_audio(listen_audio_path)
        
        src_fps = OFFLINE_FRAMES_FPS
        
        if not raw_frames:
            return train_unit
        
        # 计算实际抽取到的视频时长
        video_duration = len(raw_frames) / src_fps
        
        # 下采样到目标帧率
        video_frame_count = max(1, int(video_duration * fps))
        seg_frames = downsample_frames(raw_frames, video_frame_count)
        
        # 如果帧数不足，循环播放
        if len(seg_frames) < target_frame_count:
            original_frames = seg_frames[:]
            while len(seg_frames) < target_frame_count:
                seg_frames.extend(original_frames)
            seg_frames = seg_frames[:target_frame_count]
        else:
            seg_frames = seg_frames[:target_frame_count]
        
        # 设置 raw_frame
        train_unit.raw_frame = FrameContent(
            type="frame_list",
            frame_list=seg_frames,
            fps=fps
        )
        train_unit.has_video = True
        train_unit.raw_video_fps = fps
        
        # 先 pad raw_audio
        if prefix_dur > 0 and raw_audio_bytes:
            raw_audio_bytes = pad_audio_front_with_source(
                raw_audio_bytes, prefix_dur, source_audio=None, sr=16000
            )
            train_unit.raw_audio = AudioContent(
                type="audio",
                audio_buffer=raw_audio_bytes
            )
        
        # 混合背景音
        video_audio = video_audio_offline
        if video_audio:
            from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
            
            # 用 AudioTensor 处理
            at = AudioTensor.from_bytes(video_audio, target_sr=16000, mono=True)
            
            # 如果音轨短于目标时长，计算需要重复多少次，一次性拼接
            if at.duration < target_bgm_duration:
                repeat_times = int(target_bgm_duration / at.duration) + 1
                parts = [at] * repeat_times
                at = parts[0].concat(*parts[1:])
            
            # 截断到目标时长
            at = at.slice(0, target_bgm_duration, unit="sec")
            bgm_audio = at.to_bytes(format='WAV')
            
            if raw_audio_bytes:
                mixed_audio = _mix_audio_direct(raw_audio_bytes, bgm_audio)
                train_unit.raw_audio = AudioContent(
                    type="audio",
                    audio_buffer=mixed_audio
                )
        else:
            bgm_audio = generate_random_audio_wav(target_bgm_duration)
            if bgm_audio and raw_audio_bytes:
                raw_audio_peak = get_audio_peak(raw_audio_bytes)
                mixed_audio = mix_audio_bytes(raw_audio_bytes, bgm_audio, volume_ratio=0.1, reference_peak=raw_audio_peak)
                train_unit.raw_audio = AudioContent(
                    type="audio",
                    audio_buffer=mixed_audio
                )
        
        return train_unit
    
    # 原始逻辑：在线抽帧
    max_tries = 10
    vpath = None
    raw_frames = []
    src_fps = 10  # 与单工一致，避免抽帧过多
    
    # 限制抽取的最大时长（避免抽取长视频太慢）
    max_extract_duration = min(duration * 1.2, 90.0)  # 最多抽取 1.2 倍时长或 90 秒
    
    for attempt in range(max_tries):
        vpath = select_random_video_duplex(dataset_index)
        
        # 只抽取需要的时长（加一点余量）
        _, _, _, raw_frames = extract_frames_fps(
            vpath=vpath,
            fps=src_fps,
            start_sec=0.0,
            end_sec=max_extract_duration,  # 限制抽取时长
            to_base64=True,
            to_pilimg=False,
        )
        
        if raw_frames:
            break
    
    if not raw_frames:
        return train_unit
    
    # 计算实际抽取到的视频时长
    video_duration = len(raw_frames) / src_fps
    
    # 下采样到目标帧率
    video_frame_count = max(1, int(video_duration * fps))
    seg_frames = downsample_frames(raw_frames, video_frame_count)
    
    # 如果帧数不足，循环播放
    if len(seg_frames) < target_frame_count:
        original_frames = seg_frames[:]
        while len(seg_frames) < target_frame_count:
            seg_frames.extend(original_frames)
        seg_frames = seg_frames[:target_frame_count]
    else:
        # 截断到目标帧数
        seg_frames = seg_frames[:target_frame_count]
    
    # 设置 raw_frame
    train_unit.raw_frame = FrameContent(
        type="frame_list",
        frame_list=seg_frames,
        fps=fps
    )
    train_unit.has_video = True
    train_unit.raw_video_fps = fps
    
    # 提取视频音轨
    video_audio = extract_video_audio(vpath, 0.0, video_duration)
    
    # 先 pad raw_audio（用静音占位，后面一次性混合视频音轨）
    if prefix_dur > 0 and raw_audio_bytes:
        raw_audio_bytes = pad_audio_front_with_source(
            raw_audio_bytes, prefix_dur, source_audio=None, sr=16000  # 用静音 pad
        )
        train_unit.raw_audio = AudioContent(
            type="audio",
            audio_buffer=raw_audio_bytes
        )
    
    bgm_audio = None
    
    # 混合背景音（视频音轨 [0, total_duration) 一次性混合，保持连续）
    if video_audio:
        from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
        
        # 用 AudioTensor 处理
        at = AudioTensor.from_bytes(video_audio, target_sr=16000, mono=True)
        
        # 如果音轨短于目标时长，计算需要重复多少次，一次性拼接
        if at.duration < target_bgm_duration:
            repeat_times = int(target_bgm_duration / at.duration) + 1
            parts = [at] * repeat_times
            at = parts[0].concat(*parts[1:])
        
        # 截断到目标时长
        at = at.slice(0, target_bgm_duration, unit="sec")
        bgm_audio = at.to_bytes(format='WAV')
        
        # 有视频音轨：直接叠加（保持原始音量，不压制）
        if raw_audio_bytes:
            mixed_audio = _mix_audio_direct(raw_audio_bytes, bgm_audio)
            train_unit.raw_audio = AudioContent(
                type="audio",
                audio_buffer=mixed_audio
            )
    else:
        # 没有视频音轨，生成随机背景音
        bgm_audio = generate_random_audio_wav(target_bgm_duration)
        
        # 随机噪声：用 volume_ratio=0.1 混合
        if bgm_audio and raw_audio_bytes:
            raw_audio_peak = get_audio_peak(raw_audio_bytes)
            mixed_audio = mix_audio_bytes(raw_audio_bytes, bgm_audio, volume_ratio=0.1, reference_peak=raw_audio_peak)
            train_unit.raw_audio = AudioContent(
                type="audio",
                audio_buffer=mixed_audio
            )
    
    # 注入了视频帧后，跳过 HD slice（因为帧已经处理过了）
    train_unit.skip_hd_slice = True
    
    return train_unit
