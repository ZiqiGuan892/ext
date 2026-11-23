from __future__ import annotations

import os
import random
import math
import base64
import yaml
from io import BytesIO
from typing import Any, List, Dict, Tuple

from modelbest_audio_dataset.utils.audio import convert_to_wav, concat_audio_bytes
from modelbest_audio_dataset.utils.conversation_utils import get_prompt, has_usage_mode
import random
import math
import numpy as np
from PIL import Image
from multimodal_common.dataset.utils import detect_repetition_for_caption_zh, detect_repetition_for_caption_en, uniform_sample, concat_images_v3

from multimodal_common.utils.logger import init_logger
logger = init_logger(__name__)

# FPS 动态调整默认值
DEFAULT_VISION_TOKEN_RATE = 64.0

# ==================== Stack/Step 配置 ====================
# 可通过环境变量 STACK_CONFIG_YAML 指定 YAML 配置文件路径
#
# Stack 组合配置：step_sec -> 可选的 (n, m) 组合
# n+m 表示每秒分成2个 segment
# n=1: 第一个是 origin 单帧，第二个是 stack m帧
# n>1: 第一个是 stack n帧，第二个是 stack m帧
# 
# 基础组合（默认可选）：
#   step_sec=0.5  → 2FPS:  1+1
#   step_sec=0.2  → 5FPS:  1+4
#   step_sec=0.1  → 10FPS: 1+9
#   step_sec=0.05 → 17FPS: 1+16 (需要 HIGH_FPS_MODE)
#
# 特殊模式组合（需要对应 usage 才会加入候选）：
# STACK_BALANCED: 加入 n==m 的组合
#   - 0.1:  4+4  (8FPS)
#   - 0.05: 9+9  (18FPS)
# FLEX_STACK: 加入 n!=m 且 n!=1 且 m!=1 的组合
#   - 0.05: 4+9 (13FPS), 4+16 (20FPS)

# 默认配置
_DEFAULT_STACK_CONFIGS_BASE = {
    0.5: [(1, 1)],       # 2FPS
    0.2: [(1, 4)],       # 5FPS
    0.1: [(1, 9)],       # 10FPS
    0.05: [(1, 16)]      # 17FPS
}

# STACK_BALANCED 专属组合（n==m）
_DEFAULT_STACK_CONFIGS_BALANCED = {
    0.1: [(4, 4)],       # 8FPS
    0.05: [(9, 9)]       # 18FPS
}

# FLEX_STACK 专属组合（n!=m 且 n!=1 且 m!=1）
_DEFAULT_STACK_CONFIGS_FLEX = {
    0.05: [(4, 9), (4, 16)]  # 13FPS, 20FPS
}

# 合法 step 值配置：input_fps -> (可选 step 列表, 最小 step 阈值)
# 当 raw_step <= 阈值时从列表中随机选择，否则使用 max(最小低帧率step, raw_step)
# 10fps: step=1(10fps), 2(5fps), 5(2fps), >=10(1fps或更低)
# 20fps: step=1(20fps), 2(10fps), 4(5fps), 10(2fps), >=20(1fps或更低)
_DEFAULT_STEP_CONFIGS = {
    # 1:10fps, 2:5fps, 5:2fps
    10.0: ([1, 2, 5], 5, 10),    # 可选 steps, 阈值, 最小低帧率 step 
    # 1:20fps, 2:10fps, 4:5fps, 10:2fps
    20.0: ([1, 2, 4, 10], 10, 20)
}

# 实际使用的配置（初始化为默认值，可被 YAML 覆盖）
STACK_CONFIGS_BASE = dict(_DEFAULT_STACK_CONFIGS_BASE)
STACK_CONFIGS_BALANCED = dict(_DEFAULT_STACK_CONFIGS_BALANCED)
STACK_CONFIGS_FLEX = dict(_DEFAULT_STACK_CONFIGS_FLEX)
STEP_CONFIGS = dict(_DEFAULT_STEP_CONFIGS)


def _load_stack_configs_from_yaml():
    """从环境变量指定的 YAML 文件加载配置，覆盖实际使用的配置"""
    yaml_path = os.environ.get('STACK_CONFIG_YAML')
    
    if not yaml_path or not os.path.exists(yaml_path):
        return  # 不覆盖，使用默认配置
    
    try:
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # 解析配置，将 list 转换为 tuple
        def parse_stack_config(raw_config):
            result = {}
            for step_sec, combos in raw_config.items():
                result[float(step_sec)] = [tuple(c) for c in combos]
            return result
        
        def parse_step_config(raw_config):
            result = {}
            for fps, values in raw_config.items():
                steps, threshold, min_step = values
                result[float(fps)] = (steps, threshold, min_step)
            return result
        
        # 覆盖全局配置
        global STACK_CONFIGS_BASE, STACK_CONFIGS_BALANCED, STACK_CONFIGS_FLEX, STEP_CONFIGS
        
        if 'stack_configs_base' in config:
            STACK_CONFIGS_BASE = parse_stack_config(config['stack_configs_base'])
        if 'stack_configs_balanced' in config:
            STACK_CONFIGS_BALANCED = parse_stack_config(config['stack_configs_balanced'])
        if 'stack_configs_flex' in config:
            STACK_CONFIGS_FLEX = parse_stack_config(config['stack_configs_flex'])
        if 'step_configs' in config:
            STEP_CONFIGS = parse_step_config(config['step_configs'])
        
        logger.info(f"已从 {yaml_path} 加载 Stack/Step 配置")
        
    except Exception as e:
        logger.warning(f"加载 YAML 配置失败: {e}，使用默认配置")


# 尝试从 YAML 加载配置（如果环境变量设置了）
_load_stack_configs_from_yaml()

def _select_stack_config(step_sec: float, usage: str) -> tuple:
    """
    根据 step_sec 和 usage 选择合适的 (n, m) stack 组合
    
    Args:
        step_sec: 每帧的时间间隔（秒），如 0.1, 0.05 等
        usage: usage mode 字符串
    
    Returns:
        (n, m) 元组，表示每秒分成2个 segment：
        - n=1: 第一个是 origin 单帧，第二个是 stack m帧
        - n>1: 第一个是 stack n帧，第二个是 stack m帧
    """
    # 从基础配置开始
    configs = list(STACK_CONFIGS_BASE.get(step_sec, [(1, 1)]))
    
    # 如果启用 STACK_BALANCED，加入 balanced 专属组合
    if has_usage_mode(usage, 'STACK_BALANCED'):
        configs.extend(STACK_CONFIGS_BALANCED.get(step_sec, []))
    
    # 如果启用 FLEX_STACK，加入 flex 专属组合
    if has_usage_mode(usage, 'FLEX_STACK'):
        configs.extend(STACK_CONFIGS_FLEX.get(step_sec, []))
    
    return random.choice(configs)

def _resample_frames_by_budget(
    frame_list: list,
    audio_duration: float,
    usage: str,
    max_len: int,
    input_fps: float = 10.0,
    vision_token_rate: float = DEFAULT_VISION_TOKEN_RATE,
    audio_token_rate: float = 10.0,
    max_step_sec: float = 5.0  # 最大抽帧间隔（秒），默认 5.0 秒一帧
) -> tuple:
    """
    根据 token budget 动态采样帧序列，budget 现在是 max len - 200
    
    使用采样步长 step 保证时间精度:
    - step = 2, 3, 4, ... 帧间隔（相对于 input_fps 输入）
    - step_sec = step * frame_interval 秒（每帧的时间间隔）
    - 保证 step_sec 是 frame_interval 的整数倍
    
    Args:
        frame_list: input_fps 帧序列
        audio_duration: 音频时长（秒）
        usage: usage mode 字符串
        max_len: 最大序列长度（作为 token budget）
        input_fps: 输入帧率（必须是 10.0）
        vision_token_rate: 每帧视觉 token 数
        audio_token_rate: 每秒音频 token 数
        max_step_sec: 最大抽帧间隔（秒），默认 5.0（每 5 秒一帧）
    
    Returns:
        (resampled_frames, step_sec) - step_sec 是每帧的时间间隔（秒）
    这样做有一个风险，就是这个只支持单轮的，因为是统计这一轮的budget，如果有多轮，需要统计所有轮的budget
    """
    # 断言输入帧率是 10fps 或 20fps（20fps 需要 HIGH_FPS_MODE）
    if input_fps == 20.0:
        assert has_usage_mode(usage, 'HIGH_FPS_MODE'), \
            f"20fps 输入需要启用 HIGH_FPS_MODE，当前 usage: {usage}"
    else:
        assert input_fps == 10.0, f"输入帧率必须是 10fps 或 20fps，当前值: {input_fps}"
    frame_interval = 1.0 / input_fps  # 0.1s
    
    # max_step_sec=5.0 -> max_step=50 (对于 10fps 输入)
    max_step = int(max_step_sec * input_fps)
    
    n_frames = len(frame_list)
    if n_frames == 0:
        return [], 0.0
    
    # 计算音频占用的 tokens
    audio_tokens = audio_duration * (audio_token_rate + 1)
    remaining_budget = max_len - audio_tokens - 300
    
    if remaining_budget <= 0:
        # budget 不足，至少保留 1 帧
        raise ValueError(f"Audio duration {audio_duration}s exceeds max_len {max_len}")
    
    # 计算最大帧数
    max_frames = int(remaining_budget / (vision_token_rate + 2))
    max_frames = max(1, max_frames)
    
    # PREFER_1FPS 模式：优先使用 1fps，如果 budget 允许
    step_for_1fps = int(input_fps)  # 10fps 输入，step=10 得到 1fps
    if (has_usage_mode(usage, 'PREFER_1FPS') and random.random() < 0.5) or not has_usage_mode(usage, 'FLEX_OMNI_INTERLEAVED'):
        step = step_for_1fps
        # 使用上取整：48.5s 视频，485帧，step=10 → 需要 49 帧（0s-48s）
        target_frames_1fps = (n_frames + step - 1) // step
        if target_frames_1fps >= 1 and target_frames_1fps <= max_frames:
            resampled = uniform_sample(frame_list, target_frames_1fps)
            return resampled, 1.0  # step_sec = 1.0

    
    # 必须有 FLEX usage 才能进入动态调整
    if not has_usage_mode(usage, 'FLEX_OMNI_INTERLEAVED'):
        raise ValueError(f"FLEX usage mode not enabled, audio duration {audio_duration}s exceeds max_len {max_len} at 1FPS")
    
    # Flex 模式 - 找最小 step 使得帧数 ≤ max_frames
    # step = ceil(n_frames / max_frames)
    raw_step = max(1, (n_frames + max_frames - 1) // max_frames)
    
    # 限制 step 只能取合法值，使用 STEP_CONFIGS 配置
    step_choices, threshold, min_low_fps_step = STEP_CONFIGS.get(input_fps, ([1, 2, 5], 5, 10))
    if raw_step <= threshold:
        step = random.choice(step_choices)
    else:
        step = max(min_low_fps_step, raw_step)
    
    # 如果启用了 MIN_FPS_LIMIT 模式，检查是否超过 max_step
    if has_usage_mode(usage, 'MIN_FPS_LIMIT') and step > max_step:
        raise ValueError(
            f"step={step} 超过 max_step={max_step}（max_step_sec={max_step_sec}），"
            f"audio_duration={audio_duration}s, n_frames={n_frames}, max_frames={max_frames}"
        )
    
    # 计算 step_sec：20fps + HIGH_FPS_MODE 时保留2位小数（支持 0.05），否则1位
    precision = 2 if (input_fps == 20.0 and has_usage_mode(usage, 'HIGH_FPS_MODE')) else 1
    step_sec = round(step * frame_interval, precision)
    
    # 使用基于时间的帧数计算，与 get_omni_placeholder 保持一致
    # get_omni_placeholder 使用 ceil(duration / step_sec) 来划分 segments
    # 多取一帧作为缓冲，避免浮点精度导致的帧数不足问题
    target_frames = int(math.ceil(audio_duration / step_sec)) + 1
    target_frames = max(1, target_frames)
    
    if target_frames >= n_frames:
        resampled = frame_list
        step = 1  # 最高帧率（10fps 或 20fps）
        step_sec = round(step * frame_interval, precision)  # 重新计算 step_sec
    else:
        # 采样 target_frames 帧，如果原始帧不够则重复最后一帧
        resampled = uniform_sample(frame_list, target_frames)
        # 确保有足够的帧（如果 uniform_sample 返回不足，补最后一帧）
        while len(resampled) < target_frames:
            logger.debug(f"补帧: resampled={len(resampled)}, target_frames={target_frames}")
            resampled.append(resampled[-1] if resampled else frame_list[-1])
    
    # Assert step 合法性，使用 STEP_CONFIGS 配置
    assert step in step_choices or step >= min_low_fps_step, \
        f"step={step} 必须是 {step_choices} 之一或 >= {min_low_fps_step}（{input_fps}fps 输入），对应 step_sec={step_sec}"
    
    return resampled, step_sec

def _resample_frames_for_qwen35_native(
    frame_list: list,
    audio_duration: float,
    usage: str,
    input_fps: float = 10.0,
    max_step_sec: float = 5.0,
) -> tuple:
    "Select physical frames with the master's cadence policy."
    if input_fps == 20.0:
        if not has_usage_mode(usage, "HIGH_FPS_MODE"):
            raise ValueError(
                f"20fps input requires HIGH_FPS_MODE, usage={usage}"
            )
    elif input_fps != 10.0:
        raise ValueError(
            f"Qwen3.5 native cadence supports 10/20fps input, got {input_fps}"
        )

    if not frame_list:
        return [], 0.0
    if not math.isfinite(float(audio_duration)) or audio_duration <= 0:
        raise ValueError(f"invalid audio/video duration: {audio_duration}")

    prefer_1fps = (
        not has_usage_mode(usage, "FLEX_OMNI_INTERLEAVED")
        or (
            has_usage_mode(usage, "PREFER_1FPS")
            and random.random() < 0.5
        )
    )
    if prefer_1fps:
        target_frames = max(1, int(math.ceil(len(frame_list) / input_fps)))
        return uniform_sample(frame_list, target_frames), 1.0

    step_choices, _, min_low_fps_step = STEP_CONFIGS.get(
        input_fps,
        ([1, 2, 5], 5, 10),
    )
    step = random.choice(step_choices)
    step_sec = step / input_fps
    if (
        has_usage_mode(usage, "MIN_FPS_LIMIT")
        and step_sec > max_step_sec
    ):
        raise ValueError(
            f"selected cadence {step_sec}s exceeds max_step_sec={max_step_sec}"
        )

    precision = 2 if input_fps == 20.0 else 1
    step_sec = round(step_sec, precision)
    target_frames = max(1, int(math.ceil(audio_duration / step_sec)) + 1)
    if target_frames >= len(frame_list):
        return list(frame_list), round(1.0 / input_fps, precision)

    resampled = uniform_sample(frame_list, target_frames)
    while len(resampled) < target_frames:
        resampled.append(resampled[-1] if resampled else frame_list[-1])

    if step not in step_choices and step < min_low_fps_step:
        raise AssertionError(
            f"invalid native cadence step={step}, choices={step_choices}"
        )
    return resampled, step_sec

def _apply_frame_stacking(
    frame_list: list,
    step_sec: float,
    apply_stack: bool,
    usage: str = ''
) -> tuple:
    """
    将高帧率帧序列转换为 origin-frame + stack 的形式
    
    支持多种 (n, m) 组合模式：
    - n=1: 第一个是 origin 单帧，第二个是 stack m帧
    - n>1: 第一个是 stack n帧，第二个是 stack m帧
    
    Args:
        frame_list: 帧列表，每帧是 dict 格式 {'frame': base64, 'real_timestamps': ..., 'new_timestamps': ...}
        step_sec: 每帧的时间间隔（秒），如 0.1, 0.05 等
        apply_stack: 是否应用 stack 拼接
        usage: usage mode 字符串，用于选择 stack 组合
    
    Returns:
        (stacked_frame_list, output_step_sec)
    """
    if not frame_list:
        return [], step_sec
    
    # step_sec >= 1.0 时（fps <= 1）不需要 stack
    if step_sec >= 1.0:
        return frame_list, step_sec
    
    # 根据 step_sec 选择 (n, m) 组合
    n, m = _select_stack_config(step_sec, usage)
    target_fps = n + m  # 目标帧率（每秒需要的帧数）
    
    if target_fps <= 1:
        return frame_list, step_sec
    
    # 计算输入帧率：step_sec=0.05 → 20fps, step_sec=0.1 → 10fps
    input_fps = int(round(1.0 / step_sec))
    
    # 计算每秒需要处理多少输入帧
    frames_per_second = input_fps
    
    stacked_frame_list = []
    
    # 按秒处理：每秒 input_fps 帧，抽取 target_fps 帧，再分成 n+m
    for sec_start in range(0, len(frame_list), frames_per_second):
        sec_frames = frame_list[sec_start:sec_start + frames_per_second]
        if len(sec_frames) == 0:
            continue
        
        # 从这一秒的帧中均匀抽取 target_fps 帧
        if len(sec_frames) >= target_fps:
            # 均匀采样
            group = uniform_sample(sec_frames, target_fps)
        else:
            # 帧数不足，补帧
            group = list(sec_frames)
            while len(group) < target_fps:
                group.append(group[-1])
        
        # 分割为两部分：前 n 帧和后 m 帧
        first_part = group[:n]
        second_part = group[n:n + m]
        
        if not apply_stack:
            # 不 stack 时，只保留第一帧作为 origin
            stacked_frame_list.append(first_part[0])
            continue
        
        # 处理第一部分
        if n == 1:
            # n=1: 第一帧作为 origin 单帧
            stacked_frame_list.append(first_part[0])
        else:
            # n>1: 前 n 帧 stack 成一张图
            stack_frames = [im['frame'] for im in first_part]
            stacked_image = concat_images_v3(stack_frames)
            stacked_b64 = _image_to_base64(stacked_image)
            stacked_frame_list.append({
                'frame': stacked_b64,
                'real_timestamps': first_part[0].get('real_timestamps', 0) if isinstance(first_part[0], dict) else 0,
                'new_timestamps': first_part[0].get('new_timestamps', 0) if isinstance(first_part[0], dict) else 0,
            })
        
        # 处理第二部分：后 m 帧 stack 成一张图
        if second_part:
            stack_frames = [im['frame'] for im in second_part]
            stacked_image = concat_images_v3(stack_frames)
            stacked_b64 = _image_to_base64(stacked_image)
            stacked_frame_list.append({
                'frame': stacked_b64,
                'real_timestamps': second_part[0].get('real_timestamps', 0) if isinstance(second_part[0], dict) else 0,
                'new_timestamps': second_part[0].get('new_timestamps', 0) if isinstance(second_part[0], dict) else 0,
            })
    
    # 返回输出 step_sec
    # apply_stack 时：每秒输出2张图 → step_sec = 0.5
    # 不 apply_stack 时：只保留 origin，每秒1帧 → step_sec = 1.0
    output_step_sec = 0.5 if apply_stack else 1.0
    return stacked_frame_list, output_step_sec


def _image_to_base64(image) -> str:
    """将图像转换为 base64 字符串"""
    if isinstance(image, str):
        return image
    elif isinstance(image, (bytes, bytearray)):
        return base64.b64encode(bytes(image)).decode('ascii')
    else:
        _buf = BytesIO()
        image.save(_buf, format="JPEG")
        return base64.b64encode(_buf.getvalue()).decode('ascii')


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# + General Helpers
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# 可视化保存辅助函数
_save_counter = 0  # 全局计数器，进一步防止冲突

def _maybe_save_conv_result(unit, sample_idx, unit_idx, mode_name):
    """
    当设置环境变量 DEBUG_SAVE_VIDEO 时，保存 unit 为 MKV 视频文件
    
    Args:
        unit: MMConvTurnTrainUnit 或 TurnAwareDuplexTrainUnit 对象
        sample_idx: 样本索引
        unit_idx: unit 索引
        mode_name: 模式名称（"mmconv" 或 "duplex"）
    
    环境变量:
        DEBUG_SAVE_VIDEO: 设置为 '1' 启用保存，设置为 '0' 或不设置禁用
        DEBUG_SAVE_VIDEO_PATH: 保存目录，默认为 /tmp/debug_videos
    """
    if os.environ.get("DEBUG_SAVE_VIDEO", "0") != "1":
        return
    
    global _save_counter
    _save_counter += 1
    
    try:
        from multimodal_common.dataset.audio.visualization_utils import (
            visualize_mmconv_to_mkv,
            visualize_turn_aware_duplex_to_mkv
        )
        
        # 获取保存目录
        save_dir = os.environ.get("DEBUG_SAVE_VIDEO_PATH", "/tmp/debug_videos")
        os.makedirs(save_dir, exist_ok=True)
        
        # 构造唯一文件名：mode_counter_unit.mkv（只用计数器和unit_idx，避免特殊字符）
        import re
        # 清理 unit_idx，只保留字母数字和下划线
        unit_str = re.sub(r'[^a-zA-Z0-9]', '_', str(unit_idx))[:20]
        filename = f"{mode_name}_{_save_counter:04d}_{unit_str}.mkv"
        output_path = os.path.join(save_dir, filename)
        
        if mode_name == "mmconv":
            visualize_mmconv_to_mkv(unit, output_path)
        elif mode_name == "duplex":
            visualize_turn_aware_duplex_to_mkv(unit, output_path)
        else:
            print(f"[DEBUG] Unknown mode_name: {mode_name}")
            return
        
        print(f"[DEBUG] Saved video to: {os.path.abspath(output_path)}")
    except Exception as e:
        print(f"[DEBUG] Failed to save video: {e}")


# 用于 folder 保存的计数器
_folder_save_counter = 0

def _maybe_save_duplex_folder(unit, sample_idx, unit_idx, dataset_name=None):
    """
    当设置环境变量 DEBUG_SAVE_DUPLEX_FOLDER 时，保存 TurnAwareDuplexTrainUnit 到文件夹
    
    Args:
        unit: TurnAwareDuplexTrainUnit 对象
        sample_idx: 样本索引
        unit_idx: unit 索引
        dataset_name: 数据集名称（可选）
    
    环境变量:
        DEBUG_SAVE_DUPLEX_FOLDER: 设置为任意非空值启用保存
        DEBUG_SAVE_DUPLEX_FOLDER_PATH: 保存目录，默认为 /tmp/debug_duplex_folders
    
    输出结构:
        {save_dir}/duplex_{counter}_{dataset_name}_{unit_idx}/
        ├── video.mkv           # 视频（双声道）
        ├── raw_audio.wav       # 用户音频
        ├── ai_audio.wav        # AI 音频
        ├── subtitles.srt       # 按 2s 切分的字幕
        ├── metadata.json       # 元信息（含 sample_idx, source_video_path, dataset_name）
        ├── ref_audio.wav       # 参考音频（如有）
        └── ref_frames/         # 参考帧（如有）
    
    注意: DEBUG_SAVE_DUPLEX_FOLDER 必须设置为 '1' 才会启用，设置为 '0' 或不设置则禁用
    """
    if os.environ.get("DEBUG_SAVE_DUPLEX_FOLDER", "0") != "1":
        return
    
    global _folder_save_counter
    _folder_save_counter += 1
    
    try:
        from multimodal_common.dataset.audio.visualization_utils import save_turn_aware_duplex_to_folder
        
        # 获取保存目录
        save_dir = os.environ.get("DEBUG_SAVE_DUPLEX_FOLDER_PATH", "/tmp/debug_duplex_folders")
        os.makedirs(save_dir, exist_ok=True)
        
        # 构造唯一文件夹名
        import re
        unit_str = re.sub(r'[^a-zA-Z0-9]', '_', str(unit_idx))[:20]
        if dataset_name:
            dataset_str = re.sub(r'[^a-zA-Z0-9]', '_', str(dataset_name))[:30]
            folder_name = f"duplex_{_folder_save_counter:04d}_{dataset_str}_{unit_str}"
        else:
            folder_name = f"duplex_{_folder_save_counter:04d}_{unit_str}"
        output_dir = os.path.join(save_dir, folder_name)
        
        # 获取 video_path（从 unit 中获取）
        video_path = getattr(unit, 'video_path', None)
        
        save_turn_aware_duplex_to_folder(
            unit, 
            output_dir,
            sample_idx=sample_idx,
            video_path=video_path,
            dataset_name=dataset_name
        )
        
        print(f"[DEBUG] Saved duplex folder to: {os.path.abspath(output_dir)}")
    except Exception as e:
        print(f"[DEBUG] Failed to save duplex folder: {e}")


# 全局计数器，用于保存 windowed unit
_windowed_folder_save_counter = 0

def _maybe_save_windowed_folder(unit, sample_idx, window_idx, dataset_name=None):
    """
    当设置环境变量 DEBUG_SAVE_WINDOWED_FOLDER=1 时，保存 windowed TurnAwareDuplexTrainUnit 到文件夹
    
    用于可视化滑动窗口切分后的数据。
    
    Args:
        unit: TurnAwareDuplexTrainUnit 对象
        sample_idx: 样本索引
        window_idx: 窗口索引
        dataset_name: 数据集名称（可选）
    
    环境变量:
        DEBUG_SAVE_WINDOWED_FOLDER: 设置为 '1' 启用保存
        DEBUG_SAVE_WINDOWED_FOLDER_PATH: 保存目录，默认为 /tmp/debug_windowed_folders
    
    输出结构:
        {save_dir}/windowed_{counter}_{dataset_name}_win{window_idx}/
        ├── video.mkv           # 视频（双声道）
        ├── raw_audio.wav       # 用户音频
        ├── ai_audio.wav        # AI 音频
        ├── subtitles.srt       # 字幕
        ├── metadata.json       # 元信息
        └── ...
    """
    if os.environ.get("DEBUG_SAVE_WINDOWED_FOLDER", "0") != "1":
        return
    
    global _windowed_folder_save_counter
    _windowed_folder_save_counter += 1
    
    try:
        import re
        from multimodal_common.dataset.audio.visualization_utils import save_turn_aware_duplex_to_folder
        
        # 获取保存目录
        save_dir = os.environ.get("DEBUG_SAVE_WINDOWED_FOLDER_PATH", "/tmp/debug_windowed_folders")
        os.makedirs(save_dir, exist_ok=True)
        
        # 构造唯一文件夹名
        window_str = f"win{window_idx}"
        if dataset_name:
            dataset_str = re.sub(r'[^a-zA-Z0-9]', '_', str(dataset_name))[:30]
            folder_name = f"windowed_{_windowed_folder_save_counter:04d}_{dataset_str}_{window_str}"
        else:
            folder_name = f"windowed_{_windowed_folder_save_counter:04d}_{window_str}"
        output_dir = os.path.join(save_dir, folder_name)
        
        # 获取 video_path（从 unit 中获取）
        video_path = getattr(unit, 'video_path', None)
        
        save_turn_aware_duplex_to_folder(
            unit, 
            output_dir,
            sample_idx=sample_idx,
            video_path=video_path,
            dataset_name=dataset_name
        )
        
        print(f"[DEBUG] Saved windowed folder to: {os.path.abspath(output_dir)}")
    except Exception as e:
        print(f"[DEBUG] Failed to save windowed folder: {e}")


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# + ChatML 格式保存功能
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

_chatml_save_counter = 0  # chatml 保存的全局计数器

def _maybe_save_conv_as_chatml(unit, sample_idx, unit_idx, mode_name):
    """
    当设置环境变量 DEBUG_SAVE_CHATML 时，保存 MMConvTurnTrainUnit 为 ChatML JSON 格式
    
    保存结构：
    - 创建一个目录，目录名类似于 _maybe_save_conv_result 的命名方式
    - 目录中包含：
      - chatml.json: ChatML 格式的对话 JSON
      - audio_xxx.wav: 各轮次的音频文件
      - video_xxx.mp4: 各轮次的视频文件（由 frame_list 生成）
    
    ChatML JSON 结构：
    - messages: list of message
      - role: "system" | "user" | "assistant"
      - content: list of content
        - type: "text" | "audio" | "video"
        - text: str (当 type == "text")
        - audio_path: str (当 type == "audio", 相对路径)
        - video_path: str (当 type == "video", 相对路径)
    
    Args:
        unit: MMConvTurnTrainUnit 对象
        sample_idx: 样本索引
        unit_idx: unit 索引
        mode_name: 模式名称（"mmconv"）
    
    环境变量:
        DEBUG_SAVE_CHATML: 设置为 '1' 启用保存，设置为 '0' 或不设置禁用
        DEBUG_SAVE_CHATML_PATH: 保存目录，默认为 /tmp/debug_chatml
        DEBUG_SAVE_CHATML_FIRST_AI_ONLY: 设置为 '1' 时，只保存到第一轮 assistant 结束
    """
    if os.environ.get("DEBUG_SAVE_CHATML", "0") != "1":
        return
    
    # 是否只保存到第一轮 AI 结束
    first_ai_only = os.environ.get("DEBUG_SAVE_CHATML_FIRST_AI_ONLY", "0") == "1"
    
    global _chatml_save_counter
    _chatml_save_counter += 1
    
    try:
        import re
        import json
        import cv2
        import numpy as np
        from PIL import Image
        from pydub import AudioSegment
        
        # 获取保存根目录
        save_root = os.environ.get("DEBUG_SAVE_CHATML_PATH", "/tmp/debug_chatml")
        
        # 构造唯一目录名
        unit_str = re.sub(r'[^a-zA-Z0-9]', '_', str(unit_idx))[:20]
        dir_name = f"{mode_name}_{_chatml_save_counter:04d}_{unit_str}"
        save_dir = os.path.join(save_root, dir_name)
        os.makedirs(save_dir, exist_ok=True)
        
        # 检查 unit 是否有 conversations 属性
        if not hasattr(unit, 'conversations'):
            print(f"[DEBUG CHATML] Unit has no conversations attribute")
            return
        
        # 构建 ChatML 结构
        chatml_messages = []
        file_counter = 0
        first_ai_found = False
        
        for conv_idx, conv in enumerate(unit.conversations):
            role = conv.role  # "user", "assistant", "system"
            content_list = []
            
            for content in conv.content:
                content_type = content.type
                
                if content_type == "text":
                    # 文本内容
                    content_list.append({
                        "type": "text",
                        "text": content.text
                    })
                    
                elif content_type == "text_with_time":
                    # 带时间戳的文本内容，提取纯文本
                    content_list.append({
                        "type": "text",
                        "text": content.text
                    })
                    
                elif content_type == "audio":
                    # 音频内容，保存为文件
                    file_counter += 1
                    audio_filename = f"audio_{conv_idx:02d}_{file_counter:03d}.wav"
                    audio_path = os.path.join(save_dir, audio_filename)
                    
                    try:
                        audio_buffer = content.audio_buffer
                        if isinstance(audio_buffer, AudioSegment):
                            audio_buffer.export(audio_path, format="wav")
                        elif isinstance(audio_buffer, bytes):
                            with open(audio_path, "wb") as f:
                                f.write(audio_buffer)
                        
                        content_list.append({
                            "type": "audio",
                            "audio_path": audio_filename
                        })
                    except Exception as e:
                        print(f"[DEBUG CHATML] Failed to save audio: {e}")
                        content_list.append({
                            "type": "audio",
                            "audio_path": None,
                            "error": str(e)
                        })
                    
                elif content_type == "frame_list":
                    # 帧列表内容，保存为视频
                    file_counter += 1
                    video_filename = f"video_{conv_idx:02d}_{file_counter:03d}.mp4"
                    video_path = os.path.join(save_dir, video_filename)
                    
                    try:
                        frame_list = content.frame_list
                        fps = getattr(content, 'fps', 1.0)
                        
                        if frame_list and len(frame_list) > 0:
                            # 获取第一帧来确定尺寸
                            first_frame = frame_list[0]
                            if isinstance(first_frame, dict):
                                first_img = first_frame.get('frame')
                            else:
                                first_img = first_frame
                            
                            if isinstance(first_img, Image.Image):
                                width, height = first_img.size
                            elif hasattr(first_img, 'shape'):
                                height, width = first_img.shape[:2]
                            else:
                                width, height = 640, 480  # 默认尺寸
                            
                            # 创建视频写入器
                            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                            out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
                            
                            for frame in frame_list:
                                if isinstance(frame, dict):
                                    img = frame.get('frame')
                                else:
                                    img = frame
                                
                                if isinstance(img, Image.Image):
                                    # PIL Image 转 numpy
                                    img_np = np.array(img)
                                    if len(img_np.shape) == 3 and img_np.shape[2] == 3:
                                        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                                elif hasattr(img, 'shape'):
                                    img_np = img
                                else:
                                    continue
                                
                                # 确保尺寸一致
                                if img_np.shape[1] != width or img_np.shape[0] != height:
                                    img_np = cv2.resize(img_np, (width, height))
                                
                                out.write(img_np)
                            
                            out.release()
                            
                            content_list.append({
                                "type": "video",
                                "video_path": video_filename,
                                "fps": fps,
                                "frame_count": len(frame_list)
                            })
                        else:
                            content_list.append({
                                "type": "video",
                                "video_path": None,
                                "error": "Empty frame list"
                            })
                    except Exception as e:
                        print(f"[DEBUG CHATML] Failed to save video: {e}")
                        content_list.append({
                            "type": "video",
                            "video_path": None,
                            "error": str(e)
                        })
                else:
                    # 其他类型，记录类型信息
                    content_list.append({
                        "type": content_type,
                        "note": "unsupported content type"
                    })
            
            chatml_messages.append({
                "role": role,
                "start": getattr(conv, 'start', None),
                "end": getattr(conv, 'end', None),
                "content": content_list
            })
            
            # 如果只保存到第一轮 AI 结束，在第一个 assistant 轮次后停止
            if first_ai_only and role == "assistant":
                first_ai_found = True
                break
        
        # 构建完整的 ChatML JSON
        chatml_data = {
            "sample_idx": str(sample_idx) if sample_idx else None,
            "unit_idx": str(unit_idx) if unit_idx else None,
            "mode_name": mode_name,
            "duration": getattr(unit, 'duration', None),
            "messages": chatml_messages
        }
        
        # 保存 JSON 文件
        json_path = os.path.join(save_dir, "chatml.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(chatml_data, f, ensure_ascii=False, indent=2, default=str)
        
        print(f"[DEBUG CHATML] Saved chatml to: {os.path.abspath(save_dir)}")
        
    except Exception as e:
        import traceback
        print(f"[DEBUG CHATML] Failed to save chatml: {e}")
        traceback.print_exc()


def get_blank_audio_bytes(duration, sample_rate=16000):
    num_channels = 1
    sample_width = 2
    num_frames = int(sample_rate * duration)
    data_chunk_size = (num_frames * num_channels * sample_width).to_bytes(4, 'little')
    riff_chunk_size = (36 + num_frames * num_channels * sample_width).to_bytes(4, 'little')
    header = (
        b'RIFF' + riff_chunk_size + b'WAVE' + b'fmt ' + (16).to_bytes(4, 'little') +
        (1).to_bytes(2, 'little') + num_channels.to_bytes(2, 'little') +
        sample_rate.to_bytes(4, 'little') +
        (sample_rate * num_channels * sample_width).to_bytes(4, 'little') +
        (num_channels * sample_width).to_bytes(2, 'little') +
        (sample_width * 8).to_bytes(2, 'little') + b'data' + data_chunk_size
    )
    return header + b'\x00' * (num_frames * num_channels * sample_width)

def transform_and_concat_mp3_bytes(audio_buffer_list, delay):
    wav_buffer_list = [convert_to_wav(b) for b in audio_buffer_list]
    if delay > 0:
        wav_buffer_list.insert(0, get_blank_audio_bytes(delay))
    return concat_audio_bytes(wav_buffer_list)

# ----- tts iter 部分 -----
def tts_split_by_duration(units, min_len=20.0, max_len=30.0):
    """
    units  : List[(start, end)]，已按 start 升序。
    返回值 : List[List[(start, end)]]
        – 每段时长落在 [min_len, max_len]；
        – 若最后一段不足 min_len，则直接舍弃。
    """
    if not units:
        return []

    segments = []
    cur = [units[0]]
    seg_start = units[0]['start']
    
    max_len_random = random.randint(int(min_len), int(max_len))

    for u in units[1:]:
        new_len = u['end'] - seg_start
        if new_len <= max_len_random:
            cur.append(u)
            continue
        
        segments.append(cur)

        # 开启新片段
        max_len_random = random.randint(int(min_len), int(max_len)) # 新的max len 确保随机
        
        cur = [u]
        seg_start = u['start']

    # 只在达标时才保留最后一段
    if cur and cur[-1]['end'] - cur[0]['start'] >= min_len:
        segments.append(cur)

    return segments

def construct_vc(audio_buffer_list, reference_audio_buffer, ai_text, ctc_results, delay):
    audio_buffer = transform_and_concat_mp3_bytes(audio_buffer_list, delay)
    user_text = get_prompt('TTS') + ' ' + ai_text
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
                "text": user_text
        }]},
        {
            "role": "assistant",
            "content": [{
                "type": "audio",
                "text": ai_text,
                "audio_buffer": audio_buffer,
                "ctc": ctc_results
        }]}
    ]
    return conv

def recover_ctc_texts_skraw(input_text, align_result, start_time=0):
    '''
    将 ctc 和原始文本对齐（针对 skraw 数据集）
    
    align_result 的格式如下：[AudioToken(start=160, stop=241, text=If), AudioToken(start=401, stop=622, text=either), AudioToken(start=662, stop=983, text=party)]
    
    token直接拼接不一定能还原出text，因为可能缺少空格。所以需要参照text修改token，得到{'start':160, 'stop':241, 'text':'能完全和text匹配的形式'}
    '''
    # 检查align_result是否满足每个token的start和stop都不是None
    for token in align_result:
        if token.start is None or token.end is None:
            return []
    # 检查align_result是否满足每个token的start小于stop，且上一个token的stop小于下一个token的start
    for i in range(len(align_result)):
        if align_result[i].start >= align_result[i].end:
            return []
        if i > 0 and align_result[i-1].end > align_result[i].start:
            return []
    first_token_start_time = align_result[0].start if len(align_result) > 0 else 0
    recovered_texts=[]
    ori_text=input_text
    for i, token in enumerate(align_result):
        text=token.get_text()
        if text == '':
            continue
        # 判断text是否是ori_text的前缀，如果不是，就给text加空格，再看是否是ori_text的前缀
        for j in range(3):
            if ori_text.startswith(text):
                recovered_texts.append({'start':float(token.start) + start_time - first_token_start_time, 'end':float(token.end) + start_time - first_token_start_time, 'text':text})
                ori_text=ori_text[len(text):]
                break
            text=' '+text
    if ''.join([t['text'] for t in recovered_texts])!=input_text:
        return []
    return recovered_texts

def recover_ctc_texts_simplex(input_text, align_result, start_time=0):
    '''
    将 ctc 和原始文本对齐（针对 skraw 数据集）
    '''
    # 检查align_result是否满足每个token的start和stop都不是None
    for token in align_result:
        if token['start'] is None or token['end'] is None:
            return [], 0
    # 检查align_result是否满足每个token的start小于stop，且上一个token的stop小于下一个token的start
    for i in range(len(align_result)):
        if align_result[i]['start'] >= align_result[i]['end']:
            return [], 0
        if i > 0 and align_result[i-1]['end'] > align_result[i]['start']:
            return [], 0
    first_token_start_time = align_result[0]['start'] if len(align_result) > 0 else 0
    recovered_texts=[]
    ori_text=input_text
    for i, token in enumerate(align_result):
        text=token['text']
        if text == '':
            continue
        # 判断text是否是ori_text的前缀，如果不是，就给text加空格，再看是否是ori_text的前缀
        for j in range(3):
            if ori_text.startswith(text):
                recovered_texts.append({'start':float(token['start']) + start_time - first_token_start_time, 'end':float(token['end']) + start_time - first_token_start_time, 'text':text})
                ori_text=ori_text[len(text):]
                break
            text=' '+text
    if ''.join([t['text'] for t in recovered_texts])!=input_text:
        return [], 0
    return recovered_texts, first_token_start_time

# （已不再需要 reconstruct_english_text_from_twt_sequence）


def _get_attr_or_key(obj, name, default=None):
    if hasattr(obj, name):
        return getattr(obj, name)
    if isinstance(obj, dict):
        return obj.get(name, default)
    return default

def _set_attr_or_key(obj, name, value):
    if hasattr(obj, name):
        setattr(obj, name, value)
    elif isinstance(obj, dict):
        obj[name] = value

def enforce_prefix_alignment_on_twt_content(content) -> bool:
    """就地修复 TextWithTimeContent，使其 text_with_time 序列在逐个追加时始终是 content.text 的前缀。

    规则：
    - 使用回退算法补充缺失的内容
    - 空格加到当前部分，其他内容回退到前缀
    - 每步都要求累积结果是 content.text 的前缀
    - 返回是否修复成功

    content 既可为对象（有 .text, .text_with_time），也可为 dict（同名键）。
    """
    full_text = _get_attr_or_key(content, 'text', '') or ''
    tw_list = _get_attr_or_key(content, 'text_with_time', []) or []
    # 只处理存在 text_with_time 的样本
    if not tw_list:
        return True
    if not full_text:
        # 存在 tokens 但 full_text 为空，无法对齐
        return False

    cursor = 0
    for i, tok in enumerate(tw_list):
        if cursor >= len(full_text):
            # 已经消费完 full_text，但还有 token
            return False
            
        pre = _get_attr_or_key(tok, 'prefix_punc', '') or ''
        word = _get_attr_or_key(tok, 'text', '') or ''
        suf = _get_attr_or_key(tok, 'suffix_punc', '') or ''
        
        # 简单的三部分处理，一视同仁
        
        # 1. 处理 prefix_punc
        if pre:
            remain = full_text[cursor:]
            # 找到 pre 的位置
            pos = remain.find(pre)
            if pos < 0:
                # 找不到 pre
                return False
            elif pos > 0:
                # pre 前面有内容，补充到 prefix_punc
                missing = remain[:pos]
                _set_attr_or_key(tok, 'prefix_punc', missing + pre)
            cursor += pos + len(pre)
        
        # 2. 处理 text
        if word:
            remain = full_text[cursor:]
            # 找到 word 的位置
            pos = remain.find(word)
            if pos < 0:
                # 找不到 word
                return False
            elif pos > 0:
                # word 前面有内容
                missing = remain[:pos]
                if len(missing.split(' ')) > 3:
                    return False
                # 如果只有空格，加到 text 前面；否则加到 prefix_punc
                if missing and all(c == ' ' for c in missing):
                    _set_attr_or_key(tok, 'text', missing + word)
                else:
                    # 有非空格内容，加到 prefix_punc
                    cur_pre = _get_attr_or_key(tok, 'prefix_punc', '') or ''
                    _set_attr_or_key(tok, 'prefix_punc', cur_pre + missing)
            cursor += pos + len(word)
        
        # 3. 处理 suffix_punc
        if suf:
            remain = full_text[cursor:]
            # 找到 suf 的位置
            pos = remain.find(suf)
            if pos < 0:
                # 找不到 suf
                return False
            elif pos > 0:
                # suf 前面有内容，补充到 suffix_punc
                missing = remain[:pos]
                _set_attr_or_key(tok, 'suffix_punc', missing + suf)
            cursor += pos + len(suf)

    # 所有 token 均按前缀推进成功
    if cursor < len(full_text):
        # 处理尾部剩余：仅接受纯空白或可作为结尾标点的串
        remainder = full_text[cursor:]
        if all(ch.isspace() for ch in remainder):
            # 合并到最后一个 token 的 text
            last_tok = tw_list[-1]
            last_text = _get_attr_or_key(last_tok, 'text', '') or ''
            _set_attr_or_key(last_tok, 'text', last_text + remainder)
            cursor = len(full_text)
        else:
            TRAIL_PUNC = set(",.!?;:)]}'”%")
            if all(ch in TRAIL_PUNC for ch in remainder):
                last_tok = tw_list[-1]
                last_suf = _get_attr_or_key(last_tok, 'suffix_punc', '') or ''
                _set_attr_or_key(last_tok, 'suffix_punc', last_suf + remainder)
                cursor = len(full_text)
            else:
                # 存在非空白且非常见收尾标点的差异，不在此强行处理
                return False

    return True

def validate_text_with_time_content(content):
    asr_text = _get_attr_or_key(content, 'text', '') or ''
    tw_list = _get_attr_or_key(content, 'text_with_time', []) or []
    # 验证重建的文本是否与原文一致
    reconstructed_text = ""
    for item in tw_list:
        reconstructed_text += item.prefix_punc + item.text + item.suffix_punc
    
    # 如果重建的文本与原文不匹配，返回None
    if reconstructed_text != asr_text:
        print(f"Warning: Text reconstruction failed in convert_to_text_with_time_content")
        print(f"  Original: '{asr_text}'")
        print(f"  Reconstructed: '{reconstructed_text}'")
        return False
    return True
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# + MultiTracksRawConv / SIMPLEX_CONV Helpers
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

CONV_ITER_SYSTEM_PROMPTS = [
    "请用以上声音和用户对话。",
    "请用以上声音和用户对话。注意语气生动自然，不要像机器人一样。",
    "Please use the above voice to talk with the user.",
    "Please use the above voice to talk with the user. Please be lively and natural, do not sound like a robot.",
]
SIMPLEX_CONV_MERGE_CHAR_GAP = 1.0
SIMPLEX_CONV_MERGE_AI_TURN_GAP = 3.0
SIMPLEX_CONV_MIN_TURN = 1.0

def _collect_chars(multitrack: Any, speaker: str) -> list[Any]:
    chars: list[Any] = []
    for track in getattr(multitrack, "text_tracks_with_spk"):
        if getattr(track, "speaker_id") != speaker:
            continue
        for twt_content in getattr(track, "text_with_time_list"):
            chars.extend(getattr(twt_content, "text_with_time"))
    return sorted(chars, key=lambda c: getattr(c, "start"))

def _merge_chars(chars: list[Any], gap_th: float, speaker: str, max_dur: float) -> list[dict]:
    if not chars:
        return []
    turns, cur = [], [chars[0]]
    cur_start = getattr(chars[0], "start")
    for prev, nxt in zip(chars, chars[1:]):
        gap_ok = getattr(nxt, "start") - getattr(prev, "end") <= gap_th
        dur_ok = getattr(nxt, "end") - cur_start <= max_dur
        if gap_ok and dur_ok:
            cur.append(nxt)
        else:
            turns.append(cur)
            cur = [nxt]
            cur_start = getattr(nxt, "start")
    turns.append(cur)
    merged = []
    for seq in turns:
        start, end = getattr(seq[0], "start"), getattr(seq[-1], "end")
        merged.append(dict(
            start=start,
            end=end,
            duration=end - start,
            text="".join(getattr(c, "text") for c in seq),
            chars=seq,
            speaker=speaker
        ))
    return merged

def _gap_has_user(gap_s: float, gap_e: float, user_turns: list[dict]) -> bool:
    return any(t["start"] < gap_e and t["end"] > gap_s for t in user_turns)

def _merge_adjacent_ai(ai_turns: list[dict], user_turns: list[dict], ai_gap_th: float, max_dur: float) -> list[dict]:
    merged, i = [], 0
    while i < len(ai_turns):
        cur = ai_turns[i].copy()
        while (i + 1 < len(ai_turns) and 
               ai_turns[i + 1]["start"] - cur["end"] < ai_gap_th and 
               not _gap_has_user(cur["end"], ai_turns[i + 1]["start"], user_turns)):
            nxt = ai_turns[i + 1]
            if max_dur is not None and (nxt["end"] - cur["start"]) > max_dur:
                break
            cur["text"] += nxt["text"]
            cur["end"] = nxt["end"]
            cur["duration"] = cur["end"] - cur["start"]
            cur["chars"] += nxt["chars"]
            i += 1
        merged.append(cur)
        i += 1
    return merged

def _reassign_overlap_by_turn(ai_turns:  list[dict], user_turns: list[dict]) -> tuple[list[Any], list[Any]]:
    u_intervals = [(t["start"], t["end"]) for t in user_turns]
    def overlaps_char(char):
        s, e = getattr(char, "start"), getattr(char, "end")
        return any(not (e <= us or s >= ue) for us, ue in u_intervals)
    ai_chars_all   = [c for t in ai_turns for c in t["chars"]]
    user_chars_all = [c for t in user_turns for c in t["chars"]]
    new_user = user_chars_all + [c for c in ai_chars_all if overlaps_char(c)]
    new_ai   = [c for c in ai_chars_all if not overlaps_char(c)]
    return sorted(new_ai, key=lambda c: getattr(c, "start")), sorted(new_user, key=lambda c: getattr(c, "start")) 

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# + SK-series (Voice Clone / Mimic / AR) Constants
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# ----- AR 文本+音频 自回归 部分 -----
AR_PROMPTS = [
    "Talk randomly in this person's tone.",
    "用这个人的声音随机说些什么。"
] 

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# + MultiTracksRawConv2TurnAwareDuplexTrainUnit
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
from typing import Optional, Any
from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
    AudioContent, MultiTracksRawConv, MMConvTurnTrainUnit, MMConvChatItem, 
    TextContent, FrameContent, TextWithTimeContent, TextWithTime
)
from modelbest_audio_dataset.datasets.shared.train_units.duplex_type import TurnContent, TurnAwareDuplexTrainUnit
from modelbest_audio_dataset.utils.audio_tensor import AudioTensor, _audiosegment_to_tensor
from pydub import AudioSegment
from operator import itemgetter
import math
from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode
from modelbest_audio_dataset.utils.audio import construct_audio_segment, slice_audio_segment
import io

def MultiTracksRawConv2TurnAwareDuplexTrainUnit(train_unit: MultiTracksRawConv, sample_idx: Optional[Any], usage: str = '') -> TurnAwareDuplexTrainUnit:

    HAS_AI_AUDIO = False
    AI_ROLE = ["ai", "assistant"]
    ai_turns = []
    for text_track in train_unit.text_tracks_with_spk:
        # 检查是否是 AI 的说话人
        is_ai_speaker = (text_track.speaker_id.lower() in AI_ROLE or 
                        text_track.speaker_id == train_unit.ai_speaker_id or
                        (train_unit.ai_speaker_id and text_track.speaker_id.lower() == train_unit.ai_speaker_id.lower()))
        if not is_ai_speaker:
            continue
        for twc in text_track.text_with_time_list:
            if len(twc.text_with_time) == 0:
                continue
            # 从 text_with_time 列表中获取时间范围
            start_time = min(twt.start for twt in twc.text_with_time)
            end_time = max(twt.end for twt in twc.text_with_time)
            ai_turns.append(TurnContent(
                start=start_time, 
                end=end_time, 
                text_with_time=twc, 
                audio=None,  # 稍后会填充音频
                text=twc.text
            ))

    if len(ai_turns) == 0:
        raise ValueError(f"No AI turns found in MultiTracksRawConv2TurnAwareDuplexTrainUnit for sample_idx: {sample_idx}")
    
    # # 为每个 AI turn 提取对应的音频片段
    # ai_audio_track = None
    # for vocal_track in train_unit.vocal_tracks_with_spk:
    #     is_ai_vocal = (vocal_track.speaker_id.lower() in AI_ROLE or 
    #                   vocal_track.speaker_id == train_unit.ai_speaker_id or
    #                   (train_unit.ai_speaker_id and vocal_track.speaker_id.lower() == train_unit.ai_speaker_id.lower()))
    #     if is_ai_vocal:
    #         ai_audio_track = vocal_track
    #         break
    
    # if ai_audio_track:
    #     # 构建完整的 AI 音频
    #     ai_audio_segment = construct_audio_segment(ai_audio_track.audio_buffer)
        
    #     # 为每个 turn 切片音频
    #     for turn in ai_turns:
    #         try:
    #             # 切片音频 (时间单位是秒)
    #             turn_audio_segment = slice_audio_segment(
    #                 ai_audio_segment, 
    #                 turn.start, 
    #                 turn.end
    #             )
    #             # 转换为 bytes
    #             buffer = io.BytesIO()
    #             turn_audio_segment.export(buffer, format="wav")
    #             turn_audio_bytes = buffer.getvalue()
    #             buffer.close()
                
    #             # 更新 turn 的 audio 字段
    #             turn.audio = AudioContent(type='audio', audio_buffer=turn_audio_bytes)
    #         except Exception as e:
    #             print(f"Warning: Failed to extract audio for AI turn [{turn.start:.2f}-{turn.end:.2f}s]: {e}")
    #             # 保持 audio 为 None

    # 注意：TurnAwareDuplexTrainUnit 的 raw_audio 字段实际上是作为 input_audio 使用的
    input_audio = None
    for vocal_track in train_unit.vocal_tracks_with_spk:
        if vocal_track.speaker_id.lower() == 'user':
            input_audio = AudioContent(type='audio', audio_buffer=vocal_track.audio_buffer)
            break
    if train_unit.raw_audio is not None and input_audio is None:
        if has_usage_mode(usage, 'ASR') or has_usage_mode(usage, 'AV_EVENT'):
            # ASR 和 AV_EVENT 模式使用完整的原始音频
            input_audio = train_unit.raw_audio
        else:
            # 其他模式使用去除 AI 音频的版本
            input_audio = train_unit.get_input_audio_wo_ai()


    # 获取 AI 的参考音频
    ref_audio = None
    if train_unit.ref_audio_list:
        for ref in train_unit.ref_audio_list:
            is_ai_ref = (ref.speaker_id.lower() in AI_ROLE or 
                        ref.speaker_id == train_unit.ai_speaker_id or
                        (train_unit.ai_speaker_id and ref.speaker_id.lower() == train_unit.ai_speaker_id.lower()))
            if is_ai_ref:
                ref_audio = AudioContent(type='audio', audio_buffer=ref.audio_buffer)
                break

    return TurnAwareDuplexTrainUnit(
        ai_turns=ai_turns,
        has_ai_audio=HAS_AI_AUDIO,
        raw_audio=input_audio,
        bgm_audio=train_unit.bgm_audio,
        raw_frame=train_unit.raw_frame,
        has_video=train_unit.has_video,
        has_audio=train_unit.has_audio,
        video_path=train_unit.video_path,
        start_time=train_unit.start_time,
        end_time=train_unit.end_time,
        duration=train_unit.duration,
        raw_video_fps=train_unit.raw_video_fps,
        sys_prompt_text=train_unit.get_sys_prompt_text(usage=usage),
        ref_audio=ref_audio,
        ref_frame=getattr(train_unit, 'ref_frame', None),
        prefix_query=getattr(train_unit, 'prefix_query', ''),
        debug=train_unit.debug,
        unit_idx=train_unit.unit_idx
    )


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# + MultiTracksRawConv2MMConvTurnTrainUnit
# + 简化版：user(FrameContent + AudioContent) -> assistant(TextContent)
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

def MultiTracksRawConv2MMConvTurnTrainUnit_conv(
    train_unit: MultiTracksRawConv, 
    sample_idx: Optional[Any], 
    usage: str = ''
) -> Optional[MMConvTurnTrainUnit]:
    """
    将 MultiTracksRawConv 转换为 MMConvTurnTrainUnit（多轮对话模式）。
    以 AI 发言时间点为锚点切分多轮对话。

    conv 模式：
    - user: FrameContent + AudioContent（按时间切片）
    - assistant: TextContent（单段）

    Args:
        train_unit: 输入的 MultiTracksRawConv
        sample_idx: 样本索引（用于调试）
        usage: 使用模式

    Returns:
        MMConvTurnTrainUnit 或 None（如果没有 AI 发言）
    
    注意：需要 has_multi_speakers = True
    """
    if not train_unit.has_multi_speakers:
        raise ValueError(f"MultiTracksRawConv2MMConvTurnTrainUnit_conv: has_multi_speakers is False for sample_idx: {sample_idx}")
    AI_ROLE = ["ai", "assistant"]
    
    # 1. 提取 AI 片段（start, end, text）
    ai_segments = []
    for text_track in train_unit.text_tracks_with_spk:
        is_ai_speaker = (
            text_track.speaker_id.lower() in AI_ROLE or 
            text_track.speaker_id == train_unit.ai_speaker_id or
            (train_unit.ai_speaker_id and text_track.speaker_id.lower() == train_unit.ai_speaker_id.lower())
        )
        if not is_ai_speaker:
            continue
        for twc in text_track.text_with_time_list:
            if getattr(twc, 'asr_drop', False) or not twc.text.strip():
                continue
            if twc.text_with_time and len(twc.text_with_time) > 0:
                # 下取整到 0.1，确保不超过边界
                start_time = math.floor(min(twt.start for twt in twc.text_with_time) * 10) / 10
                end_time = math.floor(max(twt.end for twt in twc.text_with_time) * 10) / 10
            else:
                continue
            if end_time <= start_time:
                continue
            ai_segments.append({
                'start': start_time,
                'end': end_time,
                'text': twc.text
            })
    
    if len(ai_segments) == 0:
        return None
    
    # 按开始时间排序
    ai_segments.sort(key=itemgetter('start'))
    
    # 2. 获取用户音频 buffer
    user_audio_buffer = None
    for vocal_track in train_unit.vocal_tracks_with_spk:
        if vocal_track.speaker_id.lower() == 'user':
            user_audio_buffer = vocal_track.audio_buffer
            break
    if user_audio_buffer is None and train_unit.raw_audio is not None:
        # 使用去除 AI 音频的版本
        input_audio = train_unit.get_input_audio_wo_ai()
        if input_audio:
            user_audio_buffer = input_audio.audio_buffer
    
    # 3. 获取视频帧（假设 raw_fps 固定为 10）
    raw_frame = train_unit.raw_frame
    frame_list = None
    fps = 10.0  # 固定 10fps
    if raw_frame is not None:
        if isinstance(raw_frame, FrameContent):
            frame_list = raw_frame.frame_list
        elif isinstance(raw_frame, list):
            frame_list = raw_frame
    
    # 4. 构建多轮对话
    conversations = []
    last_end_time = 0.0
    
    for segment in ai_segments:
        ai_start = segment['start']
        ai_end = segment['end']
        ai_text = segment['text']
        
        # 4.1 创建 user 轮次（在 AI 说话之前的间隙）
        if ai_start > last_end_time:
            user_start = last_end_time
            user_end = ai_start
            if user_end > user_start:
                user_content = []
                
                # 切片视频帧（闭区间：0-1.1s 需要 12 帧，索引 0-11）
                if frame_list:
                    # user_start/user_end 已经是 0.1 的倍数
                    start_idx = int(user_start * fps)
                    end_idx = int(user_end * fps) + 1  # 闭区间，+1 包含结束帧
                    start_idx = max(0, start_idx)
                    end_idx = min(len(frame_list), end_idx)
                    if start_idx < end_idx:
                        sliced_frames = frame_list[start_idx:end_idx]
                        user_content.append(FrameContent(type='frame_list', frame_list=sliced_frames, fps=fps))
                
                # 切片音频（使用 AudioTensor）
                if user_audio_buffer:
                    try:
                        # 根据类型转换为 AudioTensor
                        if isinstance(user_audio_buffer, bytes):
                            at = AudioTensor.from_bytes(user_audio_buffer, target_sr=16000, mono=True)
                        elif isinstance(user_audio_buffer, AudioSegment):
                            at = _audiosegment_to_tensor(user_audio_buffer)
                        else:
                            raise TypeError(f"Unsupported audio type: {type(user_audio_buffer)}")
                        
                        # 切片并转换为 bytes
                        sliced_at = at.slice(user_start, user_end, unit="sec", copy=True)
                        sliced_audio = sliced_at.to_bytes(format="WAV")
                        
                        if sliced_audio:
                            user_content.append(AudioContent(type='audio', audio_buffer=sliced_audio))
                    except Exception as e:
                        print(f"Warning: Audio slicing failed for user turn ({user_start}-{user_end}): {e}")
                
                if user_content:
                    conversations.append(MMConvChatItem(
                        role='user',
                        start=user_start,
                        end=user_end,
                        content=user_content
                    ))
        
        # 4.2 创建 assistant 轮次
        conversations.append(MMConvChatItem(
            role='assistant',
            start=ai_start,
            end=ai_end,
            content=[TextContent(type='text', text=ai_text)]
        ))
        
        last_end_time = ai_end
    
    if len(conversations) == 0:
        return None
    
    return MMConvTurnTrainUnit(
        conversations=conversations,
        duration=train_unit.duration,
        unit_idx=train_unit.unit_idx
    )


def MultiTracksRawConv2MMConvTurnTrainUnit_cap(
    train_unit: MultiTracksRawConv, 
    sample_idx: Optional[Any], 
    usage: str = ''
) -> Optional[MMConvTurnTrainUnit]:
    """
    将 MultiTracksRawConv 转换为 MMConvTurnTrainUnit（单轮 caption 模式）。
    完整视频音频作为输入，预测指定时间段的 AI 发言内容。

    cap 模式：
    - system: 包含时间段提示的问题
    - user: 完整的 FrameContent + AudioContent（不切片）
    - assistant: 所有 AI 发言用 \\n 连接

    Args:
        train_unit: 输入的 MultiTracksRawConv
        sample_idx: 样本索引（用于调试）
        usage: 使用模式

    Returns:
        MMConvTurnTrainUnit 或 None（如果没有 AI 发言）
    
    注意：不需要 has_multi_speakers
    """
    AI_ROLE = ["ai", "assistant"]
    
    # 1. 提取 AI 片段（start, end, text）
    ai_segments = []
    for text_track in train_unit.text_tracks_with_spk:
        is_ai_speaker = (
            text_track.speaker_id.lower() in AI_ROLE or 
            text_track.speaker_id == train_unit.ai_speaker_id or
            (train_unit.ai_speaker_id and text_track.speaker_id.lower() == train_unit.ai_speaker_id.lower())
        )
        if not is_ai_speaker:
            continue
        for twc in text_track.text_with_time_list:
            if getattr(twc, 'asr_drop', False) or not twc.text.strip():
                continue
            if twc.text_with_time and len(twc.text_with_time) > 0:
                start_time = math.floor(min(twt.start for twt in twc.text_with_time) * 10) / 10
                end_time = math.floor(max(twt.end for twt in twc.text_with_time) * 10) / 10
            else:
                continue
            if end_time <= start_time:
                continue
            ai_segments.append({
                'start': start_time,
                'end': end_time,
                'text': twc.text
            })
    
    if len(ai_segments) == 0:
        return None
    
    # 按开始时间排序
    ai_segments.sort(key=itemgetter('start'))
    
    # 2. 构建 system 消息（包含时间段提示，中英文随机选择）
    time_ranges = ", ".join([f"[{seg['start']:.1f}, {seg['end']:.1f}]" for seg in ai_segments])
    if random.random() < 0.5:
        system_prompt = f"你将获得一个完整的视频片段和音频片段，请预测 {time_ranges} 片段说了什么"
    else:
        system_prompt = f"You will receive a complete video and audio clip. Please predict what is said in the {time_ranges} segments."
    
    # 3. 获取完整音频
    # TODO： 这里可以在 多有 us优化性能
    user_audio_buffer = None
    for vocal_track in train_unit.vocal_tracks_with_spk:
        if vocal_track.speaker_id.lower() == 'user':
            user_audio_buffer = vocal_track.audio_buffer
            break
    if user_audio_buffer is None and train_unit.raw_audio is not None:
        input_audio = train_unit.get_input_audio_wo_ai()
        if input_audio:
            user_audio_buffer = input_audio.audio_buffer
    
    # 4. 获取完整视频帧
    raw_frame = train_unit.raw_frame
    frame_list = None
    fps = 10.0
    if raw_frame is not None:
        if isinstance(raw_frame, FrameContent):
            frame_list = raw_frame.frame_list
        elif isinstance(raw_frame, list):
            frame_list = raw_frame
    
    # 5. 构建 user 消息（完整 frames + 完整 audio）
    user_content = []
    if frame_list:
        user_content.append(FrameContent(type='frame_list', frame_list=frame_list, fps=fps))
    
    if user_audio_buffer:
        try:
            # 转换为 bytes 格式
            if isinstance(user_audio_buffer, bytes):
                audio_bytes = user_audio_buffer
            elif isinstance(user_audio_buffer, AudioSegment):
                at = _audiosegment_to_tensor(user_audio_buffer)
                audio_bytes = at.to_bytes(format="WAV")
            else:
                raise TypeError(f"Unsupported audio type: {type(user_audio_buffer)}")
            user_content.append(AudioContent(type='audio', audio_buffer=audio_bytes))
        except Exception as e:
            print(f"Warning: Audio conversion failed for cap mode: {e}")
    
    if not user_content:
        return None
    
    # 6. 构建 assistant 消息（所有 AI 文本用 \n 连接）
    ai_text = "\n".join([seg['text'] for seg in ai_segments])
    
    # 检测字符级重复（中英文都检测）
    if detect_repetition_for_caption_zh(ai_text) or detect_repetition_for_caption_en(ai_text):
        raise ValueError(f"Detected repetitive text pattern in cap mode: {ai_text}...")
    
    # 7. 构建对话
    conversations = [
        MMConvChatItem(
            role='system',
            start=0.0,
            end=0.0,
            content=[TextContent(type='text', text=system_prompt)]
        ),
        MMConvChatItem(
            role='user',
            start=0.0,
            end=train_unit.duration,
            content=user_content
        ),
        MMConvChatItem(
            role='assistant',
            start=train_unit.duration,
            end=train_unit.duration,
            content=[TextContent(type='text', text=ai_text)]
        )
    ]
    
    return MMConvTurnTrainUnit(
        conversations=conversations,
        duration=train_unit.duration,
        unit_idx=train_unit.unit_idx
    )


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# + TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_conv
# + 从 TurnAwareDuplexTrainUnit 转换为 MMConvTurnTrainUnit
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

def TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_conv(
    turn_aware_unit: TurnAwareDuplexTrainUnit,
    sample_idx: Optional[Any] = None,
    usage: str = ''
) -> Optional[MMConvTurnTrainUnit]:
    """
    将 TurnAwareDuplexTrainUnit 转换为 MMConvTurnTrainUnit（多轮对话模式）。
    以 AI 发言时间点为锚点切分多轮对话。

    conv 模式：
    - system: sys_prompt_text + ref_audio（如果有）
    - user: FrameContent + AudioContent（按时间切片）
    - assistant: TextWithTimeContent（保留时间戳）+ AudioContent（如果有 ai audio）
    
    Usage 模式：
    - INSTANT_AI: AI 瞬时回答模式，AI 的 end = start + 0.1，下一轮 user 从此开始

    Args:
        turn_aware_unit: 输入的 TurnAwareDuplexTrainUnit
        sample_idx: 样本索引（用于调试）
        usage: 使用模式

    Returns:
        MMConvTurnTrainUnit 或 None（如果没有 AI turns）
    """
    # 检查是否是 INSTANT_AI 模式
    instant_ai_mode = has_usage_mode(usage, 'INSTANT_AI')
    if not turn_aware_unit.ai_turns or len(turn_aware_unit.ai_turns) == 0:
        return None
    
    # 1. 提取 AI 片段（start, end, text, text_with_time, audio），并按开始时间排序
    ai_segments = []
    for turn in turn_aware_unit.ai_turns:
        # 下取整到 0.1，确保不超过边界
        start_time = math.floor(turn.start * 10) / 10
        end_time = math.floor(turn.end * 10) / 10
        if end_time <= start_time:
            continue
        ai_segments.append({
            'start': start_time,
            'end': end_time,
            'text': turn.text,
            'text_with_time': turn.text_with_time,  # 保留完整的 TextWithTimeContent
            'audio': turn.audio  # 保留 AI 音频（可能为 None）
        })
    
    if len(ai_segments) == 0:
        return None
    
    # 按开始时间排序
    ai_segments.sort(key=itemgetter('start'))
    
    # 2. 获取用户音频 buffer
    user_audio_buffer = None
    if turn_aware_unit.raw_audio is not None:
        user_audio_buffer = turn_aware_unit.raw_audio.audio_buffer
    
    # 3. 获取视频帧（假设 raw_fps 固定为 10）
    raw_frame = turn_aware_unit.raw_frame
    frame_list = None
    fps = 10.0  # 固定 10fps
    if raw_frame is not None:
        if isinstance(raw_frame, FrameContent):
            frame_list = raw_frame.frame_list
        elif isinstance(raw_frame, list):
            frame_list = raw_frame
    
    # 4. 构建多轮对话
    conversations = []
    
    # 4.0 添加 system 轮次（如果有 sys_prompt_text 或 ref_audio 或 prefix_query）
    sys_content = []
    sys_text_parts = []
    if turn_aware_unit.sys_prompt_text:
        sys_text_parts.append(turn_aware_unit.sys_prompt_text)
    if turn_aware_unit.prefix_query:
        sys_text_parts.append(turn_aware_unit.prefix_query)
    if sys_text_parts:
        sys_content.append(TextContent(type='text', text='\n'.join(sys_text_parts)))
    if turn_aware_unit.ref_audio is not None and turn_aware_unit.ref_audio.audio_buffer:
        sys_content.append(AudioContent(type='audio', audio_buffer=turn_aware_unit.ref_audio.audio_buffer))
    if sys_content:
        conversations.append(MMConvChatItem(
            role='system',
            start=0.0,
            end=0.0,
            content=sys_content
        ))
    
    last_end_time = 0.0
    
    for segment in ai_segments:
        ai_start = segment['start']
        ai_end_original = segment['end']
        ai_text = segment['text']
        ai_text_with_time = segment['text_with_time']  # TextWithTimeContent
        ai_audio = segment['audio']  # AudioContent 或 None
        
        # INSTANT_AI 模式：AI 在 start 时刻瞬间完成
        if instant_ai_mode:
            ai_end = ai_start + 0.1
        else:
            ai_end = ai_end_original
        
        # 4.1 创建 user 轮次（在 AI 说话之前的间隙）
        if ai_start > last_end_time:
            user_start = last_end_time
            user_end = ai_start
            if user_end > user_start:
                user_content = []
                
                # 切片视频帧（闭区间：0-1.1s 需要 12 帧，索引 0-11）
                if frame_list:
                    # user_start/user_end 已经是 0.1 的倍数
                    start_idx = int(user_start * fps)
                    end_idx = int(user_end * fps) + 1  # 闭区间，+1 包含结束帧
                    start_idx = max(0, start_idx)
                    end_idx = min(len(frame_list), end_idx)
                    if start_idx < end_idx:
                        sliced_frames = frame_list[start_idx:end_idx]
                        user_content.append(FrameContent(type='frame_list', frame_list=sliced_frames, fps=fps))
                
                # 切片音频（使用 AudioTensor）
                if user_audio_buffer:
                    try:
                        # 根据类型转换为 AudioTensor
                        if isinstance(user_audio_buffer, bytes):
                            at = AudioTensor.from_bytes(user_audio_buffer, target_sr=16000, mono=True)
                        elif isinstance(user_audio_buffer, AudioSegment):
                            at = _audiosegment_to_tensor(user_audio_buffer)
                        else:
                            raise TypeError(f"Unsupported audio type: {type(user_audio_buffer)}")
                        
                        # 切片并转换为 bytes
                        sliced_at = at.slice(user_start, user_end, unit="sec", copy=True)
                        sliced_audio = sliced_at.to_bytes(format="WAV")
                        
                        if sliced_audio:
                            user_content.append(AudioContent(type='audio', audio_buffer=sliced_audio))
                    except Exception as e:
                        print(f"Warning: Audio slicing failed for user turn ({user_start}-{user_end}): {e}")
                
                if user_content:
                    conversations.append(MMConvChatItem(
                        role='user',
                        start=user_start,
                        end=user_end,
                        content=user_content
                    ))
        
        # 4.2 创建 assistant 轮次
        assistant_content = []
        
        # 使用 TextWithTimeContent 保留完整的时间戳信息
        if ai_text_with_time is not None:
            assistant_content.append(ai_text_with_time)
        else:
            # 如果没有 text_with_time，则从 text 构建一个简单的 TextWithTimeContent
            # 这种情况下时间戳信息会丢失，但至少保持类型一致
            assistant_content.append(TextWithTimeContent(
                type='text_with_time',
                text=ai_text,
                text_with_time=[]
            ))
        
        # 如果有 AI 音频，也添加到 assistant 内容中
        if ai_audio is not None and ai_audio.audio_buffer:
            assistant_content.append(AudioContent(type='audio', audio_buffer=ai_audio.audio_buffer))
        
        conversations.append(MMConvChatItem(
            role='assistant',
            start=ai_start,
            end=ai_end,
            content=assistant_content
        ))
        
        last_end_time = ai_end
    
    if len(conversations) == 0:
        return None
    
    return MMConvTurnTrainUnit(
        conversations=conversations,
        duration=turn_aware_unit.duration,
        unit_idx=turn_aware_unit.unit_idx
    )


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# + TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_cap
# + 从 TurnAwareDuplexTrainUnit 转换为 MMConvTurnTrainUnit (cap 模式)
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

def TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_cap(
    turn_aware_unit: TurnAwareDuplexTrainUnit,
    sample_idx: Optional[Any] = None
) -> Optional[MMConvTurnTrainUnit]:
    """
    将 TurnAwareDuplexTrainUnit 转换为 MMConvTurnTrainUnit（单轮 caption 模式）。
    完整视频音频作为输入，预测指定时间段的 AI 发言内容。

    cap 模式：
    - system: 包含时间段提示的问题
    - user: 完整的 FrameContent + AudioContent（不切片）
    - assistant: 所有 AI 发言用 \\n 连接

    Args:
        turn_aware_unit: 输入的 TurnAwareDuplexTrainUnit
        sample_idx: 样本索引（用于调试）

    Returns:
        MMConvTurnTrainUnit 或 None（如果没有 AI turns）
    """
    if not turn_aware_unit.ai_turns or len(turn_aware_unit.ai_turns) == 0:
        return None
    
    # 1. 提取 AI 片段（start, end, text），并按开始时间排序
    ai_segments = []
    for turn in turn_aware_unit.ai_turns:
        start_time = math.floor(turn.start * 10) / 10
        end_time = math.floor(turn.end * 10) / 10
        if end_time <= start_time:
            continue
        ai_segments.append({
            'start': start_time,
            'end': end_time,
            'text': turn.text
        })
    
    if len(ai_segments) == 0:
        return None
    
    # 按开始时间排序
    ai_segments.sort(key=itemgetter('start'))
    
    # 2. 构建 system 消息（包含时间段提示，中英文随机选择）
    time_ranges = ", ".join([f"[{seg['start']:.1f}, {seg['end']:.1f}]" for seg in ai_segments])
    if random.random() < 0.5:
        system_prompt = f"你将获得一个完整的视频片段和音频片段，请预测 {time_ranges} 片段说了什么"
    else:
        system_prompt = f"You will receive a complete video and audio clip. Please predict what is said in the {time_ranges} segments."
    
    # 3. 获取完整音频
    user_audio_buffer = None
    if turn_aware_unit.raw_audio is not None:
        user_audio_buffer = turn_aware_unit.raw_audio.audio_buffer
    
    # 4. 获取完整视频帧
    raw_frame = turn_aware_unit.raw_frame
    frame_list = None
    fps = 10.0
    if raw_frame is not None:
        if isinstance(raw_frame, FrameContent):
            frame_list = raw_frame.frame_list
        elif isinstance(raw_frame, list):
            frame_list = raw_frame
    
    # 5. 构建 user 消息（完整 frames + 完整 audio）
    user_content = []
    if frame_list:
        user_content.append(FrameContent(type='frame_list', frame_list=frame_list, fps=fps))
    
    if user_audio_buffer:
        try:
            # 转换为 bytes 格式
            if isinstance(user_audio_buffer, bytes):
                audio_bytes = user_audio_buffer
            elif isinstance(user_audio_buffer, AudioSegment):
                at = _audiosegment_to_tensor(user_audio_buffer)
                audio_bytes = at.to_bytes(format="WAV")
            else:
                raise TypeError(f"Unsupported audio type: {type(user_audio_buffer)}")
            user_content.append(AudioContent(type='audio', audio_buffer=audio_bytes))
        except Exception as e:
            print(f"Warning: Audio conversion failed for cap mode: {e}")
    
    if not user_content:
        return None
    
    # 6. 构建 assistant 消息（所有 AI 文本用 \n 连接）
    ai_text = "\n".join([seg['text'] for seg in ai_segments])
    
    # 检测字符级重复（中英文都检测）
    if detect_repetition_for_caption_zh(ai_text) or detect_repetition_for_caption_en(ai_text):
        raise ValueError(f"Detected repetitive text pattern in cap mode: {ai_text}...")
    
    # 7. 构建对话
    conversations = [
        MMConvChatItem(
            role='system',
            start=0.0,
            end=0.0,
            content=[TextContent(type='text', text=system_prompt)]
        ),
        MMConvChatItem(
            role='user',
            start=0.0,
            end=turn_aware_unit.duration,
            content=user_content
        ),
        MMConvChatItem(
            role='assistant',
            start=turn_aware_unit.duration,
            end=turn_aware_unit.duration,
            content=[TextContent(type='text', text=ai_text)]
        )
    ]
    
    return MMConvTurnTrainUnit(
        conversations=conversations,
        duration=turn_aware_unit.duration,
        unit_idx=turn_aware_unit.unit_idx
    )


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# + 精度对比验证函数
# + 对比两种转换路径的结果是否等价
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

def compare_conversion_paths(
    train_unit: MultiTracksRawConv,
    sample_idx: Optional[Any],
    usage: str
) -> Tuple[bool, Dict[str, Any]]:
    """
    对比两种转换路径的结果是否等价：
    - 路径A (直接): MultiTracksRawConv -> MultiTracksRawConv2MMConvTurnTrainUnit_conv -> MMConvTurnTrainUnit
    - 路径B (间接): MultiTracksRawConv -> MultiTracksRawConv2TurnAwareDuplexTrainUnit -> TurnAwareDuplexTrainUnit 
                    -> TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_conv -> MMConvTurnTrainUnit

    Args:
        train_unit: 输入的 MultiTracksRawConv
        sample_idx: 样本索引（用于调试）
        usage: 使用模式

    Returns:
        (is_equal, diff_details) 元组
        - is_equal: 两种路径的结果是否等价
        - diff_details: 差异详情字典
    """
    diff_details = {
        'path_a_success': False,
        'path_b_success': False,
        'differences': []
    }
    
    # 路径A: 直接转换
    try:
        result_a = MultiTracksRawConv2MMConvTurnTrainUnit_conv(train_unit, sample_idx, usage)
        diff_details['path_a_success'] = result_a is not None
    except Exception as e:
        diff_details['differences'].append(f"Path A failed: {str(e)}")
        result_a = None
    
    # 路径B: 间接转换
    try:
        turn_aware_unit = MultiTracksRawConv2TurnAwareDuplexTrainUnit(train_unit, sample_idx, usage)
        result_b = TurnAwareDuplexTrainUnit2MMConvTurnTrainUnit_conv(turn_aware_unit, sample_idx)
        diff_details['path_b_success'] = result_b is not None
    except Exception as e:
        diff_details['differences'].append(f"Path B failed: {str(e)}")
        result_b = None
    
    # 如果两者都为 None，认为相等
    if result_a is None and result_b is None:
        return True, diff_details
    
    # 如果只有一个为 None，认为不相等
    if result_a is None or result_b is None:
        diff_details['differences'].append(
            f"One result is None: path_a={result_a is not None}, path_b={result_b is not None}"
        )
        return False, diff_details
    
    # 比较 conversations 数量
    if len(result_a.conversations) != len(result_b.conversations):
        diff_details['differences'].append(
            f"Conversation count mismatch: path_a={len(result_a.conversations)}, path_b={len(result_b.conversations)}"
        )
        return False, diff_details
    
    # 逐轮比较
    is_equal = True
    for i, (conv_a, conv_b) in enumerate(zip(result_a.conversations, result_b.conversations)):
        turn_diffs = []
        
        # 比较 role
        if conv_a.role != conv_b.role:
            turn_diffs.append(f"role: {conv_a.role} vs {conv_b.role}")
        
        # 比较 start 和 end（允许 0.1 秒的误差）
        if abs(conv_a.start - conv_b.start) > 0.15:
            turn_diffs.append(f"start: {conv_a.start:.2f} vs {conv_b.start:.2f}")
        if abs(conv_a.end - conv_b.end) > 0.15:
            turn_diffs.append(f"end: {conv_a.end:.2f} vs {conv_b.end:.2f}")
        
        # 比较 content 类型数量
        if len(conv_a.content) != len(conv_b.content):
            turn_diffs.append(f"content count: {len(conv_a.content)} vs {len(conv_b.content)}")
        else:
            # 比较每个 content
            for j, (content_a, content_b) in enumerate(zip(conv_a.content, conv_b.content)):
                # 比较类型
                if content_a.type != content_b.type:
                    turn_diffs.append(f"content[{j}] type: {content_a.type} vs {content_b.type}")
                # 如果是文本类型，比较文本内容
                elif content_a.type == 'text':
                    if content_a.text != content_b.text:
                        turn_diffs.append(f"content[{j}] text mismatch")
        
        if turn_diffs:
            is_equal = False
            diff_details['differences'].append(f"Turn {i}: {', '.join(turn_diffs)}")
    
    # 比较 duration（允许 0.1 秒的误差）
    if abs(result_a.duration - result_b.duration) > 0.15:
        diff_details['differences'].append(
            f"Duration mismatch: path_a={result_a.duration:.2f}, path_b={result_b.duration:.2f}"
        )
        is_equal = False
    
    return is_equal, diff_details
