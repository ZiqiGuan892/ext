#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: lufs_normalizer.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-16
创建时间: 12:00:00
描述: LUFS 音频响度归一化

核心功能：
- normalize_lufs_bytes: 对音频字节流进行 LUFS 归一化（底层函数）
- normalize_train_unit_lufs: 对训练单元中所有音频进行 LUFS 归一化（上层函数）

技术实现：
- 使用 ffmpeg loudnorm filter（two-pass）
- 先检测当前 LUFS，再计算增益并归一化
- 防御性设计：空音频/极短音频/失败 → 跳过并记录

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import logging
import subprocess
import json
import tempfile
import os
from typing import Dict, Any, Union, List, Optional
from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
    MMConvTurnTrainUnit,
    MMConvChatItem,
    AudioContent,
    FrameContent,
    TextContent,
    TextWithTimeContent,
)

# 初始化 logger
logger = logging.getLogger(__name__)


def _detect_duration(audio_bytes: bytes) -> float:
    """检测音频时长（使用 ffprobe）

    Args:
        audio_bytes: 音频字节流

    Returns:
        音频时长（秒）

    Raises:
        subprocess.CalledProcessError: ffprobe 执行失败
    """
    # 创建临时文件
    with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as temp_file:
        temp_file.write(audio_bytes)
        temp_path = temp_file.name

    try:
        # 使用 ffprobe 检测时长
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json",
                temp_path
            ],
            capture_output=True,
            text=True,
            check=True
        )

        # 解析 JSON 输出
        info = json.loads(result.stdout)
        duration = float(info["format"]["duration"])

        return duration
    finally:
        # 清理临时文件
        os.unlink(temp_path)


def _ffmpeg_loudnorm_pass1(audio_bytes: bytes) -> Dict[str, Any]:
    """Pass 1: 检测音频的 LUFS 值

    Args:
        audio_bytes: 音频字节流

    Returns:
        测量信息字典，包含：
        - input_i: 测量的输入响度
        - input_tp: 测量的输入真峰值
        - input_lra: 测量的响度范围
        - input_thresh: 测量的阈值
        - target_offset: 目标偏移量

    Raises:
        subprocess.CalledProcessError: ffmpeg 执行失败
        json.JSONDecodeError: 解析 JSON 失败
    """
    # Pass 1: 检测 LUFS（输出到 null，只获取测量信息）
    result = subprocess.run(
        [
            "ffmpeg",
            "-i", "pipe:0",
            "-af", "loudnorm=I=-23.0:TP=-1.0:LRA=11.0:print_format=json",
            "-f", "null",
            "-"
        ],
        input=audio_bytes,
        capture_output=True,
        check=True
    )

    # ffmpeg 将 loudnorm 输出到 stderr（需要解码）
    # 提取 JSON 部分（在最后）
    stderr = result.stderr.decode('utf-8')
    json_start = stderr.rfind("{")
    json_end = stderr.rfind("}") + 1

    if json_start == -1 or json_end == 0:
        raise ValueError("无法从 ffmpeg 输出中提取 loudnorm JSON")

    json_str = stderr[json_start:json_end]
    measured_info = json.loads(json_str)

    return measured_info


def _apply_linear_gain(
    audio_bytes: bytes,
    current_lufs: float,
    target_lufs: float,
) -> bytes:
    """使用线性增益将音频归一化到目标 LUFS

    与 loudnorm filter 不同，这里使用纯线性增益，不进行动态压缩。

    算法：
    1. 计算增益差：gain_db = target_lufs - current_lufs
    2. 如果需要增益（当前响度小于目标）：
       - 先增益到 target + 2dB（留出余量）
       - 使用 alimiter 限制峰值（防止削波）
       - 再增益 -2dB 回到目标
       这样既实现了增益，又防止了削波
    3. 如果需要衰减（当前响度大于目标）：
       - 直接应用负增益即可（不需要限幅）

    Args:
        audio_bytes: 音频字节流
        current_lufs: 当前响度（LUFS）
        target_lufs: 目标响度（LUFS）

    Returns:
        归一化后的音频字节流（WAV 格式）

    Raises:
        subprocess.CalledProcessError: ffmpeg 执行失败
    """
    gain_db = target_lufs - current_lufs
    
    # 增益接近 0 时跳过处理
    if abs(gain_db) < 0.1:
        logger.debug(f"增益过小（{gain_db:.2f}dB），跳过处理")
        return audio_bytes
    
    if gain_db > 0:
        # 需要增益（当前响度小）：先增益多一点 + alimiter + 再衰减
        # 例如：目标 -23，当前 -30，需要增益 +7dB
        # 步骤：+9dB → alimiter → -2dB = 最终 +7dB
        headroom = 2.0  # 预留余量
        first_gain = gain_db + headroom  # 先多增益 2dB
        second_gain = -headroom  # 再衰减 2dB
        
        logger.debug(
            f"线性增益（需增益）: current={current_lufs:.2f}, target={target_lufs:.2f}, "
            f"gain={gain_db:.2f}dB → +{first_gain:.2f}dB + alimiter + {second_gain:.2f}dB"
        )
        
        # 使用 volume + alimiter + volume 链
        af_filter = f"volume={first_gain}dB,alimiter=limit=0.99,volume={second_gain}dB"
    else:
        # 需要衰减（当前响度大）：直接衰减
        logger.debug(
            f"线性增益（需衰减）: current={current_lufs:.2f}, target={target_lufs:.2f}, "
            f"gain={gain_db:.2f}dB"
        )
        af_filter = f"volume={gain_db}dB"
    
    result = subprocess.run(
        [
            "ffmpeg",
            "-i", "pipe:0",
            "-af", af_filter,
            "-ar", "16000",
            "-ac", "1",
            "-f", "wav",
            "pipe:1"
        ],
        input=audio_bytes,
        capture_output=True,
        check=True
    )

    return result.stdout


def measure_lufs(audio_bytes: bytes) -> Optional[float]:
    """测量音频的 LUFS 值

    Args:
        audio_bytes: 音频字节流

    Returns:
        测量的 LUFS 值（input_i），如果测量失败则返回 None

    Note:
        使用 ffmpeg loudnorm filter 的 Pass 1（只检测，不归一化）
    """
    if not audio_bytes:
        logger.debug("空音频字节流，无法测量 LUFS")
        return None

    try:
        # 检测音频时长
        duration = _detect_duration(audio_bytes)

        # 极短音频无法准确测量 LUFS
        if duration < 0.4:
            logger.debug(f"音频过短（{duration:.2f}s < 0.4s），无法测量 LUFS")
            return None

        # 使用 Pass 1 测量 LUFS
        measured_info = _ffmpeg_loudnorm_pass1(audio_bytes)
        lufs_value = float(measured_info['input_i'])

        logger.debug(f"测量 LUFS: {lufs_value:.2f} LUFS")
        return lufs_value

    except Exception as e:
        logger.warning(f"测量 LUFS 失败: {e}")
        return None


def normalize_lufs_bytes(
    audio_bytes: bytes,
    target_lufs: float = -23.0
) -> bytes:
    """对音频字节流进行 LUFS 归一化（使用线性增益）

    Args:
        audio_bytes: 输入音频字节流（任意格式）
        target_lufs: 目标响度（默认 -23.0 LUFS）

    Returns:
        归一化后的音频字节流（WAV 格式）

    Note:
        使用线性增益方式（不使用 loudnorm 的动态压缩）：
        - 测量当前 LUFS
        - 如果需要增益（当前响度小）：+gain + alimiter + -2dB
        - 如果需要衰减（当前响度大）：直接 -gain

        边界情况处理：
        - 空音频（0 bytes）→ 直接返回
        - 极短音频（< 0.4s）→ 跳过处理，记录 warning
        - ffmpeg 处理失败 → 返回原始音频，记录 error
        - 增益接近 0（< 0.1dB）→ 跳过处理

    Raises:
        不抛出异常（防御性设计）

    Example:
        >>> audio_bytes = load_audio("sample.wav")
        >>> normalized_bytes = normalize_lufs_bytes(audio_bytes, target_lufs=-23.0)
    """
    # 边界检查：空音频
    if len(audio_bytes) == 0:
        return b""

    logger.debug(
        f"开始 LUFS 归一化: target={target_lufs}, size={len(audio_bytes)} bytes")

    try:
        # 检测音频时长
        duration = _detect_duration(audio_bytes)

        # 边界检查：极短音频
        if duration < 0.4:
            logger.warning(f"音频过短（{duration:.2f}s < 0.4s），跳过 LUFS 归一化")
            return audio_bytes

        # 测量当前 LUFS
        measured_info = _ffmpeg_loudnorm_pass1(audio_bytes)
        current_lufs = float(measured_info['input_i'])
        logger.debug(
            f"测量完成: current_lufs={current_lufs:.2f}, target={target_lufs}")

        # 使用线性增益归一化
        normalized_bytes = _apply_linear_gain(
            audio_bytes, current_lufs, target_lufs)
        logger.debug(f"线性增益归一化完成")

        return normalized_bytes

    except Exception as e:
        logger.error(f"LUFS 归一化失败: {e}，返回原始音频")
        return audio_bytes


def normalize_train_unit_lufs(
    train_unit: MMConvTurnTrainUnit,
    target_lufs: float = -23.0
) -> MMConvTurnTrainUnit:
    """对训练单元中所有音频进行 LUFS 归一化

    Args:
        train_unit: 输入训练单元
        target_lufs: 目标响度（默认 -23.0 LUFS）

    Returns:
        所有音频归一化后的新训练单元（不修改原实例）

    Note:
        处理范围：
        - 所有 AudioContent 的 audio_buffer（包括 system role 中的 ref_audio）

        实现方式：
        - 遍历 train_unit.conversations 中所有 MMConvChatItem
        - 对每个 AudioContent 调用 normalize_lufs_bytes()
        - 返回新的 MMConvTurnTrainUnit 实例

        注意：MMConvTurnTrainUnit 没有独立的 ref_audio_bytes 字段，
        ref_audio 已经作为 system role 的一部分在 conversations 中处理

    Raises:
        不抛出异常（防御性设计）

    Example:
        >>> train_unit = get_train_unit()
        >>> normalized_unit = normalize_train_unit_lufs(train_unit, target_lufs=-23.0)
    """
    # 记录处理信息
    logger.info(
        f"开始 LUFS 归一化: train_unit.unit_idx={train_unit.unit_idx}, target_lufs={target_lufs}")

    # 统计音频数量
    audio_count = 0

    # 1. 处理所有 AudioContent
    normalized_conversations = []
    for item in train_unit.conversations:
        normalized_content: List[Union[FrameContent,
                                       AudioContent, TextContent, TextWithTimeContent]] = []
        for content in item.content:
            if isinstance(content, AudioContent):
                # 归一化音频
                # audio_buffer 可能是 bytes 或 AudioSegment，但我们只处理 bytes
                if isinstance(content.audio_buffer, bytes):
                    normalized_audio = normalize_lufs_bytes(
                        content.audio_buffer,
                        target_lufs=target_lufs
                    )
                    normalized_content.append(AudioContent(
                        type=content.type,
                        audio_buffer=normalized_audio
                    ))
                    audio_count += 1  # 统计处理的音频数量
                else:
                    # AudioSegment 类型，保持不变（不处理）
                    normalized_content.append(content)
            else:
                # 非音频内容保持不变
                normalized_content.append(content)

        normalized_conversations.append(MMConvChatItem(
            role=item.role,
            start=item.start,
            end=item.end,
            content=normalized_content
        ))

    # 2. 返回新实例
    # 注意：MMConvTurnTrainUnit 没有 ref_audio_bytes 字段
    # ref_audio 已经作为 system role 的一部分在 conversations 中处理了
    normalized_unit = MMConvTurnTrainUnit(
        unit_idx=train_unit.unit_idx,
        conversations=normalized_conversations,
        duration=train_unit.duration
    )

    # 记录处理成功
    logger.info(
        f"LUFS 归一化完成: train_unit.unit_idx={train_unit.unit_idx}, 处理音频数量={audio_count}")

    return normalized_unit


def _concat_audio_bytes(audio_list: List[bytes]) -> bytes:
    """拼接多个音频字节流为一个

    Args:
        audio_list: 音频字节流列表

    Returns:
        拼接后的音频字节流（WAV 格式）

    Note:
        使用 ffmpeg concat filter 拼接
        所有输入音频会被重采样到 16kHz mono
    """
    if not audio_list:
        return b""

    if len(audio_list) == 1:
        return audio_list[0]

    # 创建临时文件存放各个音频
    temp_files = []
    try:
        for i, audio_bytes in enumerate(audio_list):
            temp_file = tempfile.NamedTemporaryFile(
                suffix=f"_{i}.wav", delete=False)
            temp_file.write(audio_bytes)
            temp_file.close()
            temp_files.append(temp_file.name)

        # 创建 concat 输入文件列表
        concat_list_file = tempfile.NamedTemporaryFile(
            suffix=".txt", delete=False, mode='w')
        for temp_path in temp_files:
            concat_list_file.write(f"file '{temp_path}'\n")
        concat_list_file.close()

        # 使用 ffmpeg concat 拼接
        result = subprocess.run(
            [
                "ffmpeg",
                "-f", "concat",
                "-safe", "0",
                "-i", concat_list_file.name,
                "-ar", "16000",
                "-ac", "1",
                "-f", "wav",
                "pipe:1"
            ],
            capture_output=True,
            check=True
        )

        return result.stdout

    finally:
        # 清理临时文件
        for temp_path in temp_files:
            try:
                os.unlink(temp_path)
            except Exception:
                pass
        try:
            os.unlink(concat_list_file.name)
        except Exception:
            pass


def _apply_gain_db(audio_bytes: bytes, gain_db: float) -> bytes:
    """对音频应用固定增益（线性增益，防削波）

    Args:
        audio_bytes: 音频字节流
        gain_db: 增益值（dB），正值增大音量，负值减小音量

    Returns:
        应用增益后的音频字节流（WAV 格式）

    Note:
        使用 ffmpeg volume filter + alimiter 防削波
        - 正增益：先增益多一点 + alimiter + 再衰减回来
        - 负增益：直接衰减
    """
    if not audio_bytes:
        return b""

    # 增益接近 0 时跳过处理
    if abs(gain_db) < 0.1:
        logger.debug(f"增益过小（{gain_db:.2f}dB），跳过处理")
        return audio_bytes

    if gain_db > 0:
        # 正增益：先增益多一点 + alimiter + 再衰减
        headroom = 2.0
        first_gain = gain_db + headroom
        second_gain = -headroom
        af_filter = f"volume={first_gain}dB,alimiter=limit=0.99,volume={second_gain}dB"
        logger.debug(
            f"应用增益（正）: {gain_db:.2f}dB → +{first_gain:.2f}dB + alimiter + {second_gain:.2f}dB"
        )
    else:
        # 负增益：直接衰减
        af_filter = f"volume={gain_db}dB"
        logger.debug(f"应用增益（负）: {gain_db:.2f}dB")

    result = subprocess.run(
        [
            "ffmpeg",
            "-i", "pipe:0",
            "-af", af_filter,
            "-ar", "16000",
            "-ac", "1",
            "-f", "wav",
            "pipe:1"
        ],
        input=audio_bytes,
        capture_output=True,
        check=True
    )

    return result.stdout


def normalize_assistant_lufs_unified(
    train_unit: MMConvTurnTrainUnit,
    target_lufs: float = -23.0
) -> MMConvTurnTrainUnit:
    """对训练单元中 assistant turn 的音频进行整体 LUFS 归一化

    与 normalize_train_unit_lufs 的区别：
    - normalize_train_unit_lufs: 每个 turn 独立归一化（会丢失相对响度）
    - normalize_assistant_lufs_unified: 只处理 assistant，使用统一增益（保留相对响度）

    Args:
        train_unit: 输入训练单元
        target_lufs: 目标响度（默认 -23.0 LUFS）

    Returns:
        assistant 音频归一化后的新训练单元（不修改原实例）

    Note:
        处理流程：
        1. 收集所有 assistant turn 的音频 → 拼接
        2. 测量拼接后的整体 LUFS
        3. 判断是否需要处理（-22 ~ -24 LUFS 范围内跳过）
        4. 计算全局增益 gain_db = target_lufs - measured_I
        5. 对每个 assistant turn 的音频应用相同的 gain_db
        6. user / system（ref_audio）保持不变

        设计理由：
        - 保留 assistant 各 turn 之间的相对响度（轻声/强调）
        - 不处理 user（用户输入响度不应被修改）
        - 不处理 ref_audio（已单独 norm 到 -23 LUFS）

    Raises:
        不抛出异常（防御性设计）

    Example:
        >>> train_unit = get_train_unit()
        >>> normalized_unit = normalize_assistant_lufs_unified(train_unit, target_lufs=-23.0)
    """
    logger.info(
        f"开始 assistant 整体 LUFS 归一化: unit_idx={train_unit.unit_idx}, target={target_lufs}")

    # Step 1: 收集所有 assistant turn 的音频
    assistant_audios: List[bytes] = []
    assistant_indices: List[tuple] = []  # (conversation_idx, content_idx)

    for conv_idx, item in enumerate(train_unit.conversations):
        if item.role != 'assistant':
            continue
        for content_idx, content in enumerate(item.content):
            if isinstance(content, AudioContent) and isinstance(content.audio_buffer, bytes):
                if len(content.audio_buffer) > 0:
                    assistant_audios.append(content.audio_buffer)
                    assistant_indices.append((conv_idx, content_idx))

    # 边界检查：没有 assistant 音频
    if not assistant_audios:
        logger.warning("没有找到 assistant 音频，跳过归一化")
        return train_unit

    logger.info(f"收集到 {len(assistant_audios)} 个 assistant 音频片段")

    # Step 2: 拼接并测量整体 LUFS
    try:
        concatenated = _concat_audio_bytes(assistant_audios)
        measured_lufs = measure_lufs(concatenated)

        if measured_lufs is None:
            logger.warning("无法测量整体 LUFS，跳过归一化")
            return train_unit

        logger.info(f"整体 LUFS 测量: {measured_lufs:.2f} LUFS")

    except Exception as e:
        logger.error(f"拼接或测量失败: {e}，跳过归一化")
        return train_unit

    # Step 3: 判断是否需要处理（-22 ~ -24 LUFS 范围内跳过）
    skip_min = -24.0
    skip_max = -22.0
    if skip_min <= measured_lufs <= skip_max:
        logger.info(
            f"整体 LUFS 已在目标范围内 [{skip_min}, {skip_max}]，跳过归一化: {measured_lufs:.2f} LUFS"
        )
        return train_unit

    # Step 4: 计算全局增益
    gain_db = target_lufs - measured_lufs
    logger.info(
        f"计算增益: {gain_db:.2f} dB (target={target_lufs}, measured={measured_lufs:.2f})")

    # Step 5: 对每个 assistant 音频应用相同增益
    # 构建新的 conversations 列表
    normalized_conversations: List[MMConvChatItem] = []
    assistant_audio_idx = 0

    for conv_idx, item in enumerate(train_unit.conversations):
        if item.role != 'assistant':
            # user / system 保持不变
            normalized_conversations.append(item)
            continue

        # 处理 assistant turn
        normalized_content: List[Union[FrameContent,
                                       AudioContent, TextContent, TextWithTimeContent]] = []
        for content_idx, content in enumerate(item.content):
            if isinstance(content, AudioContent) and isinstance(content.audio_buffer, bytes):
                if len(content.audio_buffer) > 0:
                    # 应用增益
                    try:
                        normalized_audio = _apply_gain_db(
                            content.audio_buffer, gain_db)
                        normalized_content.append(AudioContent(
                            type=content.type,
                            audio_buffer=normalized_audio
                        ))
                        assistant_audio_idx += 1
                    except Exception as e:
                        logger.error(f"应用增益失败: {e}，保留原音频")
                        normalized_content.append(content)
                else:
                    normalized_content.append(content)
            else:
                normalized_content.append(content)

        normalized_conversations.append(MMConvChatItem(
            role=item.role,
            start=item.start,
            end=item.end,
            content=normalized_content
        ))

    # Step 6: 返回新实例
    normalized_unit = MMConvTurnTrainUnit(
        unit_idx=train_unit.unit_idx,
        conversations=normalized_conversations,
        duration=train_unit.duration
    )

    logger.info(
        f"assistant 整体 LUFS 归一化完成: unit_idx={train_unit.unit_idx}, "
        f"处理音频数量={assistant_audio_idx}, 增益={gain_db:.2f}dB"
    )

    return normalized_unit
