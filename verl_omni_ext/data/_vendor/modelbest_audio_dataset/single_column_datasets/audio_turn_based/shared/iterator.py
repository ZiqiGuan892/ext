#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: iterator.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-04
描述: Audio Turn-based 迭代器

核心功能：
    - AudioTurnBasedIterator: 基础迭代器（输出 AudioTurnBasedTrainUnit）
    - AudioTurnBasedToMMConvIterator: 转换迭代器（输出 MMConvTurnTrainUnit）

配置方式：
    通过 ColumnDataTraceInfo.usage 字符串（逗号分隔）配置：
    
    1. System Prompt 配置：
       - ht_final_system_prompt_hshn_mb: HT 标准 prompt（含面壁小钢炮身份）
       - ht_final_system_prompt_hshn: HT 标准 prompt（不含面壁小钢炮身份）
       - ht_final_system_prompt_1_mb: HT 简洁 prompt
       - 或使用 config.system_prompt_strategy_id（默认 oral_random）
    
    2. Ref Audio 配置（仅 F224 生效，M454 固定使用 RM01）：
       - ht_refaudio_ref06: 固定使用 Ref06（默认）
       - ht_refaudio_ref08_1: 固定使用 Ref08_1
       - ht_refaudio_random: 随机选择
       - usage_refaudio_in_data: 使用 column_data 中存储的
    
    3. User Mode 配置（控制 user turn 使用文本还是音频）：
       - user_use_text: user turn 使用文本（不使用音频）
       - user_use_audio: user turn 使用音频（默认，不使用文本）
       - 不能同时设置两个，会抛出 ValueError

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Type, Iterator, List, Union, Optional, Literal, NamedTuple
import re
import os
import random
import logging
from pydantic import BaseModel, Field, field_validator
from modelbest_audio_dataset.core.shared import (
    BaseTrainUnitIteratorFromStaticColumnData,
    ColumnDataTraceInfo,
)
from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
    MMConvTurnTrainUnit,
    MMConvChatItem,
    TextContent,
    AudioContent,
    FrameContent,
    TextWithTimeContent,
    TextWithTime,
)
from .group import AudioTurnBasedGroup
from .column import AudioTurnBasedColumn, AudioTurnBasedColumnData
from .train_unit import AudioTurnBasedTrainUnit
from .system_prompt_strategy import (
    AudioTurnBasedSystemPrompts,
    AudioTurnBasedSystemPromptStrategyRegistry,
)
from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
    bh_ht_system_prompt,
    bh_ht_ref_audio,
    bh_ht_speaker,
)

from modelbest_audio_dataset.utils.semantics_augmentation_utils import get_random_rewite_v2_zh, get_random_rewite_v2_en, augment_conversation


# 初始化 logger
logger = logging.getLogger(__name__)


# ============================================================================
# System Prompt 解析（统一入口）
# ============================================================================

class ResolvedSystemPrompt(NamedTuple):
    """解析后的 System Prompt 结果"""
    pre_audio: Optional[str]
    post_audio: Optional[str]
    source_id: str  # 来源标识，用于日志


def resolve_system_prompt(
    usage_tokens: List[str],
    dataset_name: str,
    default_strategy_id: str,
) -> ResolvedSystemPrompt:
    """
    解析 System Prompt（统一入口）
    
    优先级：usage 中的 HT key > usage 中的策略 ID > 默认策略
    
    Args:
        usage_tokens: usage 字符串解析后的 token 列表
        dataset_name: 数据集名称
        default_strategy_id: 默认策略 ID（来自 config）
    
    Returns:
        ResolvedSystemPrompt(pre_audio, post_audio, source_id)
    
    Raises:
        ValueError: usage 中存在多个 prompt 配置时
    """
    # 收集匹配项
    ht_keys = [t for t in usage_tokens if bh_ht_system_prompt.has(t)]
    strategy_ids = [t for t in usage_tokens if t in AudioTurnBasedSystemPromptStrategyRegistry._strategies]
    
    total_matches = len(ht_keys) + len(strategy_ids)
    
    if total_matches > 1:
        raise ValueError(
            f"usage 中存在多个 System Prompt 配置：\n"
            f"  HT key: {ht_keys}\n"
            f"  策略 ID: {strategy_ids}\n"
            f"只能指定一个。\n"
            f"\n{bh_ht_system_prompt.format_available_keys()}\n"
            f"\n{AudioTurnBasedSystemPromptStrategyRegistry.format_available_strategies()}"
        )
    
    # 优先级：HT key > 策略 ID > 默认
    if ht_keys:
        prompt = bh_ht_system_prompt.get(ht_keys[0])
        assert prompt is not None
        return ResolvedSystemPrompt(prompt.pre_audio, prompt.post_audio, f"ht:{ht_keys[0]}")
    
    if strategy_ids:
        prompts = AudioTurnBasedSystemPromptStrategyRegistry.get_system_prompts(strategy_ids[0], dataset_name)
        return ResolvedSystemPrompt(prompts.pre_audio, prompts.post_audio, strategy_ids[0])
    
    # 默认策略
    prompts = AudioTurnBasedSystemPromptStrategyRegistry.get_system_prompts(default_strategy_id, dataset_name)
    return ResolvedSystemPrompt(prompts.pre_audio, prompts.post_audio, default_strategy_id)


# ============================================================================
# Ref Audio 解析（统一入口）
# ============================================================================

# 定义有效的 usage ref audio key（可通过 usage 指定）
_USAGE_REF_AUDIO_KEYS = {
    "usage_refaudio_in_data",       # 使用 column_data 中存储的 ref_audio
    "ht_refaudio_ref06",            # 固定使用 Ref06（无 usage 时的默认）
    "ht_refaudio_ref08_1",          # 固定使用 Ref08_1
    "ht_refaudio_random",           # 随机选择当前所有可用的
}


class ResolvedRefAudio(NamedTuple):
    """解析后的 Ref Audio 结果"""
    audio_bytes: bytes
    source_desc: str  # 来源描述，用于日志


def resolve_ref_audio(
    usage_tokens: List[str],
    sample_uid: str,
    original_ref_audio: bytes,
) -> ResolvedRefAudio:
    """
    解析 Ref Audio（统一入口）
    
    逻辑：
    1. 首先根据 sample_uid 判断 speaker（M454 或 F224）
    2. 如果是 M454，固定使用 M454 的 ref audio（不受 usage 影响）
    3. 如果是 F224，根据 usage 选择：
       - usage_refaudio_in_data: 使用 column_data 中存储的 ref_audio
       - ht_refaudio_ref06: 固定使用 Ref06（无 usage 时的默认）
       - ht_refaudio_ref08_1: 固定使用 Ref08_1
       - ht_refaudio_random: 随机选择当前所有可用的
    
    Args:
        usage_tokens: usage 字符串解析后的 token 列表
        sample_uid: 样本 UID（用于判断 speaker）
        original_ref_audio: column_data 中存储的原始 ref_audio bytes
    
    Returns:
        ResolvedRefAudio(audio_bytes, source_desc)
    
    Raises:
        ValueError: usage 中存在多个 ref audio 配置时
    """
    # Step 1: 根据 sample_uid 判断 speaker
    speaker = bh_ht_speaker.identify(sample_uid)
    
    # Step 2: M454 固定使用 M454 的 ref audio
    if speaker == "M454":
        audio_bytes = bh_ht_ref_audio.get_m454_bytes()
        return ResolvedRefAudio(audio_bytes, "M454:RM01")
    
    # Step 3: F224 根据 usage 选择
    matched_keys = [t for t in usage_tokens if t in _USAGE_REF_AUDIO_KEYS]
    
    if len(matched_keys) > 1:
        raise ValueError(
            f"usage 中存在多个 Ref Audio 配置：{matched_keys}\n"
            f"只能指定一个。\n"
            f"可用选项：{sorted(_USAGE_REF_AUDIO_KEYS)}"
        )
    
    # 有 usage 指定
    if matched_keys:
        key = matched_keys[0]
        
        if key == "usage_refaudio_in_data":
            return ResolvedRefAudio(original_ref_audio, "F224:in_data")
        
        if key == "ht_refaudio_random":
            audio_bytes, chosen_key = bh_ht_ref_audio.get_f224_random_bytes()
            return ResolvedRefAudio(audio_bytes, f"F224:random({chosen_key})")
        
        # ht_refaudio_ref06 或 ht_refaudio_ref08_1
        audio_bytes = bh_ht_ref_audio.get_f224_bytes(key)
        return ResolvedRefAudio(audio_bytes, f"F224:{key}")
    
    # 无 usage 指定，默认使用 ht_refaudio_ref06
    audio_bytes = bh_ht_ref_audio.get_f224_bytes("ht_refaudio_ref06")
    return ResolvedRefAudio(audio_bytes, "F224:ht_refaudio_ref06(default)")


def _is_only_emm_text(text: str) -> bool:
    """
    检测文本去掉标点后是否只包含 '嗯' 字（可以多个）

    Args:
        text: 输入文本

    Returns:
        如果去掉标点后只包含 '嗯'，返回 True；否则返回 False

    Examples:
        >>> _is_only_emm_text("嗯")
        True
        >>> _is_only_emm_text("嗯嗯")
        True
        >>> _is_only_emm_text("嗯，嗯嗯。")
        True
        >>> _is_only_emm_text("嗯好的")
        False
        >>> _is_only_emm_text("嗯 好的")
        False
    """
    # 去掉所有标点符号和空白字符
    cleaned = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', text)
    # 检查是否只包含 '嗯'
    return bool(cleaned) and all(char == '嗯' for char in cleaned)


# ============================================================================
# User Mode 解析（统一入口）
# ============================================================================

# 定义有效的 usage user mode key
_USAGE_USER_MODE_KEYS = {
    "user_use_text",      # user turn 使用文本
    "user_use_audio",     # user turn 使用音频（默认）
}


def resolve_user_mode(
    usage_tokens: List[str],
) -> Literal["user_use_text", "user_use_audio"]:
    """
    解析 User Mode（统一入口）
    
    逻辑：
    1. 检查 usage 中是否包含 user_mode 配置
    2. 如果包含多个配置，抛出 ValueError
    3. 如果未指定，默认返回 "user_use_audio"
    
    Args:
        usage_tokens: usage 字符串解析后的 token 列表
    
    Returns:
        "user_use_text" 或 "user_use_audio"（默认）
    
    Raises:
        ValueError: usage 中存在多个 user_mode 配置时
    """
    matched_keys = [t for t in usage_tokens if t in _USAGE_USER_MODE_KEYS]
    
    if len(matched_keys) > 1:
        raise ValueError(
            f"usage 中存在多个 User Mode 配置：{matched_keys}\n"
            f"只能指定一个。\n"
            f"可用选项：{sorted(_USAGE_USER_MODE_KEYS)}"
        )
    
    # 有 usage 指定
    if matched_keys:
        key = matched_keys[0]
        if key == "user_use_text":
            return "user_use_text"
        elif key == "user_use_audio":
            return "user_use_audio"
        else:
            # 理论上不会到达这里，但为了类型安全
            raise ValueError(f"未知的 user_mode key: {key}")
    
    # 无 usage 指定，默认使用 audio
    return "user_use_audio"


class AudioTurnBasedToMMConvConfig(BaseModel):
    """
    AudioTurnBasedToMMConvIterator 配置类

    配置项：
        - system_prompt_strategy_id: 默认 System Prompt 策略（可被 usage 覆盖）
        - lufs_norm_mode: LUFS 归一化模式
        - append_interrupt_token_for_emm: 是否追加 <|interrupt|>
        - log_info: 是否打印处理日志

    ========================================
    使用方式（推荐通过 usage 配置，而非修改此 config）
    ========================================
    
    在 ColumnDataTraceInfo.usage 中传入逗号分隔的 token：
    
    1. System Prompt 配置（优先级：usage > config.system_prompt_strategy_id）：
       - ht_final_system_prompt_hshn_mb: HT 标准 prompt（含面壁小钢炮身份）
       - ht_final_system_prompt_hshn: HT 标准 prompt（不含面壁小钢炮身份）
       - ht_final_system_prompt_1_mb: HT 简洁 prompt
       - ht_final_system_prompt_hshn_mb_casual: HT 闲聊 prompt
    
    2. Ref Audio 配置（仅 F224 生效，M454 固定使用 RM01）：
       - ht_refaudio_ref06: 固定使用 Ref06（无 usage 时的默认）
       - ht_refaudio_ref08_1: 固定使用 Ref08_1
       - ht_refaudio_random: 随机选择当前可用的
       - usage_refaudio_in_data: 使用 column_data 中存储的
    
    3. User Mode 配置（控制 user turn 使用文本还是音频）：
       - user_use_text: user turn 使用文本（不使用音频）
       - user_use_audio: user turn 使用音频（默认，不使用文本）
       - 不能同时设置两个，会抛出 ValueError
    
    usage 示例：
        "ht_final_system_prompt_hshn_mb,ht_refaudio_ref06"
        "ht_final_system_prompt_1_mb,ht_refaudio_random"
        "ht_final_system_prompt_hshn_mb_casual,usage_refaudio_in_data,user_use_text"

    ========================================
    旧策略模式（保留用于对比实验，不推荐新代码使用）
    ========================================
    
    可用策略：
        - "oral_random"（默认）：随机高拟真口语 prompt
        - "oral_fixed"：固定高拟真口语 prompt
        - "sft_random"：随机 SFT prompt
        - "sft_fixed"：固定 SFT prompt

    System Content 结构（根据策略动态生成）：
        [
            TextContent(pre_audio),      # 如果策略返回 pre_audio 不为 None
            AudioContent(ref_audio),     # 必须存在
            TextContent(post_audio),     # 如果策略返回 post_audio 不为 None
        ]
    """
    # === System Prompt 策略配置 ===
    system_prompt_strategy_id: str = Field(
        default="oral_random",
        description="System Prompt 生成策略的 ID。可用策略：oral_random（推荐）, oral_fixed, sft_random, sft_fixed"
    )

    # === 音频处理配置（v1.6.0 新增，v1.7.0 改为模式选择） ===
    lufs_norm_mode: Literal["none", "per_turn", "assistant_unified"] = Field(
        default="assistant_unified",
        description=(
            "LUFS 归一化模式：\n"
            "  - 'none': 不进行 LUFS 归一化\n"
            "  - 'per_turn': 每个 turn 独立归一化到 -23 LUFS（旧行为，会丢失相对响度）\n"
            "  - 'assistant_unified': 只对 assistant turn 整体归一化（推荐，保留相对响度）\n"
            "    * 拼接所有 assistant 音频 → 测量整体 LUFS → 同一增益系数\n"
            "    * user 和 ref_audio 不处理（ref_audio 已单独 norm）"
        )
    )

    # === 其他配置 ===
    append_interrupt_token_for_emm: bool = Field(
        default=True,
        description="是否为 AI turn 中只包含 '嗯' 的情况追加 <|interrupt|> token"
    )

    log_info: bool = Field(
        default=True,
        description="是否在处理每个样本时打印 INFO 日志（包含 sample_uid、数据集、策略配置）"
    )

    # === Validators ===
    @field_validator("system_prompt_strategy_id")
    @classmethod
    def check_system_prompt_strategy_id(cls, v: str) -> str:
        """校验 System Prompt 策略 ID 是否有效"""
        return AudioTurnBasedSystemPromptStrategyRegistry.validate_strategy_id(v)


class AudioTurnBasedIterator(
    BaseTrainUnitIteratorFromStaticColumnData[
        AudioTurnBasedColumnData, AudioTurnBasedTrainUnit
    ]
):
    """
    Audio Turn-based 迭代器

    工作流程：
    1. 从 SStable 读取 AudioTurnBasedColumnData
    2. 包装为 AudioTurnBasedTrainUnit（添加质量信息）
    3. 输出给训练流程
    """

    def __init__(
        self,
        column_data_trace_info: ColumnDataTraceInfo,
        column_data: AudioTurnBasedColumnData,
        **kwargs
    ):
        """初始化迭代器"""
        super().__init__(column_data_trace_info, column_data)
        self._processed = False

    @classmethod
    def column_kclass(cls) -> Type[AudioTurnBasedColumn]:
        """返回对应的静态列类型"""
        return AudioTurnBasedColumn

    @classmethod
    def unit_kclass(cls) -> Type[AudioTurnBasedTrainUnit]:
        """返回输出的训练单元类型"""
        return AudioTurnBasedTrainUnit

    @classmethod
    def iterator_name(cls) -> str:
        """返回迭代器名称"""
        return "audio_turn_based_iterator"

    def __iter__(self) -> Iterator[AudioTurnBasedTrainUnit]:
        """返回迭代器自身"""
        return self

    def __next__(self) -> AudioTurnBasedTrainUnit:
        """
        返回下一个训练单元

        直接包装 ColumnData 为 AudioTurnBasedTrainUnit
        """
        if self._processed:
            raise StopIteration
        self._processed = True

        # 包装为 UnifiedAudioChatTurnBasedTrainUnit
        from modelbest_audio_dataset.unified_data.audio.train_unit import (
            UnifiedAudioChatTurnBasedTrainUnit,
        )
        train_data = UnifiedAudioChatTurnBasedTrainUnit(
            **self.column_data.model_dump()
        )

        # 包装为 TrainUnit
        train_unit = AudioTurnBasedTrainUnit(
            unit_idx=0,
            train_unit_data=train_data,
        )
        return train_unit


@AudioTurnBasedGroup.register_static_iterator
class AudioTurnBasedToMMConvIterator(
    BaseTrainUnitIteratorFromStaticColumnData[
        AudioTurnBasedColumnData, MMConvTurnTrainUnit
    ]
):
    """
    Audio Turn-based 到 MMConvTurnTrainUnit 迭代器

    工作流程：
        1. 从 SStable 读取 AudioTurnBasedColumnData
        2. 解析 usage 配置（System Prompt + Ref Audio）
        3. 转换为 MMConvTurnTrainUnit（包含 MMConvChatItem 格式）
        4. 输出给训练流程

    ========================================
    Ref Audio 路由逻辑（前提假设）
    ========================================
    
    任何情况都首先根据 sample_uid 判断 speaker：
        - 包含 "M454" → M454 speaker → 固定使用 M454:RM01（不受 usage 影响）
        - 否则 → F224 speaker → 根据 usage 选择
    
    F224 的 usage 选项：
        - ht_refaudio_ref06: 固定使用 Ref06（无 usage 时的默认）
        - ht_refaudio_ref08_1: 固定使用 Ref08_1
        - ht_refaudio_random: 随机选择当前可用的
        - usage_refaudio_in_data: 使用 column_data 中存储的

    ========================================
    System Role 转换规则
    ========================================
    
    System Content 结构：
        [
            TextContent(system_pre_audio_prompt),    # 可选
            AudioContent(ref_audio_bytes),           # 必须
            TextContent(post_audio_prompt),          # 可选
        ]

    可能的组合：
        - [audio] - 所有 prompt 为 None
        - [text, audio] - 只有 pre 或只有 post
        - [text, audio, text] - 有 pre 和 post

    ========================================
    其他转换规则
    ========================================
    
    - Duration：填 0（目前未使用）
    - 时间戳：如果缺失，填 0
    - Content：只使用 TextContent 和 AudioContent
    - LUFS 归一化：根据 config.lufs_norm_mode 配置
    - User Mode：根据 usage 中的 user_mode 配置决定 user turn 使用 text 还是 audio
      - user_use_text: user turn 只包含 TextContent
      - user_use_audio（默认）: user turn 只包含 AudioContent
    """

    def __init__(
        self,
        column_data_trace_info: ColumnDataTraceInfo,
        column_data: AudioTurnBasedColumnData,
        audio_turn_based_to_mm_conv_iter_config: Optional[AudioTurnBasedToMMConvConfig] = None,
        **kwargs
    ):
        """
        初始化迭代器

        Args:
            column_data_trace_info: 列数据追踪信息（包含 usage 配置）
            column_data: 列数据
            audio_turn_based_to_mm_conv_iter_config: 迭代器配置对象

        初始化流程：
            1. 解析 usage 字符串为 token 列表
            2. 解析 System Prompt（优先级：usage HT key > usage 策略 ID > config 默认）
            3. 解析 Ref Audio（M454 固定 RM01；F224 根据 usage 选择）
        """
        super().__init__(column_data_trace_info, column_data)
        self._processed = False
        self.config = audio_turn_based_to_mm_conv_iter_config or AudioTurnBasedToMMConvConfig()

        # === usage 解析 ===
        usage_str: str = column_data_trace_info.usage or ""
        self._usage_str = usage_str
        self._usage_tokens: List[str] = [t.strip() for t in usage_str.split(",") if t.strip()]

        # === System Prompt 解析（统一入口）===
        resolved_prompt = resolve_system_prompt(
            usage_tokens=self._usage_tokens,
            dataset_name=column_data_trace_info.dataset_name,
            default_strategy_id=self.config.system_prompt_strategy_id,
        )
        self._system_prompt_pre_audio: Optional[str] = resolved_prompt.pre_audio
        self._system_prompt_post_audio: Optional[str] = resolved_prompt.post_audio
        self._effective_system_prompt_strategy_id = resolved_prompt.source_id

        # === Ref Audio 解析（统一入口）===
        resolved_ref = resolve_ref_audio(
            usage_tokens=self._usage_tokens,
            sample_uid=column_data.sample_uid,
            original_ref_audio=column_data.ref_audio_bytes,
        )
        self._ref_audio_bytes = resolved_ref.audio_bytes
        self._ref_audio_msg = resolved_ref.source_desc

        # === User Mode 解析（统一入口）===
        self._user_mode = resolve_user_mode(usage_tokens=self._usage_tokens)

        # 保存 trace_info，用于日志打印
        self._trace_info = column_data_trace_info

    def _log_sample_processing(self) -> None:
        """打印样本处理日志（如果 log_info 开启）"""
        if not self.config.log_info:
            return

        logger.info(
            f"处理样本: {self.column_data.sample_uid} | "
            f"Trace: {str(self._trace_info)} | "
            f"System Prompt: {self._effective_system_prompt_strategy_id} | "
            f"RefAudio: {self._ref_audio_msg}"
        )

    @classmethod
    def column_kclass(cls) -> Type[AudioTurnBasedColumn]:
        """返回对应的静态列类型"""
        return AudioTurnBasedColumn

    @classmethod
    def unit_kclass(cls) -> Type[MMConvTurnTrainUnit]:
        """返回输出的训练单元类型"""
        return MMConvTurnTrainUnit

    @classmethod
    def iterator_name(cls) -> str:
        """返回迭代器名称"""
        return "audio_turn_based_to_mm_conv_iterator"

    def __iter__(self) -> Iterator[MMConvTurnTrainUnit]:
        """返回迭代器自身"""
        return self

    def __next__(self) -> MMConvTurnTrainUnit:
        """
        返回下一个训练单元

        将 AudioTurnBasedColumnData 转换为 MMConvTurnTrainUnit

        System Content 构建逻辑：
            1. 如果 system_pre_audio_prompt 不为 None:
                添加 TextContent(text=system_pre_audio_prompt)

            2. 添加 AudioContent(audio_buffer=ref_audio_bytes)  # 必须

            3. 如果 system_post_audio_base_prompt 或 system_post_audio_appending_prompt 任一不为 None:
                拼接文本 = base + appending（直接拼接，无分隔符）
                添加 TextContent(text=拼接文本)

        最终 system content 可能是：
            - [audio] - 所有 prompt 都是 None
            - [text, audio] - 只有 pre 或只有 post
            - [text, audio, text] - 有 pre 和 post
        """
        if self._processed:
            raise StopIteration
        self._processed = True

        # 构建 conversations 列表
        conversations: List[MMConvChatItem] = []

        # === 构建 system content（策略生成）===
        system_content: List[Union[FrameContent, AudioContent,
                                   TextContent, TextWithTimeContent]] = []

        # 1. pre-audio text（如果策略返回不为 None）
        if self._system_prompt_pre_audio is not None:
            system_content.append(TextContent(
                type='text',
                text=self._system_prompt_pre_audio
            ))

        # 2. audio（使用策略选定的 ref_audio）
        system_content.append(AudioContent(
            type='audio',
            audio_buffer=self._ref_audio_bytes
        ))

        # 3. post-audio text（如果策略返回不为 None）
        if self._system_prompt_post_audio is not None:
            system_content.append(TextContent(
                type='text',
                text=self._system_prompt_post_audio
            ))

        # 添加 system role
        conversations.append(MMConvChatItem(
            role='system',
            start=0.0,
            end=0.0,
            content=system_content
        ))

        # 转换 messages 为 MMConvChatItem
        messages = list(self.column_data.messages)

        # usage: ensure_user_first → 如果第一轮是 assistant，则删除，直到第一轮为 user 或为空
        if "ensure_user_first" in self._usage_tokens:
            while messages and getattr(messages[0], "role", None) == "assistant":
                messages.pop(0)

        for msg in messages:
            # 获取时间戳（缺失时填 0）
            start = msg.start_time if msg.start_time is not None else 0.0
            end = msg.end_time if msg.end_time is not None else 0.0

            # KEEP COMMENT: 处理 assistant turn 的 interrupt token
            # 如果启用了 append_interrupt_token_for_emm，且当前是 assistant turn，
            # 且文本去掉标点后只包含 "嗯"，则在 text 末尾追加 <|interrupt|>
            text = msg.text
            if (self.config.append_interrupt_token_for_emm
                and msg.role == 'assistant'
                    and _is_only_emm_text(msg.text)):
                text = msg.text + '<|interrupt|>'

            # 构建 content 列表
            if msg.role == 'assistant':
                # 如果有 CTC 字时间戳，使用 TextWithTimeContent 透传
                if msg.words:
                    from modelbest_audio_dataset.utils.lang import detect_lang, LangType
                    
                    text_with_time_list: List[TextWithTime] = []
                    for idx, w in enumerate(msg.words):
                        # strip 防止 word 本身带空格导致多余空格
                        word_text = w.text.strip()
                        
                        # 使用数据源的 punc_prefix（如 '《'、'（'）
                        # 非第一个词，且是英文，在 punc_prefix 前加空格
                        # 这样下游 get_text() + ''.join() 时自动有空格
                        prefix_punc = w.punc_prefix
                        if idx > 0:
                            lang = detect_lang(word_text)
                            if lang in [LangType.EN, LangType.ZH_EN, LangType.OTHER]:
                                prefix_punc = ' ' + prefix_punc  # 空格在前缀标点之前
                        
                        text_with_time_list.append(
                            TextWithTime(
                                text=word_text,
                                start=w.start,
                                end=w.end,
                                prefix_punc=prefix_punc,
                                suffix_punc=w.punc_suffix,
                            )
                        )
                    
                    text_content: Union[TextContent, TextWithTimeContent] = TextWithTimeContent(
                        type='text_with_time',
                        text=text,
                        text_with_time=text_with_time_list,
                    )
                else:
                    text_content = TextContent(
                        type='text',
                        text=text
                    )
                
                content: List[Union[FrameContent, AudioContent,
                                    TextContent, TextWithTimeContent]] = [
                    text_content,
                    AudioContent(
                        type='audio',
                        audio_buffer=msg.audio
                    )
                ]
            else: # user
                # 根据 user_mode 决定使用 text 还是 audio
                if self._user_mode == "user_use_text":
                    content: List[Union[FrameContent, AudioContent,
                                        TextContent, TextWithTimeContent]] = [
                        TextContent(
                            type='text',
                            text=msg.text
                        )
                    ]
                else:  # user_use_audio (默认)
                    content: List[Union[FrameContent, AudioContent,
                                        TextContent, TextWithTimeContent]] = [
                        AudioContent(
                            type='audio',
                            audio_buffer=msg.audio
                        )
                    ]

            # 创建 MMConvChatItem
            conversations.append(MMConvChatItem(
                role=msg.role,  # 'user' 或 'assistant'
                start=start,
                end=end,
                content=content
            ))
        
        # # 数据增强
        # if self._usage_tokens and "语义增强_rewrite_v2_zh" in self._usage_tokens:
        #     if random.random() < 0.5:
        #         conversations = augment_conversation(conversations, get_random_rewite_v2_zh)
        
        # if self._usage_tokens and "语义增强_rewrite_v2_en" in self._usage_tokens:
        #     if random.random() < 0.1:
        #         conversations = augment_conversation(conversations, get_random_rewite_v2_en)

        # 数据增强
        if os.environ.get("AUG_ZH", "0") == "1":
            if random.random() < 0.5:
                conversations = augment_conversation(conversations, get_random_rewite_v2_zh)
        
        if os.environ.get("AUG_EN", "0") == "1":
            if random.random() < 0.1:
                conversations = augment_conversation(conversations, get_random_rewite_v2_en)

        # 创建 MMConvTurnTrainUnit
        train_unit = MMConvTurnTrainUnit(
            unit_idx=0,
            conversations=conversations,
            duration=0.0  # 目前未使用，填 0
        )

        # LUFS 归一化（v1.6.0 新增，v1.7.0 支持模式选择）
        if self.config.lufs_norm_mode == "per_turn":
            from .lufs_normalizer import normalize_train_unit_lufs
            train_unit = normalize_train_unit_lufs(
                train_unit, target_lufs=-23.0)
        elif self.config.lufs_norm_mode == "assistant_unified":
            from .lufs_normalizer import normalize_assistant_lufs_unified
            train_unit = normalize_assistant_lufs_unified(
                train_unit, target_lufs=-23.0)
        # "none" 模式不做任何处理

        # 打印处理日志（如果开启）
        self._log_sample_processing()

        return train_unit
