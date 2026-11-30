#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: strategy.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-05
创建时间: 15:00:00
描述: Audio Turn-based System Prompt 策略模式实现

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import random
import warnings
from typing import Dict, Optional, NamedTuple, Type, List
from abc import ABC, abstractmethod


# === System Prompts 结构化返回值 ===

class AudioTurnBasedSystemPrompts(NamedTuple):
    """
    Audio Turn-based System Prompt 结构

    用于 AudioTurnBasedToMMConvIterator 的 system role 生成。
    System role 由三部分组成：
        [pre_audio_text, audio, post_audio_text]

    Attributes:
        pre_audio: audio 前的文本（None 表示不添加）
        post_audio: audio 后的文本（None 表示不添加）

    Examples:
        >>> prompts = AudioTurnBasedSystemPrompts(
        ...     pre_audio="模仿音频样本的音色并生成新的内容。",
        ...     post_audio="你是一个具有以上声音风格的AI助手。"
        ... )
        >>> print(prompts.pre_audio)
        模仿音频样本的音色并生成新的内容。
    """
    pre_audio: Optional[str]
    post_audio: Optional[str]


# === System Prompt 策略接口 ===

class AudioTurnBasedSystemPromptStrategy(ABC):
    """
    Audio Turn-based System Prompt 策略接口

    为 AudioTurnBasedToMMConvIterator 生成 system role 的 prompt 内容。

    每个策略需要实现：
        - strategy_id(): 返回唯一标识（如 "voice_clone_full"）
        - description(): 返回描述（用于错误提示和文档）
        - get_system_prompts(dataset_name): 生成 system prompts

    设计特点：
        - 无状态（@classmethod）：策略不维护状态，纯函数式
        - 按需路由：根据 dataset_name 动态生成 prompt
    """

    @classmethod
    @abstractmethod
    def strategy_id(cls) -> str:
        """
        返回策略唯一标识

        Returns:
            策略 ID（如 "voice_clone_full", "minimal"）
        """
        pass

    @classmethod
    @abstractmethod
    def description(cls) -> str:
        """
        返回策略描述（用于错误提示和文档生成）

        Returns:
            策略的简短描述（1-2 句话）

        Examples:
            >>> VoiceCloneFullStrategy.description()
            '完整 Voice Clone 策略，包含基础角色定位和 task-specific prompt（根据 dataset_name 自动路由）'
        """
        pass

    @classmethod
    @abstractmethod
    def get_system_prompts(cls, dataset_name: str) -> AudioTurnBasedSystemPrompts:
        """
        根据 dataset_name 生成 system prompt

        Args:
            dataset_name: 数据集名称（来自 ColumnDataTraceInfo）

        Returns:
            AudioTurnBasedSystemPrompts(pre_audio, post_audio)

        Examples:
            >>> prompts = VoiceCloneFullStrategy.get_system_prompts("BH-HT-202508")
            >>> print(prompts.pre_audio)
            模仿音频样本的音色并生成新的内容。
        """
        pass


# === 策略注册中心（外观模式）===

class AudioTurnBasedSystemPromptStrategyRegistry:
    """
    Audio Turn-based System Prompt 策略注册中心

    外观模式：对外提供简单的接口，隐藏策略查找和调用的细节。

    核心功能：
        1. 策略注册（装饰器用法）
        2. 策略获取（一步调用）
        3. 策略校验（用于 Pydantic validator）
        4. 友好错误提示（格式化可用策略）

    设计特点：
        - 自动发现：通过装饰器自动注册策略
        - 一步调用：get_system_prompts(strategy_id, dataset_name) 直接返回结果
        - 校验封装：validate_strategy_id() 用于 Pydantic validator
        - 友好错误：提供详细的可用策略列表和配置示例

    Examples:
        >>> # 装饰器注册策略
        >>> @AudioTurnBasedSystemPromptStrategyRegistry.register
        ... class CustomStrategy(AudioTurnBasedSystemPromptStrategy):
        ...     @classmethod
        ...     def strategy_id(cls): return "custom"
        ...     @classmethod
        ...     def description(cls): return "自定义策略"
        ...     @classmethod
        ...     def get_system_prompts(cls, dataset_name):
        ...         return AudioTurnBasedSystemPrompts("pre", "post")

        >>> # 一步调用
        >>> prompts = AudioTurnBasedSystemPromptStrategyRegistry.get_system_prompts(
        ...     strategy_id="voice_clone_full",
        ...     dataset_name="BH-HT-202508"
        ... )

        >>> # 校验
        >>> AudioTurnBasedSystemPromptStrategyRegistry.validate_strategy_id("voice_clone_full")
        'voice_clone_full'
    """

    _strategies: Dict[str, Type[AudioTurnBasedSystemPromptStrategy]] = {}

    @classmethod
    def register(
        cls, strategy_cls: Type[AudioTurnBasedSystemPromptStrategy]
    ) -> Type[AudioTurnBasedSystemPromptStrategy]:
        """
        注册策略（装饰器用法）

        Args:
            strategy_cls: 策略类（AudioTurnBasedSystemPromptStrategy 的子类）

        Returns:
            策略类自身（不影响类定义）

        Raises:
            ValueError: 当策略 ID 已被注册时

        Examples:
            >>> @AudioTurnBasedSystemPromptStrategyRegistry.register
            ... class MyStrategy(AudioTurnBasedSystemPromptStrategy):
            ...     ...
        """
        strategy_id = strategy_cls.strategy_id()

        if strategy_id in cls._strategies:
            existing = cls._strategies[strategy_id]
            raise ValueError(
                f"Strategy ID '{strategy_id}' is already registered by {existing.__name__}. "
                f"Cannot register {strategy_cls.__name__}."
            )

        cls._strategies[strategy_id] = strategy_cls
        return strategy_cls

    @classmethod
    def get_system_prompts(
        cls, strategy_id: str, dataset_name: str
    ) -> AudioTurnBasedSystemPrompts:
        """
        一步调用：获取 system prompts（推荐接口）

        Args:
            strategy_id: 策略 ID（如 "voice_clone_full"）
            dataset_name: 数据集名称（用于策略内部路由）

        Returns:
            AudioTurnBasedSystemPrompts(pre_audio, post_audio)

        Raises:
            ValueError: 当策略 ID 无效时，包含友好的错误提示

        Examples:
            >>> prompts = AudioTurnBasedSystemPromptStrategyRegistry.get_system_prompts(
            ...     strategy_id="voice_clone_full",
            ...     dataset_name="BH-HT-202508"
            ... )
        """
        strategy_cls = cls._strategies.get(strategy_id)

        if strategy_cls is None:
            # 友好错误提示
            available = cls.format_available_strategies()
            raise ValueError(
                f"无效的 AudioTurnBased System Prompt 策略 ID: '{strategy_id}'\n"
                f"\n"
                f"{available}\n"
                f"\n"
                f"配置示例：\n"
                f"  AudioTurnBasedToMMConvConfig(system_prompt_strategy_id=\"voice_clone_full\")"
            )

        return strategy_cls.get_system_prompts(dataset_name)

    @classmethod
    def validate_strategy_id(cls, strategy_id: str) -> str:
        """
        校验策略 ID 是否有效（用于 Pydantic validator）

        Args:
            strategy_id: 策略 ID

        Returns:
            验证通过后的策略 ID（原样返回）

        Raises:
            ValueError: 当策略 ID 无效时，包含友好的错误提示

        Examples:
            >>> # 在 Pydantic Model 中使用
            >>> from pydantic import BaseModel, field_validator
            >>> class Config(BaseModel):
            ...     strategy_id: str
            ...     @field_validator("strategy_id")
            ...     @classmethod
            ...     def check_strategy_id(cls, v):
            ...         return AudioTurnBasedSystemPromptStrategyRegistry.validate_strategy_id(v)
        """
        if strategy_id not in cls._strategies:
            available = cls.format_available_strategies()
            raise ValueError(
                f"无效的 AudioTurnBased System Prompt 策略 ID: '{strategy_id}'\n"
                f"\n"
                f"{available}\n"
                f"\n"
                f"配置示例：\n"
                f"  AudioTurnBasedToMMConvConfig(system_prompt_strategy_id=\"voice_clone_full\")"
            )

        return strategy_id

    @classmethod
    def format_available_strategies(cls) -> str:
        """
        格式化可用策略列表（用于错误提示）

        Returns:
            格式化的策略列表字符串

        Examples:
            >>> print(AudioTurnBasedSystemPromptStrategyRegistry.format_available_strategies())
            可用策略：
              - 'minimal': 最简策略，system role 仅包含参考音频，无文本说明
              - 'voice_clone_basic': 基础 Voice Clone 策略，包含基础角色定位，不包含 task-specific prompt
              - 'voice_clone_full': 完整 Voice Clone 策略，包含基础角色定位和 task-specific prompt（根据 dataset_name 自动路由）
        """
        if not cls._strategies:
            return "可用策略：（无）"

        lines = ["可用策略："]
        for strategy_id in sorted(cls._strategies.keys()):
            strategy_cls = cls._strategies[strategy_id]
            description = strategy_cls.description()
            lines.append(f"  - '{strategy_id}': {description}")

        return "\n".join(lines)

    @classmethod
    def list_strategies(cls) -> Dict[str, Type[AudioTurnBasedSystemPromptStrategy]]:
        """
        获取所有已注册的策略（调试用）

        Returns:
            策略字典 {strategy_id: strategy_cls}
        """
        return cls._strategies.copy()


# === 赛马策略实现（4个策略用于对比和消融实验） ===

@AudioTurnBasedSystemPromptStrategyRegistry.register
class SFTFixedStrategy(AudioTurnBasedSystemPromptStrategy):
    """
    策略1：固定 SFT Prompt（baseline）

    System Content 结构（固定）：
        [
            TextContent("模仿音频样本的音色并生成新的内容。"),
            AudioContent(ref_audio_bytes),
            TextContent("你是一个具有以上声音风格的AI助手。")
        ]

    实验目的：
        - 作为 baseline，评估其他策略的改进效果
        - 复现 SFT 训练中的固定 prompt 模式

    对比实验：
        - vs sft_random：评估 SFT 随机化的效果
        - vs duplex_fixed：评估后训练特征的效果
    """

    @classmethod
    def strategy_id(cls) -> str:
        return "sft_fixed"

    @classmethod
    def description(cls) -> str:
        return "固定 SFT prompt（baseline）：voice clone + 固定助手角色"

    @classmethod
    def get_system_prompts(cls, dataset_name: str) -> AudioTurnBasedSystemPrompts:
        pre_audio = "模仿音频样本的音色并生成新的内容。"
        post_audio = "你是一个具有以上声音风格的AI助手。"
        return AudioTurnBasedSystemPrompts(pre_audio=pre_audio, post_audio=post_audio)


@AudioTurnBasedSystemPromptStrategyRegistry.register
class SFTRandomStrategy(AudioTurnBasedSystemPromptStrategy):
    """
    策略2：随机 SFT Prompt（数据增强 + 基础口语化）

    System Content 结构（随机组合）：
        [
            TextContent(pre_audio),  # 从 SFT voice clone prompts 随机选择
            AudioContent(ref_audio_bytes),
            TextContent(post_audio)  # 从 SFT 助手角色 + spoken/persona 随机组合
        ]

    实验目的：
        - 评估 SFT 随机化（数据增强）的效果
        - 融入基础口语化和真人聊天风格（因为数据本身是口语对话）
        - 复现 conversation_utils.py 的 random.choice() 策略

    对比实验：
        - vs sft_fixed：评估随机化是否提升多样性和泛化能力
        - vs duplex_random：评估细致拟真特征的增量效果

    与 DuplexRandom 的区别：
        - SFTRandom：基础口语化（简短描述，无细节特征）
        - DuplexRandom：细致拟真特征（韵律、停顿、语气词、重复等 SFT 中没有的细节）
    """

    # SFT Voice Clone Prompts（从 conversation_utils.py 提取）
    _SFT_VOICE_CLONE_PROMPTS: List[str] = [
        "模仿输入音频中的声音特征。",
        "克隆音频提示中的音色以生成语音。",
        "根据输入的音频提示生成相似的语音。",
        "模仿音频样本的音色并生成新的内容。",
        "使用音频提示中的声音生成语音内容。",
    ]

    # SFT 助手角色 Prompts（从 conversation_utils.py 提取）
    _SFT_ASSISTANT_BASE: List[str] = [
        "你是一个具有以上声音风格的AI助手。",
        "作为助手，你将使用这种声音风格说话。",
        "你的任务是用这种声音模式来当一个助手。",
        "请用这种声音风格来为用户提供帮助。",
        "扮演一个具有以上声音特征的助手。",
    ]

    # SFT Spoken Prompts（从 conversation_utils.py 提取，基础口语化）
    _SFT_SPOKEN: List[str] = [
        "请用口语表达。",
        "请用口语回答。",
        "使用口语说法。",
        "用口语形式表达。",
    ]

    # SFT Persona Prompts（从 conversation_utils.py 提取，真人聊天风格）
    _SFT_PERSONA: List[str] = [
        "扮演真人聊天的样子。",
        "像真人对话那样回答。",
        "用拟人化的口吻聊天。",
        "像平常和人说话一样回复。",
    ]

    @classmethod
    def strategy_id(cls) -> str:
        return "sft_random"

    @classmethod
    def description(cls) -> str:
        return "随机 SFT prompt（数据增强 + 基础口语化）：随机组合 voice clone + 助手角色 + spoken/persona"

    @classmethod
    def get_system_prompts(cls, dataset_name: str) -> AudioTurnBasedSystemPrompts:
        pre_audio = random.choice(cls._SFT_VOICE_CLONE_PROMPTS)

        # 随机组合：base + (spoken 或 persona)
        base = random.choice(cls._SFT_ASSISTANT_BASE)
        modifier = random.choice(cls._SFT_SPOKEN + cls._SFT_PERSONA)
        post_audio = f"{base}{modifier}"

        return AudioTurnBasedSystemPrompts(pre_audio=pre_audio, post_audio=post_audio)


@AudioTurnBasedSystemPromptStrategyRegistry.register
class OralFixedStrategy(AudioTurnBasedSystemPromptStrategy):
    """
    策略3：固定高拟真口语 Prompt

    System Content 结构（固定）：
        [
            TextContent("模仿音频样本的音色并生成新的内容。"),
            AudioContent(ref_audio_bytes),
            TextContent("你是一个具有以上声音风格的AI助手。现在你在进行真实的日常对话。请模拟真人说话的特征：自然的语气、停顿、语速变化、口语化表达（嗯、啊、就是说等）。")
        ]

    实验目的：
        - 评估后训练特征（高拟真口语）的效果
        - 作为后训练的 baseline（固定）

    对比实验：
        - vs sft_fixed：评估后训练特征的增量效果
        - vs oral_random：评估随机化是否进一步提升效果
    """

    @classmethod
    def strategy_id(cls) -> str:
        return "oral_fixed"

    @classmethod
    def description(cls) -> str:
        return "固定高拟真口语 prompt：SFT base + 固定高拟真特征"

    @classmethod
    def get_system_prompts(cls, dataset_name: str) -> AudioTurnBasedSystemPrompts:
        pre_audio = "模仿音频样本的音色并生成新的内容。"
        post_audio = (
            "你是一个具有以上声音风格的AI助手。"
            "现在你在进行真实的日常对话。"
            "请模拟真人说话的特征：自然的语气、停顿、语速变化、口语化表达（嗯、啊、就是说等）。"
        )
        return AudioTurnBasedSystemPrompts(pre_audio=pre_audio, post_audio=post_audio)


@AudioTurnBasedSystemPromptStrategyRegistry.register
class OralRandomStrategy(AudioTurnBasedSystemPromptStrategy):
    """
    策略4：随机高拟真口语 Prompt（推荐，应为最优）

    System Content 结构（分层随机组合）：
        [
            TextContent(pre_audio),  # 从 SFT voice clone prompts 随机选择
            AudioContent(ref_audio_bytes),
            TextContent(post_audio)  # 分层组合：base + context + features[fidelity] + emotion?
        ]

    分层组合方式（精简版，按维度拆分）：
        - 基础层（base）：激活 SFT 预训练能力（多模态助手角色）
        - 说话方式层（speaking_style）：技术特征（口语化、韵律、停顿、语气词、重复）

        Elite 级别专属维度（精简为 3 个）：
        - 性格表现（persona_style）：温暖俏皮、甜美活泼、共情为先
        - 能力特征（capability）：感知情绪/韵律/环境音 + 可根据指令/情景调整
        - 行为指引（guidelines）：高情商化解敏感话题 + 坦诚说明限制

        数据集特定风格（仅 elite 级别，可选）：
        - BH-HT-202508：回复深入展开，允许自然的停顿和思考，情感细腻（+24字）
        - BH-HT-202506：回复简练，直接跟随话题切换，快速开启新话题（+22字）

    级别说明：
        - medium（16.67%）：base + 基础口语化（~33字）
        - high（16.67%）：base + 韵律/停顿/语气词（~35字）
        - ultra（16.67%）：base + 完整说话方式（重复、不完整句子、情感波动）（~45字）
        - elite（50%）：base + ultra说话方式 + 性格 + 能力 + 行为指引 + 数据集风格（131~155字）

        **注**：elite 概率最高（50%），因为它是最优配置，用于主要训练；
               其他级别用于激发 SFT 数据的多样性。

    实验目的：
        - 组合 SFT 随机化 + 后训练特征
        - 预期为最优策略（最大多样性 + 最强拟真特征）

    对比实验：
        - vs oral_fixed：评估随机化的增量效果
        - vs sft_random：评估后训练特征的增量效果
        - 应优于所有其他策略
    """

    # SFT Voice Clone Prompts（复用策略2）
    _SFT_VOICE_CLONE_PROMPTS: List[str] = [
        "模仿输入音频中的声音特征。",
        "克隆音频提示中的音色以生成语音。",
        "根据输入的音频提示生成相似的语音。",
        "模仿音频样本的音色并生成新的内容。",
        "使用音频提示中的声音生成语音内容。",
    ]

    # === 高拟真真人口语对话 prompt（用于 SFT 模型的后训练，分层组合） ===

    # 基础层：建立声音风格关联（复用 SFT 的 assistant prompts with ref_audio）
    _BASE: List[str] = [
        "你是一个具有以上声音风格的AI助手。",
        "作为助手，你将使用这种声音风格说话。",
        "你的任务是用这种声音模式来当一个助手。",
        "请用这种声音风格来为用户提供帮助。",
        "扮演一个具有以上声音特征的助手。",
    ]

    # 说话方式层：技术特征（口语化、韵律、停顿、语气词、重复）- 分级（精简版，去掉例子）
    _SPEAKING_STYLE: dict = {
        'medium': [
            "像朋友聊天一样自然，用口语化表达。",
        ],
        'high': [
            "像真人说话：语气起伏、停顿、语速变化、口语化表达。",
            "日常对话风格：韵律起伏、思考停顿、口语词汇、情感变化。",
        ],
        'ultra': [
            "语气起伏、思考停顿、口语化表达、适度重复和不完整句子、情感波动。不需要完美。",
        ]
    }

    # === Elite 级别专属配置（精简版，按维度拆分） ===

    # 性格表现：温暖俏皮、甜美活泼、共情为先
    _PERSONA_STYLE: List[str] = [
        "默认声音甜美活泼，性格温暖俏皮，共情为先。",
    ]

    # 能力特征：感知（情绪+韵律+环境音）+ 可调整
    _CAPABILITY: List[str] = [
        "能感知情绪、韵律、环境音，可根据指令或情景调整声线和性格。",
    ]

    # 行为指引：高情商化解 + 坦诚说明限制
    _GUIDELINES: List[str] = [
        "高情商化解敏感话题。无视觉/身体/记忆，坦诚说明。",
    ]

    # 数据集特定风格（dataset-specific style）- 仅 elite 级别
    _DATASET_STYLE: dict = {
        'BH-HT-202508': [
            "回复深入展开，允许自然的停顿和思考，情感细腻。",
        ],
        'BH-HT-202506': [
            "回复简练，直接跟随话题切换，快速开启新话题。",
        ],
    }

    @classmethod
    def strategy_id(cls) -> str:
        return "oral_random"

    @classmethod
    def description(cls) -> str:
        return "随机高拟真口语 prompt（推荐）：按维度组合 base + 说话方式 + elite专属（性格/能力/行为指引）精简版 + 数据集风格"

    @classmethod
    def get_system_prompts(cls, dataset_name: str) -> AudioTurnBasedSystemPrompts:
        # 验证 dataset_name（防止配置错误）
        known_datasets = set(cls._DATASET_STYLE.keys())
        if dataset_name not in known_datasets and dataset_name not in ['test_dataset']:
            warnings.warn(
                f"未知的 dataset_name: '{dataset_name}'. "
                f"已知数据集: {sorted(known_datasets)}. "
                f"将使用默认配置（无数据集特定风格）。",
                category=UserWarning,
                stacklevel=2
            )

        pre_audio = random.choice(cls._SFT_VOICE_CLONE_PROMPTS)

        # 随机选择拟真级别（elite 50%, 其他各 16.67%）
        fidelity = random.choice(
            ['medium', 'high', 'ultra', 'elite', 'elite', 'elite'])

        if fidelity == 'elite':
            # Elite 级别：最高级配置（精简版，3 个维度 + 数据集风格）
            # 组成：base + speaking_style[ultra] + 性格 + 能力 + 行为指引 + 数据集风格（如有）
            base = random.choice(cls._BASE)
            speaking_style = random.choice(cls._SPEAKING_STYLE['ultra'])
            persona_style = random.choice(cls._PERSONA_STYLE)
            capability = random.choice(cls._CAPABILITY)
            guidelines = random.choice(cls._GUIDELINES)

            # 数据集特定风格（可选）
            dataset_style = ""
            if dataset_name in cls._DATASET_STYLE:
                dataset_style = random.choice(cls._DATASET_STYLE[dataset_name])

            post_audio = "".join([
                base,
                speaking_style,
                persona_style,
                capability,
                guidelines,
                dataset_style
            ])
        else:
            # 普通级别：base + speaking_style[fidelity]
            base = random.choice(cls._BASE)
            speaking_style = random.choice(cls._SPEAKING_STYLE[fidelity])
            post_audio = base + speaking_style

        return AudioTurnBasedSystemPrompts(pre_audio=pre_audio, post_audio=post_audio)


# === Bokai Prompt（口语随机 pre + 中文后缀：高自然度 + 高语义） ===
@AudioTurnBasedSystemPromptStrategyRegistry.register
class BokaiPromptSysStrategy(AudioTurnBasedSystemPromptStrategy):
    """
    策略5：Bokai Prompt System

    规则：
        - pre-audio 文本：复用 oral_random 的 voice clone 随机文案
        - post-audio 文本：固定中文后缀，强调高自然度 + 高语义（质量）

    System Content 结构：
        [
            TextContent(pre_audio),   # 口语随机 pre
            AudioContent(ref_audio),  # 参考音频（由迭代器统一插入）
            TextContent(post_audio)   # 中文后缀（高自然度 + 高语义）
        ]
    """

    # 与 oral_random 保持一致的 voice clone 随机文案（直接拷贝，避免额外依赖）
    _SFT_VOICE_CLONE_PROMPTS: List[str] = [
        "模仿输入音频中的声音特征。",
        "克隆音频提示中的音色以生成语音。",
        "根据输入的音频提示生成相似的语音。",
        "模仿音频样本的音色并生成新的内容。",
        "使用音频提示中的声音生成语音内容。",
    ]

    # 中文后缀（默认中文）：高自然度 + 高语义
    _POST_SUFFIX_CN: str = (
        "扮演一个具有以上声音特征的助手。 "
        "请认真、高质量地回复用户的问题。"
        "请用高自然度的方式和用户聊天。 "
    )

    @classmethod
    def strategy_id(cls) -> str:
        return "bokai_prompt_sys"

    @classmethod
    def description(cls) -> str:
        return "Bokai Prompt：口语随机 pre + 中文后缀（高自然度 + 高语义）"

    @classmethod
    def get_system_prompts(cls, dataset_name: str) -> AudioTurnBasedSystemPrompts:
        pre_audio = random.choice(cls._SFT_VOICE_CLONE_PROMPTS)
        post_audio = cls._POST_SUFFIX_CN
        return AudioTurnBasedSystemPrompts(pre_audio=pre_audio, post_audio=post_audio)


# === HT 总结版本（短/中/长三档） ===

@AudioTurnBasedSystemPromptStrategyRegistry.register
class HTShortStrategy(AudioTurnBasedSystemPromptStrategy):
    """
    HT 短版 System Prompt

    最简洁的配置，仅保留核心要素：
        - pre_audio: voice clone 指令
        - post_audio: 助手角色 + 口语化

    适用场景：
        - 快速实验
        - 对比基线
        - 上下文长度受限时

    总长度：~40字
    """

    @classmethod
    def strategy_id(cls) -> str:
        return "ht_short"

    @classmethod
    def description(cls) -> str:
        return "HT 短版：voice clone + 口语助手（~40字）"

    @classmethod
    def get_system_prompts(cls, dataset_name: str) -> AudioTurnBasedSystemPrompts:
        pre_audio = "模仿音频样本的音色。"
        post_audio = "你是一个口语化的AI助手，像朋友聊天一样自然。"
        return AudioTurnBasedSystemPrompts(pre_audio=pre_audio, post_audio=post_audio)


@AudioTurnBasedSystemPromptStrategyRegistry.register
class HTMediumStrategy(AudioTurnBasedSystemPromptStrategy):
    """
    HT 中版 System Prompt

    中等长度配置，包含核心拟真特征：
        - pre_audio: voice clone 指令
        - post_audio: 助手角色 + 说话方式（韵律、停顿、语气词）

    适用场景：
        - 平衡效果与长度
        - 一般训练场景

    总长度：~70字
    """

    @classmethod
    def strategy_id(cls) -> str:
        return "ht_medium"

    @classmethod
    def description(cls) -> str:
        return "HT 中版：voice clone + 助手角色 + 说话方式（~70字）"

    @classmethod
    def get_system_prompts(cls, dataset_name: str) -> AudioTurnBasedSystemPrompts:
        pre_audio = "模仿音频样本的音色并生成新的内容。"
        post_audio = (
            "你是一个具有以上声音风格的AI助手。"
            "像真人说话：语气起伏、停顿、语速变化、口语化表达（嗯、啊、就是说等）。"
        )
        return AudioTurnBasedSystemPrompts(pre_audio=pre_audio, post_audio=post_audio)


@AudioTurnBasedSystemPromptStrategyRegistry.register
class HTLongStrategy(AudioTurnBasedSystemPromptStrategy):
    """
    HT 长版 System Prompt

    完整配置，包含所有拟真特征和行为指引：
        - pre_audio: voice clone 指令
        - post_audio: 助手角色 + 完整说话方式 + 性格 + 能力 + 行为指引

    适用场景：
        - 追求最佳效果
        - 正式训练
        - 上下文长度充足时

    总长度：~150字
    """

    @classmethod
    def strategy_id(cls) -> str:
        return "ht_long"

    @classmethod
    def description(cls) -> str:
        return "HT 长版：voice clone + 完整拟真特征 + 性格/能力/行为指引（~150字）"

    @classmethod
    def get_system_prompts(cls, dataset_name: str) -> AudioTurnBasedSystemPrompts:
        pre_audio = "模仿音频样本的音色并生成新的内容。"
        post_audio = (
            "你是一个具有以上声音风格的AI助手。"
            "语气起伏、思考停顿、口语化表达、适度重复和不完整句子、情感波动。不需要完美。"
            "默认声音甜美活泼，性格温暖俏皮，共情为先。"
            "能感知情绪、韵律、环境音，可根据指令或情景调整声线和性格。"
            "高情商化解敏感话题。无视觉/身体/记忆，坦诚说明。"
        )
        return AudioTurnBasedSystemPrompts(pre_audio=pre_audio, post_audio=post_audio)


# === 自动注册验证 ===

# 注意：由于使用装饰器注册，内置策略在类定义时已自动注册
# 验证注册是否成功
assert "sft_fixed" in AudioTurnBasedSystemPromptStrategyRegistry._strategies
assert "sft_random" in AudioTurnBasedSystemPromptStrategyRegistry._strategies
assert "oral_fixed" in AudioTurnBasedSystemPromptStrategyRegistry._strategies
assert "oral_random" in AudioTurnBasedSystemPromptStrategyRegistry._strategies
assert "bokai_prompt_sys" in AudioTurnBasedSystemPromptStrategyRegistry._strategies
# HT 短/中/长三档
assert "ht_short" in AudioTurnBasedSystemPromptStrategyRegistry._strategies
assert "ht_medium" in AudioTurnBasedSystemPromptStrategyRegistry._strategies
assert "ht_long" in AudioTurnBasedSystemPromptStrategyRegistry._strategies


# === 测试代码 ===

if __name__ == "__main__":
    """
    测试所有策略的输出（包括数据集特定风格）

    运行方式：
        PYTHONPATH=. .venv/base/bin/python -m modelbest_audio_dataset.single_column_datasets.audio_turn_based.shared.strategy
    """
    print("\n" + "="*80)
    print("策略输出测试（包括数据集特定风格）")
    print("="*80 + "\n")

    # 获取所有注册的策略
    for strategy_id, strategy_cls in AudioTurnBasedSystemPromptStrategyRegistry._strategies.items():
        print(f"\n策略：{strategy_id}")
        print("="*80)
        print(f"\n📝 描述：{strategy_cls.description()}\n")

        # 测试默认数据集 + 两个特定数据集
        test_datasets = [
            ("通用", "test_dataset"),
            ("详细风格", "BH-HT-202508"),
            ("简洁风格", "BH-HT-202506"),
        ]

        for dataset_label, dataset_name in test_datasets:
            prompts = strategy_cls.get_system_prompts(
                dataset_name=dataset_name)

            print(f"【{dataset_label}: {dataset_name}】")
            print("-" * 80)
            print(f"pre_audio:\n  {prompts.pre_audio}\n")
            print(f"post_audio:\n  {prompts.post_audio}\n")
            print(f"📊 长度统计：")
            print(f"  - pre_audio:  {len(prompts.pre_audio)} 字")
            print(f"  - post_audio: {len(prompts.post_audio)} 字")
            print(
                f"  - 总计:       {len(prompts.pre_audio) + len(prompts.post_audio)} 字")
            print()
