#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_chat_turn_based.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-03
创建时间: 17:28:09
描述: Turn-based 的语音对话训练单元

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
import json

from typing import Any, Dict, List, Literal, Optional
from typing_extensions import Self
from pydantic import BaseModel, Field, model_validator

from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    Messages, Msg, Content, DocType, Audio,
)


class TurnWord(BaseModel):
    """Turn 内的单词时间戳（v3.76 新增，v3.77 添加 punc_prefix）
    
    用于存储每个 turn 内部的词级别时间戳信息，支持精确的词级别控制。
    时间戳参考系：相对于原始双工音频的全局时间（与 start_time/end_time 一致）。
    
    标点处理：
    - punc_prefix: 前缀标点（如 '《'、'（'、'['），默认空字符串
    - punc_suffix: 后缀标点（如 '，'、'。'、'》'），默认空字符串
    - 与 CTCInterval 和 AudioDuplexWord 保持一致的设计
    """
    text: str = Field(..., description="词文本（无标点）")
    start: float = Field(..., description="开始时间（秒，相对于原始双工音频）")
    end: float = Field(..., description="结束时间（秒，相对于原始双工音频）")
    punc_prefix: str = Field(default="", description="前缀标点（如 '《'、'（'、'['）")
    punc_suffix: str = Field(default="", description="后缀标点（如 '，'、'。'、'》'）")

    @property
    def text_with_punc(self) -> str:
        """返回带标点的文本"""
        return f"{self.punc_prefix}{self.text}{self.punc_suffix}"


class AudioChatMessage(BaseModel):
    """单轮对话数据"""
    role: Literal["user", "assistant"] = Field(..., description="角色")
    text: str = Field(..., description="文本")
    audio: bytes = Field(..., description="音频，wav 16bit 16khz mono")

    # v3.41 新增：时间戳字段（可选，向后兼容）
    start_time: Optional[float] = Field(
        default=None,
        description="开始时间（秒，相对于原始双工音频）"
    )
    end_time: Optional[float] = Field(
        default=None,
        description="结束时间（秒，相对于原始双工音频）"
    )

    # v3.76 新增：词级别时间戳（可选，向后兼容）
    words: Optional[List[TurnWord]] = Field(
        default=None,
        description="Turn 内的词级别时间戳列表（可选，用于精确控制）"
    )

    @classmethod
    def user(
        cls,
        text: str,
        audio: bytes,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        words: Optional[List[TurnWord]] = None,
    ) -> Self:
        return cls(
            role="user",
            text=text,
            audio=audio,
            start_time=start_time,
            end_time=end_time,
            words=words,
        )

    @classmethod
    def assistant(
        cls,
        text: str,
        audio: bytes,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        words: Optional[List[TurnWord]] = None,
    ) -> Self:
        return cls(
            role="assistant",
            text=text,
            audio=audio,
            start_time=start_time,
            end_time=end_time,
            words=words,
        )


class UnifiedAudioChatTurnBasedTrainUnit(BaseModel):
    """
    统一的 Turn-based 语音对话训练单元

    适用场景：
    - 客服对话、教学对话、问答系统、语音助手等所有 turn-based 场景
    - 用户和助手交替发言的结构化对话

    数据结构：
    - system_prompt: 系统提示文本
    - ref_audio_bytes: AI 参考音频（用于语音风格模仿）
    - messages: 对话轮次列表（user 和 assistant 交替）
    - sample_uid: 样本文件 ID

    约束：
    1. messages 中 user 和 assistant 必须交替出现
    2. 首轮可以是 user 或 assistant
    3. 至少 2 轮对话
    """
    system_prompt: str = Field(
        default="Please imitate the voice tone and speaking style of this audio.",
        description="系统提示文本"
    )
    ref_audio_bytes: Optional[bytes] = Field(
        default=None,
        description="AI参考音频, wav 16bit 16khz mono（某些数据集不需要，为 None）"
    )
    messages: List[AudioChatMessage] = Field(
        ..., min_length=2,
        description=(
            "对话轮次列表, 要求:"
            "1. assistant和user一定是交替进行，不存在连续两轮都是一个role。"
            "2. 首轮可以是user也可以是assistant。"
            "3. 至少2轮"
        )
    )
    sample_uid: str = Field(..., description="样本文件ID")
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="数据集特有的元数据（如质量标注），可选字段"
    )

    @model_validator(mode='after')
    def validate_messages_alternating(self) -> Self:
        """验证 messages 中 user 和 assistant 必须交替出现"""
        if len(self.messages) < 2:
            raise ValueError("messages 必须至少包含 2 轮对话")

        for i in range(len(self.messages) - 1):
            current_role = self.messages[i].role
            next_role = self.messages[i + 1].role
            if current_role == next_role:
                raise ValueError(
                    f"messages[{i}] 和 messages[{i+1}] 的 role 都是 '{current_role}'，"
                    f"违反了交替规则。user 和 assistant 必须交替出现。"
                )
        return self

    def to_messages(self) -> Messages:
        """
        将 UnifiedAudioChatTurnBasedTrainUnit 转换为 SDK 的 Messages 对象

        Messages 格式：
        - messages[0]: System role, 文本提示
        - messages[1]: System role, 参考音频
        - messages[2+]: User/AI role, 对话内容（音频+文本）

        v3.41: 时间戳存储在 reserved_column 的 "timestamps" 字段中
        v3.76: 词级别时间戳存储在 "timestamps[].words" 字段中
        """
        msgs: List[Msg] = []

        # msg[0]: 系统文本提示
        msgs.append(Msg(
            role="System",
            content=[Content(
                dtype=DocType.AUDIO,
                value=Audio(wav=None, text=self.system_prompt,
                            tokens=[]),  # type: ignore[arg-type]
            )],
        ))

        # msg[1]: 参考音频（可选，某些数据集不需要）
        if self.ref_audio_bytes is not None:
            msgs.append(Msg(
                role="System",
                content=[Content(
                    dtype=DocType.AUDIO,
                    value=Audio(wav=self.ref_audio_bytes, text=None,
                                tokens=[]),  # type: ignore[arg-type]
                )],
            ))

        # msg[2+]: 对话内容
        for message in self.messages:
            role = "User" if message.role == "user" else "AI"
            msgs.append(Msg(
                role=role,
                content=[Content(
                    dtype=DocType.AUDIO,
                    value=Audio(wav=message.audio,
                                text=message.text, tokens=[]),
                )],
            ))

        # v3.41: 构建 reserved_column（包含 timestamps）
        # v3.55: 新增 metadata 字段（数据集特有的元数据）
        # v3.76: 新增 words 字段（词级别时间戳）
        reserved_data: Dict[str, Any] = {
            "sample_uid": self.sample_uid,
            "timestamps": [
                {
                    "start_time": msg.start_time,
                    "end_time": msg.end_time,
                    "words": [w.model_dump() for w in msg.words] if msg.words else None,
                }
                for msg in self.messages
            ]
        }
        if self.metadata is not None:
            reserved_data["metadata"] = self.metadata

        return Messages(msgs, reserved_column=json.dumps(reserved_data))

    @classmethod
    def from_messages(cls, messages: Messages) -> Self:
        """
        从 SDK 的 Messages 对象构造 UnifiedAudioChatTurnBasedTrainUnit

        Messages 格式：
        - messages[0]: System role, 文本提示
        - messages[1]: System role, 参考音频
        - messages[2+]: User/AI role, 对话内容（音频+文本）

        v3.41: 从 reserved_column 的 "timestamps" 字段中恢复时间戳（兼容旧数据）
        v3.76: 从 reserved_column 的 "timestamps[].words" 字段中恢复词级别时间戳（兼容旧数据）
        """
        if messages.reserved_column is None:
            print(f"Warning: messages.reserved_column is None")
            sample_uid = "unknown"
            timestamps = None
            metadata = None
        else:
            reserved_data = json.loads(messages.reserved_column)
            sample_uid = reserved_data.get("sample_uid", "unknown")
            # v3.41: 提取 timestamps（兼容旧数据）
            timestamps = reserved_data.get("timestamps", None)
            # v3.55: 提取 metadata（兼容旧数据）
            metadata = reserved_data.get("metadata", None)

        # 最少需要 3 条消息：1 System (prompt) + 2 对话
        # 如果有 ref_audio，则为 4 条：2 System + 2 对话
        if len(messages.messages) < 3:
            raise ValueError(
                f"Expected at least 3 messages (1 System + 2 dialogue), "
                f"got {len(messages.messages)}"
            )

        # msg[0]: 系统文本提示
        msg0 = messages.messages[0]
        if msg0.role != "System" or len(msg0.content) != 1:
            raise ValueError(
                "messages[0] should be System role with 1 content")
        system_prompt = msg0.content[0].value.text  # type: ignore[union-attr]
        if system_prompt is None:
            raise ValueError("messages[0] system_prompt is None")

        # msg[1]: 参考音频（可选）
        # 检测 messages[1] 是 System role（ref_audio）还是 User/AI role（对话消息）
        msg1 = messages.messages[1]
        ref_audio_bytes: Optional[bytes] = None
        chat_start_idx = 1  # 对话消息的起始索引
        
        if msg1.role == "System" and len(msg1.content) == 1:
            # 有参考音频
            ref_audio_bytes = msg1.content[0].value.wav  # type: ignore[union-attr]
            chat_start_idx = 2
        # else: 没有参考音频，对话从 msg[1] 开始

        # msg[chat_start_idx+]: 对话内容
        chat_messages: List[AudioChatMessage] = []
        for i, msg in enumerate(messages.messages[chat_start_idx:], start=chat_start_idx):
            if msg.role not in ["User", "AI"]:
                raise ValueError(
                    f"messages[{i}] role should be User or AI, got {msg.role}")
            if len(msg.content) != 1:
                raise ValueError(f"messages[{i}] should have 1 content")

            audio = msg.content[0].value.wav  # type: ignore[union-attr]
            text = msg.content[0].value.text  # type: ignore[union-attr]

            if audio is None:
                raise ValueError(f"messages[{i}] audio is None")
            if text is None:
                raise ValueError(f"messages[{i}] text is None")

            # v3.41: 提取时间戳（兼容旧数据和不完整数据）
            # v3.76: 提取词级别时间戳（兼容旧数据）
            msg_idx = i - chat_start_idx  # 消息索引（从 0 开始，考虑 ref_audio 可选）
            start_time = None
            end_time = None
            words: Optional[List[TurnWord]] = None
            if timestamps and msg_idx < len(timestamps):
                ts = timestamps[msg_idx]
                if ts:  # 确保不是 None
                    start_time = ts.get("start_time")
                    end_time = ts.get("end_time")
                    # v3.76: 提取 words（兼容旧数据）
                    words_data = ts.get("words")
                    if words_data:
                        words = [TurnWord(**w) for w in words_data]

            # 将 "User" 映射为 "user"，"AI" 映射为 "assistant"
            if msg.role == "User":
                chat_messages.append(AudioChatMessage(
                    role="user",
                    text=text,
                    audio=audio,
                    start_time=start_time,
                    end_time=end_time,
                    words=words,
                ))
            else:  # AI
                chat_messages.append(AudioChatMessage(
                    role="assistant",
                    text=text,
                    audio=audio,
                    start_time=start_time,
                    end_time=end_time,
                    words=words,
                ))

        return cls(
            system_prompt=system_prompt,
            ref_audio_bytes=ref_audio_bytes,
            messages=chat_messages,
            sample_uid=sample_uid,
            metadata=metadata,
        )
