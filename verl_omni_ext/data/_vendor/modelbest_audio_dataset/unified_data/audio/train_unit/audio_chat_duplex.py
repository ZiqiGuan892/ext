#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_chat_duplex.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-29
创建时间: 18:06:07
描述: 双工对话

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from pydantic import BaseModel, Field, model_validator
from typing import Any, Dict, List, Optional, TYPE_CHECKING
from typing_extensions import Self
import logging
from modelbest_audio_dataset.utils.audio import get_audio_duration

if TYPE_CHECKING:
    from modelbest_sdk.schema.data import Messages


class AudioDuplexWord(BaseModel):
    no_punc_text: str = Field(..., description="不带标点符号的文本")
    start: float = Field(
        ..., description="字的发声开始时间（相对于 assistant_audio_bytes 的开始时刻，单位：秒）")
    end: float = Field(
        ..., description="字的发声结束时间（相对于 assistant_audio_bytes 的开始时刻，单位：秒）")
    prefix_punc: str = Field(
        default="", description="字的前缀标点符号, 默认为空字符串, 表示无标点")
    suffix_punc: str = Field(
        default="", description="字的后缀标点符号, 默认为空字符串, 表示无标点")

    @property
    def text(self) -> str:
        """返回带标点符号的文本"""
        return f"{self.prefix_punc}{self.no_punc_text}{self.suffix_punc}"


class UnifiedAudioChatDuplexTrainUnit(BaseModel):
    """统一的双工对话训练单元（二层扁平结构）
    双工，即用户和助手（AI）同时说话，且用户和助手说话时间交叉，没有明显的先后顺序。
    作为一个训练单元，模型持续输入用户的音频，以ref_audio为参考音色，持续输出助手文本和助手音频。
    包括：
    - 系统提示词
    - 用户完整音频
    - AI 参考音频
    - AI 完整回复音频
    - AI 回复的字序列（扁平，未预先划分 Turn）

    组成结构：字 -> 对话单元（二层）

    注意：
    - 用户音频和助手音频长度相同
    - Turn 的划分交给应用层处理（按 VAD / 标点 / 静音间隔等策略）
    - 保持数据的原子性和通用性
    """
    sample_idx: str = Field(..., description="样本溯源索引")
    system_prompt_text: str = Field(..., description="系统提示词（可按任务/数据修改）")
    user_audio_bytes: bytes = Field(
        ..., description="用户完整音频bytes，16kHz 16bit mono wav")
    ref_audio_bytes: Optional[bytes] = Field(
        default=None, description="助手参考音频bytes，16kHz 16bit mono wav（某些数据集不需要，为 None）")
    assistant_audio_bytes: bytes = Field(
        ..., description="助手完整音频bytes，16kHz 16bit mono wav")
    assistant_words: List[AudioDuplexWord] = Field(
        ..., description="助手回复的每一个字和其时间戳")
    duration: float = Field(..., description="对话总时间，等于用户/助手音频长度，单位秒")
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="数据集特有的元数据（如质量标注），可选字段"
    )

    # 时长检测阈值（秒），差异超过此值才警告
    # 可通过环境变量 DURATION_THRESHOLD 配置，默认 1.0
    DURATION_THRESHOLD: float = 1.0
    
    @model_validator(mode="after")
    def validate_and_align_duration(self) -> Self:
        """验证并对齐音频时长
        
        处理逻辑：
        1. 计算 user_audio 和 assistant_audio 的实际时长
        2. 检测差异，超过阈值时输出警告（包含 sample_idx 和 metadata 便于追溯）
        3. 取两者的最大值，向上取整到 0.1 秒精度（ceil to 0.1）
        4. 将两个音频都 pad 静音到这个统一长度
        5. 更新 duration 字段
        
        这样确保：
        - user_audio 和 assistant_audio 长度完全一致
        - duration 是一个整齐的 0.1 秒倍数
        """
        import math
        import os
        from modelbest_audio_dataset.utils.video_clip_ext import pad_audio_to_target_duration
        
        threshold = float(os.environ.get("DURATION_THRESHOLD", self.DURATION_THRESHOLD))
        
        # 1. 计算两个音频的实际时长
        duration_user_audio = get_audio_duration(self.user_audio_bytes)
        duration_assistant_audio = get_audio_duration(self.assistant_audio_bytes)
        
        # 2. 检测差异并警告（包含 sample_idx 和 metadata 便于追溯）
        diff_user_assistant = abs(duration_user_audio - duration_assistant_audio)
        if diff_user_assistant > threshold:
            logging.warning(
                f"音频时长不一致: user={duration_user_audio:.3f}s, assistant={duration_assistant_audio:.3f}s, "
                f"diff={diff_user_assistant:.3f}s | sample_idx={self.sample_idx}, metadata={self.metadata}"
            )
        
        # 3. 取最大值，向上取整到 0.1 秒精度
        # 例如: ceil(76.774 * 10) / 10 = ceil(767.74) / 10 = 768 / 10 = 76.8
        max_duration = max(duration_user_audio, duration_assistant_audio)
        target_duration = math.ceil(max_duration * 10) / 10
        
        # 4. pad 两个音频到统一长度
        self.user_audio_bytes = pad_audio_to_target_duration(
            self.user_audio_bytes, target_duration)
        self.assistant_audio_bytes = pad_audio_to_target_duration(
            self.assistant_audio_bytes, target_duration)
        
        # 5. 更新 duration 字段
        self.duration = target_duration
        
        return self

    def to_messages(self) -> "Messages":
        """转换为 SDK Messages 格式

        Messages 结构：
        - messages[0]: system_prompt (System role, text) ← 文本提示
        - messages[1]: ref_audio (System role, audio) ← 参考音频
        - messages[2]: user_audio (System role, audio) ← 用户音频
        - messages[3]: assistant_audio (System role, audio) ← 助手音频
        - reserved_column: JSON (sample_idx, assistant_words, duration)

        Returns:
            Messages: SDK Messages 对象
        """
        from modelbest_audio_dataset.modelbest_sdk_toolkits import (
            Messages,
            Msg,
            Content,
            DocType,
            Audio,
        )
        import json

        # 构造 reserved_column（仅元数据）
        # v3.55: 新增 metadata 字段（数据集特有的元数据）
        reserved_data: dict[str, Any] = {
            "sample_idx": self.sample_idx,
            "assistant_words": [word.model_dump() for word in self.assistant_words],
            "duration": self.duration,
        }
        if self.metadata is not None:
            reserved_data["metadata"] = self.metadata

        msgs: list[Msg] = []

        # msg[0]: 系统文本提示（使用 Audio 类，wav=None）
        msgs.append(
            Msg(
                role="System",
                content=[
                    Content(
                        dtype=DocType.AUDIO,
                        value=Audio(
                            wav=None,  # type: ignore[arg-type]
                            text=self.system_prompt_text,
                            tokens=[],
                        ),
                    )
                ],
            )
        )

        # msg[1]: 参考音频（可选，某些数据集不需要）
        if self.ref_audio_bytes is not None:
            msgs.append(
                Msg(
                    role="System",
                    content=[
                        Content(
                            dtype=DocType.AUDIO,
                            value=Audio(
                                wav=self.ref_audio_bytes,
                                text=None,  # type: ignore[arg-type]
                                tokens=[],
                            ),
                        )
                    ],
                )
            )

        # msg[2]: 用户音频
        msgs.append(
            Msg(
                role="System",
                content=[
                    Content(
                        dtype=DocType.AUDIO,
                        value=Audio(
                            wav=self.user_audio_bytes,
                            text=None,  # type: ignore[arg-type]
                            tokens=[],
                        ),
                    )
                ],
            )
        )

        # msg[3]: 助手音频
        msgs.append(
            Msg(
                role="System",
                content=[
                    Content(
                        dtype=DocType.AUDIO,
                        value=Audio(
                            wav=self.assistant_audio_bytes,
                            text=None,  # type: ignore[arg-type]
                            tokens=[],
                        ),
                    )
                ],
            )
        )

        return Messages(msgs, reserved_column=json.dumps(reserved_data, ensure_ascii=False))

    @classmethod
    def from_messages(cls, messages: "Messages") -> Self:
        """从 SDK Messages 恢复

        Messages 格式：
        - messages[0]: system_prompt (System role, text)
        - messages[1]: ref_audio (System role, audio)
        - messages[2]: user_audio (System role, audio)
        - messages[3]: assistant_audio (System role, audio)
        - reserved_column: JSON (sample_idx, assistant_words, duration)

        Args:
            messages: SDK Messages 对象

        Returns:
            UnifiedAudioChatDuplexTrainUnit: 训练单元对象

        Raises:
            ValueError: 如果 messages 格式不符合预期
        """
        import json

        # 1. 验证 messages 数量
        # 支持两种格式：
        #   - 3 条消息：无 ref_audio（text + user_audio + assistant_audio）
        #   - 4 条消息：有 ref_audio（text + ref_audio + user_audio + assistant_audio）
        if len(messages.messages) < 3 or len(messages.messages) > 4:
            raise ValueError(
                f"Expected 3 or 4 messages (1 text + 2-3 audio), got {len(messages.messages)}"
            )

        # 2. msg[0]: 系统文本提示
        msg0 = messages.messages[0]
        if msg0.role != "System" or len(msg0.content) != 1:
            raise ValueError(
                "messages[0] should be System role with 1 content"
            )
        # type: ignore[union-attr]
        system_prompt_text = msg0.content[0].value.text
        if system_prompt_text is None:
            raise ValueError("messages[0] system_prompt_text is None")

        # 3. msg[1]: 参考音频（可选）
        # 检测消息结构：有 ref_audio 时 len >= 4，无 ref_audio 时 len >= 3
        ref_audio_bytes: Optional[bytes] = None
        audio_start_idx = 1  # user_audio 的消息索引
        
        if len(messages.messages) >= 4:
            # 假设有 ref_audio
            msg1 = messages.messages[1]
            if msg1.role == "System" and len(msg1.content) == 1:
                ref_audio_bytes = msg1.content[0].value.wav  # type: ignore[union-attr]
                audio_start_idx = 2
        
        # 4. user_audio
        msg_user = messages.messages[audio_start_idx]
        if msg_user.role != "System" or len(msg_user.content) != 1:
            raise ValueError(
                f"messages[{audio_start_idx}] should be System role with 1 content"
            )
        user_audio_bytes = msg_user.content[0].value.wav  # type: ignore[union-attr]
        if user_audio_bytes is None:
            raise ValueError(f"messages[{audio_start_idx}] user_audio_bytes is None")

        # 5. assistant_audio
        msg_assistant = messages.messages[audio_start_idx + 1]
        if msg_assistant.role != "System" or len(msg_assistant.content) != 1:
            raise ValueError(
                f"messages[{audio_start_idx + 1}] should be System role with 1 content"
            )
        assistant_audio_bytes = msg_assistant.content[0].value.wav  # type: ignore[union-attr]
        if assistant_audio_bytes is None:
            raise ValueError(f"messages[{audio_start_idx + 1}] assistant_audio_bytes is None")

        # 6. 解析 reserved_column
        if messages.reserved_column is None:
            raise ValueError("reserved_column is None")
        reserved_data = json.loads(messages.reserved_column)
        sample_idx = reserved_data["sample_idx"]
        assistant_words_data = reserved_data["assistant_words"]
        duration = reserved_data["duration"]
        # v3.55: 提取 metadata（兼容旧数据）
        metadata = reserved_data.get("metadata", None)

        # 7. 恢复 assistant_words
        assistant_words = [
            AudioDuplexWord(**word_data) for word_data in assistant_words_data
        ]

        # 8. 构造对象
        return cls(
            sample_idx=sample_idx,
            system_prompt_text=system_prompt_text,
            user_audio_bytes=user_audio_bytes,
            ref_audio_bytes=ref_audio_bytes,
            assistant_audio_bytes=assistant_audio_bytes,
            assistant_words=assistant_words,
            duration=duration,
            metadata=metadata,
        )
