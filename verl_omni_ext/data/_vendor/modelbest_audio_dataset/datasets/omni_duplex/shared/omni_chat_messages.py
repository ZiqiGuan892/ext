#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: omni_chat_messages.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-06-25
描述: 定义用于 OmniDuplex 迭代器的聊天消息结构，与 mm_iter_type 解耦。
"""
from __future__ import annotations

import os
from enum import Enum
from pydantic import BaseModel, Field
from typing import List, Literal, Union, Optional
from pydub import AudioSegment
from modelbest_audio_dataset.core.shared import BaseTrainUnit
from modelbest_audio_dataset.utils.audio import save_bytes_to_mp3, get_audio_duration, get_audio_segment_duration


class OmniChatRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class OmniTextContent(BaseModel):
    """等价于 mm_iter_type.TextWithTimeContent"""
    type: Literal['text'] = Field(default='text', description="内容类型")
    text: str


class OmniAudioContent(BaseModel):
    """等价于 mm_iter_type.AudioContent"""
    model_config = {"arbitrary_types_allowed": True}
    type: Literal['audio'] = Field(default='audio', description="内容类型")
    audio_buffer: bytes | AudioSegment

    @property
    def duration(self) -> float:
        if isinstance(self.audio_buffer, bytes):
            return get_audio_duration(self.audio_buffer)
        elif isinstance(self.audio_buffer, AudioSegment):
            return get_audio_segment_duration(self.audio_buffer)
        else:
            raise ValueError(
                f"Unsupported audio buffer type: {type(self.audio_buffer)}")

    def __repr__(self) -> str:
        if isinstance(self.audio_buffer, bytes):
            return f"OmniAudioContent(type={self.type}, audio_buffer=bytes, duration={get_audio_duration(self.audio_buffer)})"
        elif isinstance(self.audio_buffer, AudioSegment):
            return f"OmniAudioContent(type={self.type}, audio_buffer=AudioSegment, duration={get_audio_segment_duration(self.audio_buffer)})"
        else:
            raise ValueError(
                f"Unsupported audio buffer type: {type(self.audio_buffer)}")

    def save_audio(self, save_path: str, format: Literal['mp3', 'wav'] = 'mp3'):
        """
        保存为 mp3 文件
        """
        if format == 'mp3':
            if isinstance(self.audio_buffer, bytes):
                save_bytes_to_mp3(self.audio_buffer, save_path)
            elif isinstance(self.audio_buffer, AudioSegment):
                self.audio_buffer.export(save_path, format="mp3")
            else:
                raise ValueError(
                    f"Unsupported audio buffer type: {type(self.audio_buffer)}")
        elif format == 'wav':
            if isinstance(self.audio_buffer, bytes):
                with open(save_path, 'wb') as f:
                    f.write(self.audio_buffer)
            elif isinstance(self.audio_buffer, AudioSegment):
                self.audio_buffer.export(save_path, format="wav")
            else:
                raise ValueError(
                    f"Unsupported audio buffer type: {type(self.audio_buffer)}")
        else:
            raise ValueError(f"Unsupported format: {format}")


OmniChatContent = Union[OmniAudioContent, OmniTextContent]


class OmniChatMessage(BaseModel):
    """等价于 mm_iter_type.MMConvChatItem"""
    role: OmniChatRole
    content: List[OmniChatContent]


class OmniChatMessages(BaseTrainUnit):
    messages: List[OmniChatMessage]
    original_uid: Optional[str] = Field(
        default=None, description="源id，用于溯源")

    @property
    def ai_uid(self) -> str:
        if self.original_uid:
            if "BH" in self.original_uid:
                return self.original_uid.split("-")[1]
            else:
                # TODO: 需要修改
                return "HT"
        else:
            return "UNKNOWN"

    def save(self, save_dir: str, save_name: str, audio_save_format: Literal['mp3', 'wav'] = 'mp3'):
        """
        保存为 json 文件
        """

        os.makedirs(save_dir, exist_ok=True)
        for idx, message in enumerate(self.messages):
            role = message.role.value
            for content in message.content:
                added_save_name = f"{save_name}.{self.original_uid}.turn_{idx}.{role}"
                if isinstance(content, OmniAudioContent):
                    content.save_audio(os.path.join(
                        save_dir, f"{added_save_name}.{audio_save_format}"), format=audio_save_format)

                elif isinstance(content, OmniTextContent):
                    text = content.text
                    with open(os.path.join(save_dir, f"{added_save_name}.txt"), 'w') as f:
                        f.write(text)

    def save_for_pick_assistant_refaudio(self, save_dir: str, save_name: str, audio_save_format: Literal['mp3', 'wav'] = 'wav'):
        """
        保存为 json 文件
        """

        os.makedirs(save_dir, exist_ok=True)
        save_dir = os.path.join(save_dir, self.ai_uid)
        os.makedirs(save_dir, exist_ok=True)
        for idx, message in enumerate(self.messages):
            role = message.role.value
            if role != OmniChatRole.ASSISTANT.value:
                continue
            if idx < 20:
                continue
            for content in message.content:
                added_save_name = f"{save_name}.{self.original_uid}.turn_{idx}.{role}"
                if isinstance(content, OmniAudioContent):
                    if not (5 < content.duration < 7):
                        continue
                    content.save_audio(os.path.join(
                        save_dir, f"{added_save_name}.{audio_save_format}"), format=audio_save_format)

                elif isinstance(content, OmniTextContent):
                    text = content.text
                    with open(os.path.join(save_dir, f"{added_save_name}.txt"), 'w') as f:
                        f.write(text)
