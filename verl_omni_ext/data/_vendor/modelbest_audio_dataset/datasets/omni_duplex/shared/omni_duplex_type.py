#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: omni_duplex_type.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-06-09
创建时间: 21:56:49
描述: 全双工对话类型

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


from enum import Enum
from typing import List


class OmniDuplexStreamRole(str, Enum):
    USER_AUDIO = "user_audio"
    USER_VIDEO = "user_video"
    ASSISTANT_AUDIO = "assistant_audio"
    VIDEO_INFO = "video_info"


class OmniDuplexType(str, Enum):
    AUDIO_AUDIO_CHAT = "audio_audio_chat"
    VIDEO_AUDIO_CHAT = "video_audio_chat"
    VIDEO_WITH_AUDIO_NARRATION = "video_with_audio_narration"
    VIDEO_SELF_NARRATION = "video_self_narration"

    @property
    def stream_roles(self) -> List[OmniDuplexStreamRole]:
        if self == OmniDuplexType.AUDIO_AUDIO_CHAT:
            return [
                OmniDuplexStreamRole.USER_AUDIO,
                OmniDuplexStreamRole.ASSISTANT_AUDIO
            ]
        elif self == OmniDuplexType.VIDEO_AUDIO_CHAT:
            return [
                OmniDuplexStreamRole.USER_VIDEO,
                OmniDuplexStreamRole.USER_AUDIO,
                OmniDuplexStreamRole.ASSISTANT_AUDIO
            ]
        elif self == OmniDuplexType.VIDEO_WITH_AUDIO_NARRATION:
            return [
                OmniDuplexStreamRole.USER_VIDEO,
                OmniDuplexStreamRole.USER_AUDIO,
                OmniDuplexStreamRole.ASSISTANT_AUDIO,
                OmniDuplexStreamRole.VIDEO_INFO,
            ]
        elif self == OmniDuplexType.VIDEO_SELF_NARRATION:
            return [
                OmniDuplexStreamRole.USER_VIDEO,
                OmniDuplexStreamRole.USER_AUDIO,
                OmniDuplexStreamRole.ASSISTANT_AUDIO,
                OmniDuplexStreamRole.VIDEO_INFO,
            ]
        else:
            raise ValueError(f"Unknown OmniDuplexType: {self}")
