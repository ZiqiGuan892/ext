#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音频训练单元数据结构

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from modelbest_audio_dataset.unified_data.audio.train_unit.audio_chat_duplex import (
    AudioDuplexWord,
    UnifiedAudioChatDuplexTrainUnit,
)
from modelbest_audio_dataset.unified_data.audio.train_unit.audio_chat_turn_based import (
    AudioChatMessage,
    TurnWord,
    UnifiedAudioChatTurnBasedTrainUnit,
)
from modelbest_audio_dataset.unified_data.audio.train_unit.content_item import (
    ContentItem,
    MultiContentMessage,
    MultiContentConversation,
    MultiContentConversationTrainUnit,
    WordTimestamp,
)

__all__ = [
    # Turn-based（单一 text + audio）
    "AudioChatMessage",
    "TurnWord",
    "UnifiedAudioChatTurnBasedTrainUnit",
    # Duplex
    "AudioDuplexWord",
    "UnifiedAudioChatDuplexTrainUnit",
    # Multi-Content（三明治结构）
    "ContentItem",
    "MultiContentMessage",
    "MultiContentConversation",
    "MultiContentConversationTrainUnit",
    "WordTimestamp",
]

