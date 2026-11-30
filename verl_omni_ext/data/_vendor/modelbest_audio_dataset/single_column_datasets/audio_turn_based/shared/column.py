#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: column.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-11-04
创建时间: 12:00:00
描述: Audio Turn-based 列定义

包含：
- AudioTurnBasedColumnData: 列数据结构
- AudioTurnBasedColumn: 静态列定义

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Type, Optional
from typing_extensions import Self

from modelbest_audio_dataset.core.shared import (
    BaseStaticColumn,
    BaseStaticColumnData,
    FileConfig,
    ValidationData,
)
from modelbest_audio_dataset.modelbest_sdk_toolkits import Messages
from modelbest_audio_dataset.unified_data.audio.train_unit import (
    UnifiedAudioChatTurnBasedTrainUnit,
    AudioChatMessage,
)

from .group import AudioTurnBasedGroup


class AudioTurnBasedColumnData(BaseStaticColumnData):
    """
    Audio Turn-based 列数据

    数据结构与 UnifiedAudioChatTurnBasedTrainUnit 完全一致。

    设计说明：
    - 继承 BaseStaticColumnData 满足框架要求
    - 字段与 UnifiedAudioChatTurnBasedTrainUnit 相同（零重复）
    - 通过 from_messages/to_messages 复用转换逻辑

    维护规则：
    - 当 UnifiedAudioChatTurnBasedTrainUnit 修改字段时，此处同步修改

    数据结构：
    - system_prompt: 系统提示文本
    - ref_audio_bytes: 参考音频（16kHz mono 16bit WAV）
    - messages: 对话轮次列表（user 和 assistant 交替）
    - sample_uid: 样本文件 ID

    用途：
    - 从 SStable 读取的完整训练数据
    - 通过 iterator 包装为训练单元（添加质量信息）
    """

    system_prompt: str
    ref_audio_bytes: Optional[bytes] = None  # 与 UnifiedAudioChatTurnBasedTrainUnit 一致
    messages: list[AudioChatMessage]
    sample_uid: str

    @classmethod
    def from_messages(cls, messages: Messages) -> Self:
        """
        从 SDK Messages 对象构造 AudioTurnBasedColumnData

        直接复用 UnifiedAudioChatTurnBasedTrainUnit.from_messages() 的逻辑
        """
        unified_train_unit = UnifiedAudioChatTurnBasedTrainUnit.from_messages(
            messages)
        return cls(
            system_prompt=unified_train_unit.system_prompt,
            ref_audio_bytes=unified_train_unit.ref_audio_bytes,
            messages=unified_train_unit.messages,
            sample_uid=unified_train_unit.sample_uid,
        )

    def to_messages(self) -> Messages:
        """
        转换为 SDK Messages 对象

        直接复用 UnifiedAudioChatTurnBasedTrainUnit.to_messages() 的逻辑
        """
        unified_train_unit = UnifiedAudioChatTurnBasedTrainUnit(
            system_prompt=self.system_prompt,
            ref_audio_bytes=self.ref_audio_bytes,
            messages=self.messages,
            sample_uid=self.sample_uid,
        )
        return unified_train_unit.to_messages()

    @property
    def file_config(self) -> FileConfig:
        """返回文件配置（用于 SStable 存储）"""
        return FileConfig(file_name=f"{self.sample_uid}.msgpack")

    @property
    def validation_data(self) -> ValidationData:
        """返回验证数据（用于质量检查）"""
        from modelbest_audio_dataset.modelbest_sdk_toolkits import IdxTrace

        # 计算 duration（所有轮次的音频时长之和）
        from modelbest_audio_dataset.utils.audio import get_audio_duration
        total_duration = sum(get_audio_duration(msg.audio)
                             for msg in self.messages)

        return ValidationData(
            idx_trace=IdxTrace.mock(),
            duration=total_duration,
            wav_file_path="",
            status="success",
            message=f"sample_uid: {self.sample_uid}",
        )


@AudioTurnBasedGroup.register_static_column
class AudioTurnBasedColumn(BaseStaticColumn[AudioTurnBasedColumnData]):
    """
    Audio Turn-based 静态列

    存储内容：
    - Turn-based 语音对话数据
    - 包含用户、助手、参考音频
    - 包含轮次结构（user 和 assistant 交替）

    数据来源：
    - omni_duplex Pipeline 的 train_unit_turn_based Feature
    - 经过 export_to_sstable.py 导出为 SStable 格式

    配置方式：
    - 通过 storage_setting.yaml 指定存储路径
    """

    @classmethod
    def data_kclass(cls) -> Type[AudioTurnBasedColumnData]:
        """返回列数据类型"""
        return AudioTurnBasedColumnData

    @classmethod
    def column_name(cls) -> str:
        """返回列名称"""
        return "audio_turn_based_unified_train_unit"
