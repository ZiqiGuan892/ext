#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_processed.py
作者: Wang Tianran
邮箱: wangtianran@modelbest.cn
创建日期: 2024-03-26
描述: 处理后的音频列定义

Copyright (c) 2024 Wang Tianran
"""
from __future__ import annotations

from typing import Type, Optional
from typing_extensions import Self
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn, BaseStaticColumnData
from modelbest_audio_dataset.utils.audio import get_metadata_of_wav_bytes, WavMetadata
from modelbest_audio_dataset.modelbest_sdk_toolkits import Messages, Audio, Content, DocType, Msg, Metadata, IdxTrace
from modelbest_audio_dataset.core.shared.schema import ValidationData, FileConfig
from modelbest_audio_dataset.datasets.mm_sstable.mm_sstable_group import MMSstableGroup


class PrototypeError(Exception):
    pass


class AudioProcessedColumnData(BaseStaticColumnData):
    """
    表示处理后的音频样本的模型。

    属性:
        audio_bytes (bytes | None): 音频数据的字节流。
        wav_file_path (str): WAV文件的路径。
        status (str): 处理状态，'success' 或 'failed'。
        msg (str | None): 可选的消息，通常用于记录错误信息。
    """
    audio_bytes: Optional[bytes]
    wav_file_path: str
    status: str
    msg: Optional[str] = None


    @classmethod
    def from_messages(cls, data: Messages) -> 'AudioProcessedColumnData':
        """从Messages对象创建AudioProcessedColumnData实例"""
        if len(data.messages) != 1:
            raise ValueError("Expected exactly one message")
        
        msg = data.messages[0]
        if len(msg.content) != 1:
            raise ValueError("Expected exactly one content")
        
        content = msg.content[0]
        if content.dtype != DocType.AUDIO:
            raise ValueError(f"Expected AUDIO type, got {content.dtype}")
        
        audio = content.value
        if not isinstance(audio, Audio):
            raise ValueError(f"Expected Audio type, got {type(audio)}")
        return cls(
            audio_bytes=audio.wav,
            wav_file_path=data.metadata.wav_file_path,
            status='success' if audio.wav else 'failed',
            msg=None
        )

    def to_messages(self) -> Messages:
        """生成Messages对象"""
        msg = Msg(
            role='',
            content=[Content(dtype=DocType.AUDIO, value=Audio(
                wav=self.audio_bytes))]
        )
        return Messages(
            messages=[msg],
            metadata=Metadata(
                wav_file_path=self.wav_file_path
            )
        )


class BaseAudioProcessedColumn(BaseStaticColumn[AudioProcessedColumnData]):
    """处理后音频列的基类"""
    @classmethod
    def data_kclass(cls) -> Type[AudioProcessedColumnData]:
        return AudioProcessedColumnData

    def default_save_func(self, file_config: FileConfig, idx_trace: IdxTrace, data: AudioProcessedColumnData) -> None:
        self._default_save_func_audio(file_config, idx_trace, data.audio_bytes)


@MMSstableGroup.register_static_column
class AudioDemucsVocalColumn(BaseAudioProcessedColumn):
    """Demucs处理后的人声音频列"""
    @classmethod
    def column_name(cls) -> str:
        return 'audio_demucs_vocal'


@MMSstableGroup.register_static_column
class AudioDemucsOtherColumn(BaseAudioProcessedColumn):
    """Demucs处理后的其他声音音频列"""
    @classmethod
    def column_name(cls) -> str:
        return 'audio_demucs_other'
