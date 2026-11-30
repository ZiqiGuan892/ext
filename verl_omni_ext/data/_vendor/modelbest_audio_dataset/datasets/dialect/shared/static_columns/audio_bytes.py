#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_bytes.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-01-27
创建时间: 10:00:00
描述: dialect_audio_bytes 静态列
作为模型的方言音频理解的输入，模型直接基于原始方言音频进行现场的特征提取
该列无需后续做任何处理，直接作为模型的输入

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations
from typing import Type
from typing_extensions import Self
from decimal import Decimal

from modelbest_audio_dataset.modelbest_sdk_toolkits import Messages, Audio, DocType, Msg, Metadata, Content, IdxTrace
from modelbest_audio_dataset.core.shared import BaseStaticColumn, BaseStaticColumnData, FileConfig, ValidationData
from modelbest_audio_dataset.utils.audio import get_metadata_of_wav_bytes, WavMetadata
from modelbest_audio_dataset.datasets.dialect import DialectGroup
from modelbest_audio_dataset.datasets.passage_level.shared.dynamic_columns.audio_with_annotations import AudioTrack, AudioInterval


class WavBytesRawColumnData(BaseStaticColumnData):
    """
    音频wav字节列的数据结构，为wav文件的字节数据。

    属性:
        audio_bytes (bytes): 音频数据的字节序列。
        wav_file_path (str): WAV文件的路径。
        idx_trace (IdxTrace): 数据的索引信息。
        audio_duration (float): 音频时长。
    """

    audio_bytes: bytes
    wav_file_path: str
    idx_trace: IdxTrace
    audio_duration: float

    @classmethod
    def mock(cls) -> Self:
        return cls(audio_bytes=b'', wav_file_path='', idx_trace=IdxTrace.mock(), audio_duration=0.0)

    @property
    def validation_data(self) -> ValidationData:
        return ValidationData(
            idx_trace=self.idx_trace,
            wav_file_path=self.wav_file_path,
            status='success',
            duration=self.duration
        )

    @property
    def duration(self) -> float:
        return self.wav_metadata.duration

    @property
    def wav_metadata(self) -> WavMetadata:
        return get_metadata_of_wav_bytes(self.audio_bytes)

    def to_audio_track(self) -> AudioTrack:
        """将原始音频字节数据转换为 AudioTrack"""
        return AudioTrack(
            intervals=[
                AudioInterval(
                    start=Decimal(0),
                    end=Decimal(str(self.duration)),
                    audio_bytes=self.audio_bytes,
                )
            ]
        )

    def __repr__(self) -> str:
        return f"[{self.audio_duration}s][metadata: sample_rate={self.wav_metadata.sample_rate}, num_channels={self.wav_metadata.num_channels}, bit_depth={self.wav_metadata.bit_depth}, num_frames={self.wav_metadata.num_frames}]"


    def check_audio_bytes(self) -> None:
        metadata = self.wav_metadata
        err_msgs = []
        if metadata.sample_rate != 16000:
            err_msgs.append(
                f"audio_bytes.sample_rate: {metadata.sample_rate}, which should be 16000")
        if metadata.num_channels != 1:
            err_msgs.append(
                f"audio_bytes.num_channels: {metadata.num_channels}, which should be 1")
        if metadata.bit_depth != 16:
            err_msgs.append(
                f"audio_bytes.bit_depth: {metadata.bit_depth}, which should be 16")
        if err_msgs:
            raise ValueError(
                f"audio_bytes.check_audio_bytes: {err_msgs}")

    @classmethod
    def from_messages(cls, data: Messages) -> Self:
        """
        从Messages对象创建实例。
        """
        obj = cls.model_validate_json(data.reserved_column)
        obj.audio_bytes = data.messages[0].content[0].value.wav
        if data.metadata.wav_file_path != obj.wav_file_path:
            raise ValueError(
                f"wav_file_path mismatch: {data.metadata.wav_file_path} != {obj.wav_file_path}")
        return obj

    def to_messages(self) -> Messages:
        """生成Messages对象"""
        metadata = Metadata(wav_file_path=self.wav_file_path)
        # 将大的二进制数据放入 message，其余放入 reserved_column
        audio_for_msg = Audio(wav=self.audio_bytes)
        data_for_reserved_column = self.model_copy(deep=True)
        data_for_reserved_column.audio_bytes = b''

        msg = Msg(
            role='user',
            content=[Content(dtype=DocType.AUDIO, value=audio_for_msg)]
        )
        return Messages(
            messages=[msg],
            metadata=metadata,
            reserved_column=data_for_reserved_column.model_dump_json()
        )


@DialectGroup.register_static_column
class DialectAudioRawColumn(BaseStaticColumn[WavBytesRawColumnData]):
    """
    原始方言音频列
    """
    @classmethod
    def data_kclass(cls) -> Type[WavBytesRawColumnData]:
        return WavBytesRawColumnData

    @classmethod
    def column_name(cls) -> str:
        return 'dialect_audio_raw'

    def default_save_func(self, file_config: FileConfig, idx_trace: IdxTrace, data: WavBytesRawColumnData) -> None:
        self._default_save_func_audio(file_config, idx_trace, data.audio_bytes)


def test_data_self_insistancy():
    """测试数据能否在 to_messages 和 from_messages 之间无损转换"""
    data = WavBytesRawColumnData(
        audio_bytes=b'123',
        wav_file_path='444',
        idx_trace=IdxTrace.mock()
    )
    messages = data.to_messages()
    data_from_messages = WavBytesRawColumnData.from_messages(messages)
    assert data == data_from_messages
    print("test_data_self_insistancy for WavBytesRawColumnData passed")


if __name__ == '__main__':
    test_data_self_insistancy() 