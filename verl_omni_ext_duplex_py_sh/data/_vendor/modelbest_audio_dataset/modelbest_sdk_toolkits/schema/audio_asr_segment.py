#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_asr_segment.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-02
创建时间: 17:09:27
描述: 

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations


from typing_extensions import Self

from pydantic import BaseModel

from modelbest_sdk.dataset.thrift_wrapper.messages import Messages, DocType


class PrototypeError(Exception):
    pass


class AudioASRSegmentSample(BaseModel):
    """
    表示原始sstable中的segment级别的样本，包含音频数据和文本。

    属性:
        audio_bytes (bytes): 音频数据的字节流。
        wav_file_path (str): WAV文件的路径。
    """

    audio_bytes: bytes
    text: str
    wav_file_path: str

    @classmethod
    def from_messages(cls, data: Messages) -> Self:
        """
        从Messages对象创建RawAudioSample实例。

        参数:
            data (Messages): 包含音频数据的Messages对象。

        返回:
            RawAudioSample: 创建的RawAudioSample实例。

        异常:
            PrototypeError: 当数据格式不符合预期时抛出。
        """

        if len(data.messages) != 1:
            raise PrototypeError(
                f"len(data.messages) {len(data.messages)} != 1 @ {data.metadata}")

        msg = data.messages[0]
        role = msg.role

        if len(msg.content) != 1:
            raise PrototypeError(
                f"len(msg.content) {len(msg.content)} != 1 @ {data.metadata}")

        content = msg.content[0]

        dtype = content.dtype
        if dtype.value != DocType.AUDIO.value:
            raise PrototypeError(
                f"dtype.value `{dtype.value}` != DocType.AUDIO.value `{DocType.AUDIO.value}` @ {data.metadata}")

        audio = content.value
        text = audio.text
        audio_bytes = audio.wav
        if text is None or not text:
            text = ""
            print(
                f"warning: text `{text}` is None or empty @ {data.metadata}, change to empty string")

        return cls(text=text, audio_bytes=audio_bytes, wav_file_path=data.metadata.wav_file_path)
