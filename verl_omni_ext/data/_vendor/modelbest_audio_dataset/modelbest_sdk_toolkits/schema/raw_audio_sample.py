#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: raw_audio_sample.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-10-23
创建时间: 19:35:19
描述: 

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing_extensions import Self

from pydantic import BaseModel

from modelbest_sdk.dataset.thrift_wrapper.messages import Messages, Audio, DocType


class PrototypeError(Exception):
    pass


class RawAudioSample(BaseModel):
    """
    表示原始音频样本的模型。

    属性:
        audio_bytes (bytes): 音频数据的字节流。
        wav_file_path (str): WAV文件的路径。
    """

    audio_bytes: bytes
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
            raise PrototypeError(data.metadata)

        msg = data.messages[0]
        # role = msg.role

        if len(msg.content) != 1:
            raise PrototypeError(data.metadata)

        content = msg.content[0]

        dtype = content.dtype
        if dtype.value != DocType.AUDIO.value:
            raise PrototypeError(
                data.metadata,
                dtype,
                DocType.AUDIO,
                dtype.__class__,
                DocType.AUDIO.__class__,
            )

        audio = content.value
        text = audio.text
        audio_bytes = audio.wav
        if not (text is None or not text):
            raise PrototypeError(text)

        return cls(audio_bytes=audio_bytes, wav_file_path=data.metadata.wav_file_path)
