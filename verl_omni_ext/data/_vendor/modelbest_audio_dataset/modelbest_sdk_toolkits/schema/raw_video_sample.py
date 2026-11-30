#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: raw_video_sample.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-03-06
创建时间: 16:09:14
描述: 原始的一条视频数据Schema与Messages对象的转换
TODO 因为底层未实现video类，我们姑且还是用Audio类的底层来存，本质上都是bytes没有区别
Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


from typing_extensions import Self

from pydantic import BaseModel

from modelbest_sdk.dataset.thrift_wrapper.messages import Messages, Audio, DocType, Metadata, Content, Msg


class PrototypeError(Exception):
    pass


class RawVideoSample(BaseModel):
    """
    表示原始视频样本的模型。

    属性:
        audio_bytes (bytes): 音频数据的字节流。
        wav_file_path (str): WAV文件的路径。
    """

    video_bytes: bytes
    video_file_path: str

    def to_messages(self) -> Messages:
        """
        将AISHELLMESHSample对象转换为Messages对象。

        Returns:
            Messages: 转换后的Messages对象。
        """

        metadata = Metadata(wav_file_path=self.video_file_path)
        content = Content(dtype=DocType.AUDIO, value=Audio(
            wav=self.video_bytes, text=None, tokens=[]))
        msg = Msg(role='VIDEO', content=[content])
        msg_list = [msg]
        return Messages(msg_list, metadata)

    @classmethod
    def from_messages(cls, data: Messages) -> Self:
        """
        从Messages对象创建RawVideoSample实例。

        参数:
            data (Messages): 包含视频数据的Messages对象。

        返回:
            RawVideoSample: 创建的RawVideoSample实例。

        异常:
            PrototypeError: 当数据格式不符合预期时抛出。
        """

        if len(data.messages) != 1:
            raise PrototypeError(data.metadata)

        msg = data.messages[0]
        role = msg.role
        if role != 'VIDEO':
            raise PrototypeError(data.metadata)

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
        video_bytes = audio.wav
        if not (text is None or not text):
            raise PrototypeError(text)

        return cls(video_bytes=video_bytes, video_file_path=data.metadata.wav_file_path)


def test_self_insistancy():
    """
    测试self一致性
    """
    sample = RawVideoSample(
        video_bytes=b'1234',
        video_file_path='tmp.mp4'
    )
    messages = sample.to_messages()
    sample_from_messages = RawVideoSample.from_messages(messages)
    assert sample == sample_from_messages
    print("test_self_insistancy passed")


if __name__ == '__main__':
    test_self_insistancy()
