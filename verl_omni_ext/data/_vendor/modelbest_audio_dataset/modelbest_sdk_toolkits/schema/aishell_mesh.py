#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: aishell_mesh.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-02-27
创建时间: 15:44:05
描述: 用于AI Shell Mesh 数据集的schema定义
可以和和Messages对象进行转换

https://aishell-doc.oss-cn-beijing.aliyuncs.com/AISHELL-DMASH.pdf
文件命名规则
<Time><Speaker_ID><Device_ID><Point_ID><Channel_ID><WAV_NUM><Speed>

Time: First（F）、Second（S）、Third（T） 录制次数
Speaker_ID: 0001-0550 录音人 ID
Device_ID: A: 安卓系统手机、I：iOS 系统手机、MIC: 高保真麦克风、
PAD：安卓系统平板、PCM：16 麦圆形阵列板
Point_ID: 0.25M、-1.5M、1M、3M、L3M（左）、R3M（右）、5M、 点位信息. 负表示后方
Channel_ID: 1-16 信道信息
WAV_NUM: 0019 WAV 编号
Speed: normal、fast、slow 语速

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import os
from typing_extensions import Self
from pydantic import BaseModel, Field
from modelbest_sdk.dataset.thrift_wrapper.messages import Messages, DocType, Content, Metadata, Msg, Audio
from typing import Literal
from modelbest_audio_dataset.utils.audio import get_audio_duration


class PrototypeError(Exception):
    pass


class AISHELLMESHSampleFeature(BaseModel):
    """
    音频特征
    """
    record_time: Literal["F", "S",
                         "T"] = Field(..., description="录制次数, F: 第一次, S: 第二次, T: 第三次")
    speaker_id: int = Field(..., description="录音人 ID")
    gender: Literal["male", "female"]
    age: int
    device_id: Literal["A", "I", "MIC", "PAD", "PCM"] = Field(
        ..., description="设备类型: A: 安卓系统手机, I: iOS 系统手机, MIC: 高保真麦克风, PAD: 安卓系统平板, PCM: 16 麦圆形阵列板")
    point_id: Literal['0.25M', '-1.5M', '1M', '3M', 'L3M', 'R3M',
                      '5M'] = Field(..., description="点位信息, 0.25M: 0.25米, -1.5M: 后方-1.5米, 1M: 1米, 3M: 3米, L3M: 左3米, R3M: 右3米, 5M: 5米")
    channel_id: str = Field(..., description="信道信息")
    wav_num: int = Field(..., description="WAV 编号")
    speed: Literal["slow", "normal",
                   "fast"] = Field(..., description="语速, slow: 慢速, normal: 正常, fast: 快速")


class AISHELLMESHSample(BaseModel):
    """
    表示原始sstable中的segment级别的样本，包含音频数据和文本。

    属性:
        audio_bytes (bytes): 音频数据的字节流。
        wav_file_path (str): WAV文件的路径。
    """

    audio_bytes: bytes = Field(...,
                               description="音频数据wav bytes, 16000Hz, 16bit, 单声道")
    text: str = Field(..., description="文本")
    wav_file_path: str = Field(..., description="WAV文件的路径")
    feature: AISHELLMESHSampleFeature = Field(..., description="样本特征")

    @property
    def wav_file_name(self) -> str:
        """
        WAV文件名
        """
        return os.path.basename(self.wav_file_path)

    @property
    def duration(self) -> float:
        """
        音频时长
        """
        return get_audio_duration(self.audio_bytes)

    def __str__(self) -> str:
        return f"AISHELLMESHSample(audio_bytes=`an audio with {self.duration} seconds`, text={self.text}, wav_file_path={self.wav_file_path}, feature={self.feature})"

    def __repr__(self) -> str:
        return self.__str__()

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
            print(
                f"text `{text}` is None or empty @ {data.metadata}")
            text = ""

        return cls(
            text=text,
            audio_bytes=audio_bytes,
            wav_file_path=data.metadata.wav_file_path,
            feature=AISHELLMESHSampleFeature.model_validate_json(
                data.reserved_column)
        )

    def to_messages(self) -> Messages:
        """
        将AISHELLMESHSample对象转换为Messages对象。

        Returns:
            Messages: 转换后的Messages对象。
        """

        metadata = Metadata(wav_file_path=self.wav_file_path)
        content = Content(dtype=DocType.AUDIO, value=Audio(
            wav=self.audio_bytes, text=self.text, tokens=[]))
        msg = Msg(role='', content=[content])
        msg_list = [msg]
        return Messages(msg_list, metadata, reserved_column=self.feature.model_dump_json())


def test_self_insistancy():
    """
    测试self一致性
    """
    sample = AISHELLMESHSample(
        text="你好",
        audio_bytes=b'1234',
        wav_file_path="3.wav",
        feature=AISHELLMESHSampleFeature(
            record_time="F",
            speaker_id=1,
            gender="male",
            age=20,
            device_id="A",
            point_id="0.25M",
            channel_id='any',
            wav_num=1,
            speed="normal"
        )
    )
    messages = sample.to_messages()
    sample_from_messages = AISHELLMESHSample.from_messages(messages)
    assert sample == sample_from_messages


def test_read_sstable(write_to_file: bool = False):
    """
    测试读取sstable
    """
    import os
    from modelbest_audio_dataset.modelbest_sdk_toolkits import MbTableIterator, Messages
    path = os.path.join(os.path.dirname(__file__),
                        "test_dataset/test_aishell_mesh.sstable")
    with MbTableIterator(path) as iterator:
        for record in iterator:
            messages = Messages.deserialize(record)
            sample = AISHELLMESHSample.from_messages(messages)
            if write_to_file:
                save_folder = os.path.join(os.path.dirname(__file__),
                                           "test_dataset/aishell_mesh_examples")
                os.makedirs(save_folder, exist_ok=True)
                with open(os.path.join(save_folder, sample.wav_file_name), "wb") as f:
                    f.write(sample.audio_bytes)
            print(sample)


if __name__ == "__main__":
    test_self_insistancy()
    # test_read_sstable(write_to_file=False)
