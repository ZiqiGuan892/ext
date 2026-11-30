#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: dialect_column.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-01-27
描述: 用于处理所有 Dialect 类型的统一动态列。
"""
from __future__ import annotations
from typing import List, Type
from typing_extensions import Self
import json

from modelbest_audio_dataset.core.shared import (
    BaseDynamicColumn,
    BaseDynamicColumnData,
    BaseStaticColumn,
    ColumnsDictData,
)
from modelbest_audio_dataset.datasets.dialect.dialect_group import DialectGroup

from modelbest_audio_dataset.datasets.dialect.shared.static_columns import (
    WavBytesRawColumnData,
    DialectAudioRawColumn,
    ASRStepAudio2FromRawAlignSDDiarizenAlignVADColumn,
    ASRStepAudio2ColumnData,
)


class AudioRawAndASRStepAudio2ColumnData(BaseDynamicColumnData):
    """
    同时包含音频原始数据和StepAudio2 ASR结果的数据类
    """
    dialect_audio_raw: WavBytesRawColumnData
    asr_stepaudio2_from_raw_align_sd_darizen_align_vad: ASRStepAudio2ColumnData

    @property
    def non_audio_json_str(self) -> str:
        """
        返回非音频数据的JSON字符串表示
        """
        data = {
            'asr_stepaudio2_from_raw_align_sd_darizen_align_vad': self.asr_stepaudio2_from_raw_align_sd_darizen_align_vad.model_dump(mode='json'),
        }
        return json.dumps(data, ensure_ascii=False)

    def to_column_dict_data(self) -> ColumnsDictData:
        """
        将当前数据转换为列字典数据
        """
        data = ColumnsDictData()
        data[DialectAudioRawColumn] = self.dialect_audio_raw
        data[ASRStepAudio2FromRawAlignSDDiarizenAlignVADColumn] = self.asr_stepaudio2_from_raw_align_sd_darizen_align_vad
        return data

    @classmethod
    def static_column_types(cls) -> List[Type[BaseStaticColumn]]:
        """
        返回此动态列包含的静态列类型列表
        """
        return [
            DialectAudioRawColumn,
            ASRStepAudio2FromRawAlignSDDiarizenAlignVADColumn,
        ]

    @classmethod
    def construct_from_dict_data(cls, dict_data: ColumnsDictData) -> Self:
        """
        从列字典数据构造数据对象
        """
        return cls(
            dialect_audio_raw=dict_data[DialectAudioRawColumn],
            asr_stepaudio2_from_raw_align_sd_darizen_align_vad=dict_data[ASRStepAudio2FromRawAlignSDDiarizenAlignVADColumn],
        )


@DialectGroup.register_dynamic_column
class DialectAudioRawAndASRStepAudio2Column(BaseDynamicColumn[AudioRawAndASRStepAudio2ColumnData]):
    """
    包含方言音频原始数据和StepAudio2 ASR结果的动态列
    """
    @classmethod
    def data_kclass(cls) -> Type[AudioRawAndASRStepAudio2ColumnData]:
        """
        返回动态列的数据类
        """
        return AudioRawAndASRStepAudio2ColumnData

    @classmethod
    def column_name(cls) -> str:
        """
        返回列名
        """
        return 'dialect_audio_raw_and_asr_stepaudio2'


# 保持向后兼容性的别名
DialectColumnData = AudioRawAndASRStepAudio2ColumnData
DialectColumn = DialectAudioRawAndASRStepAudio2Column 