#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: audio_with_annotations.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-03
创建时间: 01:40:16
描述: 音频数据集的动态列，包含音频、音频标注、视频路径等。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


from modelbest_audio_dataset.utils.lang import LangType, detect_lang
import json
from enum import Enum
from typing import List, Type, Generic, TypeVar, Literal
from decimal import Decimal
from typing_extensions import Self
from deprecated import deprecated
from pydantic import BaseModel, Field, field_validator, field_serializer
from modelbest_audio_dataset.core.shared import BaseDynamicColumn, BaseDynamicColumnData

from modelbest_audio_dataset.datasets.passage_level.shared.static_columns import (
    BaseStaticColumn, ColumnsDictData,
    AudioRawColumnData, AudioRawColumn,
    AudioProcessedColumnData, AudioDemucsVocalColumn, AudioDemucsOtherColumn,
    ASRWhisperColumnData, ASRWhisperPuncFromRawColumn, ASRWhisperContent,
    SDPyannoteFromVocalColumnData, SDPyannoteFromVocalColumn, PyannoteSDContent,
    ASRParaformerFromVocalAlignASRWhisperColumnData, ASRParaformerFromVocalAlignASRWhisperFromRawColumn,
    ASRParaformerPuncFromVocalAlignASRWhisperFromRawColumn, ASRParaformerContent,
    TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData, TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumn,

)
from modelbest_audio_dataset.datasets.passage_level.shared.dynamic_columns.video import compute_video_path,compute_video_path_thunlp
from modelbest_audio_dataset.algorithms.text_align_sense_voice.sample_level_schema import SampleLevelTextAlignContent
from modelbest_audio_dataset.utils.audio import get_audio_duration, slice_audio_bytes
from intervaltree import Interval, IntervalTree
from modelbest_audio_dataset.utils.interval_tree import get_reverse_intervals, merge_intervals
from modelbest_audio_dataset.utils.string_util import match_prefix_ignore_special_chars
from modelbest_audio_dataset.utils.punc import PuncType, all_punc


def _add_punc_between_ctcs_if_needed(prev_ctc: "CTCInterval",
                                     next_ctc: "CTCInterval",
                                     min_silence_for_comma: float,
                                     min_silence_for_full_stop: float) -> None:
    """若 prev_ctc 与 next_ctc 之间存在足够静音，则为 prev_ctc 添加标点（就地修改）。"""
    # 规整前后缀，确保内部标点被分离出来
    prev_ctc.auto_set_prefix_and_suffix()
    next_ctc.auto_set_prefix_and_suffix()

    if prev_ctc.punc_suffix:
        return

    # Decimal(str(float)) 不会抛出异常，简化代码
    comma_th = Decimal(str(min_silence_for_comma))
    full_th = Decimal(str(min_silence_for_full_stop))

    gap = next_ctc.start - prev_ctc.end

    if prev_ctc.lang == LangType.ZH:
        comma_char = "，"
        full_char = "。"
    else:
        comma_char = ","
        full_char = "."

    if gap >= full_th:
        prev_ctc.punc_suffix += full_char
    elif gap >= comma_th:
        prev_ctc.punc_suffix += comma_char


class BaseInterval(BaseModel):
    start: Decimal = Field(..., description="开始时间")
    end: Decimal = Field(..., description="结束时间")

    @property
    def duration(self) -> Decimal:
        """区间长度"""
        return self.end - self.start


TInterval = TypeVar("TInterval", bound=BaseInterval)


class AnnotationStatus(str, Enum):
    success = "success"
    error = "error"


class BaseTrack(BaseModel, Generic[TInterval]):
    intervals: List[TInterval] = Field(..., description="时间区间列表")

    @field_validator("intervals")
    def validate_intervals(cls, v: List[TInterval]) -> List[TInterval]:
        # 按照start排序
        v.sort(key=lambda x: x.start)
        return v

    def __bool__(self) -> bool:
        return len(self.intervals) > 0

    @property
    def is_empty(self) -> bool:
        return len(self.intervals) == 0

    def intervals_in_range(
        self,
        start: Decimal,
        end: Decimal,
        left_overlap_ratio_threshold: Decimal = Decimal(0.5),
        right_overlap_ratio_threshold: Decimal = Decimal(0.5),
    ) -> List[TInterval]:
        """获取在指定时间范围内的区间 左闭右开

        left_overlap_ratio_threshold(inclusive=True): 某个区间跨越左端点时，若与左端点重叠的比例大于等于该阈值，则认为该区间在范围内
        right_overlap_ratio_threshold(inclusive=False): 某个区间跨越右端点时，若与右端点重叠的比例大于该阈值，则认为该区间在范围内
        """
        def is_interval_in_range(interval: TInterval) -> bool:
            if interval.start >= start and interval.end <= end:
                # 区间完全在范围内
                return True
            if interval.start <= start and interval.end >= end:
                # 区间完全覆盖了范围
                return True
            if interval.start < start and interval.end > start and (start - interval.start) / interval.duration >= left_overlap_ratio_threshold:
                # 区间跨越左端点，且重叠比例大于等于阈值
                return True
            if interval.start < end and interval.end > end and (interval.end - end) / interval.duration > right_overlap_ratio_threshold:
                # 区间跨越右端点，且重叠比例大于阈值
                return True
            return False
        return [interval for interval in self.intervals
                if is_interval_in_range(interval)]


class AudioInterval(BaseInterval):
    audio_bytes: bytes = Field(..., description="音频字节")

    @field_serializer('audio_bytes')
    def serialize_audio_bytes(self, audio_bytes: bytes) -> str:
        """在 model_dump 时，将 audio_bytes 序列化为描述性字符串"""
        return f"<audio bytes with duration {get_audio_duration(audio_bytes)}>"

    def __repr__(self) -> str:
        return f"AudioInterval(start={self.start}, end={self.end}, audio_bytes=<audio bytes with duration {get_audio_duration(self.audio_bytes)}>)"


class AudioTrack(BaseTrack[AudioInterval]):

    def _check_mono_interval(self) -> None:
        if not self.intervals:
            raise ValueError("AudioTrack has no intervals")
        if len(self.intervals) > 1:
            raise ValueError("AudioTrack only supports one interval")
        if self.intervals[0].start != Decimal(0):
            raise ValueError("AudioTrack interval start must be 0")
        # if self.intervals[0].end != Decimal(get_audio_duration(self.intervals[0].audio_bytes)):
        #     raise ValueError(
        #         "AudioTrack interval end must be duration of audio_bytes")

    def get_sliced_bytes(self, start: Decimal, end: Decimal) -> bytes:
        """
        获取指定时间段的音频切片。
        时间是相对于整个音轨的。
        必须是单个区间的AudioTrack
        时间范围必须在音轨的持续时间范围内

        Args:
            start (Decimal): 开始时间（秒）
            end (Decimal): 结束时间（秒）

        Returns:
            bytes: 切片后的音频字节数据
        """
        self._check_mono_interval()

        if self.is_empty:
            raise ValueError("Cannot slice an empty AudioTrack.")

        track_duration = self.duration
        if start < 0 or end > track_duration or start >= end:
            raise ValueError(
                f"Invalid slice range [{start}, {end}] for track with duration {track_duration}")

        return slice_audio_bytes(self.audio_bytes, float(start), float(end))

    @property
    def audio_bytes(self) -> bytes:
        self._check_mono_interval()
        return self.intervals[0].audio_bytes

    @property
    def duration(self) -> Decimal:
        self._check_mono_interval()
        return self.intervals[0].duration

    @classmethod
    def from_audio_raw_column_data(cls, original_data: AudioRawColumnData) -> Self:
        audio_bytes = original_data.audio_bytes
        duration = get_audio_duration(audio_bytes)
        return cls(intervals=[AudioInterval(start=Decimal(0), end=Decimal(duration), audio_bytes=audio_bytes)])

    @classmethod
    def from_audio_processed_column_data(cls, original_data: AudioProcessedColumnData) -> Self:
        if original_data.status != 'success' or original_data.audio_bytes is None:
            return cls(intervals=[])
        audio_bytes = original_data.audio_bytes
        duration = get_audio_duration(audio_bytes)
        return cls(intervals=[AudioInterval(start=Decimal(0), end=Decimal(duration), audio_bytes=audio_bytes)])


class CTCInterval(BaseInterval):
    text: str = Field(..., description="单个ctc单元的文本, 被strip过")
    punc_prefix: str = Field(
        default="", description="单个ctc单元的标点前缀，被strip过")
    punc_suffix: str = Field(
        default="", description="单个ctc单元的标点后缀，被strip过")
    prob: float = Field(..., description="单个ctc单元的模型输出概率")
    status: AnnotationStatus = Field(..., description="状态")
    loss: float = Field(..., description="ctc单元位于原始句子的asr loss")

    @field_validator("text")
    def validate_text(cls, v: str) -> str:
        return v.strip()

    @field_validator("punc_prefix")
    def validate_punc_prefix(cls, v: str) -> str:
        return v.strip()

    @field_validator("punc_suffix")
    def validate_punc_suffix(cls, v: str) -> str:
        return v.strip()

    @property
    def lang(self) -> LangType:
        return detect_lang(self.text)

    def is_success(self) -> bool:
        return self.status == AnnotationStatus.success

    @property
    def punc_text(self) -> str:
        return self.punc_prefix + str(self.text) + self.punc_suffix

    def auto_set_prefix_and_suffix(self) -> None:
        """根据text自动设置punc_prefix和punc_suffix"""
        while self.text and PuncType.analyze(self.text[0]) == PuncType.prefix:
            self.punc_prefix += self.text[0]
            self.text = self.text[1:]
        while self.text and PuncType.analyze(self.text[-1]) in [PuncType.suffix, PuncType.adjacent]:
            self.punc_suffix += self.text[-1]
            self.text = self.text[:-1]


class CTCTrack(BaseTrack[CTCInterval]):
    """ctc 单元序列, 每个单元是一个字或者英文子词，不包含空格"""
    @property
    def duration(self) -> Decimal:
        """ctc 单元序列的持续时间(最后一个interval的end - 第一个interval的start)（秒）"""
        if not self.intervals:
            return Decimal(0)
        return self.intervals[-1].end - self.intervals[0].start

    @property
    @deprecated("use formatted_full_text instead")
    def text(self) -> str:
        return "".join([interval.text for interval in self.intervals])

    @property
    @deprecated("use formatted_full_text instead")
    def text_with_space(self) -> str:
        return " ".join([interval.text for interval in self.intervals])

    @property
    @deprecated("use formatted_full_text instead")
    def punc_text(self) -> str:
        return "".join([interval.punc_text for interval in self.intervals])

    @property
    def formatted_full_text(self) -> str:
        """返回整个ctc的完整文本，是正则后的利于文本训练的版本，是所有intervals的text的拼接，加了标点，并根据lang加空格，
        中文-中文之间不加空格，否则加空格
        """
        if not self.intervals:
            return ""

        all_text = self.intervals[0].punc_text

        for i in range(1, len(self.intervals)):
            prev_interval = self.intervals[i-1]
            curr_interval = self.intervals[i]

            if prev_interval.lang == LangType.ZH and curr_interval.lang == LangType.ZH:
                all_text += curr_interval.punc_text
            else:
                all_text += " " + curr_interval.punc_text

        return all_text

    @property
    def ave_prob(self) -> float:
        """平均ctc概率, 0-1，1表示最可能
        若没有ctc单元，则返回0.0"""
        if len(self.intervals) == 0:
            return 0.0
        return sum([interval.prob for interval in self.intervals]) / len(self.intervals)

    @property
    def ave_loss(self) -> float:
        """平均asr loss, >= 0, 越小越好
        若没有ctc单元，则返回100"""
        if len(self.intervals) == 0:
            return 100
        return sum([interval.loss for interval in self.intervals]) / len(self.intervals)

    def punctuate_by_silence_gap(self, min_silence_for_comma: float, min_silence_for_full_stop: float) -> None:
        """
        基于相邻 CTC 单元之间的静音为整条 CTCTrack 添加标点（就地更新）。

        规则：
        - 若相邻两个 CTC 间隔时间 >= full_stop 阈值，则在前一 CTC 末尾补句号（中英自适应）。
        - 否则若间隔时间 >= comma 阈值，则补逗号（中英自适应）。
        - 若前一 CTC 已存在后缀标点，则不重复添加。
        """
        if not self.intervals or len(self.intervals) < 2:
            return

        for i in range(len(self.intervals) - 1):
            _add_punc_between_ctcs_if_needed(
                self.intervals[i],
                self.intervals[i + 1],
                min_silence_for_comma,
                min_silence_for_full_stop,
            )

    def update_punc_text(self, punc_text: str) -> None:
        """ 为 ctc intervals 添加标点
        该方法将一个带标点的完整文本字符串 (punc_text) 的标点信息，
        精确地分配给组成 CTCTrack 的一系列 CTCInterval 对象。

        算法核心要点:
        1. **内容预校验**:
           - 首先会移除 `self.text` (所有 interval.text 的拼接) 和 `punc_text` 中的所有标点符号和空格，
           - 然后比较两者在忽略大小写的情况下是否相等。如果内容不匹配，则函数会提前返回，避免错误更新。

        2. **分块匹配**:
           - 遍历每一个 `CTCInterval`。对于每个 interval，使用 `match_prefix_ignore_special_chars` 函数，
             在 `punc_text` 的剩余部分中，查找与当前 `interval.text` 相匹配的文本段。
           - 这个匹配过程会忽略标点和空格，因此非常鲁棒，能找到包含标点和不规则空格的对应文本块。

        3. **文本更新与内部解析**:
           - 找到匹配的文本块后（例如，对于 text="hello"，可能匹配到 " `hello`, "），
             该文本块会直接更新 `interval.text` 字段。
           - 随后调用 `interval.auto_set_prefix_and_suffix()` 方法，该方法会解析 `interval.text` 内部，
             将前导和后置的标点符号分离出来，分别存入 `punc_prefix` 和 `punc_suffix` 字段，
             并保持 `interval.text` 字段的纯净。

        4. **边界标点处理**:
           - 特殊处理了后缀标点（如逗号）可能被粘连到下一个词块开头的情况。
           - 如果发现当前 interval 更新后的 text 以一个后缀类标点开头，该标点会被正确地转移到前一个 interval 的 `punc_suffix` 中。
        
        5. **结尾标点处理**:
           - 处理 punc_text 末尾的标点符号（如句号、问号、感叹号等）。
           - 当所有 intervals 都匹配完成后，如果 punc_text 还有剩余的标点符号，
             这些标点会被添加到最后一个 interval 的 `punc_suffix` 字段中。

        通过这种"宏观分块匹配"+"微观内部解析"+"结尾标点处理"的策略，该方法能够健壮地将标点信息完整地赋予时间轴上的每个词元。
        """
        if self.text == punc_text or self.text_with_space == punc_text:
            return

        translation = str.maketrans("", "", all_punc + ' ')
        if self.text.translate(translation).lower() != punc_text.translate(translation).lower():
            # print(
            #     f"skip update punc_text as chars not eq, for {self.text} and {punc_text}")
            return

        punc_text_lower = punc_text.lower()

        # 进行匹配，然后把标点分到某个ctc_unit中
        next_ctc_idx = 0
        next_text_idx = 0
        while next_ctc_idx < len(self.intervals) and next_text_idx < len(punc_text):
            next_ctc_interval = self.intervals[next_ctc_idx]
            last_ctc_interval = self.intervals[next_ctc_idx -
                                               1] if next_ctc_idx > 0 else None
            remain_text = punc_text[next_text_idx:]
            remain_text_lower = punc_text_lower[next_text_idx:]

            match_length = match_prefix_ignore_special_chars(
                remain_text_lower, next_ctc_interval.text.lower(), special_chars=all_punc + ' ')
            if match_length <= 0:
                raise RuntimeError(
                    f"match_length <= 0, for {remain_text_lower} and {next_ctc_interval.text.lower()}, this should not happen, as it should early return")

            next_ctc_interval.text = remain_text[:match_length]
            if last_ctc_interval is not None:
                # 将 后缀标点添加到 last_ctc_interval 上
                while next_ctc_interval.text and PuncType.analyze(next_ctc_interval.text[0]) == PuncType.suffix:
                    last_ctc_interval.punc_suffix += next_ctc_interval.text[0]
                    next_ctc_interval.text = next_ctc_interval.text[1:]
            next_ctc_interval.auto_set_prefix_and_suffix()
            next_ctc_idx += 1
            next_text_idx += match_length
        
        # 处理结尾的标点
        if next_ctc_idx == len(self.intervals) and next_text_idx < len(punc_text):
            remaining_text = punc_text[next_text_idx:]
            if all(char in all_punc + ' ' for char in remaining_text):
                if self.intervals:
                    remaining_puncs = ''.join(char for char in remaining_text if char in all_punc)
                    if remaining_puncs:
                        self.intervals[-1].punc_suffix += remaining_puncs

    def cap_at_duration(self, max_duration: Decimal, tolerance: Decimal = Decimal("0.5")):
        """
        修正最后一个CTC interval的时间戳，确保它不超过给定的max_duration。

        如果最后一个interval的结束时间超过 `max_duration` 但在 `tolerance` 范围之内，
        它的结束时间会被修正为 `max_duration`。如果修正后导致 `start >= end`，
        或者开始时间就已经大于 `max_duration`，则会抛出异常。

        Args:
            max_duration (Decimal): 音频的最大时长。
            tolerance (Decimal): 允许最后一个interval的结束时间超过max_duration的最大容忍度。
                                 如果超过这个容忍度，会抛出ValueError。

        Raises:
            ValueError: 如果最后一个CTC interval的结束时间超出容差，或者其开始时间已经
                        在 `max_duration` 之外，无法修正。
        """
        if not self.intervals:
            return

        last_interval = self.intervals[-1]

        if last_interval.end <= max_duration:
            return

        overrun = last_interval.end - max_duration
        if overrun > tolerance:
            raise ValueError(
                f"Last CTC interval end time {last_interval.end} exceeds max_duration {max_duration} "
                f"by {overrun}, which is more than the tolerance of {tolerance}."
            )

        if last_interval.start >= max_duration:
            raise ValueError(
                f"Last CTC interval start time {last_interval.start} is already "
                f"at or after max_duration {max_duration}. The interval would be empty."
            )

        # 修正时间
        last_interval.end = max_duration

    def limit_each_interval_duration(self, max_interval_duration: Decimal = Decimal("0.4")) -> None:
        """
        将每个 CTCInterval 的 end 限制为 `start + max_interval_duration`（就地更新）。

        假设 intervals 已按时间递增且互不重叠，收缩 end 不会引入重叠。

        参数:
            max_interval_duration (Decimal): 单个 token 最大时长（秒）。默认 0.4。
        """
        for interval in self.intervals:
            cap_end = interval.start + max_interval_duration
            if interval.end > cap_end:
                interval.end = cap_end

    @classmethod
    def from_whisper(
        cls,
        text_align: TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData,
        punc_asr: ASRWhisperColumnData,
    ) -> Self:
        if text_align.status != 'success' or text_align.content is None:
            return cls(intervals=[])
        if punc_asr.status != 'success' or punc_asr.data is None:
            return cls(intervals=[])
        text_align_content: SampleLevelTextAlignContent = text_align.content
        asr_punc_content: ASRWhisperContent = punc_asr.data
        if len(asr_punc_content.sentences) != len(text_align_content.sentences):
            raise ValueError(
                f"asr_punc_content.sentences length {len(asr_punc_content.sentences)} != text_align_content.sentences length {len(text_align_content.sentences)}")
        intervals: List[CTCInterval] = []
        for sentence_ctc, sentence_asr_punc in zip(text_align_content.sentences, asr_punc_content.sentences):
            timestamps = sentence_ctc.get_timestamps()
            sentence_ctc_intervals = [
                CTCInterval(
                    start=timestamp.start_time,
                    end=timestamp.end_time,
                    text=timestamp.token,
                    prob=timestamp.prob,
                    status=AnnotationStatus.success,
                    loss=sentence_asr_punc.loss,
                )
                for timestamp in timestamps
            ]

            # 这里可以调用 update_punc_text 为当前的 sentence_ctc_intervals 添加标点
            # 但需要注意 update_punc_text 是实例方法，需要一个临时的 CTCTrack 对象
            temp_track_for_sentence = cls(intervals=sentence_ctc_intervals)
            temp_track_for_sentence.update_punc_text(sentence_asr_punc.text)
            # 使用更新过标点的intervals
            intervals.extend(temp_track_for_sentence.intervals)

        return cls(intervals=intervals)

    @classmethod
    def from_paraformer(
        cls,
        asr_paraformer: ASRParaformerFromVocalAlignASRWhisperColumnData,
        asr_paraformer_punc: ASRParaformerFromVocalAlignASRWhisperColumnData,
    ) -> Self:
        try:
            if asr_paraformer.status != 'success' or asr_paraformer.data is None:
                return cls(intervals=[])
            if asr_paraformer_punc.status != 'success' or asr_paraformer_punc.data is None:
                return cls(intervals=[])
            asr_paraformer_content: ASRParaformerContent = asr_paraformer.data
            asr_paraformer_punc_content: ASRParaformerContent = asr_paraformer_punc.data

            if asr_paraformer_content.num_sentences != asr_paraformer_punc_content.num_sentences:
                raise ValueError(
                    f"asr_paraformer_content.num_sentences {asr_paraformer_content.num_sentences} != asr_paraformer_punc_content.num_sentences {asr_paraformer_punc_content.num_sentences}")

            intervals: List[CTCInterval] = []
            for sentence_asr_paraformer, sentence_asr_paraformer_punc in zip(asr_paraformer_content.sentences, asr_paraformer_punc_content.sentences):
                units = sentence_asr_paraformer.get_ctc_units()
                sentence_intervals = [
                    CTCInterval(
                        start=unit.start,
                        end=unit.end,
                        text=unit.text,
                        prob=1.0,
                        status=AnnotationStatus.success,
                        loss=sentence_asr_paraformer.loss,
                    )
                    for unit in units
                ]
                temp_sentence_track = cls(intervals=sentence_intervals)
                if sentence_asr_paraformer_punc.text:
                    temp_sentence_track.update_punc_text(
                        sentence_asr_paraformer_punc.text)
                intervals.extend(temp_sentence_track.intervals)
        except Exception:
            return cls(intervals=[])
        return cls(intervals=intervals)

    @staticmethod
    def _split_group_if_needed(group: List[CTCInterval], max_duration: Decimal) -> List[List[CTCInterval]]:
        """
        如果一个group的时间过长，则递归地进行切分。
        切分策略：
        1. 首先尝试在最大的正向静音间隔处进行切分。
        2. 如果组内没有正向的静音间隔（即所有CTC单元紧密相连或重叠），但总时长仍然超过max_duration，
           则会寻找最接近组时长中点的切分位置（在两个CTC单元之间）进行强制切分。
        3. 只有一个CTC单元的组，即使时长超标，也无法切分。
        """
        if not group:
            return []

        group_duration = group[-1].end - group[0].start
        if group_duration <= max_duration:
            return [group]

        if len(group) <= 1:
            # 无法切分仅包含单个interval的group
            return [group]

        # 1. 寻找最大的正向静音间隔
        largest_gap = Decimal("-1.0")
        split_index = -1
        for i in range(len(group) - 1):
            gap = group[i+1].start - group[i].end
            if gap > largest_gap:
                largest_gap = gap
                split_index = i + 1

        # 2. 如果没有找到正向的静音间隔，则进行强制切分
        if largest_gap <= 0:
            # 在最接近中点的位置切分
            midpoint_time = group[0].start + group_duration / 2
            min_dist_to_midpoint = Decimal('inf')
            force_split_index = -1
            for i in range(1, len(group)):
                # 切分点在 i-1 和 i 之间，以 i 的开始时间作为参考
                dist = abs(group[i].start - midpoint_time)
                if dist < min_dist_to_midpoint:
                    min_dist_to_midpoint = dist
                    force_split_index = i
            split_index = force_split_index

        if split_index == -1:
            # 理论上，对于超过一个interval的group，总能找到一个切分点
            return [group]

        left_group = group[:split_index]
        right_group = group[split_index:]

        # 在切分出的两部分上递归进行
        return CTCTrack._split_group_if_needed(left_group, max_duration) + \
            CTCTrack._split_group_if_needed(right_group, max_duration)

    def to_grouped_track(self, max_allow_silence: Decimal, max_group_duration: Decimal) -> "GroupedCTCTrack":
        """将CTC时间间隔分组为更大的片段。

        分组逻辑:
        1. 首先，根据 `max_allow_silence` 参数将CTCInterval进行分组。两个相邻interval之间的间隔小于等于此值的会分到一组。
        2. 接着，对于时长超过 `max_group_duration` 的分组，会递归地在最大的静音间隔处进行切分，直到所有子分组都满足时长限制。

        参数:
            max_allow_silence (Decimal): 组内CTC interval之间允许的最大静音间隔。
            max_group_duration (Decimal): 每个分组的最大时长。

        返回:
            GroupedCTCTrack: 包含分组后CTC interval的轨道。
        """
        obj = self.model_copy(deep=True)
        if not obj.intervals:
            return GroupedCTCTrack(intervals=[])

        # Step 1: Group by max_allow_silence
        initial_groups: List[List[CTCInterval]] = []
        current_group: List[CTCInterval] = [obj.intervals[0]]
        for i in range(1, len(obj.intervals)):
            gap = obj.intervals[i].start - obj.intervals[i-1].end
            if gap > max_allow_silence:
                initial_groups.append(current_group)
                current_group = [obj.intervals[i]]
            else:
                current_group.append(obj.intervals[i])
        initial_groups.append(current_group)

        # Step 2: Split groups that are too long
        final_groups: List[List[CTCInterval]] = []
        for group in initial_groups:
            sub_groups = CTCTrack._split_group_if_needed(
                group, max_group_duration)
            final_groups.extend(sub_groups)

        # Create GroupedCTCIntervals from the final groups
        grouped_intervals = [GroupedCTCInterval.from_intervals(
            g) for g in final_groups if g]

        return GroupedCTCTrack(intervals=grouped_intervals)


class SingleSpeakerSDWithCTCInterval(BaseInterval):
    """一个SD interval 是一个 单人说话的最小单元，其中包含若干ctc单元"""
    ctc_intervals: List[CTCInterval] = Field(..., description="ctc单元列表")

    def shrink(self) -> None:
        """收缩ctc interval，使得ctc interval的开始和结束时间与segment的开始和结束时间重合
        """
        if not self.ctc_intervals:
            return
        self._shrink_left()
        self._shrink_right()

    def _shrink_left(self) -> None:
        ctc_interval = self.ctc_intervals[0]
        max_start = max(ctc_interval.start, self.start)
        self.start, ctc_interval.start = max_start, max_start

    def _shrink_right(self) -> None:
        ctc_interval = self.ctc_intervals[-1]
        min_end = min(ctc_interval.end, self.end)
        self.end, ctc_interval.end = min_end, min_end

    @field_validator("ctc_intervals")
    def validate_ctc_intervals(cls, v: List[CTCInterval]) -> List[CTCInterval]:
        v.sort(key=lambda x: x.start)
        return v

    def punctuate_within_interval_by_silence_gap(self, min_silence_for_comma: float, min_silence_for_full_stop: float) -> None:
        """在本 SD 段内，基于相邻 CTC 单元之间的静音加标点（就地更新）。"""
        if not self.ctc_intervals or len(self.ctc_intervals) < 2:
            return
        # 原地更新：遍历相邻 CTC 对并调用通用逻辑
        for i in range(len(self.ctc_intervals) - 1):
            _add_punc_between_ctcs_if_needed(
                self.ctc_intervals[i],
                self.ctc_intervals[i + 1],
                min_silence_for_comma,
                min_silence_for_full_stop,
            )

    def punctuate_if_gap_before_next(self, next_interval: "SingleSpeakerSDWithCTCInterval", min_silence_for_comma: float, min_silence_for_full_stop: float) -> None:
        """若本段与下一段之间存在足够静音，则在本段最后一个 CTC 后补标点。"""
        if not self.ctc_intervals or not next_interval.ctc_intervals:
            return

        last_ctc = self.ctc_intervals[-1]
        first_next_ctc = next_interval.ctc_intervals[0]
        _add_punc_between_ctcs_if_needed(
            last_ctc,
            first_next_ctc,
            min_silence_for_comma,
            min_silence_for_full_stop,
        )


class SingleSpeakerSDWithCTCTrack(BaseTrack[SingleSpeakerSDWithCTCInterval]):
    speaker_id: int = Field(..., description="说话人id, sd 原始标记的")

    def punctuate_by_silence_gap(self, min_silence_for_comma: float, min_silence_for_full_stop: float) -> None:
        """
        基于静音在 Track 级别为 CTC 添加标点（就地更新）。

        策略：
        1) 段内：对每个 `SingleSpeakerSDWithCTCInterval` 内部按相邻 token 的 gap 加标点；
        2) 段间：对相邻的两个 SD 段，若 `next.first_ctc.start - prev.last_ctc.end` 达到阈值，
           则在 `prev.last_ctc` 末尾补“，/。”（若其 `punc_suffix` 已存在则不修改）。
        """
        if not self.intervals:
            return

        # 1) 段内标点
        for interval in self.intervals:
            interval.punctuate_within_interval_by_silence_gap(
                min_silence_for_comma,
                min_silence_for_full_stop,
            )

        # 2) 段间标点
        for i in range(len(self.intervals) - 1):
            self.intervals[i].punctuate_if_gap_before_next(
                self.intervals[i + 1],
                min_silence_for_comma,
                min_silence_for_full_stop,
            )

    @classmethod
    def construct_tracks_from_pyannote_sd_column_data_and_mix_ctc(cls, sd_data: SDPyannoteFromVocalColumnData, mix_ctc: CTCTrack) -> List[Self]:
        if sd_data.status != 'success' or sd_data.content is None:
            return []
        content: PyannoteSDContent = sd_data.content
        return [cls.construct_track_from_pyannote_sd_column_data_and_mix_ctc(sd_data, speaker_id, mix_ctc) for speaker_id in content.speakers]

    @classmethod
    def construct_track_from_pyannote_sd_column_data_and_mix_ctc(cls, original_data: SDPyannoteFromVocalColumnData, speaker_id: int, mix_ctc: CTCTrack) -> Self:
        """将每个ctc interval匹配到某一个sd的segment上，形成SingleSpeakerSegment
        全局
        """
        if original_data.status != 'success' or original_data.content is None:
            return cls(intervals=[], speaker_id=speaker_id)
        content: PyannoteSDContent = original_data.content
        intervals: List[SingleSpeakerSDWithCTCInterval] = []

        segment_intervals_for_speaker = [Interval(segment.start, segment.end)
                                         for segment in content.segments if segment.speaker == speaker_id]
        segment_intervals_for_speaker.sort(key=lambda x: x.begin)  # 确保按开始时间排序

        # 检查当前说话人的 VAD 区间是否有重叠
        for i in range(len(segment_intervals_for_speaker) - 1):
            if segment_intervals_for_speaker[i].end > segment_intervals_for_speaker[i+1].begin and speaker_id >= 0:
                print(
                    f"Speaker {speaker_id} has overlapping VAD intervals: "
                    f"{segment_intervals_for_speaker[i]} and {segment_intervals_for_speaker[i+1]}. "
                    "Returning empty track for this speaker."
                )
                return cls(intervals=[], speaker_id=speaker_id)

        # 检查 mix_ctc 中的 CTC 区间是否有重叠 (这个检查可能在 mix_ctc 构建时更合适)
        # for i in range(len(mix_ctc.intervals) - 1):
        #     if mix_ctc.intervals[i].end > mix_ctc.intervals[i+1].start:
        #         print(f"mix_ctc has overlapping intervals: {mix_ctc.intervals[i]} and {mix_ctc.intervals[i+1]}. "
        #               "This might affect segment assignment.")
                # return cls(intervals=[]) # 根据策略决定是否在此处中断

        next_segment_interval_idx = 0
        next_ctc_interval_idx = 0

        current_segment_interval: Interval | None = None
        current_segment_ctc_intervals: List[CTCInterval] = []

        while next_segment_interval_idx < len(segment_intervals_for_speaker) and next_ctc_interval_idx < len(mix_ctc.intervals):
            if not current_segment_interval:  # 尝试获取下一个 VAD segment
                current_segment_interval = segment_intervals_for_speaker[next_segment_interval_idx]

            ctc_interval = mix_ctc.intervals[next_ctc_interval_idx]

            if ctc_interval.end <= current_segment_interval.begin:
                # CTC 在当前 VAD segment 左侧，且无重叠，跳过此 CTC
                next_ctc_interval_idx += 1
                continue

            if ctc_interval.start >= current_segment_interval.end:
                # CTC 在当前 VAD segment 右侧，且无重叠
                # 结算当前的 VAD segment (如果其中有 CTCs)
                if current_segment_ctc_intervals:
                    intervals.append(SingleSpeakerSDWithCTCInterval(
                        start=Decimal(str(current_segment_interval.begin)),
                        end=Decimal(str(current_segment_interval.end)),
                        ctc_intervals=current_segment_ctc_intervals,
                    ))
                current_segment_ctc_intervals = []
                next_segment_interval_idx += 1
                current_segment_interval = None  # 标记当前segment已处理完毕
                continue  # 下一轮循环会尝试获取新的segment_interval 或 结束

            # CTC 与当前 VAD segment 有重叠
            # 将 CTC (的深拷贝) 添加到当前 segment 的 CTC 列表中
            current_segment_ctc_intervals.append(
                ctc_interval.model_copy(deep=True))
            next_ctc_interval_idx += 1

        # 处理最后一个 VAD segment (如果循环因 CTCs 耗尽而结束)
        if current_segment_interval and current_segment_ctc_intervals:
            intervals.append(SingleSpeakerSDWithCTCInterval(
                start=Decimal(str(current_segment_interval.begin)),
                end=Decimal(str(current_segment_interval.end)),
                ctc_intervals=current_segment_ctc_intervals,
            ))

        # 收缩所有生成的 SingleSpeakerSDWithCTCInterval 的时间戳
        for interval in intervals:
            interval.shrink()
        return cls(intervals=intervals, speaker_id=speaker_id)


class GroupedCTCInterval(BaseInterval):
    """表示一个由多个连续的CTCInterval组成的单元组。"""
    intervals: List[CTCInterval] = Field(..., description="ctc单元列表")

    @property
    def text(self) -> str:
        return "".join([interval.text for interval in self.intervals])

    @property
    def punc_text(self) -> str:
        return "".join([interval.punc_text for interval in self.intervals])

    @classmethod
    def from_intervals(cls, intervals: List[CTCInterval]) -> Self:
        if not intervals:
            raise ValueError(
                "Cannot create GroupedCTCInterval from an empty list of intervals.")
        return cls(
            start=intervals[0].start,
            end=intervals[-1].end,
            intervals=intervals
        )


class GroupedCTCTrack(BaseTrack[GroupedCTCInterval]):
    """表示由多个GroupedCTCInterval组成的序列。"""

    def delete_last_group(self) -> None:
        """删除最后一个分组。"""
        if self.intervals:
            self.intervals.pop()

    def to_ctc_track(self) -> "CTCTrack":
        """将分组后的轨道转换回扁平的CTC轨道。"""
        all_ctc_intervals: List[CTCInterval] = []
        obj = self.model_copy(deep=True)
        for group in obj.intervals:
            all_ctc_intervals.extend(group.intervals)
        return CTCTrack(intervals=all_ctc_intervals)


class VADInterval(BaseInterval):
    active: bool = Field(..., description="true表示说话, false表示静音")
    status: AnnotationStatus = Field(..., description="状态")


class VADTrack(BaseTrack[VADInterval]):
    duration: Decimal = Field(..., description="总持续时间")

    @classmethod
    def from_pyannote_vad_column_data(cls, duration: Decimal, original_data: SDPyannoteFromVocalColumnData) -> Self:
        if original_data.status != 'success' or original_data.content is None:
            return cls(intervals=[VADInterval(start=Decimal(0), end=duration, active=False, status=AnnotationStatus.error)], duration=duration)

        content: PyannoteSDContent = original_data.content
        # 注意：这里的 segments 可能包含所有说话人的，需要先合并所有说话人的活动区间
        all_speaker_active_intervals = [Interval(segment.start, segment.end)
                                        for segment in content.segments]

        # 合并所有说话人的活动区间，得到整体的语音活动区间
        merged_active_intervals = merge_intervals(all_speaker_active_intervals)

        # 计算静音区间
        silence_intervals = get_reverse_intervals(
            Interval(Decimal(0), duration), merged_active_intervals)

        vad_intervals: List[VADInterval] = []
        for interval in merged_active_intervals:
            vad_intervals.append(VADInterval(
                start=Decimal(str(interval.begin)),
                end=Decimal(str(interval.end)),
                active=True,
                status=AnnotationStatus.success,
            ))
        for interval in silence_intervals:
            vad_intervals.append(VADInterval(
                start=Decimal(str(interval.begin)),
                end=Decimal(str(interval.end)),
                active=False,
                status=AnnotationStatus.success,
            ))
        # 确保vad_intervals按开始时间排序
        vad_intervals.sort(key=lambda x: x.start)
        return cls(intervals=vad_intervals, duration=duration)


class AudioAnnotationEnsemble(BaseModel):
    audio_raw: AudioTrack
    audio_vocal: AudioTrack
    audio_non_vocal: AudioTrack
    speaker_tracks_whisper: List[SingleSpeakerSDWithCTCTrack]
    speaker_tracks_paraformer: List[SingleSpeakerSDWithCTCTrack]
    mix_ctc_whisper: CTCTrack
    mix_ctc_paraformer: CTCTrack
    language_by_whisper: LangType


class AssistantTrack(BaseModel):
    # speaker_id: Literal["assistant"]
    audio_track: AudioTrack
    ctc_track: SingleSpeakerSDWithCTCTrack


class AudioAnnotationEnsemble_mkv(BaseModel):
    audio_track_wo_ai: AudioTrack  # 纯Audio， 是除了AI以外的所有轨道的mix
    all_track_of_ai: AssistantTrack  # AI轨道音频 和 时间戳
    video_path: str = Field("", description="视频文件路径")
    video_start_time: float = Field(0.0, description="视频开始时间")
    video_end_time: float = Field(0.0, description="视频结束时间")
    video_duration: float = Field(0.0, description="视频总时长")


class AudioWithAnnotationsColumnData(BaseDynamicColumnData):
    audio_raw: AudioRawColumnData
    audio_vocal: AudioProcessedColumnData
    audio_non_vocal: AudioProcessedColumnData
    asr_whisper_punc_from_raw: ASRWhisperColumnData
    asr_paraformer_from_vocal_align_whisper_from_raw: ASRParaformerFromVocalAlignASRWhisperColumnData
    asr_paraformer_punc_from_vocal_align_whisper_from_raw: ASRParaformerFromVocalAlignASRWhisperColumnData
    pyannote_sd: SDPyannoteFromVocalColumnData
    text_align_sense_voice_from_asr_whisper_from_raw_and_vocal: TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData
    ensemble: AudioAnnotationEnsemble | None

    def video_path(self, dataset_name: str) -> tuple[str, float] | None:
        """返回 (video_path, offset) 元组，None 表示没有 video
        offset: 视频起始偏置（秒），用于从长视频中提取特定片段
        注意：只有 youtube 数据集允许 offset 不为 0
        """
        try:
            path, offset = compute_video_path_thunlp(self.audio_raw.wav_file_path)
            # 只有 youtube 数据集允许 offset 不为 0
            if offset != 0.0 and 'youtube' not in dataset_name.lower():
                raise ValueError(f"数据集 '{dataset_name}' 不允许 video offset 不为 0，当前 offset={offset}")
            return path, offset
        except Exception as e:
            # print(f"Error computing video path: {e}")  # 添加日志
            return None

    @property
    def non_audio_json_str(self) -> str:
        data = {
            'asr_whisper_punc_from_raw': self.asr_whisper_punc_from_raw.model_dump(mode='json'),
            'asr_paraformer_from_vocal_align_whisper_from_raw': self.asr_paraformer_from_vocal_align_whisper_from_raw.model_dump(mode='json'),
            'asr_paraformer_punc_from_vocal_align_whisper_from_raw': self.asr_paraformer_punc_from_vocal_align_whisper_from_raw.model_dump(mode='json'),
            'pyannote_sd': self.pyannote_sd.model_dump(mode='json'),
            'text_align_sense_voice_from_asr_whisper_from_raw_and_vocal': self.text_align_sense_voice_from_asr_whisper_from_raw_and_vocal.model_dump(mode='json'),
        }
        return json.dumps(data, ensure_ascii=False)

    def to_column_dict_data(self) -> ColumnsDictData:
        data = ColumnsDictData()
        data[AudioRawColumn] = self.audio_raw
        data[AudioDemucsVocalColumn] = self.audio_vocal
        data[AudioDemucsOtherColumn] = self.audio_non_vocal
        data[ASRWhisperPuncFromRawColumn] = self.asr_whisper_punc_from_raw
        data[ASRParaformerFromVocalAlignASRWhisperFromRawColumn] = self.asr_paraformer_from_vocal_align_whisper_from_raw
        data[ASRParaformerPuncFromVocalAlignASRWhisperFromRawColumn] = self.asr_paraformer_punc_from_vocal_align_whisper_from_raw
        data[SDPyannoteFromVocalColumn] = self.pyannote_sd
        data[TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumn] = self.text_align_sense_voice_from_asr_whisper_from_raw_and_vocal
        return data

    @classmethod
    def static_column_types(cls) -> List[Type[BaseStaticColumn]]:
        return [
            AudioRawColumn,
            AudioDemucsVocalColumn,
            AudioDemucsOtherColumn,
            ASRWhisperPuncFromRawColumn,
            ASRParaformerFromVocalAlignASRWhisperFromRawColumn,
            ASRParaformerPuncFromVocalAlignASRWhisperFromRawColumn,
            SDPyannoteFromVocalColumn,
            TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumn,
        ]

    @classmethod
    def construct_from_dict_data(cls, dict_data: ColumnsDictData) -> Self:
        # TODO
        audio_raw = dict_data[AudioRawColumn]
        audio_vocal = dict_data[AudioDemucsVocalColumn]
        audio_non_vocal = dict_data[AudioDemucsOtherColumn]
        asr_whisper_punc_from_raw = dict_data[ASRWhisperPuncFromRawColumn]
        asr_paraformer_from_vocal_align_whisper_from_raw = dict_data[
            ASRParaformerFromVocalAlignASRWhisperFromRawColumn]
        asr_paraformer_punc_from_vocal_align_whisper_from_raw = dict_data[
            ASRParaformerPuncFromVocalAlignASRWhisperFromRawColumn]
        pyannote_sd = dict_data[SDPyannoteFromVocalColumn]
        text_align_sense_voice_from_asr_whisper_from_raw_and_vocal = dict_data[
            TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumn]

        # 传递 punc_asr 参数
        mix_ctc_whisper = CTCTrack.from_whisper(
            text_align=text_align_sense_voice_from_asr_whisper_from_raw_and_vocal,
            punc_asr=asr_whisper_punc_from_raw  # 添加了缺失的参数
        )
        mix_ctc_paraformer = CTCTrack.from_paraformer(
            asr_paraformer=asr_paraformer_from_vocal_align_whisper_from_raw,
            asr_paraformer_punc=asr_paraformer_punc_from_vocal_align_whisper_from_raw,
        )
        speaker_tracks_whisper = SingleSpeakerSDWithCTCTrack.construct_tracks_from_pyannote_sd_column_data_and_mix_ctc(
            pyannote_sd, mix_ctc_whisper)
        speaker_tracks_paraformer = SingleSpeakerSDWithCTCTrack.construct_tracks_from_pyannote_sd_column_data_and_mix_ctc(
            pyannote_sd, mix_ctc_paraformer)

        ensemble = AudioAnnotationEnsemble(
            audio_raw=AudioTrack.from_audio_raw_column_data(audio_raw),
            audio_vocal=AudioTrack.from_audio_processed_column_data(
                audio_vocal),
            audio_non_vocal=AudioTrack.from_audio_processed_column_data(
                audio_non_vocal),
            speaker_tracks_whisper=speaker_tracks_whisper,
            speaker_tracks_paraformer=speaker_tracks_paraformer,
            mix_ctc_whisper=mix_ctc_whisper,
            mix_ctc_paraformer=mix_ctc_paraformer,
            language_by_whisper=asr_whisper_punc_from_raw.language_by_whisper,
        )
        return cls(
            audio_raw=audio_raw,
            audio_vocal=audio_vocal,
            audio_non_vocal=audio_non_vocal,
            asr_whisper_punc_from_raw=asr_whisper_punc_from_raw,
            asr_paraformer_from_vocal_align_whisper_from_raw=asr_paraformer_from_vocal_align_whisper_from_raw,
            asr_paraformer_punc_from_vocal_align_whisper_from_raw=asr_paraformer_punc_from_vocal_align_whisper_from_raw,
            pyannote_sd=pyannote_sd,
            text_align_sense_voice_from_asr_whisper_from_raw_and_vocal=text_align_sense_voice_from_asr_whisper_from_raw_and_vocal,
            ensemble=ensemble,
        )


class AudioWithAnnotationsColumn(BaseDynamicColumn[AudioWithAnnotationsColumnData]):
    @classmethod
    def data_kclass(cls) -> Type[AudioWithAnnotationsColumnData]:
        return AudioWithAnnotationsColumnData

    @classmethod
    def column_name(cls) -> str:
        return 'audio_with_annotations'

class AudioWithAnnotationsForConvColumnData(BaseDynamicColumnData):
    audio_raw: AudioRawColumnData
    audio_vocal: AudioProcessedColumnData
    audio_non_vocal: AudioProcessedColumnData
    asr_whisper_punc_from_raw: ASRWhisperColumnData
    asr_paraformer_from_vocal_align_whisper_from_raw: ASRParaformerFromVocalAlignASRWhisperColumnData
    asr_paraformer_punc_from_vocal_align_whisper_from_raw: ASRParaformerFromVocalAlignASRWhisperColumnData
    pyannote_sd: SDPyannoteFromVocalColumnData
    text_align_sense_voice_from_asr_whisper_from_raw_and_vocal: TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumnData
    ensemble: AudioAnnotationEnsemble | None

    def video_path(self, dataset_name: str) -> tuple[str, float] | None:
        """返回 (video_path, offset) 元组，None 表示没有 video
        offset: 视频起始偏置（秒），用于从长视频中提取特定片段
        注意：只有 youtube 数据集允许 offset 不为 0
        """
        try:
            path, offset = compute_video_path_thunlp(self.audio_raw.wav_file_path)
            # 只有 youtube 数据集允许 offset 不为 0
            if offset != 0.0 and 'youtube' not in dataset_name.lower():
                raise ValueError(f"数据集 '{dataset_name}' 不允许 video offset 不为 0，当前 offset={offset}")
            return path, offset
        except Exception as e:
            # print(f"Error computing video path: {e}")  # 添加日志
            return None

    @property
    def non_audio_json_str(self) -> str:
        data = {
            'asr_whisper_punc_from_raw': self.asr_whisper_punc_from_raw.model_dump(mode='json'),
            'asr_paraformer_from_vocal_align_whisper_from_raw': self.asr_paraformer_from_vocal_align_whisper_from_raw.model_dump(mode='json'),
            'asr_paraformer_punc_from_vocal_align_whisper_from_raw': self.asr_paraformer_punc_from_vocal_align_whisper_from_raw.model_dump(mode='json'),
            'pyannote_sd': self.pyannote_sd.model_dump(mode='json'),
            'text_align_sense_voice_from_asr_whisper_from_raw_and_vocal': self.text_align_sense_voice_from_asr_whisper_from_raw_and_vocal.model_dump(mode='json'),
        }
        return json.dumps(data, ensure_ascii=False)

    def to_column_dict_data(self) -> ColumnsDictData:
        data = ColumnsDictData()
        data[AudioRawColumn] = self.audio_raw
        data[AudioDemucsVocalColumn] = self.audio_vocal
        data[AudioDemucsOtherColumn] = self.audio_non_vocal
        data[ASRWhisperPuncFromRawColumn] = self.asr_whisper_punc_from_raw
        data[ASRParaformerFromVocalAlignASRWhisperFromRawColumn] = self.asr_paraformer_from_vocal_align_whisper_from_raw
        data[ASRParaformerPuncFromVocalAlignASRWhisperFromRawColumn] = self.asr_paraformer_punc_from_vocal_align_whisper_from_raw
        data[SDPyannoteFromVocalColumn] = self.pyannote_sd
        data[TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumn] = self.text_align_sense_voice_from_asr_whisper_from_raw_and_vocal
        return data

    @classmethod
    def static_column_types(cls) -> List[Type[BaseStaticColumn]]:
        return [
            AudioRawColumn,
            AudioDemucsVocalColumn,
            AudioDemucsOtherColumn,
            ASRWhisperPuncFromRawColumn,
            ASRParaformerFromVocalAlignASRWhisperFromRawColumn,
            ASRParaformerPuncFromVocalAlignASRWhisperFromRawColumn,
            SDPyannoteFromVocalColumn,
            TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumn,
        ]

    @classmethod
    def construct_from_dict_data(cls, dict_data: ColumnsDictData) -> Self:
        # TODO
        audio_raw = dict_data[AudioRawColumn]
        audio_vocal = dict_data[AudioDemucsVocalColumn]
        audio_non_vocal = dict_data[AudioDemucsOtherColumn]
        asr_whisper_punc_from_raw = dict_data[ASRWhisperPuncFromRawColumn]
        asr_paraformer_from_vocal_align_whisper_from_raw = dict_data[
            ASRParaformerFromVocalAlignASRWhisperFromRawColumn]
        asr_paraformer_punc_from_vocal_align_whisper_from_raw = dict_data[
            ASRParaformerPuncFromVocalAlignASRWhisperFromRawColumn]
        pyannote_sd = dict_data[SDPyannoteFromVocalColumn]
        text_align_sense_voice_from_asr_whisper_from_raw_and_vocal = dict_data[
            TextAlignSenseVoiceFromASRWhisperFromRawAndVocalColumn]
        if pyannote_sd.content is not None:
            # pyannote_sd.content.flatten_segments(print_info=False)
            pyannote_sd.content.merge_adjacent_segments(max_gap=3.0, print_info=False)
            pyannote_sd.content.mark_low_duration_speakers_as_dirty(threshold_ratio=0.1, print_info=False)
            pyannote_sd.content.mark_short_segments_as_negative(min_duration=0.5, print_info=False)
            pyannote_sd.content.merge_adjacent_segments(max_gap=1.0, print_info=False)
        # 传递 punc_asr 参数
        mix_ctc_whisper = CTCTrack.from_whisper(
            text_align=text_align_sense_voice_from_asr_whisper_from_raw_and_vocal,
            punc_asr=asr_whisper_punc_from_raw  # 添加了缺失的参数
        )
        mix_ctc_paraformer = CTCTrack.from_paraformer(
            asr_paraformer=asr_paraformer_from_vocal_align_whisper_from_raw,
            asr_paraformer_punc=asr_paraformer_punc_from_vocal_align_whisper_from_raw,
        )
        speaker_tracks_whisper = SingleSpeakerSDWithCTCTrack.construct_tracks_from_pyannote_sd_column_data_and_mix_ctc(
            pyannote_sd, mix_ctc_whisper)
        speaker_tracks_paraformer = SingleSpeakerSDWithCTCTrack.construct_tracks_from_pyannote_sd_column_data_and_mix_ctc(
            pyannote_sd, mix_ctc_paraformer)

        ensemble = AudioAnnotationEnsemble(
            audio_raw=AudioTrack.from_audio_raw_column_data(audio_raw),
            audio_vocal=AudioTrack.from_audio_processed_column_data(
                audio_vocal),
            audio_non_vocal=AudioTrack.from_audio_processed_column_data(
                audio_non_vocal),
            speaker_tracks_whisper=speaker_tracks_whisper,
            speaker_tracks_paraformer=speaker_tracks_paraformer,
            mix_ctc_whisper=mix_ctc_whisper,
            mix_ctc_paraformer=mix_ctc_paraformer,
            language_by_whisper=asr_whisper_punc_from_raw.data.language
        )
        return cls(
            audio_raw=audio_raw,
            audio_vocal=audio_vocal,
            audio_non_vocal=audio_non_vocal,
            asr_whisper_punc_from_raw=asr_whisper_punc_from_raw,
            asr_paraformer_from_vocal_align_whisper_from_raw=asr_paraformer_from_vocal_align_whisper_from_raw,
            asr_paraformer_punc_from_vocal_align_whisper_from_raw=asr_paraformer_punc_from_vocal_align_whisper_from_raw,
            pyannote_sd=pyannote_sd,
            text_align_sense_voice_from_asr_whisper_from_raw_and_vocal=text_align_sense_voice_from_asr_whisper_from_raw_and_vocal,
            ensemble=ensemble,
        )


class AudioWithAnnotationsForConvColumn(BaseDynamicColumn):
    @classmethod
    def data_kclass(cls) -> Type[BaseDynamicColumnData]:
        return AudioWithAnnotationsForConvColumnData

    @classmethod
    def column_name(cls) -> str:
        return 'audio_with_annotations_for_conv'