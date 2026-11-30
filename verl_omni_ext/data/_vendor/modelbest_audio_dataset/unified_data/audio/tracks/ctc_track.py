#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ctc_track.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-28
描述: CTC 轨道和区间（CTCInterval, CTCTrack）

从 passage_level 完整提取，确保 100% 兼容性。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing_extensions import Self
from enum import Enum
from decimal import Decimal
from pydantic import BaseModel, Field, field_validator, model_validator

from modelbest_audio_dataset.unified_data.audio.tracks.base import BaseInterval, BaseTrack
from modelbest_audio_dataset.utils.lang import LangType, detect_lang
from modelbest_audio_dataset.utils.punc import PuncType, all_punc
from modelbest_audio_dataset.utils.string_util import match_prefix_ignore_special_chars


class AnnotationStatus(str, Enum):
    """标注状态"""
    success = "success"
    error = "error"


class CTCInterval(BaseInterval):
    """CTC 时间区间（单个词/字）

    表示 CTC 输出的一个时间区间，包含文本、标点、概率等信息。
    """
    text: str = Field(..., description="单个 ctc 单元的文本（被 strip 过）")
    punc_prefix: str = Field(
        default="", description="单个 ctc 单元的标点前缀（被 strip 过）")
    punc_suffix: str = Field(
        default="", description="单个 ctc 单元的标点后缀（被 strip 过）")
    prob: float = Field(..., description="单个 ctc 单元的模型输出概率")
    status: AnnotationStatus = Field(..., description="状态（success/error）")
    loss: float = Field(..., description="ctc 单元位于原始句子的 asr loss")

    @field_validator("text")
    def validate_text(cls, v: str) -> str:
        """自动 strip text"""
        return v.strip()

    @field_validator("punc_prefix")
    def validate_punc_prefix(cls, v: str) -> str:
        """自动 strip punc_prefix"""
        return v.strip()

    @field_validator("punc_suffix")
    def validate_punc_suffix(cls, v: str) -> str:
        """自动 strip punc_suffix"""
        return v.strip()

    @model_validator(mode="after")
    def check_interval(self) -> Self:
        """验证区间有效性"""
        if self.start > self.end:
            raise ValueError(
                f"Invalid interval: start ({self.start}) > end ({self.end})")
        return self

    @property
    def lang(self) -> LangType:
        """语言类型（自动检测）"""
        return detect_lang(self.text)

    def is_success(self) -> bool:
        """是否标注成功"""
        return self.status == AnnotationStatus.success

    @property
    def punc_text(self) -> str:
        """完整文本（含标点）"""
        return self.punc_prefix + str(self.text) + self.punc_suffix

    def auto_set_prefix_and_suffix(self) -> None:
        """根据 text 自动设置 punc_prefix 和 punc_suffix

        将 text 中的前导和后置标点分离到 punc_prefix/punc_suffix。
        """
        # 处理前导标点
        while self.text and PuncType.analyze(self.text[0]) == PuncType.prefix:
            self.punc_prefix += self.text[0]
            self.text = self.text[1:]

        # 处理后置标点
        while self.text and PuncType.analyze(self.text[-1]) in [PuncType.suffix, PuncType.adjacent]:
            self.punc_suffix += self.text[-1]
            self.text = self.text[:-1]


class CTCTrack(BaseTrack[CTCInterval]):
    """CTC 轨道（多个词/字的序列）

    表示 CTC 输出的完整序列，包含时间对齐的文本。
    """

    @property
    def duration(self) -> Decimal:
        """ctc 单元序列的持续时间（最后一个 interval 的 end）（秒）"""
        if not self.intervals:
            return Decimal(0)
        return self.intervals[-1].end

    @property
    def text(self) -> str:
        """无标点文本（拼接所有 interval.text）"""
        return "".join([interval.text for interval in self.intervals])

    @property
    def text_with_punc(self) -> str:
        """带标点文本（拼接所有 interval.punc_text）"""
        return "".join([interval.punc_text for interval in self.intervals])

    @property
    def text_with_space(self) -> str:
        """无标点文本（用空格分隔）"""
        return " ".join([interval.text for interval in self.intervals])

    def to_text(self, include_punc: bool = True) -> str:
        """智能拼接文本，根据相邻词的语种决定是否加空格
        
        规则：
        - 英文 + 英文 → 加空格（"hello" + "world" → "hello world"）
        - 其他组合 → 不加空格（"hello" + "你好" → "hello你好"）
        
        Args:
            include_punc: 是否包含标点（默认 True）
        
        Returns:
            智能拼接后的文本
        """
        if not self.intervals:
            return ""
        
        parts: list[str] = []
        for i, interval in enumerate(self.intervals):
            # 获取当前词的文本
            text = interval.punc_text if include_punc else interval.text
            
            if i == 0:
                parts.append(text)
            else:
                # 判断是否需要加空格：当前词和前一词都是英文时加空格
                prev_interval = self.intervals[i - 1]
                prev_is_en = prev_interval.lang == LangType.EN
                curr_is_en = interval.lang == LangType.EN
                
                if prev_is_en and curr_is_en:
                    parts.append(" " + text)
                else:
                    parts.append(text)
        
        return "".join(parts)

    def text_in_range(
        self, 
        start: float, 
        end: float, 
        include_punc: bool = True
    ) -> str:
        """获取指定时间范围内的文本，根据相邻词的语种智能拼接
        
        Args:
            start: 开始时间（秒）
            end: 结束时间（秒）
            include_punc: 是否包含标点（默认 True）
        
        Returns:
            智能拼接后的文本（英文词之间加空格，中文直接拼接）
        """
        if not self.intervals:
            return ""
        
        # 筛选在范围内的 intervals（简单的重叠判断）
        filtered: list[CTCInterval] = []
        for interval in self.intervals:
            iv_start = float(interval.start)
            iv_end = float(interval.end)
            # 如果 CTC 区间与目标范围有重叠
            if iv_start < end and iv_end > start:
                filtered.append(interval)
        
        if not filtered:
            return ""
        
        # 智能拼接
        parts: list[str] = []
        for i, interval in enumerate(filtered):
            text = interval.punc_text if include_punc else interval.text
            if not text:
                continue
            
            if not parts:
                parts.append(text)
            else:
                # 判断是否需要加空格：当前词和前一词都是英文时加空格
                prev_interval = filtered[i - 1]
                prev_is_en = prev_interval.lang == LangType.EN
                curr_is_en = interval.lang == LangType.EN
                
                if prev_is_en and curr_is_en:
                    parts.append(" " + text)
                else:
                    parts.append(text)
        
        return "".join(parts).strip()

    def update_punc_text(self, punc_text: str) -> None:
        """为 ctc intervals 添加标点

        该方法将一个带标点的完整文本字符串 (punc_text) 的标点信息，
        精确地分配给组成 CTCTrack 的一系列 CTCInterval 对象。

        算法核心要点:
        1. **内容预校验**:
           - 首先会移除 `self.text` 和 `punc_text` 中的所有标点符号和空格
           - 然后比较两者在忽略大小写的情况下是否相等
           - 如果内容不匹配，则函数会提前返回，避免错误更新

        2. **分块匹配**:
           - 遍历每一个 `CTCInterval`
           - 使用 `match_prefix_ignore_special_chars` 函数，
             在 `punc_text` 的剩余部分中，查找与当前 `interval.text` 相匹配的文本段
           - 这个匹配过程会忽略标点和空格，因此非常鲁棒

        3. **文本更新与内部解析**:
           - 找到匹配的文本块后，该文本块会直接更新 `interval.text` 字段
           - 随后调用 `interval.auto_set_prefix_and_suffix()` 方法
             将前导和后置的标点符号分离出来

        4. **边界标点处理**:
           - 特殊处理了后缀标点（如逗号）可能被粘连到下一个词块开头的情况
           - 如果发现当前 interval 更新后的 text 以一个后缀类标点开头，
             该标点会被正确地转移到前一个 interval 的 `punc_suffix` 中

        Args:
            punc_text: 带标点的完整文本字符串（如 "Hello, world."）
        """
        # 快速检查：如果已经相同，直接返回
        if self.text == punc_text or self.text_with_space == punc_text:
            return

        # Step 1: 内容预校验
        translation = str.maketrans("", "", all_punc + ' ')
        if self.text.translate(translation).lower() != punc_text.translate(translation).lower():
            # 内容不匹配，不更新
            return

        punc_text_lower = punc_text.lower()

        # Step 2-4: 分块匹配 + 文本更新 + 边界标点处理
        next_ctc_idx = 0
        next_text_idx = 0
        while next_ctc_idx < len(self.intervals) and next_text_idx < len(punc_text):
            next_ctc_interval = self.intervals[next_ctc_idx]
            last_ctc_interval = self.intervals[next_ctc_idx -
                                               1] if next_ctc_idx > 0 else None

            remain_text = punc_text[next_text_idx:]
            remain_text_lower = punc_text_lower[next_text_idx:]

            # 分块匹配
            match_length = match_prefix_ignore_special_chars(
                remain_text_lower,
                next_ctc_interval.text.lower(),
                special_chars=all_punc + ' '
            )

            if match_length <= 0:
                raise RuntimeError(
                    f"match_length <= 0, for {remain_text_lower} and {next_ctc_interval.text.lower()}, "
                    "this should not happen, as it should early return"
                )

            # 更新文本
            next_ctc_interval.text = remain_text[:match_length]

            # 边界标点处理：将后缀标点转移到前一个 interval
            if last_ctc_interval is not None:
                while (next_ctc_interval.text and
                       PuncType.analyze(next_ctc_interval.text[0]) == PuncType.suffix):
                    last_ctc_interval.punc_suffix += next_ctc_interval.text[0]
                    next_ctc_interval.text = next_ctc_interval.text[1:]

            # 内部解析：分离标点
            next_ctc_interval.auto_set_prefix_and_suffix()

            next_ctc_idx += 1
            next_text_idx += match_length

    def punctuate_by_silence_gap(
        self,
        min_silence_for_comma: float = 0.3,
        min_silence_for_full_stop: float = 0.8
    ) -> None:
        """根据静音间隔添加标点

        根据 CTC 区间之间的静音长度，自动添加逗号或句号。
        中英文自动选择对应的标点符号。

        Args:
            min_silence_for_comma: 逗号阈值（秒，默认 0.3）
            min_silence_for_full_stop: 句号阈值（秒，默认 0.8）
        """
        if len(self.intervals) < 2:
            return

        # 遍历相邻的 interval 对
        for i in range(len(self.intervals) - 1):
            prev_interval = self.intervals[i]
            next_interval = self.intervals[i + 1]

            # 自动设置标点（确保内部标点已分离）
            prev_interval.auto_set_prefix_and_suffix()
            next_interval.auto_set_prefix_and_suffix()

            # 如果已有后缀标点，跳过
            if prev_interval.punc_suffix:
                continue

            # 计算静音间隔
            gap = next_interval.start - prev_interval.end

            # 根据语言选择标点
            if prev_interval.lang == LangType.ZH:
                comma_char = "，"
                full_char = "。"
            else:
                comma_char = ","
                full_char = "."

            # 根据静音长度添加标点
            comma_threshold = Decimal(str(min_silence_for_comma))
            full_threshold = Decimal(str(min_silence_for_full_stop))

            if gap >= full_threshold:
                prev_interval.punc_suffix += full_char
            elif gap >= comma_threshold:
                prev_interval.punc_suffix += comma_char

    def clip_to_vad(self, vad_intervals: list[tuple[Decimal, Decimal]]) -> None:
        """根据 VAD 区间修正 CTCInterval 的时间边界

        确保每个 CTCInterval 的时间不超过其所在的 VAD 区间。
        这是一个后处理步骤，解决句尾字结束时间过长的问题。

        原因：
        - SenseVoice CTC 输出的每个字只有 start_time（frame_idx）
        - 算法层计算 end_time 时，句尾字延伸到音频片段末尾
        - 但 ASR 句子可能合并了多个 VAD 区间，音频片段 != VAD 区间
        - 正确做法：用 VAD 区间截断，因为字的发声时间是 VAD 区间的子集

        Args:
            vad_intervals: VAD 区间列表 [(start, end), ...]
                          必须是有序的，不重叠的区间

        Example:
            >>> track = CTCTrack(intervals=[...])
            >>> vad_intervals = [(Decimal('0.0'), Decimal('2.5')), 
            ...                  (Decimal('3.0'), Decimal('5.0'))]
            >>> track.clip_to_vad(vad_intervals)
        """
        if not vad_intervals or not self.intervals:
            return

        for interval in self.intervals:
            # 找到包含当前 interval.start 的 VAD 区间
            vad_start = None
            vad_end = None

            for vad_s, vad_e in vad_intervals:
                if vad_s <= interval.start <= vad_e:
                    vad_start = vad_s
                    vad_end = vad_e
                    break

            # 如果找到了对应的 VAD 区间
            if vad_start is not None and vad_end is not None:
                # 限制 end_time 不超过 VAD 区间的结束时间
                interval.end = min(interval.end, vad_end)
                # 限制 start_time 不小于 VAD 区间的开始时间
                interval.start = max(interval.start, vad_start)
                # 确保 start <= end
                interval.start = min(interval.start, interval.end)

    def align_to_vad(self, vad_intervals: list[tuple[Decimal, Decimal]]) -> None:
        """将 CTC intervals 强制对齐到 VAD 区间边界

        确保每个 VAD 区间内的第一个 CTC 的 start 强制对齐到 VAD start，
        最后一个 CTC 的 end 强制对齐到 VAD end。

        对齐逻辑（强制对齐）：
        - 第一个 CTC: start = vad.start（强制对齐，无论原值）
        - 最后一个 CTC: end = vad.end（强制对齐，无论原值）

        设计理由：
        - 解决"句"首 CTC 单元可能不对齐 VAD 边界的问题
        - CTC 对齐结果可能不精确，VAD 检测的边界更准确
        - 强制对齐确保 CTC 时间范围与 VAD 语音活动区间完全一致

        Args:
            vad_intervals: VAD 区间列表 [(start, end), ...]
                          必须是有序的，不重叠的区间

        Example:
            >>> track = CTCTrack(intervals=[...])
            >>> vad_intervals = [(Decimal('0.0'), Decimal('2.5')), 
            ...                  (Decimal('3.0'), Decimal('5.0'))]
            >>> track.align_to_vad(vad_intervals)
            # 第一个 VAD 区间内的第一个 CTC start 会对齐到 0.0
            # 第一个 VAD 区间内的最后一个 CTC end 会对齐到 2.5
        """
        if not vad_intervals or not self.intervals:
            return

        # 将 CTC intervals 分组到各个 VAD 区间
        # 使用字典：{vad_interval_index: [ctc_intervals]}
        vad_groups: dict[int, list[CTCInterval]] = {}

        for interval in self.intervals:
            # 找到包含当前 interval 的 VAD 区间
            for idx, (vad_start, vad_end) in enumerate(vad_intervals):
                # 判断 CTC interval 是否与 VAD 区间有重叠
                if interval.start < vad_end and interval.end > vad_start:
                    if idx not in vad_groups:
                        vad_groups[idx] = []
                    vad_groups[idx].append(interval)
                    break  # 一个 CTC 只分配到一个 VAD 区间

        # 对每个 VAD 区间的 CTC 列表执行强制对齐操作
        for idx, ctc_list in vad_groups.items():
            if not ctc_list:
                continue

            vad_start, vad_end = vad_intervals[idx]

            # 强制对齐：第一个 CTC 的 start 对齐到 VAD start
            first_ctc = ctc_list[0]
            first_ctc.start = vad_start

            # 强制对齐：最后一个 CTC 的 end 对齐到 VAD end
            last_ctc = ctc_list[-1]
            last_ctc.end = vad_end

            # 确保 start <= end（边界情况：单个 CTC 的 VAD 区间）
            first_ctc.start = min(first_ctc.start, first_ctc.end)
            last_ctc.start = min(last_ctc.start, last_ctc.end)
