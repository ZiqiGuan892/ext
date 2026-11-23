#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: vad_ctc_track.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-12-27
描述: VAD + CTC 三层结构（VADSegmentWithCTC, VADCTCTrack）

三层结构对应数据流程的本质：
  VAD → 合并某些 VAD → ASR + CTC → 原始 VAD 修复 CTC 时间

层次结构：
  VADCTCTrack（整体）
    └── VADSegmentWithCTC（VAD 区间）
        └── CTCInterval（字级时间戳）

设计参考：
  passage_level/shared/dynamic_columns/audio_with_annotations.py
  - SingleSpeakerSDWithCTCInterval
  - SingleSpeakerSDWithCTCTrack

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing import List, Optional
from decimal import Decimal
from pydantic import Field, field_validator

from modelbest_audio_dataset.unified_data.audio.tracks.base import BaseInterval, BaseTrack
from modelbest_audio_dataset.unified_data.audio.tracks.ctc_track import CTCTrack, CTCInterval
from modelbest_audio_dataset.algorithms.vad.vad_schema import IntegratedVADOutput
from modelbest_audio_dataset.utils.lang import LangType


class VADSegmentWithCTC(BaseInterval):
    """一个 VAD 区间 + 其中的 CTC 词
    
    三层结构的中间层：表示一段语音活动，包含该段内的所有 CTC 词级时间戳。
    
    这是最本质的 turn 单元——一个 VAD 区间就是一个"最小发言单元"。
    
    Attributes:
        start: VAD 区间开始时间（秒）
        end: VAD 区间结束时间（秒）
        ctc_intervals: 该 VAD 区间内的 CTC 词列表（按时间排序）
    """
    ctc_intervals: List[CTCInterval] = Field(
        default_factory=list,
        description="该 VAD 区间内的 CTC 词列表"
    )
    
    @field_validator("ctc_intervals")
    def validate_ctc_intervals(cls, v: List[CTCInterval]) -> List[CTCInterval]:
        """确保 CTC 词按时间排序"""
        v.sort(key=lambda x: x.start)
        return v
    
    @property
    def text(self) -> str:
        """该 VAD 段的文本（无标点，智能拼接）
        
        根据相邻词的语种智能拼接：
        - 英文词之间加空格
        - 中英混合/纯中文不加空格
        """
        if not self.ctc_intervals:
            return ""
        
        result_parts: List[str] = []
        for i, interval in enumerate(self.ctc_intervals):
            if i == 0:
                result_parts.append(interval.text)
            else:
                prev_interval = self.ctc_intervals[i - 1]
                # 智能拼接：两个英文词之间加空格
                if prev_interval.lang == LangType.EN and interval.lang == LangType.EN:
                    result_parts.append(" ")
                result_parts.append(interval.text)
        
        return "".join(result_parts)
    
    @property
    def text_with_punc(self) -> str:
        """该 VAD 段的文本（带标点，智能拼接）
        
        根据相邻词的语种智能拼接。
        """
        if not self.ctc_intervals:
            return ""
        
        result_parts: List[str] = []
        for i, interval in enumerate(self.ctc_intervals):
            if i == 0:
                result_parts.append(interval.punc_text)
            else:
                prev_interval = self.ctc_intervals[i - 1]
                # 智能拼接：两个英文词之间加空格（且前一个词没有后缀标点）
                if (prev_interval.lang == LangType.EN and 
                    interval.lang == LangType.EN and 
                    not prev_interval.punc_suffix):
                    result_parts.append(" ")
                result_parts.append(interval.punc_text)
        
        return "".join(result_parts)
    
    @property
    def word_count(self) -> int:
        """该 VAD 段的词数"""
        return len(self.ctc_intervals)
    
    @property
    def is_empty(self) -> bool:
        """该 VAD 段是否没有 CTC 词"""
        return len(self.ctc_intervals) == 0
    
    def shrink_to_ctc_bounds(self) -> None:
        """收缩 VAD 边界到 CTC 边界
        
        使 VAD 区间的 start/end 与其包含的 CTC 词的实际边界对齐。
        用于修正 VAD 和 CTC 的时间不一致问题。
        """
        if not self.ctc_intervals:
            return
        
        # 左边界：取 VAD.start 和第一个 CTC.start 的较大值
        first_ctc = self.ctc_intervals[0]
        self.start = max(self.start, first_ctc.start)
        first_ctc.start = self.start
        
        # 右边界：取 VAD.end 和最后一个 CTC.end 的较小值
        last_ctc = self.ctc_intervals[-1]
        self.end = min(self.end, last_ctc.end)
        last_ctc.end = self.end


class VADCTCTrack(BaseTrack[VADSegmentWithCTC]):
    """VAD + CTC 三层结构的顶层
    
    三层结构：
      VADCTCTrack（整体）
        └── VADSegmentWithCTC（VAD 区间）
            └── CTCInterval（字级时间戳）
    
    这是描述语音数据的本质结构，对应数据流程：
      VAD → 合并某些 VAD → ASR + CTC → 原始 VAD 修复 CTC 时间
    
    核心优势：
      - 保留 VAD 分段信息（不丢失）
      - 每个 VAD 段内有完整的 CTC 词级时间戳
      - 结构清晰，便于 LLM 理解和处理
    """
    
    @classmethod
    def from_ctc_and_vad(
        cls,
        ctc_track: CTCTrack,
        vad: IntegratedVADOutput,
        use_funasr: bool = True,
    ) -> "VADCTCTrack":
        """从 CTCTrack 和 IntegratedVADOutput 构建三层结构
        
        将 CTC 词分配到对应的 VAD 区间内。
        
        Args:
            ctc_track: CTC 轨道（扁平的词列表）
            vad: 集成 VAD 输出（包含 silero 和 funasr）
            use_funasr: 优先使用 funasr VAD（默认 True，因为 CTC 时间是用 funasr VAD 修复的）
        
        Returns:
            VADCTCTrack: 三层结构
        
        分配规则：
            - CTC 词的中心点在 VAD 区间内，则分配到该区间
            - 如果 CTC 词跨越多个 VAD 区间，分配到重叠比例最大的区间
        
        Note:
            默认 use_funasr=True 是因为 CTC 时间戳是通过 funasr VAD 修复的，
            使用相同的 VAD 源可以确保分段与 CTC 时间对齐。
        """
        # 获取 VAD 区间列表
        if use_funasr and vad.funasr_output:
            vad_intervals = vad.funasr_output.vad_content.intervals
        elif vad.silero_output:
            vad_intervals = vad.funasr_output.vad_content.intervals
        else:
            # 无 VAD 数据，创建一个包含所有 CTC 的单一区间
            if ctc_track.intervals:
                single_segment = VADSegmentWithCTC(
                    start=ctc_track.intervals[0].start,
                    end=ctc_track.intervals[-1].end,
                    ctc_intervals=list(ctc_track.intervals),
                )
                return cls(intervals=[single_segment])
            else:
                return cls(intervals=[])
        
        # 创建 VAD 段，每段初始化为空的 CTC 列表
        segments: List[VADSegmentWithCTC] = []
        for vad_iv in vad_intervals:
            segment = VADSegmentWithCTC(
                start=Decimal(str(vad_iv.start)),
                end=Decimal(str(vad_iv.end)),
                ctc_intervals=[],
            )
            segments.append(segment)
        
        # 将 CTC 词分配到 VAD 段
        for ctc_iv in ctc_track.intervals:
            # 计算 CTC 词的中心点
            ctc_center = (ctc_iv.start + ctc_iv.end) / 2
            
            # 找到包含该中心点的 VAD 段
            assigned = False
            for segment in segments:
                if segment.start <= ctc_center <= segment.end:
                    segment.ctc_intervals.append(ctc_iv)
                    assigned = True
                    break
            
            # 如果中心点不在任何 VAD 段内，找重叠最大的段
            if not assigned:
                best_segment: Optional[VADSegmentWithCTC] = None
                best_overlap = Decimal("0")
                
                for segment in segments:
                    # 计算重叠
                    overlap_start = max(segment.start, ctc_iv.start)
                    overlap_end = min(segment.end, ctc_iv.end)
                    overlap = max(Decimal("0"), overlap_end - overlap_start)
                    
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_segment = segment
                
                if best_segment is not None:
                    best_segment.ctc_intervals.append(ctc_iv)
        
        # 过滤空段（可选：保留空段以保持完整的 VAD 结构）
        # segments = [s for s in segments if s.ctc_intervals]
        
        return cls(intervals=segments)
    
    @property
    def total_text(self) -> str:
        """整个 Track 的文本（无标点）"""
        return " ".join(seg.text for seg in self.intervals if seg.text)
    
    @property
    def total_text_with_punc(self) -> str:
        """整个 Track 的文本（带标点）"""
        return " ".join(seg.text_with_punc for seg in self.intervals if seg.text_with_punc)
    
    @property
    def segment_count(self) -> int:
        """VAD 段数量"""
        return len(self.intervals)
    
    @property
    def total_word_count(self) -> int:
        """总词数"""
        return sum(seg.word_count for seg in self.intervals)
    
    def non_empty_segments(self) -> List[VADSegmentWithCTC]:
        """获取非空的 VAD 段（有 CTC 词的段）"""
        return [seg for seg in self.intervals if not seg.is_empty]
    
    def format_timeline(self, role_prefix: str = "") -> str:
        """格式化为时间线字符串（用于 LLM 输入）
        
        Args:
            role_prefix: 角色前缀（如 "User", "Asst"）
        
        Returns:
            格式化的时间线字符串，每行一个 VAD 段：
            [Role-0] (0.5s-2.3s, 1.8s): 这是第一段文本
            [Role-1] (3.1s-5.2s, 2.1s): 这是第二段文本
        """
        lines: List[str] = []
        for i, seg in enumerate(self.intervals):
            if seg.is_empty:
                continue
            
            start = float(seg.start)
            end = float(seg.end)
            duration = float(seg.duration)
            text = seg.text_with_punc or seg.text
            
            prefix = f"{role_prefix}-{i}" if role_prefix else f"Seg-{i}"
            line = f"[{prefix}] ({start:.1f}s-{end:.1f}s, {duration:.1f}s): {text}"
            lines.append(line)
        
        return "\n".join(lines)

