#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: schema.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-06
创建时间: 23:20:49
描述: 

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


import torch
from typing import List, Optional, Callable, Dict, Union, Literal
from pydantic import BaseModel, Field
from typing import List


class VADInterval(BaseModel):
    start: float = Field(..., description="语音开始时间(s)")
    end: float = Field(..., description="语音结束时间(s)")


class VADContent(BaseModel):
    intervals: List[VADInterval] = Field(..., description="语音片段列表")
    audio_duration: float = Field(..., description="音频总时长(s)")

    @property
    def speech_time(self) -> float:
        return sum(interval.end - interval.start for interval in self.intervals)

    @property
    def speech_time_ratio(self) -> float:
        return self.speech_time / self.audio_duration


class SileroVADConfig(BaseModel):
    """Silero VAD处理器的配置项"""
    onnx: bool = Field(default=True, description="是否使用ONNX模型")
    device: str = Field(default="cuda" if torch.cuda.is_available(
    ) else "cpu", description="计算设备, e.g., 'cpu', 'cuda'")
    threshold: float = Field(default=0.5, description="VAD阈值，值越高越保守")
    sample_rate: int = Field(default=16000, description="音频采样率")
    min_speech_duration_ms: int = Field(
        default=250, description="最短有效语音片段的毫秒数")
    max_speech_duration_s: float = Field(
        default=float('inf'), description="最长语音片段的秒数")
    min_silence_duration_ms: int = Field(
        default=100, description="分割语音的最小静音时长（毫秒）")
    speech_pad_ms: int = Field(default=30, description="在语音片段两端填充的毫秒数")
    return_seconds: bool = Field(default=True, description="是否以秒为单位返回时间戳")
    progress_tracking_callback: Optional[Callable[[float], None]] = Field(
        default=None, description="进度回调函数")
    round_digits: int = Field(default=4, description="返回时间戳秒数时，保留的小数位数")
    speech_probs_round_digits: Optional[int] = Field(
        default=4, description="语音概率值保留的小数位数,用于压缩存储大小。设为None则不进行四舍五入。")


class SileroVADInput(BaseModel):
    """VAD处理器的输入"""
    audio_bytes: bytes = Field(description="原始音频字节流")
    sample_rate: int = Field(default=16000, description="音频采样率")


class SpeechProbsResult(BaseModel):
    """
    保存VAD模型计算的语音概率及相关参数。

    Attributes:
        speech_probs (List[float]): 每个窗口的语音概率列表。
        audio_length_samples (int): (可能经过重采样后)音频的总样本点数。
        step (int): 重采样步长，如果原始采样率是16k的倍数，则>1。
        sampling_rate (int): 用于VAD模型的采样率 (8k或16k)。
        window_size_samples (int): VAD窗口大小(采样点数)。
    """
    speech_probs: List[float]
    audio_length_samples: int
    step: int
    sampling_rate: int
    window_size_samples: int

    def to_vad_content(self, config: "SileroVADConfig") -> VADContent:
        """根据概率计算VAD结果"""
        speech_timestamps = get_speech_timestamps_from_speech_probs(
            self,
            threshold=config.threshold,
            min_speech_duration_ms=config.min_speech_duration_ms,
            max_speech_duration_s=config.max_speech_duration_s,
            min_silence_duration_ms=config.min_silence_duration_ms,
            speech_pad_ms=config.speech_pad_ms,
            return_seconds=True,
            round_digits=config.round_digits
        )

        intervals = [VADInterval(start=ts['start'], end=ts['end'])
                     for ts in speech_timestamps]
        audio_duration = self.audio_length_samples / self.sampling_rate

        return VADContent(intervals=intervals, audio_duration=audio_duration)


class SileroVADOutput(BaseModel):
    """VAD处理器的统一输出格式"""
    vad_content: Optional[VADContent] = None
    speech_probs_result: Optional[SpeechProbsResult] = None
    status: Literal["success", "error"]
    message: Optional[str] = None


def get_speech_timestamps_from_speech_probs(
    speech_probs_result: SpeechProbsResult,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    max_speech_duration_s: float = float('inf'),
    min_silence_duration_ms: int = 100,
    speech_pad_ms: int = 30,
    return_seconds: bool = False,
    neg_threshold: Optional[float] = None,
    round_digits: int = 1,
) -> List[Dict[str, Union[int, float]]]:
    """
    根据语音概率计算语音片段的时间戳。
    这是VAD处理的第二步，逻辑密集，适合在CPU上运行。

    参数:
        speech_probs_result (SpeechProbsResult): 来自 get_speech_probs 的结果。
        threshold (float): 语音判定的概率阈值。
        min_speech_duration_ms (int): 最短有效语音片段的毫秒数。
        max_speech_duration_s (float): 最长语音片段的秒数。
        min_silence_duration_ms (int): 分割语音的最小静音时长（毫秒）。
        speech_pad_ms (int): 在语音片段两端填充的毫秒数。
        return_seconds (bool): 是否以秒为单位返回时间戳。
        neg_threshold (Optional[float]): 非语音判定的概率阈值。
        round_digits (int): 返回秒数时，保留的小数位数。

    返回:
        List[Dict[str, Union[int, float]]]]: 语音片段的时间戳列表。
    """
    speech_probs = speech_probs_result.speech_probs
    sampling_rate = speech_probs_result.sampling_rate
    step = speech_probs_result.step
    audio_length_samples = speech_probs_result.audio_length_samples
    window_size_samples = speech_probs_result.window_size_samples

    min_speech_samples = sampling_rate * min_speech_duration_ms / 1000
    speech_pad_samples = sampling_rate * speech_pad_ms / 1000
    max_speech_samples = sampling_rate * max_speech_duration_s - \
        window_size_samples - 2 * speech_pad_samples
    min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
    min_silence_samples_at_max_speech = sampling_rate * 98 / 1000

    triggered = False
    speeches: List[Dict[str, Union[int, float]]] = []
    current_speech: Dict[str, Union[int, float]] = {}

    if neg_threshold is None:
        neg_threshold = threshold - 0.15
    temp_end = 0  # to save potential segment end (and tolerate some silence)
    # to save potential segment limits in case of maximum segment size reached
    prev_end = next_start = 0

    for i, speech_prob in enumerate(speech_probs):
        if (speech_prob >= threshold) and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = window_size_samples * i

        if (speech_prob >= threshold) and not triggered:
            triggered = True
            current_speech['start'] = window_size_samples * i
            continue

        if triggered and (window_size_samples * i) - current_speech.get('start', 0) > max_speech_samples:
            if prev_end:
                current_speech['end'] = prev_end
                speeches.append(current_speech)
                current_speech = {}
                # previously reached silence (< neg_thres) and is still not speech (< thres)
                if next_start < prev_end:
                    triggered = False
                else:
                    current_speech['start'] = next_start
                prev_end = next_start = temp_end = 0
            else:
                current_speech['end'] = window_size_samples * i
                speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue

        if (speech_prob < neg_threshold) and triggered:
            if not temp_end:
                temp_end = window_size_samples * i
            # condition to avoid cutting in very short silence
            if ((window_size_samples * i) - temp_end) > min_silence_samples_at_max_speech:
                prev_end = temp_end
            if (window_size_samples * i) - temp_end < min_silence_samples:
                continue
            else:
                current_speech['end'] = temp_end
                if (current_speech.get('end', 0) - current_speech.get('start', 0)) > min_speech_samples:
                    speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue

    if current_speech and (audio_length_samples - current_speech.get('start', 0)) > min_speech_samples:
        current_speech['end'] = audio_length_samples
        speeches.append(current_speech)

    for i, speech in enumerate(speeches):
        if i == 0:
            speech['start'] = int(max(0, speech['start'] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i+1]['start'] - speech['end']
            if silence_duration < 2 * speech_pad_samples:
                speech['end'] += int(silence_duration // 2)
                speeches[i+1]['start'] = int(max(0, speeches[i+1]
                                             ['start'] - silence_duration // 2))
            else:
                speech['end'] = int(
                    min(audio_length_samples, speech['end'] + speech_pad_samples))
                speeches[i+1]['start'] = int(max(0, speeches[i+1]
                                             ['start'] - speech_pad_samples))
        else:
            speech['end'] = int(
                min(audio_length_samples, speech['end'] + speech_pad_samples))

    # Cast to a new list with a more general type hint to satisfy mypy
    processed_speeches: List[Dict[str, Union[int, float]]] = speeches

    if return_seconds:
        for speech_dict in processed_speeches:
            speech_dict['start'] = round(
                speech_dict['start'] / sampling_rate, round_digits)
            speech_dict['end'] = round(
                speech_dict['end'] / sampling_rate, round_digits)
    elif step > 1:
        for speech_dict in processed_speeches:
            speech_dict['start'] = int(speech_dict['start']) * step
            speech_dict['end'] = int(speech_dict['end']) * step

    return processed_speeches


class FunasrVADConfig(BaseModel):
    """Funasr VAD处理器的配置项"""
    device: str = Field(default="cuda" if torch.cuda.is_available(
    ) else "cpu", description="计算设备, e.g., 'cpu', 'cuda'")
    model: str = Field(default="fsmn-vad", description="Funasr VAD 模型名称")
    model_revision: str = Field(
        default="v2.0.4", description="Funasr VAD 模型版本")
    round_digits: int = Field(default=3, description="返回秒数时，保留的小数位数")


class FunasrVADOutput(BaseModel):
    """Funasr VAD处理器的统一输出格式"""
    vad_content: Optional[VADContent] = None
    status: Literal["success", "error"]
    message: Optional[str] = None


class IntegratedVADOutput(BaseModel):
    """
    集成VAD处理的统一输出结构。

    属性:
        funasr_output (Optional[FunasrVADOutput]): Funasr VAD处理器的完整输出。
        silero_output (Optional[SileroVADOutput]): Silero VAD处理器的完整输出。
    """
    funasr_output: Optional[FunasrVADOutput] = None
    silero_output: Optional[SileroVADOutput] = None
