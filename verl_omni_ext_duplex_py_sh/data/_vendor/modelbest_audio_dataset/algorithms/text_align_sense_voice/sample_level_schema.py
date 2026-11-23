#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: sample_level_schema.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-19
描述: 基于ASR结果的sample级别文本对齐相关的数据模型定义

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Optional, Literal
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self
from decimal import Decimal
from pydub import AudioSegment
from modelbest_audio_dataset.algorithms.text_align_sense_voice.asr_schema import CoreASRContent, CoreASRSentence
from modelbest_audio_dataset.algorithms.text_align_sense_voice.segment_schema import TextAlignSegmentOutput, TokenWithTimeStamp
from modelbest_audio_dataset.utils.text_norm import add_space_before_and_after_chinese, is_chinese_char, add_space_before_and_after_digit


class SampleLevelTextAlignSentence(BaseModel):
    """扩展ASR的句子结果，添加文本对齐信息"""
    # ASR结果
    asr_result: CoreASRSentence = Field(..., description="ASR的原始结果")
    # 文本对齐结果
    align_result: TextAlignSegmentOutput = Field(
        ..., description="文本对齐的完整结果，包含状态和内容")

    @property
    def start(self) -> Decimal:
        return self.asr_result.start

    @property
    def end(self) -> Decimal:
        return self.asr_result.end

    def get_timestamps(self) -> List[TokenWithTimeStamp]:
        sentence_start = self.asr_result.start
        sentence_align_content = self.align_result.content
        if sentence_align_content is None:
            return []

        sentence_timestamps = sentence_align_content.get_timestamps()
        for timestamp in sentence_timestamps:
            timestamp.start_time += sentence_start
            timestamp.end_time += sentence_start

        asr_text = self.asr_result.text

        # 原始的timestamp因为 sensevoice 可能是拆分了单个单词的
        # 根据asr_text 中的单个单词，将 timestamp中 的拆分的token进行合并
        # 例如 asr_text = "I'm a student"
        # timestamps: I m a stu dent
        # 合并后: I'm a student
        updated_timestamps: List[TokenWithTimeStamp] = []
        # Note: This implementation assumes `all_punc` (a string containing all relevant punctuation characters)
        # is defined in the scope. This is used to clean words from `asr_text` for matching against
        # punctuation-free tokens from `sentence_timestamps`.
        # e.g., from modelbest_audio_dataset.algorithms.punc_recover.utils import all_punc
        # If all_punc is not available, the punctuation cleaning step will need adjustment.
        try:
            # Attempt to use all_punc if it's in scope (e.g. imported at module level)
            # This is a common pattern, so try-except for robustness if it's critical path.
            # However, for this specific insertion, we assume it's available or the user will add it.
            from modelbest_audio_dataset.algorithms.punc_recover.utils import all_punc as PUNC_CHARS_STRING
            _all_punc_set = set(PUNC_CHARS_STRING)
        except ImportError:
            # Fallback or raise error if all_punc is essential and not found.
            # For this exercise, we'll assume a basic set if import fails,
            # or the user is expected to ensure all_punc is available.
            # This fallback is just for making the snippet runnable in isolation with common punc.
            # In a real scenario, this dependency should be properly managed.
            # print("Warning: modelbest_audio_dataset.algorithms.punc_recover.utils.all_punc not found. Using default punctuation set.")
            import string
            _all_punc_set = set(
                string.punctuation + "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｢｣､、〃《》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—''‛""„‟…‧﹏.")

        asr_text = add_space_before_and_after_chinese(asr_text)
        asr_text = add_space_before_and_after_digit(asr_text)
        timestamp_cursor = 0
        asr_words_raw = asr_text.split(' ')

        for raw_word in asr_words_raw:
            # Skip empty strings from split (e.g. due to multiple spaces)
            if not raw_word:
                continue

            if timestamp_cursor >= len(sentence_timestamps):
                # No more timestamps left to form this word or subsequent words.
                # print(f"Warning: Ran out of timestamps before processing word: '{raw_word}'")
                break

            if len(raw_word) == 1 and (is_chinese_char(raw_word) or raw_word.isdigit()):
                # 处理中文：假设中文词在 timestamps 中是单个 token，不进行合并
                token_obj = sentence_timestamps[timestamp_cursor]
                # Clean the raw_word by removing all punctuation for matching purposes.
                # This might be necessary if ASR output includes punctuation attached to Chinese chars,
                # while timestamps might not. Adapt based on actual ASR behavior.
                word_for_matching = "".join(
                    c for c in raw_word if c not in _all_punc_set)

                # Clean the token from timestamps similarly, just in case.
                token_for_matching = "".join(
                    c for c in token_obj.token if c not in _all_punc_set)

                if word_for_matching == token_for_matching:
                    # 直接使用原始 raw_word (可能包含标点) 和找到的 token 时间戳
                    chinese_token = TokenWithTimeStamp(
                        token=raw_word,  # 保留原始可能有标点的词
                        start_time=token_obj.start_time,
                        end_time=token_obj.end_time,
                        frame_idx=token_obj.frame_idx,
                        prob=token_obj.prob
                    )
                    updated_timestamps.append(chinese_token)
                    timestamp_cursor += 1
                else:
                    # 无法匹配，可能出现 ASR 文本和 timestamps 对不上的情况
                    # print(f"Warning: Chinese word '{raw_word}' (match form: '{word_for_matching}') "
                    #       f"does not match timestamp token '{token_obj.token}' (match form: '{token_for_matching}') "
                    #       f"at cursor {timestamp_cursor}. Skipping timestamp.")
                    # 跳过这个 timestamp，尝试下一个 ASR 词匹配下一个 timestamp
                    timestamp_cursor += 1
                continue  # 处理完中文，进入下一个 asr_word

            # --- 以下是处理非中文字符的逻辑 ---

            # Clean the raw_word by removing all punctuation for matching purposes.
            # Tokens in sentence_timestamps are assumed to be free of punctuation.
            word_for_matching = "".join(
                c for c in raw_word if c not in _all_punc_set)

            if not word_for_matching:
                # If raw_word consisted only of punctuation (e.g., a comma between words),
                # it won't be found in sentence_timestamps (which filters punctuation).
                # So, we skip such "words".
                continue

            # 这部分逻辑保持不变，用于合并英文单词等
            current_word_sub_tokens: List[TokenWithTimeStamp] = []
            accumulated_sub_token_str = ""
            # Record where we start scanning timestamps for the current word_for_matching
            current_word_start_timestamp_idx = timestamp_cursor
            # This scanner will advance as we consume sub_tokens
            sub_token_scan_idx = current_word_start_timestamp_idx

            while sub_token_scan_idx < len(sentence_timestamps):
                token_obj = sentence_timestamps[sub_token_scan_idx]

                # Check if adding the current token_obj.token helps form word_for_matching
                potential_new_accumulated_str = accumulated_sub_token_str + token_obj.token
                if len(potential_new_accumulated_str) <= len(word_for_matching) and \
                        word_for_matching.startswith(potential_new_accumulated_str):

                    accumulated_sub_token_str = potential_new_accumulated_str
                    current_word_sub_tokens.append(token_obj)
                    sub_token_scan_idx += 1

                    if accumulated_sub_token_str == word_for_matching:
                        break  # Successfully formed the word_for_matching
                else:
                    # This token_obj.token does not fit or makes the accumulated string deviate.
                    break

            if accumulated_sub_token_str == word_for_matching and current_word_sub_tokens:
                # Successfully formed the word_for_matching using one or more sub_tokens.
                first_token = current_word_sub_tokens[0]
                last_token = current_word_sub_tokens[-1]

                # Calculate average probability for the merged token
                valid_probs = [
                    t.prob for t in current_word_sub_tokens]
                avg_prob_decimal = sum(valid_probs) / len(valid_probs)

                merged_token = TokenWithTimeStamp(
                    # Use the original raw_word (which can contain punctuation)
                    token=raw_word,
                    start_time=first_token.start_time,
                    end_time=last_token.end_time,
                    frame_idx=first_token.frame_idx,  # Use frame_idx of the first sub-token
                    prob=avg_prob_decimal
                )
                updated_timestamps.append(merged_token)

                # Advance the main timestamp_cursor past the consumed sub_tokens
                timestamp_cursor = sub_token_scan_idx
            else:
                # Failed to form word_for_matching from raw_word.
                # This indicates a mismatch or an issue with tokenization alignment.
                # print(f"Warning: Could not form word '{raw_word}' (match form: '{word_for_matching}'). "
                #       f"Accumulated: '{accumulated_sub_token_str}'. Started at timestamp index: {current_word_start_timestamp_idx}.")

                # To ensure progress and avoid getting stuck on an unmatchable word/timestamp:
                if sub_token_scan_idx > current_word_start_timestamp_idx:
                    # Some tokens were consumed (current_word_sub_tokens is not empty)
                    # but they didn't complete the word_for_matching.
                    # Advance timestamp_cursor past these consumed tokens.
                    timestamp_cursor = sub_token_scan_idx
                elif timestamp_cursor < len(sentence_timestamps):
                    # No tokens were consumed for this word_for_matching (the very first token_obj didn't fit).
                    # Advance timestamp_cursor by 1 to skip this problematic timestamp for the next ASR word.
                    timestamp_cursor += 1
                # If timestamp_cursor is already at the end of sentence_timestamps,
                # the outer loop's check `if timestamp_cursor >= len(sentence_timestamps):` will handle breaking.

        return updated_timestamps


class ASRMetadata(BaseModel):
    """ASR元数据"""
    language: Optional[str] = Field(None, description="最大概率的语言")
    language_probability: Optional[float] = Field(
        None, description="如果有语言，该语言的概率")
    speech_time: float = Field(..., description="语音时长")


class Metadata(BaseModel):
    """音频元数据"""
    duration: float = Field(..., description="音频总时长(秒)")


class ProcessingState(BaseModel):
    """批处理状态"""
    total_sentences: int = 0
    success_sentences: int = 0
    failed_sentences: int = 0
    forced_align_success: int = 0
    forced_align_failed: int = 0
    sparse_prob_success: int = 0
    sparse_prob_failed: int = 0

    @property
    def all_sentences_success(self) -> bool:
        return (self.failed_sentences == 0 and
                self.sparse_prob_failed == 0 and
                self.forced_align_failed == 0)

    @property
    def all_sentences_failed(self) -> bool:
        return (self.failed_sentences == self.total_sentences)

    @property
    def all_sparse_prob_success(self) -> bool:
        return self.sparse_prob_failed == 0 and self.sparse_prob_success > 0

    @property
    def all_sparse_prob_failed(self) -> bool:
        return self.sparse_prob_success == 0

    @property
    def all_forced_align_success(self) -> bool:
        return self.forced_align_failed == 0 and self.forced_align_success > 0

    @property
    def all_forced_align_failed(self) -> bool:
        return self.forced_align_success == 0


class SampleLevelTextAlignContent(BaseModel):
    """扩展ASR的输出内容，将sentences替换为带对齐信息的版本"""
    sentences: List[SampleLevelTextAlignSentence] = Field(
        ..., description="带对齐信息的句子列表, 需要递增")
    asr_metadata: ASRMetadata = Field(..., description="ASR相关的元数据")
    metadata: Metadata = Field(..., description="音频相关的元数据")

    def get_sample_level_timestamps(self) -> List[TokenWithTimeStamp]:
        timestamps: List[TokenWithTimeStamp] = []
        for sentence in self.sentences:
            timestamps.extend(sentence.get_timestamps())
        return timestamps

    @property
    def processing_state(self) -> ProcessingState:
        state = ProcessingState()
        for sentence in self.sentences:
            state.total_sentences += 1
            content = sentence.align_result.content
            if content is not None:
                state.success_sentences += 1
                if content.forced_align.status == "success" and content.forced_align.content is not None:
                    state.forced_align_success += 1
                else:
                    state.forced_align_failed += 1
                if content.sparse_prob.status == "success" and content.sparse_prob.content is not None:
                    state.sparse_prob_success += 1
                else:
                    state.sparse_prob_failed += 1
            else:
                state.failed_sentences += 1

        return state

    # @model_validator(mode="after")
    # def check_sentences(self) -> Self:
    #     if not self.sentences:
    #         raise ValueError("sentences不能为空")
    #     if not all(s1.end <= s2.start for s1, s2 in zip(self.sentences[:-1], self.sentences[1:])):
    #         raise ValueError(f"sentences需要递增, {self.sentences}")
    #     return self


class SampleLevelTextAlignOutput(BaseModel):
    """扩展ASR的输出，将content替换为带对齐信息的版本"""
    content: Optional[SampleLevelTextAlignContent] = Field(
        None, description="如果成功，为带对齐信息的转录内容")
    status: Literal["success", "error"] = Field(..., description="处理状态")
    message: Optional[str] = Field(None, description="如果失败，保存错误信息")


class SampleLevelTextAlignInput(BaseModel):
    """输入包含音频数据和ASR结果"""
    audio_segment: AudioSegment = Field(..., description="音频数据")
    asr_output: CoreASRContent = Field(..., description="ASR的输出结果")

    class Config:
        arbitrary_types_allowed = True
