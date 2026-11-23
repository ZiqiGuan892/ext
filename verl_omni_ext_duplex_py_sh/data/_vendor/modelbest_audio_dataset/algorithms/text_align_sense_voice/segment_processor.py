#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: segment_processor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-01-23
创建时间: 15:37:02
描述: 

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import torch
# [data-audio migration - Plan C] torchaudio 顶层 import 在 msadapter 下会崩
# （加载 C++ 原生库 libtorchaudio）。改为惰性代理：import 期零副作用，
# 真正调用 torchaudio 功能时才导入并抛清晰错误。见
# docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md（方案 C）。
from minicpmo_lazy_torchaudio import torchaudio
from typing import List, Dict
from decimal import Decimal

from modelbest_audio_dataset.utils.audio.legacy import get_audio_array
from modelbest_audio_dataset.algorithms.text_align_sense_voice.sense_voice import SenseVoiceSmall
from modelbest_audio_dataset.algorithms.text_align_sense_voice.segment_schema import (
    TextAlignSegmentOutput,
    TextAlignSegmentInput, TextAlignSegmentOutputContent, SparseProbMatrix,
    ForcedAlignResult, ForcedAlignContent, SparseProbResult, SparseProbContent,
    AlignmentMetadata
)
from modelbest_audio_dataset.algorithms.text_align_sense_voice.tokenizer_util import cleanup_unk_token


class TextAlignSegmentProcessor:
    def __init__(self, model_path: str = "examples/text_align/ckpts/SenseVoiceSmall",
                 device: str = "cpu") -> None:
        self.sense_voice: SenseVoiceSmall = SenseVoiceSmall.from_pretrained(
            model=model_path, device=device)
        self.device = device
        self.prob_threshold = 0.01
        self.sample_rate = 16000
        self.frame_shift = 960  # 添加帧移参数

    def __call__(self, align_input: TextAlignSegmentInput) -> TextAlignSegmentOutput:
        try:
            # 1. 音频预处理
            audio_array, input_sr = get_audio_array(
                align_input.audio_bytes, mono=True)
            assert input_sr == self.sample_rate, f"音频采样率应为{self.sample_rate}"

            # get_audio_array 返回 (C, T)，SenseVoice 期望 (B, N)
            try:
                wav = torch.from_numpy(audio_array[0]).unsqueeze(0)
            except TypeError: # 1225 bug fix: expected np.ndarray (got numpy.float32)
                wav = torch.from_numpy(audio_array).unsqueeze(0)
            
            content = self.prepare_alignment(
                wav, [align_input.text], [wav.size(1)])

            return TextAlignSegmentOutput(
                content=content,
                status="success",
                message=None
            )

        except Exception as e:
            return TextAlignSegmentOutput(
                content=None,
                status="error",
                message=str(e)
            )

    @torch.no_grad()
    def prepare_alignment(self, batch_wav: torch.Tensor, batch_text: List[str],
                          batch_length: List[int]) -> TextAlignSegmentOutputContent:
        sense_voice_out = self.sense_voice(batch_wav, self.sample_rate)
        log_probs = sense_voice_out[:, 4:].contiguous()
        ctc_targets = [
            self.sense_voice.tokenizer.encode(t) for t in batch_text
        ]

        content_list: List[TextAlignSegmentOutputContent] = []
        for i in range(batch_wav.size(0)):
            w_wav = (batch_length[i] + self.frame_shift -
                     1) // self.frame_shift  # 使用frame_shift参数
            clean_targets, unk_info = cleanup_unk_token(
                ctc_targets[i], batch_text[i], self.sense_voice.tokenizer)
            log_probs = log_probs[i:i + 1, :w_wav]

            res, _ = torchaudio.functional.forced_align(
                log_probs,
                torch.tensor([clean_targets], dtype=torch.long,
                             device=log_probs.device),
                None,
                None
            )
            forced_align_result_dict: Dict[int, str] = {}
            for frame_idx, token_idx in enumerate(res[0].tolist()):
                if token_idx != 0:
                    forced_align_result_dict[frame_idx] = self.sense_voice.tokenizer.decode([
                        int(token_idx)])

            content_list.append(TextAlignSegmentOutputContent(
                forced_align=ForcedAlignResult(
                    content=ForcedAlignContent(
                        result_dict=forced_align_result_dict
                    ),
                    status="success",
                    message=None
                ),
                sparse_prob=SparseProbResult(
                    content=SparseProbContent(
                        matrix=SparseProbMatrix.construct_sparse_prob_matrix(
                            log_probs[0],
                            self.sense_voice.tokenizer,
                            self.prob_threshold)
                    ),
                    status="success",
                    message=None
                ),
                metadata=AlignmentMetadata(
                    n_frames=len(res[0]),
                    second_per_frame=Decimal(
                        self.frame_shift) / Decimal(self.sample_rate),
                    audio_duration=Decimal(
                        batch_length[i]) / Decimal(self.sample_rate)
                )
            ))
        return content_list[0]
