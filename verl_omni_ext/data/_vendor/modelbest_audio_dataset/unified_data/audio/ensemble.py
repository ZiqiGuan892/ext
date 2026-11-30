#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ensemble.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-28
描述: AudioAnnotationEnsemble（音频标注集合）

预留接口，暂未实现。

从 passage_level 提取的 AudioAnnotationEnsemble 数据结构，
用于聚合多种标注（CTC、VAD、Speaker）。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from pydantic import BaseModel


class AudioAnnotationEnsemble(BaseModel):
    """音频标注集合（Ensemble）
    
    聚合多种标注（CTC、VAD、Speaker Diarization）的数据结构。
    
    预留接口，暂未实现。
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("AudioAnnotationEnsemble 暂未实现")

