#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: batch_schema.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-19
描述: 文本对齐相关的数据模型定义

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Optional, Literal, Dict
from typing_extensions import Self
from decimal import Decimal
from pydantic import BaseModel, Field, field_validator, model_validator
import torch

from modelbest_audio_dataset.utils.punc import PuncType, is_punc


class SparseProbMatrix(BaseModel):
    """稀疏概率分布矩阵: frame x token"""
    num: int = Field(..., description="概率分布稀疏矩阵非零元素个数")
    frame_idx_list: List[int] = Field(...,
                                      description="帧索引列表, 表示token在原矩阵中的帧数索引")
    token_str_list: List[Optional[str]
                         ] = Field(..., description="token文本列表, None 表示 BLANK")
    prob_list: List[float] = Field(...,
                                   description="概率列表，表示对应token在对应frame的概率")

    def get_prob_of_token_at_frame(
        self, 
        query_frame_idx: int, 
        query_token_str: str,
        frame_tolerance: int = 1
    ) -> float:
        """获取指定帧和token的概率
        
        Fallback 策略（按顺序尝试）：
        1. 精确 frame + 精确 token
        2. 精确 frame + lowercase token（SenseVoice 词表只有小写英文）
        3. 附近 frame（±tolerance）+ 精确 token
        4. 附近 frame + lowercase token
        
        Args:
            query_frame_idx: 查询的帧索引
            query_token_str: 查询的 token 字符串
            frame_tolerance: 帧偏移容忍度，默认 ±1 帧
        """
        query_lower = query_token_str.lower()
        has_case_diff = query_lower != query_token_str
        
        # 构建搜索范围：先精确 frame，再附近 frame
        frame_search_order = [query_frame_idx]
        for offset in range(1, frame_tolerance + 1):
            frame_search_order.append(query_frame_idx - offset)
            frame_search_order.append(query_frame_idx + offset)
        
        for search_frame in frame_search_order:
            indexes = [i for i, frame_idx in enumerate(
                self.frame_idx_list) if search_frame == frame_idx]
            if len(indexes) == 0:
                continue
            
            # 先尝试精确 token 匹配
            value_probs = []
            for idx in indexes:
                if self.token_str_list[idx] == query_token_str:
                    value_probs.append(self.prob_list[idx])
            if len(value_probs) > 0:
                return sum(value_probs) / len(value_probs)
            
            # 再尝试 lowercase fallback
            if has_case_diff:
                for idx in indexes:
                    if self.token_str_list[idx] == query_lower:
                        value_probs.append(self.prob_list[idx])
                if len(value_probs) > 0:
                    return sum(value_probs) / len(value_probs)
        
        return 0.0

    @classmethod
    def construct_sparse_prob_matrix(cls, log_probs: torch.Tensor, tokenizer, prob_threshold=0.01):
        prob = torch.exp(log_probs)
        prob = prob.masked_fill(
            prob < prob_threshold, 0)
        if prob.ndim != 2:
            raise RuntimeError(f"prob 必须是二维的, got: {prob.ndim}")
        sparse_prob = prob.to_sparse()
        prob_list = sparse_prob.values().tolist()
        # round
        prob_list = [round(v, 3) for v in prob_list]
        frame_idx_list = sparse_prob.indices()[0].tolist()
        token_idx_list = sparse_prob.indices()[1].tolist()
        # None 表示 0 表示 BLANK
        token_str_list = [tokenizer.decode(
            [int(x)]) if x != 0 else None for x in token_idx_list]

        return SparseProbMatrix(
            num=len(prob_list),
            prob_list=prob_list,
            frame_idx_list=frame_idx_list,
            token_str_list=token_str_list
        )

    @model_validator(mode='after')
    def validate_num(self) -> Self:
        num = self.num
        if len(self.frame_idx_list) != num:
            raise ValueError(
                f"非零数量与帧索引数量不一致, {num} != {len(self.frame_idx_list)}")
        if len(self.token_str_list) != num:
            raise ValueError(
                f"非零数量与token文本数量不一致, {num} != {len(self.token_str_list)}")
        if len(self.prob_list) != num:
            raise ValueError(f"非零数量与概率数量不一致, {num} != {len(self.prob_list)}")
        return self


class TokenWithTimeStamp(BaseModel):
    """token 和 对应的时间戳"""
    token: str = Field(..., description="token")
    start_time: Decimal = Field(..., description="开始时间")
    end_time: Decimal = Field(..., description="结束时间")
    frame_idx: int       = Field(0, description="帧索引，默认 0")
    prob: float          = Field(0.0, description="概率，默认 0.0")

class AlignmentMetadata(BaseModel):
    """对齐相关的元数据"""
    n_frames: int = Field(..., description="帧数")
    second_per_frame: Decimal = Field(..., description="每帧对应的时间")
    audio_duration: Decimal = Field(..., description="音频时长")


class ForcedAlignContent(BaseModel):
    """强制对齐结果"""
    result_dict: Dict[int, str] = Field(
        ..., description="forced align 结果, key=frame_idx, value=token_str")

    def get_merged_forced_align_result(self, metadata: AlignmentMetadata) -> List[Optional[str]]:
        """获取合并后的 forced align 结果

        Args:
            metadata: 对齐元数据

        Returns:
            合并后的token列表，None表示该帧没有token
        """
        token_str_list: List[Optional[str]] = [None] * metadata.n_frames
        for frame_idx, token_str in self.result_dict.items():
            if frame_idx < metadata.n_frames:  # 添加索引检查
                token_str_list[frame_idx] = token_str
            else:
                print(
                    f"Warning: frame_idx {frame_idx} >= n_frames {metadata.n_frames}")
        for j in reversed(range(len(token_str_list) - 1)):
            if token_str_list[j] == token_str_list[j + 1]:
                token_str_list[j + 1] = None
        return token_str_list

    def _get_timestamps(self, metadata: AlignmentMetadata) -> List[TokenWithTimeStamp]:
        """获取时间戳 an original version

        Args:
            metadata: 对齐元数据

        Returns:
            时间戳列表
        """
        timestamps: List[TokenWithTimeStamp] = []
        merged_token_str_list = self.get_merged_forced_align_result(metadata)
        for i in range(len(merged_token_str_list)):
            token = merged_token_str_list[i]
            if token is not None:
                timestamps.append(TokenWithTimeStamp(
                    token=token,
                    start_time=i * metadata.second_per_frame,
                    end_time=(i + 1) * metadata.second_per_frame))
        for s1, s2 in zip(timestamps, timestamps[1:]):
            s1.end_time = s2.start_time
        if timestamps:  # 防止空列表
            timestamps[-1].end_time = metadata.audio_duration
            timestamps[0].start_time = Decimal(0)
        return timestamps


class ForcedAlignResult(BaseModel):
    """强制对齐的处理结果"""
    content: Optional[ForcedAlignContent] = Field(
        None, description="如果成功，为强制对齐内容")
    status: Literal["success", "error"] = Field(..., description="是否对齐成功")
    message: Optional[str] = Field(None, description="如果失败，保存错误信息")


class SparseProbContent(BaseModel):
    """稀疏概率分布内容"""
    matrix: SparseProbMatrix = Field(..., description="稀疏概率分布矩阵")


class SparseProbResult(BaseModel):
    """稀疏概率分布的处理结果"""
    content: Optional[SparseProbContent] = Field(
        None, description="如果成功，为概率分布内容")
    status: Literal["success", "error"] = Field(..., description="是否处理成功")
    message: Optional[str] = Field(None, description="如果失败，保存错误信息")


class TextAlignSegmentOutputContent(BaseModel):
    """文本对齐结果内容"""
    forced_align: ForcedAlignResult = Field(..., description="强制对齐结果")
    sparse_prob: SparseProbResult = Field(..., description="稀疏概率分布结果")
    metadata: AlignmentMetadata = Field(..., description="对齐元数据")

    def get_timestamps(self) -> List[TokenWithTimeStamp]:
        """获取时间戳，仅在forced_align成功时可用"""
        sparse_prob_content = self.sparse_prob.content
        forced_align_content = self.forced_align.content
        if sparse_prob_content is None or forced_align_content is None \
            or self.forced_align.status != "success" \
                or self.sparse_prob.status != "success":
            return []

        metadata = self.metadata

        timestamps: List[TokenWithTimeStamp] = []
        merged_token_str_list = forced_align_content.get_merged_forced_align_result(
            metadata)
        for frame_idx in range(len(merged_token_str_list)):
            token = merged_token_str_list[frame_idx]
            if token is not None and \
                    token != '' and \
                    not is_punc(token):  # 跳过标点，标点会自动归于前一个token
                timestamps.append(TokenWithTimeStamp(
                    token=token,
                    start_time=frame_idx * metadata.second_per_frame -
                    Decimal(0.03),  # 通常大多情况，ctc token会晚于实际发音半帧被预测出来
                    end_time=Decimal(0),  # 先随便设置一个
                    frame_idx=frame_idx,
                    prob=sparse_prob_content.matrix.get_prob_of_token_at_frame(
                        frame_idx, token)
                ))

        # 维护时间戳的连续性
        for s1, s2 in zip(timestamps[:-1], timestamps[1:]):
            s1.end_time = min(s2.start_time, s1.start_time + 2)  # 通常最多一个字2s

        if timestamps:  # 防止空列表 处理最后一个和第一个
            timestamps[-1].end_time = min(metadata.audio_duration,
                                          timestamps[-1].start_time + 2)  # 最多一个字2s
            # 第一个不能小于0
            timestamps[0].start_time = max(
                Decimal(0), timestamps[0].start_time)
        return timestamps


class TextAlignSegmentOutput(BaseModel):
    """文本对齐的输出"""
    content: Optional[TextAlignSegmentOutputContent] = Field(
        None, description="如果成功，为对齐内容")
    status: Literal["success", "partial_success", "error", 'input_error'] = Field(
        ..., description="对齐状态")
    message: Optional[str] = Field(None, description="如果失败，保存错误信息")


class TextAlignSegmentInput(BaseModel):
    """文本对齐的输入"""
    audio_bytes: bytes = Field(..., description="声道16khz音频数据")
    text: str = Field(..., description="需要对齐的文本")
