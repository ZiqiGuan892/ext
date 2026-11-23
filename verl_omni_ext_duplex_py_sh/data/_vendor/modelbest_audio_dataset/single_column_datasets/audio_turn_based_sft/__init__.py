"""Audio Turn-based SFT Dataset

SFT 数据处理模块：将原始 Record 转换为标准化 StandardData，并生成 Chat 模板。

目录结构：
- shared/: 核心组件（Group, Column, Iterator）
- delivery/: 下游交付 SDK（需要 msgspec，显式导入）
- develop/: 数据生成工具（Record 解析 + 转换）

使用方式：
    # 迭代器方式（推荐，训练用）
    from modelbest_audio_dataset.single_column_datasets.audio_turn_based_sft import (
        AudioTurnBasedSFTGroup,
        AudioTurnBasedSFTToMMConvIterator,
    )
    
    # 通过 usage 配置 System Prompt 和 Ref Audio
    # 示例: "ht_final_system_prompt_hshn_mb,ht_refaudio_ref06,recommended"
    
    # delivery 工具（生产用，需要 msgspec）
    from modelbest_audio_dataset.single_column_datasets.audio_turn_based_sft.delivery import (
        load_standard_data,
        DefaultTemplateStrategy,
    )
"""
from __future__ import annotations

# 导出 shared 的核心组件（只导出外部需要的）
from .shared import (
    AudioTurnBasedSFTGroup,
    AudioTurnBasedSFTColumn,
    AudioTurnBasedSFTColumnData,
    AudioTurnBasedSFTTrainUnit,
    AudioTurnBasedSFTToMMConvIterator,
)

# 注意：delivery 不在此导出，避免强制依赖 msgspec
# 需要时显式导入：from ...audio_turn_based_sft.delivery import load_standard_data

__all__ = [
    "AudioTurnBasedSFTGroup",
    "AudioTurnBasedSFTColumn",
    "AudioTurnBasedSFTColumnData",
    "AudioTurnBasedSFTTrainUnit",
    "AudioTurnBasedSFTToMMConvIterator",
]
