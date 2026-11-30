"""数据集特定模块

本目录包含各数据集的特定资源定义和 API。
作为 unified_data 层的一部分，是下游（export、dataloader、pipeline）的单一真相源。

已支持数据集：
- bh_mb: BH-MB 数据集（质量标注、参考音频）
- bh_ht: BH-HT 数据集（参考音频）
- ref_audio_router: 根据 sample_uid 自动选择 ref audio 的路由器

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import (
        bh_mb_quality,
        bh_mb_ref_audio,
    )
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
        bh_ht_ref_audio,
    )
    from modelbest_audio_dataset.unified_data.dataset_specific.ref_audio_router import (
        get_ref_audio_path,
        get_ref_audio_bytes,
        identify_dataset,
    )
"""
from __future__ import annotations

from modelbest_audio_dataset.unified_data.dataset_specific import bh_mb, bh_ht
from modelbest_audio_dataset.unified_data.dataset_specific.ref_audio_router import (
    get_ref_audio_path,
    get_ref_audio_bytes,
    identify_dataset,
    DatasetType,
)

__all__ = [
    "bh_mb",
    "bh_ht",
    # ref_audio_router exports
    "get_ref_audio_path",
    "get_ref_audio_bytes",
    "identify_dataset",
    "DatasetType",
]

