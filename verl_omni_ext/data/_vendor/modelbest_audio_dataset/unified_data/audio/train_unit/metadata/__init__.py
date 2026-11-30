"""数据集特定的 Metadata 定义（兼容层）

⚠️ 已迁移到 unified_data/dataset_specific/bh_mb/
本模块保留向后兼容导入，新代码请直接使用：

    from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import (
        BHMBQualityMetadata,
        QualityLabel,
        bh_mb_quality,
        bh_mb_ref_audio,
    )
"""
from __future__ import annotations

# 向后兼容：从新位置重新导出
from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import (
    BHMBQualityMetadata,
    QualityLabel,
    bh_mb_quality,
)

__all__ = [
    "BHMBQualityMetadata",
    "QualityLabel",
    "bh_mb_quality",
]

