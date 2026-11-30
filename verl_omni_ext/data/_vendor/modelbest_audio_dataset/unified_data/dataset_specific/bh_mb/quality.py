"""BH-MB 数据集的质量标注

本模块定义 BH-MB 数据集的质量标注 schema 和对外 API。
作为 unified_data 层的一部分，是 export、dataloader 等下游的单一真相源。

数据来源：
    - quality.csv：人工质量评估结果（796 条）
    - 字段：录制切片ID, 质量评级, 评价反馈

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import (
        BHMBQualityMetadata,
        bh_mb_quality,
    )
    
    # 获取某个样本的质量标注
    quality = bh_mb_quality.get("BH-A15-D0615-T2-S0")
    if quality:
        print(quality.quality_label)  # "好" / "中" / "差"
        print(quality.quality_feedback)  # 评价反馈文本
    
    # 检查是否有质量标注
    if bh_mb_quality.has("BH-A15-D0615-T2-S0"):
        ...
    
    # 获取所有样本 ID
    all_uids = bh_mb_quality.list_sample_uids()
    
    # 按质量等级筛选
    good_uids = bh_mb_quality.filter_by_label("好")
    bad_uids = bh_mb_quality.filter_by_label("差")
    
    # 统计
    stats = bh_mb_quality.stats()
    # {"好": 234, "中": 456, "差": 106, "total": 796}
"""

from __future__ import annotations

import csv
from enum import Enum
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel, Field


# ============================================================================
# Schema 定义
# ============================================================================


class QualityLabel(str, Enum):
    """BH-MB 质量评级枚举
    
    继承 str 使得序列化时直接输出中文值（如 "好"），
    而非枚举名（如 "GOOD"）。
    
    使用示例：
        if quality.quality_label == QualityLabel.GOOD:
            ...
        
        good_uids = bh_mb_quality.filter_by_label(QualityLabel.GOOD)
    """
    GOOD = "好"
    NORMAL = "一般"
    BAD = "差"
    
    @property
    def score(self) -> int:
        """质量分数（好=2, 一般=1, 差=0）"""
        return {
            QualityLabel.GOOD: 2,
            QualityLabel.NORMAL: 1,
            QualityLabel.BAD: 0,
        }[self]


# 有效的质量评级值（用于 CSV 加载时验证）
VALID_QUALITY_LABELS = {label.value for label in QualityLabel}


class BHMBQualityMetadata(BaseModel):
    """BH-MB 数据集的质量标注元数据
    
    来源：bh_mb_quality.csv（人工质量评估）
    
    Attributes:
        quality_label: 质量评级（好/一般/差），支持 .score 属性
        quality_feedback: 评价反馈文本（可能为空）
    
    使用示例：
        q = bh_mb_quality.get("BH-A15-D0615-T2-S0")
        if q.quality_label == QualityLabel.GOOD:
            print(q.quality_label.score)  # 2
    """
    quality_label: QualityLabel = Field(
        ..., 
        description="质量评级：好（高质量）、一般（中等）、差（低质量）"
    )
    quality_feedback: str = Field(
        default="", 
        description="评价反馈文本，描述具体问题或优点"
    )


# ============================================================================
# Registry 实现
# ============================================================================

class BHMBQualityRegistry:
    """BH-MB 质量标注 Registry
    
    懒加载设计：首次访问时才加载 CSV 数据。
    单例模式：通过模块级变量 `bh_mb_quality` 访问。
    """
    
    def __init__(self) -> None:
        self._data: dict[str, BHMBQualityMetadata] | None = None
        self._csv_path = Path(__file__).parent / "quality.csv"
    
    @cached_property
    def _loaded_data(self) -> dict[str, BHMBQualityMetadata]:
        """懒加载 CSV 数据"""
        if not self._csv_path.exists():
            raise FileNotFoundError(
                f"BH-MB 质量标注文件不存在: {self._csv_path}\n"
                f"请确保文件已放置在 unified_data/dataset_specific/bh_mb/ 目录下"
            )
        
        data: dict[str, BHMBQualityMetadata] = {}
        skipped_count = 0
        with open(self._csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sample_uid = row["录制切片ID"].strip()
                quality_label = row["质量评级"].strip()
                quality_feedback = row["评价反馈"].strip()
                
                # 跳过无效的质量评级（非标准值）
                if quality_label not in VALID_QUALITY_LABELS:
                    skipped_count += 1
                    continue
                
                data[sample_uid] = BHMBQualityMetadata(
                    quality_label=QualityLabel(quality_label),
                    quality_feedback=quality_feedback,
                )
        
        if skipped_count > 0:
            print(f"⚠️ BH-MB 质量标注：跳过 {skipped_count} 条非标准评级")
        
        return data
    
    # ========================================================================
    # 对外 API
    # ========================================================================
    
    def get(self, sample_uid: str) -> BHMBQualityMetadata | None:
        """获取指定样本的质量标注
        
        Args:
            sample_uid: 样本 ID（如 "BH-A15-D0615-T2-S0"）
        
        Returns:
            BHMBQualityMetadata 对象，如果不存在则返回 None
        """
        return self._loaded_data.get(sample_uid)
    
    def has(self, sample_uid: str) -> bool:
        """检查是否有指定样本的质量标注
        
        Args:
            sample_uid: 样本 ID
        
        Returns:
            是否存在质量标注
        """
        return sample_uid in self._loaded_data
    
    def list_sample_uids(self) -> list[str]:
        """获取所有有质量标注的样本 ID
        
        Returns:
            样本 ID 列表
        """
        return list(self._loaded_data.keys())
    
    def filter_by_label(self, label: QualityLabel) -> list[str]:
        """按质量等级筛选样本
        
        Args:
            label: 质量等级枚举（QualityLabel.GOOD / NORMAL / BAD）
        
        Returns:
            符合条件的样本 ID 列表
        
        示例：
            good_uids = bh_mb_quality.filter_by_label(QualityLabel.GOOD)
        """
        return [
            uid for uid, meta in self._loaded_data.items()
            if meta.quality_label == label
        ]
    
    def stats(self) -> dict[str, int]:
        """获取质量标注统计
        
        Returns:
            统计字典，如 {"好": 275, "一般": 360, "差": 57, "total": 692}
        """
        result: dict[str, int] = {label.value: 0 for label in QualityLabel}
        result["total"] = 0
        for meta in self._loaded_data.values():
            # quality_label 是 QualityLabel 枚举，继承 str，.value 获取字符串值
            result[meta.quality_label.value] += 1
            result["total"] += 1
        return result
    
    def __len__(self) -> int:
        """返回质量标注总数"""
        return len(self._loaded_data)
    
    def __contains__(self, sample_uid: str) -> bool:
        """支持 `if uid in bh_mb_quality:` 语法"""
        return self.has(sample_uid)


# ============================================================================
# 模块级单例
# ============================================================================

bh_mb_quality = BHMBQualityRegistry()

if __name__ == "__main__":
    """BH-MB 质量标注 Registry 单例

    使用示例：
        from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import bh_mb_quality
        
        quality = bh_mb_quality.get("BH-A15-D0615-T2-S0")
        if quality:
            print(quality.quality_label)
    """
    print(bh_mb_quality.get("BH-A15-D0615-T2-S0"))

