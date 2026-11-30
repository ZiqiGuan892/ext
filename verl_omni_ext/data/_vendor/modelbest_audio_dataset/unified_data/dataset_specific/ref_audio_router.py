"""Ref Audio 路由器

根据 sample_uid 自动选择正确的 ref audio 来源。
作为 unified_data 层的一部分，是所有 ref audio 选择逻辑的单一真相源。

支持的数据集：
    - BH-HT: 固定使用 F224 Ref06（所有样本共享）
    - BH-MB: 根据 sample_uid 提取 speaker_id，动态选择

sample_uid 格式约定：
    - BH-HT: BH-D{MMDD}-chat-{N}.{M}（如 BH-D0823-chat-1.18）
    - BH-MB: BH-A{N}-D{MMDD}-T{N}-S{N}（如 BH-A12-D0705-T2-s1-S0）
    - 其他: 不需要 ref audio，返回 None

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.ref_audio_router import (
        get_ref_audio_path,
        get_ref_audio_bytes,
    )
    
    # 根据 sample_uid 获取 ref audio 路径
    path = get_ref_audio_path("BH-A12-D0705-T2-s1-S0")
    # → /user/.../[ref-audio]BH-MB-A12-v1.wav
    
    path = get_ref_audio_path("BH-D0823-chat-1.18")
    # → /user/.../BH-Ref-HT-F224-Ref06_82_U001_话题_3_348s-355s.wav
    
    path = get_ref_audio_path("inst_zh_general_001")
    # → None（不需要 ref audio）
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal


# ============================================================================
# 数据集类型识别
# ============================================================================

DatasetType = Literal["BH-HT", "BH-MB", "OTHER"]


def identify_dataset(sample_uid: str) -> DatasetType:
    """根据 sample_uid 识别数据集类型
    
    Args:
        sample_uid: 样本 ID
    
    Returns:
        数据集类型
    
    识别规则：
        - BH-A{N}-*: BH-MB（以 BH-A 开头，后跟数字）
        - BH-D{MMDD}-*: BH-HT（以 BH-D 开头）
        - 其他: OTHER（不需要 ref audio）
    """
    if sample_uid.startswith("BH-A") and len(sample_uid) > 4 and sample_uid[4:5].isdigit():
        return "BH-MB"
    elif sample_uid.startswith("BH-D"):
        return "BH-HT"
    else:
        return "OTHER"


# ============================================================================
# Ref Audio 路由
# ============================================================================

def get_ref_audio_path(sample_uid: str) -> Path | None:
    """根据 sample_uid 获取 ref audio 路径
    
    Args:
        sample_uid: 样本 ID
    
    Returns:
        ref audio 的绝对路径，不需要时返回 None
    
    Raises:
        FileNotFoundError: 当需要 ref audio 但文件不存在时
    """
    dataset_type = identify_dataset(sample_uid)
    
    if dataset_type == "BH-HT":
        from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
            bh_ht_ref_audio,
        )
        return bh_ht_ref_audio.get_default_path()
    
    elif dataset_type == "BH-MB":
        from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import (
            bh_mb_ref_audio,
        )
        path = bh_mb_ref_audio.get_path(sample_uid)
        if path is None:
            speaker_id = bh_mb_ref_audio.extract_speaker_id(sample_uid)
            raise FileNotFoundError(
                f"BH-MB ref audio 不存在：speaker_id={speaker_id}, sample_uid={sample_uid}"
            )
        return path
    
    else:
        # 其他数据集不需要 ref audio
        return None


def get_ref_audio_bytes(sample_uid: str) -> bytes | None:
    """根据 sample_uid 获取 ref audio 内容
    
    Args:
        sample_uid: 样本 ID
    
    Returns:
        ref audio 的 bytes 内容，不需要时返回 None
    
    Raises:
        FileNotFoundError: 当需要 ref audio 但文件不存在时
    """
    path = get_ref_audio_path(sample_uid)
    
    if path is None:
        return None
    
    return path.read_bytes()

