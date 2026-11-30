"""BH-MB 数据集特定模块

BH-MB 数据集的资源定义和 API：
- quality: 质量标注（好/一般/差）
- ref_audio: 参考音频路径管理
- character_prompt: 助手人物画像（原始属性）
- system_prompt: System Prompt（三版随机选择）

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import (
        # 质量标注
        bh_mb_quality,
        BHMBQualityMetadata,
        QualityLabel,
        # 参考音频
        bh_mb_ref_audio,
        # 人物画像（原始属性）
        bh_mb_character,
        BHMBCharacterPrompt,
        # System Prompt（三版随机选择）
        bh_mb_system_prompt,
    )
    
    # 获取质量标注
    q = bh_mb_quality.get("BH-A12-D0705-T2-s1-S0")
    if q and q.quality_label == QualityLabel.GOOD:
        print("高质量样本")
    
    # 获取 ref audio 路径
    path = bh_mb_ref_audio.get_path("BH-A12-D0705-T2-s1-S0")
    
    # 获取人物画像（原始属性）
    char = bh_mb_character.get("A12")
    if char:
        print(char.persona)  # "热情开朗的好哥们"
    
    # 获取 System Prompt（随机选择短/中/长版，概率 20/30/50）
    prompt = bh_mb_system_prompt.get_random("A12")
"""
from __future__ import annotations

from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb.quality import (
    bh_mb_quality,
    BHMBQualityMetadata,
    BHMBQualityRegistry,
    QualityLabel,
    VALID_QUALITY_LABELS,
)
from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb.ref_audio import (
    bh_mb_ref_audio,
    BHMBRefAudioRegistry,
    REF_AUDIO_DIR,
    CURRENT_VERSION,
)
from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb.character_prompt import (
    bh_mb_character,
    BHMBCharacterPrompt,
    BHMBCharacterPromptRegistry,
    bh_mb_system_prompt,
    BHMBSystemPrompts,
    BHMBSystemPromptRegistry,
)

__all__ = [
    # 质量标注
    "bh_mb_quality",
    "BHMBQualityMetadata",
    "BHMBQualityRegistry",
    "QualityLabel",
    "VALID_QUALITY_LABELS",
    # 参考音频
    "bh_mb_ref_audio",
    "BHMBRefAudioRegistry",
    "REF_AUDIO_DIR",
    "CURRENT_VERSION",
    # 人物画像（原始属性）
    "bh_mb_character",
    "BHMBCharacterPrompt",
    "BHMBCharacterPromptRegistry",
    # System Prompt（三版随机选择）
    "bh_mb_system_prompt",
    "BHMBSystemPrompts",
    "BHMBSystemPromptRegistry",
]

