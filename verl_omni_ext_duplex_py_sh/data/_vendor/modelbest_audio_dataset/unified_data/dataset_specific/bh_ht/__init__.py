"""BH-HT 数据集特定模块

BH-HT 数据集的资源定义和 API：
- ref_audio: 参考音频路径管理（按 speaker 分组）
- speaker: 根据 sample_uid 路由 speaker
- system_prompt: System Prompt 定义（跨数据集通用）

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
        bh_ht_ref_audio,
        bh_ht_speaker,
        bh_ht_system_prompt,
    )
    
    # 根据 sample_uid 路由 speaker
    speaker = bh_ht_speaker.identify("BH-HT-202506_M454_001")
    # → "M454"
    
    # 获取对应的 ref audio
    path = bh_ht_ref_audio.get_path_by_speaker(speaker)
    
    # 或者分别获取
    path = bh_ht_ref_audio.get_f224_path("ht_refaudio_ref06")
    path = bh_ht_ref_audio.get_m454_path()
    
    # 获取 system prompt
    result = bh_ht_system_prompt.get("ht_final_system_prompt_hshn_mb")
    if result:
        print(result.pre_audio, result.post_audio)
"""
from __future__ import annotations

from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht.ref_audio import (
    bh_ht_ref_audio,
    BHHTRefAudioRegistry,
    REF_AUDIO_DIR,
    DEFAULT_F224_KEY,
)
from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht.speaker import (
    bh_ht_speaker,
    BHHTSpeakerRouter,
    HTSpeaker,
)
from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht.system_prompt import (
    bh_ht_system_prompt,
    BHHTSystemPromptRegistry,
    BHHTSystemPrompt,
)

__all__ = [
    # ref_audio
    "bh_ht_ref_audio",
    "BHHTRefAudioRegistry",
    "REF_AUDIO_DIR",
    "DEFAULT_F224_KEY",
    # speaker
    "bh_ht_speaker",
    "BHHTSpeakerRouter",
    "HTSpeaker",
    # system_prompt
    "bh_ht_system_prompt",
    "BHHTSystemPromptRegistry",
    "BHHTSystemPrompt",
]
