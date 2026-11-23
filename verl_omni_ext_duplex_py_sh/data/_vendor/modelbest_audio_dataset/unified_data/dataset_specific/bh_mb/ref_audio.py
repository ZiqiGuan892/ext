"""BH-MB 数据集的参考音频管理

本模块定义 BH-MB 数据集的参考音频路径管理。
作为 unified_data 层的一部分，是 export、dataloader、RefAudioLoader 等下游的单一真相源。

资源位置：
    - 参考音频文件存放在外部存储（不在 git 中）
    - 路径：/user/sunweiyue/dataset/raw_media_data/bh_data/ref_audio/
    - 命名格式：[ref-audio]BH-MB-{speaker_id}-v{version}.wav
    - 示例：[ref-audio]BH-MB-A12-v1.wav

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import bh_mb_ref_audio
    
    # 根据 sample_uid 获取 ref audio 路径
    path = bh_mb_ref_audio.get_path("BH-A12-D0705-T2-s1-S0")
    # → .../[ref-audio]BH-MB-A12-v1.wav
    
    # 检查是否有 ref audio
    if bh_mb_ref_audio.has("BH-A12-D0705-T2-s1-S0"):
        ...
    
    # 获取所有可用的 speaker_id
    speakers = bh_mb_ref_audio.available_speakers
    # → {"A0", "A1", "A2", "A4", ...}
    
    # 从 sample_uid 提取 speaker_id
    speaker = bh_mb_ref_audio.extract_speaker_id("BH-A12-D0705-T2-s1-S0")
    # → "A12"
"""

from __future__ import annotations

import re
from functools import cached_property
from pathlib import Path
from typing import Set


# ============================================================================
# 常量定义
# ============================================================================

# 参考音频存放目录（外部存储，不在 git 中）
REF_AUDIO_DIR = Path("/user/sunweiyue/dataset/raw_media_data/bh_data/ref_audio")

# 当前版本
CURRENT_VERSION = "v1"

# sample_uid 格式：BH-A{N}-D{MMDD}-T{N}-S{N} 或 BH-A{N}-D{MMDD}-T{N}-s{N}-S{N}
# 提取 speaker_id 的正则表达式
SPEAKER_ID_PATTERN = re.compile(r"^BH-(A\d+)-")


# ============================================================================
# Registry 实现
# ============================================================================

class BHMBRefAudioRegistry:
    """BH-MB 参考音频 Registry
    
    管理 BH-MB 数据集的参考音频路径。
    支持根据 sample_uid 动态获取对应说话人的 ref audio。
    
    命名约定：
        - 格式：[ref-audio]BH-MB-{speaker_id}-v{version}.wav
        - 示例：[ref-audio]BH-MB-A12-v1.wav
    
    sample_uid 格式：
        - 标准：BH-A{N}-D{MMDD}-T{session}-S{segment}
        - 示例：BH-A12-D0705-T2-s1-S0
        - speaker_id 提取：第二个 "-" 分隔的部分（A12）
    """
    
    def __init__(self, version: str = CURRENT_VERSION) -> None:
        """初始化 Registry
        
        Args:
            version: ref audio 版本号（默认 v1）
        """
        self.version = version
        self._ref_audio_dir = REF_AUDIO_DIR
    
    @cached_property
    def available_speakers(self) -> Set[str]:
        """获取所有可用的 speaker_id
        
        Returns:
            可用的 speaker_id 集合（如 {"A0", "A1", "A12", ...}）
        """
        speakers: Set[str] = set()
        # 文件名前缀（用于匹配）
        prefix = "[ref-audio]BH-MB-"
        suffix = f"-{self.version}.wav"
        
        search_path = self._ref_audio_dir
        
        if search_path.exists():
            # 使用 iterdir 避免 glob 特殊字符问题（[ 是 glob 特殊字符）
            for f in search_path.iterdir():
                name = f.name
                if name.startswith(prefix) and name.endswith(suffix):
                    # [ref-audio]BH-MB-A12-v1.wav → A12
                    speaker_id = name[len(prefix):-len(suffix)]
                    speakers.add(speaker_id)
        
        return speakers
    
    @staticmethod
    def extract_speaker_id(sample_uid: str) -> str | None:
        """从 sample_uid 提取 speaker_id
        
        Args:
            sample_uid: 样本 ID（如 "BH-A12-D0705-T2-s1-S0"）
        
        Returns:
            speaker_id（如 "A12"），无法提取时返回 None
        """
        match = SPEAKER_ID_PATTERN.match(sample_uid)
        if match:
            return match.group(1)
        return None
    
    def get_filename(self, speaker_id: str) -> str:
        """获取 ref audio 文件名
        
        Args:
            speaker_id: 说话人 ID（如 "A12"）
        
        Returns:
            文件名（如 "[ref-audio]BH-MB-A12-v1.wav"）
        """
        return f"[ref-audio]BH-MB-{speaker_id}-{self.version}.wav"
    
    def get_path(self, sample_uid: str) -> Path | None:
        """根据 sample_uid 获取 ref audio 绝对路径
        
        Args:
            sample_uid: 样本 ID（如 "BH-A12-D0705-T2-s1-S0"）
        
        Returns:
            ref audio 的绝对路径，无法获取时返回 None
        """
        speaker_id = self.extract_speaker_id(sample_uid)
        if speaker_id is None:
            return None
        
        filename = self.get_filename(speaker_id)
        ref_path = self._ref_audio_dir / filename
        
        if ref_path.exists():
            return ref_path.resolve()
        
        return None
    
    def get_relative_path(self, sample_uid: str) -> str | None:
        """根据 sample_uid 获取 ref audio 相对路径（相对于项目根目录）
        
        Args:
            sample_uid: 样本 ID（如 "BH-A12-D0705-T2-s1-S0"）
        
        Returns:
            相对路径字符串，无法获取时返回 None
        """
        speaker_id = self.extract_speaker_id(sample_uid)
        if speaker_id is None:
            return None
        
        filename = self.get_filename(speaker_id)
        return str(self._ref_audio_dir / filename)
    
    def has(self, sample_uid: str) -> bool:
        """检查是否有对应的 ref audio
        
        Args:
            sample_uid: 样本 ID
        
        Returns:
            是否存在对应的 ref audio
        """
        speaker_id = self.extract_speaker_id(sample_uid)
        if speaker_id is None:
            return False
        return speaker_id in self.available_speakers
    
    def __contains__(self, sample_uid: str) -> bool:
        """支持 `if uid in bh_mb_ref_audio:` 语法"""
        return self.has(sample_uid)


# ============================================================================
# 模块级单例
# ============================================================================

bh_mb_ref_audio = BHMBRefAudioRegistry()
"""BH-MB 参考音频 Registry 单例

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import bh_mb_ref_audio
    
    path = bh_mb_ref_audio.get_path("BH-A12-D0705-T2-s1-S0")
    if path:
        print(path)  # 绝对路径
"""

