"""BH-HT 数据集的参考音频管理

本模块定义 BH-HT 数据集的参考音频路径管理。
作为 unified_data 层的一部分，是所有 ref audio 选择逻辑的单一真相源。

设计特点：
- 简洁的 key → path 映射（字典查找，O(1)）
- 按 speaker 分组：F224（多个 ref 版本）、M454（单一 ref）
- 支持扩展：新增 ref audio 只需在 _F224_REFS 中添加条目

Speaker 说明：
- F224: 女声，有多个 ref 版本（Ref06、Ref08_1 等）
- M454: 男声，目前只有一个 ref（RM01）

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
        bh_ht_ref_audio,
    )
    
    # 获取 F224 的 ref audio 路径（通过 key）
    path = bh_ht_ref_audio.get_f224_path("ht_refaudio_ref06")
    # → /user/.../BH-Ref-HT-F224-Ref06_82_U001_话题_3_348s-355s.wav
    
    # 获取 M454 的 ref audio 路径（固定）
    path = bh_ht_ref_audio.get_m454_path()
    # → /user/.../BH-Ref-HT-M454-RM01-M454_213_U004话题_5_319s-326s.wav
    
    # 列出 F224 可用的 ref audio key
    keys = bh_ht_ref_audio.list_f224_keys()
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Tuple

from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht.speaker import HTSpeaker


# ============================================================================
# 常量定义
# ============================================================================

# 参考音频存放目录（外部存储，不在 git 中）
REF_AUDIO_DIR = Path("/user/sunweiyue/dataset/raw_media_data/bh_data/ref_audio")


# ============================================================================
# F224 Ref Audio 定义
# ============================================================================

# F224 的 key → 文件名映射
# 新增 ref audio 只需在此处添加条目
_F224_REFS: dict[str, str] = {
    # Ref06 版本（默认，6s，LUFS -23 dB 归一化）
    "ht_refaudio_ref06": "BH-Ref-HT-F224-Ref06_82_U001_话题_3_348s-355s.wav",
    # Ref08_1 版本（旧版本，14.7s）
    "ht_refaudio_ref08_1": "BH-Ref-HT-F224-Ref08_1-D0823-chat-1.6.wav",
}

# 默认 F224 ref audio key
DEFAULT_F224_KEY = "ht_refaudio_ref06"


# ============================================================================
# M454 Ref Audio 定义
# ============================================================================

# M454 只有一个固定的 ref audio（RM01）
_M454_REF_FILENAME = "BH-Ref-HT-M454-RM01-M454_213_U004话题_5_319s-326s.wav"


# ============================================================================
# Registry 实现
# ============================================================================


class BHHTRefAudioRegistry:
    """BH-HT 参考音频 Registry
    
    管理 BH-HT 数据集的参考音频路径，按 speaker 分组。
    
    Speaker：
        - F224: 女声，支持多个 ref 版本（通过 key 选择）
        - M454: 男声，固定 ref（RM01）
    
    使用示例：
        from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
            bh_ht_ref_audio,
        )
        
        # F224 ref audio
        path = bh_ht_ref_audio.get_f224_path("ht_refaudio_ref06")
        bytes_data = bh_ht_ref_audio.get_f224_bytes("ht_refaudio_ref06")
        
        # M454 ref audio（固定）
        path = bh_ht_ref_audio.get_m454_path()
        bytes_data = bh_ht_ref_audio.get_m454_bytes()
    """
    
    def __init__(self) -> None:
        """初始化 Registry"""
        self._ref_audio_dir = REF_AUDIO_DIR
    
    # ========================================================================
    # F224 接口
    # ========================================================================
    
    def get_f224_path(self, key: str = DEFAULT_F224_KEY) -> Path:
        """获取 F224 ref audio 的绝对路径
        
        Args:
            key: ref audio 标识符（如 "ht_refaudio_ref06"）
        
        Returns:
            ref audio 的绝对路径
        
        Raises:
            KeyError: 如果 key 不存在
            FileNotFoundError: 如果文件不存在
        """
        if key not in _F224_REFS:
            available = self.format_f224_keys()
            raise KeyError(
                f"无效的 F224 ref audio key: '{key}'\n\n{available}"
            )
        
        filename = _F224_REFS[key]
        path = self._ref_audio_dir / filename
        
        if not path.exists():
            raise FileNotFoundError(f"F224 ref audio 不存在: {path}")
        
        return path.resolve()
    
    def get_f224_bytes(self, key: str = DEFAULT_F224_KEY) -> bytes:
        """获取 F224 ref audio 的 bytes 内容
        
        Args:
            key: ref audio 标识符
        
        Returns:
            ref audio 的 bytes 内容
        
        Raises:
            KeyError: 如果 key 不存在
            FileNotFoundError: 如果文件不存在
        """
        path = self.get_f224_path(key)
        return path.read_bytes()
    
    def has_f224_key(self, key: str) -> bool:
        """检查 F224 是否有指定 key 的 ref audio"""
        return key in _F224_REFS
    
    def list_f224_keys(self) -> list[str]:
        """获取 F224 所有可用的 ref audio key
        
        Returns:
            key 列表（按字母顺序排序）
        """
        return sorted(_F224_REFS.keys())
    
    def format_f224_keys(self) -> str:
        """格式化 F224 可用 key 列表（用于错误提示）
        
        Returns:
            格式化的 key 列表字符串
        """
        if not _F224_REFS:
            return "F224 可用 key：（无）"
        
        lines = ["F224 可用 key："]
        for key in sorted(_F224_REFS.keys()):
            filename = _F224_REFS[key]
            lines.append(f"  - '{key}': {filename}")
        
        return "\n".join(lines)
    
    def get_f224_random_bytes(self) -> Tuple[bytes, str]:
        """随机获取 F224 ref audio 的 bytes 内容
        
        从所有可用的 F224 ref audio 中随机选择一个。
        
        Returns:
            (bytes, key): ref audio 的 bytes 内容和选中的 key
        
        Raises:
            FileNotFoundError: 如果选中的文件不存在
        """
        key = random.choice(self.list_f224_keys())
        return self.get_f224_bytes(key), key
    
    # ========================================================================
    # M454 接口
    # ========================================================================
    
    def get_m454_path(self) -> Path:
        """获取 M454 ref audio 的绝对路径（固定 RM01）
        
        Returns:
            ref audio 的绝对路径
        
        Raises:
            FileNotFoundError: 如果文件不存在
        """
        path = self._ref_audio_dir / _M454_REF_FILENAME
        
        if not path.exists():
            raise FileNotFoundError(f"M454 ref audio 不存在: {path}")
        
        return path.resolve()
    
    def get_m454_bytes(self) -> bytes:
        """获取 M454 ref audio 的 bytes 内容
        
        Returns:
            ref audio 的 bytes 内容
        
        Raises:
            FileNotFoundError: 如果文件不存在
        """
        path = self.get_m454_path()
        return path.read_bytes()
    
    # ========================================================================
    # 通用接口
    # ========================================================================
    
    def get_path_by_speaker(
        self,
        speaker: HTSpeaker,
        f224_key: str = DEFAULT_F224_KEY,
    ) -> Path:
        """根据 speaker 获取 ref audio 路径
        
        Args:
            speaker: speaker 类型（"F224" 或 "M454"）
            f224_key: F224 的 ref audio key（仅当 speaker == "F224" 时使用）
        
        Returns:
            ref audio 的绝对路径
        
        Raises:
            ValueError: 如果 speaker 无效
            KeyError: 如果 F224 的 key 无效
            FileNotFoundError: 如果文件不存在
        """
        if speaker == "F224":
            return self.get_f224_path(f224_key)
        elif speaker == "M454":
            return self.get_m454_path()
        else:
            raise ValueError(f"无效的 HT speaker: '{speaker}'，应为 'F224' 或 'M454'")
    
    def get_bytes_by_speaker(
        self,
        speaker: HTSpeaker,
        f224_key: str = DEFAULT_F224_KEY,
    ) -> bytes:
        """根据 speaker 获取 ref audio bytes
        
        Args:
            speaker: speaker 类型（"F224" 或 "M454"）
            f224_key: F224 的 ref audio key（仅当 speaker == "F224" 时使用）
        
        Returns:
            ref audio 的 bytes 内容
        """
        path = self.get_path_by_speaker(speaker, f224_key)
        return path.read_bytes()


# ============================================================================
# 模块级单例
# ============================================================================

bh_ht_ref_audio = BHHTRefAudioRegistry()
"""BH-HT 参考音频 Registry 单例

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import bh_ht_ref_audio
    
    # F224 ref audio
    path = bh_ht_ref_audio.get_f224_path("ht_refaudio_ref06")
    
    # M454 ref audio
    path = bh_ht_ref_audio.get_m454_path()
"""


# ============================================================================
# 测试入口
# ============================================================================

def main() -> None:
    """测试 ref audio registry"""
    print("=" * 60)
    print("BH-HT Ref Audio Registry 测试")
    print("=" * 60)
    
    # 测试 F224
    print("\n[F224 Ref Audio]")
    print(bh_ht_ref_audio.format_f224_keys())
    
    for key in bh_ht_ref_audio.list_f224_keys():
        try:
            path = bh_ht_ref_audio.get_f224_path(key)
            print(f"  ✓ {key}: {path.name}")
        except FileNotFoundError as e:
            print(f"  ✗ {key}: {e}")
    
    # 测试 M454
    print("\n[M454 Ref Audio]")
    try:
        path = bh_ht_ref_audio.get_m454_path()
        print(f"  ✓ RM01: {path.name}")
    except FileNotFoundError as e:
        print(f"  ✗ RM01: {e}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
