"""BH-HT 数据集的 Speaker 路由

本模块定义根据 sample_uid 识别 speaker 的通用逻辑。
作为 unified_data 层的一部分，是 speaker 路由的单一真相源。

Speaker 说明：
- F224: 女声（默认）
- M454: 男声（sample_uid 中包含 'M454'）

sample_uid 格式约定：
- BH-D{MMDD}-chat-{N}.{M}（如 BH-D0823-chat-1.18）
- 包含 'M454' 则为 M454 speaker，否则为 F224

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
        bh_ht_speaker,
    )
    
    # 识别 speaker
    speaker = bh_ht_speaker.identify("BH-D0823-chat-1.18")
    # → "F224"
    
    speaker = bh_ht_speaker.identify("BH-HT-202506_M454_001")
    # → "M454"
    
    # 快速判断
    is_m454 = bh_ht_speaker.is_m454("BH-HT-202506_M454_001")
    # → True
"""

from __future__ import annotations

from typing import Literal


# ============================================================================
# 类型定义
# ============================================================================

HTSpeaker = Literal["F224", "M454"]


# ============================================================================
# Speaker 路由实现
# ============================================================================


class BHHTSpeakerRouter:
    """BH-HT Speaker 路由器
    
    根据 sample_uid 识别 speaker 类型。
    
    路由规则：
        - sample_uid 包含 'M454' → M454
        - 其他情况 → F224（默认）
    
    使用示例：
        from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
            bh_ht_speaker,
        )
        
        speaker = bh_ht_speaker.identify("BH-HT-202506_M454_001")
        # → "M454"
    """
    
    def identify(self, sample_uid: str) -> HTSpeaker:
        """根据 sample_uid 识别 speaker
        
        Args:
            sample_uid: 样本唯一标识
        
        Returns:
            speaker 类型（"F224" 或 "M454"）
        
        Examples:
            >>> bh_ht_speaker.identify("BH-D0823-chat-1.18")
            'F224'
            >>> bh_ht_speaker.identify("BH-HT-202506_M454_001")
            'M454'
        """
        if "M454" in sample_uid:
            return "M454"
        return "F224"
    
    def is_f224(self, sample_uid: str) -> bool:
        """判断 sample_uid 是否为 F224 speaker"""
        return self.identify(sample_uid) == "F224"
    
    def is_m454(self, sample_uid: str) -> bool:
        """判断 sample_uid 是否为 M454 speaker"""
        return self.identify(sample_uid) == "M454"


# ============================================================================
# 模块级单例
# ============================================================================

bh_ht_speaker = BHHTSpeakerRouter()
"""BH-HT Speaker 路由器单例

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import bh_ht_speaker
    
    speaker = bh_ht_speaker.identify("BH-D0823-chat-1.18")
"""


# ============================================================================
# 测试入口
# ============================================================================

def main() -> None:
    """测试 speaker 路由"""
    print("=" * 60)
    print("BH-HT Speaker Router 测试")
    print("=" * 60)
    
    test_cases = [
        "BH-D0823-chat-1.18",        # F224
        "BH-D0825-chat-2.5",         # F224
        "BH-HT-202506_M454_001",     # M454
        "M454_sample_test",          # M454
        "sample_without_marker",     # F224 (default)
    ]
    
    print("\n[Speaker 识别测试]")
    for sample_uid in test_cases:
        speaker = bh_ht_speaker.identify(sample_uid)
        print(f"  {sample_uid:<35} → {speaker}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
