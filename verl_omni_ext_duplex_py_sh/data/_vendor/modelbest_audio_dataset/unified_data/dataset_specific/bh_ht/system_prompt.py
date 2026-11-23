"""BH-HT 数据集的 System Prompt 定义

本模块定义 BH-HT 数据集通用的 system prompt 配置。
作为 unified_data 层的一部分，是构建 system prompt 的单一真相源。

设计特点：
- 简洁的 key → prompt 映射（字典查找，O(1)）
- 返回 NamedTuple(pre_audio, post_audio)，语义清晰
- 支持扩展：新增 prompt 只需在 _PROMPTS 中添加条目

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
        bh_ht_system_prompt,
    )
    
    # 获取 prompt
    result = bh_ht_system_prompt.get("ht_final_system_prompt_hshn_mb")
    if result:
        print(result.pre_audio)   # "模仿输入音频中的声音特征。"
        print(result.post_audio)  # "你的任务是用这种声音模式来当一个助手。..."
    
    # 检查是否存在
    if bh_ht_system_prompt.has("ht_final_system_prompt_1_mb"):
        ...
    
    # 列出所有可用 key
    keys = bh_ht_system_prompt.list_keys()
"""

from __future__ import annotations

from typing import NamedTuple


# ============================================================================
# Schema 定义
# ============================================================================


class BHHTSystemPrompt(NamedTuple):
    """BH-HT System Prompt 结构

    Attributes:
        pre_audio: ref audio 之前的文本（voice clone 指令）
        post_audio: ref audio 之后的文本（角色定位 + 任务说明）
    """
    pre_audio: str
    post_audio: str


# ============================================================================
# Prompt 定义（单一真相源）
# ============================================================================

# Key → Prompt 映射
# 新增 prompt 只需在此处添加条目
_PROMPTS: dict[str, BHHTSystemPrompt] = {
    # 高自然度 + 高语义 + 面壁小钢炮
    "ht_final_system_prompt_hshn_mb": BHHTSystemPrompt(
        pre_audio="模仿输入音频中的声音特征。",
        post_audio=(
            "你的任务是用这种声音模式来当一个助手。"
            "请认真、高质量地回复用户的问题。"
            "请用高自然度的方式和用户聊天。"
            "你是由面壁智能开发的人工智能助手：面壁小钢炮。"
        ),
    ),

    # 高自然度 + 高语义（不含面壁小钢炮身份）
    "ht_final_system_prompt_hshn": BHHTSystemPrompt(
        pre_audio="模仿输入音频中的声音特征。",
        post_audio=(
            "你的任务是用这种声音模式来当一个助手。"
            "请认真、高质量地回复用户的问题。"
            "请用高自然度的方式和用户聊天。"
        ),
    ),

    # 简版：仅面壁小钢炮身份
    "ht_final_system_prompt_1_mb": BHHTSystemPrompt(
        pre_audio="模仿输入音频中的声音特征。",
        post_audio="你是由面壁智能开发的人工智能助手：面壁小钢炮。",
    ),

    # 高自然度 + 高语义 + 面壁小钢炮 + 闲聊模式
    "ht_final_system_prompt_hshn_mb_casual": BHHTSystemPrompt(
        pre_audio="模仿输入音频中的声音特征。",
        post_audio=(
            "你的任务是用这种声音模式来当一个助手。"
            "请认真、高质量地回复用户的问题。"
            "请用高自然度的方式和用户聊天。"
            "你是由面壁智能开发的人工智能助手：面壁小钢炮。"
            "请你和用户展开闲聊。"
        ),
    ),
}


# ============================================================================
# Registry 实现
# ============================================================================


class BHHTSystemPromptRegistry:
    """BH-HT System Prompt Registry

    简洁的 key → prompt 查找，支持扩展。

    使用示例：
        from modelbest_audio_dataset.unified_data.dataset_specific.bh_ht import (
            bh_ht_system_prompt,
        )

        # 获取 prompt
        result = bh_ht_system_prompt.get("ht_final_system_prompt_hshn_mb")

        # 检查是否存在
        if bh_ht_system_prompt.has("ht_final_system_prompt_1_mb"):
            ...

        # 列出所有可用 key
        keys = bh_ht_system_prompt.list_keys()
    """

    def get(self, key: str) -> BHHTSystemPrompt | None:
        """获取指定 key 的 system prompt

        Args:
            key: prompt 标识符（如 "ht_final_system_prompt_hshn_mb"）

        Returns:
            BHHTSystemPrompt(pre_audio, post_audio)，如果 key 不存在则返回 None
        """
        return _PROMPTS.get(key)

    def has(self, key: str) -> bool:
        """检查是否有指定 key 的 prompt"""
        return key in _PROMPTS

    def list_keys(self) -> list[str]:
        """获取所有可用的 prompt key

        Returns:
            key 列表（按字母顺序排序）
        """
        return sorted(_PROMPTS.keys())

    def format_available_keys(self) -> str:
        """格式化可用 key 列表（用于错误提示）

        Returns:
            格式化的 key 列表字符串
        """
        if not _PROMPTS:
            return "可用 key：（无）"

        lines = ["可用 key："]
        for key in sorted(_PROMPTS.keys()):
            prompt = _PROMPTS[key]
            # 截取 post_audio 前 30 字符作为预览
            preview = prompt.post_audio[:30] + "..." if len(prompt.post_audio) > 30 else prompt.post_audio
            lines.append(f"  - '{key}': {preview}")

        return "\n".join(lines)

    def __len__(self) -> int:
        return len(_PROMPTS)

    def __contains__(self, key: str) -> bool:
        return self.has(key)


# ============================================================================
# 模块级单例
# ============================================================================

bh_ht_system_prompt = BHHTSystemPromptRegistry()
def main():
    for key in bh_ht_system_prompt.list_keys():
        prompt = bh_ht_system_prompt.get(key)
        print(f"Key: {key}")
        print("pre_audio:")
        print(prompt.pre_audio)
        print("post_audio:")
        print(prompt.post_audio)
        print("=" * 40)

if __name__ == "__main__":
    main()
