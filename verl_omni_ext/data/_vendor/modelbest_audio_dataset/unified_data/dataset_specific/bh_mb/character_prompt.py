"""BH-MB 数据集的助手人物画像

本模块定义 BH-MB 数据集的助手人物画像 schema 和对外 API。
作为 unified_data 层的一部分，是构建 system prompt 的单一真相源。

数据来源：
    - character_prompt_original.csv：人工标注的人物画像原始属性（13 个助手）
    - character_prompts.csv：生成的三版 System Prompt（短/中/长）
    - 字段：助手ID, 昵称, 性别, 人设, 音色, 口癖, 口音, 语速, 语调, 
           反应速度, 知识面, 擅长话题, 信息密度, 情绪价值, 讲话风格/感觉, 
           特殊能力, 综合评级

TODO: 以下 6 个助手（A9, A10, A11, A20, A21, A22）目前是临时版本，
      三版 prompt 内容相同，之后需要补充完整的短/中/长差异化版本。

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import (
        BHMBCharacterPrompt,
        bh_mb_character,
    )
    
    # 通过 speaker_id 获取
    char = bh_mb_character.get("A12")
    if char:
        print(char.persona)        # "热情开朗的好哥们"
        print(char.voice_tone)     # "爽朗轻快，阳光大男孩的音色。"
        print(char.gender)         # "男"
    
    # 通过 sample_uid 获取（自动提取 speaker_id）
    char = bh_mb_character.get_by_sample_uid("BH-A12-D0705-T2-S0")
    
    # 检查是否存在
    if bh_mb_character.has("A12"):
        ...
    
    # 获取所有助手 ID
    speakers = bh_mb_character.list_speaker_ids()  # ["A0", "A1", "A2", ...]
    
    # 统计
    stats = bh_mb_character.stats()
    # {"男": 5, "女": 13, "total": 18}
"""

from __future__ import annotations

import csv
import random
import re
from functools import cached_property
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field


# ============================================================================
# Schema 定义
# ============================================================================


class BHMBCharacterPrompt(BaseModel):
    """BH-MB 助手人物画像
    
    包含助手的完整人设描述，可用于构建 system prompt。
    
    Attributes:
        speaker_id: 助手 ID（如 "A0", "A12"）
        nickname: 昵称（可能为空或"无"）
        gender: 性别
        persona: 人设定位
        voice_tone: 音色描述
        verbal_habit: 口癖
        accent: 口音
        speech_speed: 语速
        intonation: 语调
        response_speed: 反应速度
        knowledge_scope: 知识面
        expertise_topics: 擅长话题
        info_density: 信息密度
        emotional_value: 情绪价值
        speaking_style: 讲话风格/感觉
        special_ability: 特殊能力
        overall_rating: 综合评级
    """
    speaker_id: str = Field(..., description="助手 ID（如 A0, A12）")
    nickname: str | None = Field(None, description="昵称（可能为空）")
    gender: Literal["男", "女"] = Field(..., description="性别")
    persona: str = Field(..., description="人设定位")
    voice_tone: str = Field(..., description="音色描述")
    verbal_habit: str = Field(default="", description="口癖")
    accent: str = Field(default="", description="口音")
    speech_speed: str = Field(default="", description="语速")
    intonation: str = Field(default="", description="语调")
    response_speed: str = Field(default="", description="反应速度")
    knowledge_scope: str = Field(default="", description="知识面")
    expertise_topics: str = Field(default="", description="擅长话题")
    info_density: str = Field(default="", description="信息密度")
    emotional_value: str = Field(default="", description="情绪价值")
    speaking_style: str = Field(default="", description="讲话风格/感觉")
    special_ability: str = Field(default="", description="特殊能力")
    overall_rating: str = Field(default="", description="综合评级")


# ============================================================================
# Registry 实现
# ============================================================================

# 从 sample_uid 提取 speaker_id 的正则表达式
SPEAKER_ID_PATTERN = re.compile(r"^BH-(A\d+)-")


class BHMBCharacterPromptRegistry:
    """BH-MB 助手人物画像 Registry
    
    懒加载设计：首次访问时才加载 CSV 数据。
    单例模式：通过模块级变量 `bh_mb_character` 访问。
    """
    
    def __init__(self) -> None:
        self._csv_path = Path(__file__).parent / "character_prompt_original.csv"
    
    @cached_property
    def _loaded_data(self) -> dict[str, BHMBCharacterPrompt]:
        """懒加载 CSV 数据"""
        if not self._csv_path.exists():
            raise FileNotFoundError(
                f"BH-MB 人物画像文件不存在: {self._csv_path}\n"
                f"请确保文件已放置在 unified_data/dataset_specific/bh_mb/ 目录下"
            )
        
        data: dict[str, BHMBCharacterPrompt] = {}
        with open(self._csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                speaker_id = row["助手ID"].strip()
                if not speaker_id:
                    continue
                
                # 处理昵称：空或"无"视为 None
                nickname_raw = row.get("昵称", "").strip()
                nickname = None if nickname_raw in ("", "无") else nickname_raw
                
                # 处理性别
                gender_raw = row.get("性别", "").strip()
                if gender_raw not in ("男", "女"):
                    continue  # 跳过无效记录
                
                data[speaker_id] = BHMBCharacterPrompt(
                    speaker_id=speaker_id,
                    nickname=nickname,
                    gender=gender_raw,  # type: ignore[arg-type]
                    persona=row.get("人设", "").strip(),
                    voice_tone=row.get("音色", "").strip(),
                    verbal_habit=row.get("口癖", "").strip(),
                    accent=row.get("口音", "").strip(),
                    speech_speed=row.get("语速", "").strip(),
                    intonation=row.get("语调", "").strip(),
                    response_speed=row.get("反应速度", "").strip(),
                    knowledge_scope=row.get("知识面", "").strip(),
                    expertise_topics=row.get("擅长话题", "").strip(),
                    info_density=row.get("信息密度", "").strip(),
                    emotional_value=row.get("情绪价值", "").strip(),
                    speaking_style=row.get("讲话风格/感觉", "").strip(),
                    special_ability=row.get("特殊能力", "").strip(),
                    overall_rating=row.get("综合评级", "").strip(),
                )
        
        return data
    
    # ========================================================================
    # 对外 API
    # ========================================================================
    
    def get(self, speaker_id: str) -> BHMBCharacterPrompt | None:
        """获取指定助手的人物画像
        
        Args:
            speaker_id: 助手 ID（如 "A12"）
        
        Returns:
            BHMBCharacterPrompt 对象，如果不存在则返回 None
        """
        return self._loaded_data.get(speaker_id)
    
    def get_by_sample_uid(self, sample_uid: str) -> BHMBCharacterPrompt | None:
        """通过 sample_uid 获取人物画像
        
        自动从 sample_uid 提取 speaker_id。
        
        Args:
            sample_uid: 样本 ID（如 "BH-A12-D0705-T2-S0"）
        
        Returns:
            BHMBCharacterPrompt 对象，如果不存在则返回 None
        """
        speaker_id = self.extract_speaker_id(sample_uid)
        if speaker_id is None:
            return None
        return self.get(speaker_id)
    
    @staticmethod
    def extract_speaker_id(sample_uid: str) -> str | None:
        """从 sample_uid 提取 speaker_id
        
        Args:
            sample_uid: 样本 ID（如 "BH-A12-D0705-T2-S0"）
        
        Returns:
            speaker_id（如 "A12"），无法提取时返回 None
        """
        match = SPEAKER_ID_PATTERN.match(sample_uid)
        if match:
            return match.group(1)
        return None
    
    def has(self, speaker_id: str) -> bool:
        """检查是否有指定助手的人物画像
        
        Args:
            speaker_id: 助手 ID
        
        Returns:
            是否存在人物画像
        """
        return speaker_id in self._loaded_data
    
    def list_speaker_ids(self) -> list[str]:
        """获取所有有人物画像的助手 ID
        
        Returns:
            助手 ID 列表（按字母顺序排序）
        """
        return sorted(self._loaded_data.keys(), key=lambda x: (len(x), x))
    
    def stats(self) -> dict[str, int]:
        """获取人物画像统计
        
        Returns:
            统计字典，如 {"男": 5, "女": 13, "total": 18}
        """
        result: dict[str, int] = {"男": 0, "女": 0, "total": 0}
        for char in self._loaded_data.values():
            result[char.gender] += 1
            result["total"] += 1
        return result
    
    def __len__(self) -> int:
        """返回人物画像总数"""
        return len(self._loaded_data)
    
    def __contains__(self, speaker_id: str) -> bool:
        """支持 `if speaker_id in bh_mb_character:` 语法"""
        return self.has(speaker_id)


# ============================================================================
# 模块级单例
# ============================================================================

bh_mb_character = BHMBCharacterPromptRegistry()
"""BH-MB 人物画像 Registry 单例

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import bh_mb_character
    
    char = bh_mb_character.get("A12")
    if char:
        print(char.persona)
"""


# ============================================================================
# System Prompt Registry（三版 prompt 随机选择）
# ============================================================================


class BHMBSystemPrompts(NamedTuple):
    """BH-MB 助手的三版 System Prompt
    
    Attributes:
        speaker_id: 助手 ID
        short: 短版 prompt（~27 字）
        medium: 中版 prompt（~78 字）
        long: 长版 prompt（~161 字）
    """
    speaker_id: str
    short: str
    medium: str
    long: str


class BHMBSystemPromptRegistry:
    """BH-MB System Prompt Registry
    
    提供随机选择三版 prompt 的功能，概率分配：
    - 短版：20%
    - 中版：30%
    - 长版：50%
    
    使用示例：
        from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import bh_mb_system_prompt
        
        # 随机获取一个 prompt（按 20/30/50 概率）
        prompt = bh_mb_system_prompt.get_random("A12")
        
        # 获取指定版本
        prompt = bh_mb_system_prompt.get("A12", "long")
        
        # 获取所有三版
        prompts = bh_mb_system_prompt.get_all("A12")
        print(prompts.short, prompts.medium, prompts.long)
    """
    
    # 概率分配：短版 20%，中版 30%，长版 50%
    WEIGHTS: tuple[float, float, float] = (0.2, 0.3, 0.5)
    VERSIONS: tuple[str, str, str] = ("short", "medium", "long")
    
    def __init__(self) -> None:
        self._csv_path = Path(__file__).parent / "character_prompts.csv"
    
    @cached_property
    def _loaded_data(self) -> dict[str, BHMBSystemPrompts]:
        """懒加载 CSV 数据"""
        if not self._csv_path.exists():
            raise FileNotFoundError(
                f"BH-MB system prompt 文件不存在: {self._csv_path}"
            )
        
        data: dict[str, BHMBSystemPrompts] = {}
        with open(self._csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                speaker_id = row["speaker_id"].strip()
                if not speaker_id:
                    continue
                data[speaker_id] = BHMBSystemPrompts(
                    speaker_id=speaker_id,
                    short=row["prompt_short"],
                    medium=row["prompt_medium"],
                    long=row["prompt_long"],
                )
        return data
    
    def get_random(self, speaker_id: str) -> str | None:
        """随机获取一个 system prompt（按 20/30/50 概率）
        
        Args:
            speaker_id: 助手 ID（如 "A12"）
        
        Returns:
            随机选择的 prompt 字符串，如果助手不存在则返回 None
        """
        prompts = self._loaded_data.get(speaker_id)
        if prompts is None:
            return None
        
        # 按权重随机选择
        version = random.choices(self.VERSIONS, weights=self.WEIGHTS, k=1)[0]
        return getattr(prompts, version)
    
    def get_random_by_sample_uid(self, sample_uid: str) -> str | None:
        """通过 sample_uid 随机获取 system prompt
        
        Args:
            sample_uid: 样本 ID（如 "BH-A12-D0705-T2-S0"）
        
        Returns:
            随机选择的 prompt 字符串，如果助手不存在则返回 None
        """
        speaker_id = BHMBCharacterPromptRegistry.extract_speaker_id(sample_uid)
        if speaker_id is None:
            return None
        return self.get_random(speaker_id)
    
    def get(
        self, 
        speaker_id: str, 
        version: Literal["short", "medium", "long"] = "long"
    ) -> str | None:
        """获取指定版本的 system prompt
        
        Args:
            speaker_id: 助手 ID
            version: 版本（short/medium/long，默认 long）
        
        Returns:
            指定版本的 prompt 字符串，如果助手不存在则返回 None
        """
        prompts = self._loaded_data.get(speaker_id)
        if prompts is None:
            return None
        return getattr(prompts, version)
    
    def get_all(self, speaker_id: str) -> BHMBSystemPrompts | None:
        """获取所有三版 system prompt
        
        Args:
            speaker_id: 助手 ID
        
        Returns:
            BHMBSystemPrompts 对象，如果助手不存在则返回 None
        """
        return self._loaded_data.get(speaker_id)
    
    def has(self, speaker_id: str) -> bool:
        """检查是否有指定助手的 system prompt"""
        return speaker_id in self._loaded_data
    
    def list_speaker_ids(self) -> list[str]:
        """获取所有有 system prompt 的助手 ID"""
        return sorted(self._loaded_data.keys(), key=lambda x: (len(x), x))
    
    def __len__(self) -> int:
        return len(self._loaded_data)
    
    def __contains__(self, speaker_id: str) -> bool:
        return self.has(speaker_id)


bh_mb_system_prompt = BHMBSystemPromptRegistry()
"""BH-MB System Prompt Registry 单例

使用示例：
    from modelbest_audio_dataset.unified_data.dataset_specific.bh_mb import bh_mb_system_prompt
    
    # 随机获取（按 20/30/50 概率）
    prompt = bh_mb_system_prompt.get_random("A12")
    
    # 通过 sample_uid 随机获取
    prompt = bh_mb_system_prompt.get_random_by_sample_uid("BH-A12-D0705-T2-S0")
    
    # 获取指定版本
    prompt = bh_mb_system_prompt.get("A12", "long")
"""

