"""ContentItem - 支持三明治结构的内容块

设计理念：
- 一个 Turn 可以包含多个 ContentItem（三明治结构）
- 每个 ContentItem 可以是：纯文本 / 纯音频 / 音频+关联文本
- for_train 标记控制训练时使用哪个槽位
- word_timestamps 提供词级时间戳（句内相对时间）

示例（三明治 System Turn）：
    [text] "你是一个 AI 助手"
    [audio] <ref_audio>
    [text] "请用以上声音说话"

示例（User Turn 带 ICL）：
    [text] "请模仿下面的声音说："
    [audio + text] <icl_audio, "你好世界">  # audio 的关联文本
    [text] "今天天气真好"

示例（AI Turn）：
    [audio + text] <output_audio, "今天天气真好">  # 输出

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

from modelbest_audio_dataset.core.shared import BaseTrainUnit


class WordTimestamp(BaseModel):
    """词级时间戳（句内相对时间）
    
    时间参考系：相对于所属 ContentItem.audio_bytes 的开始时刻（0 秒）
    
    使用场景：
    - TTS 训练数据的字级对齐
    - 精确控制语速、停顿
    
    与 TTSCTC 的区别：
    - TTSCTC: 全局时间（相对于完整音频）+ ctc_prob/asr_loss
    - WordTimestamp: 句内相对时间 + debug_info（存原始信息）
    """
    text: str = Field(..., description="词文本（含标点，与原始 CTC 一致）")
    start: float = Field(..., description="开始时间（秒，相对于本音频片段，从 0 开始）")
    end: float = Field(..., description="结束时间（秒，相对于本音频片段）")
    
    debug_info: Optional[Dict[str, Any]] = Field(
        default=None,
        description="调试信息（原始全局时间、ctc_prob、asr_loss 等）"
    )
    
    @property
    def duration(self) -> float:
        """词的持续时长（秒）"""
        return self.end - self.start


class ContentItem(BaseModel):
    """单个内容块（支持三明治结构）
    
    三种模式：
    1. 纯文本：text 有值，audio_bytes 为 None
       → 例：指令文本、TTS 目标文本
       
    2. 纯音频：audio_bytes 有值，text 为 None
       → 例：ref_audio（无需展示关联文本）
       
    3. 音频+关联文本：audio_bytes 和 text 都有值
       → 例：ICL 示例音频 + 它说的内容
       → 例：AI 输出音频 + 对应的文本
    
    训练用途（for_train 语义说明）：
    - text_for_train: text 是否参与训练过程（作为模型 input 或 output）
    - audio_for_train: audio 是否参与训练过程（作为模型 input 或 output）
    
    注意：模型只会在 AI 轮计算 loss，这是训练框架层面决定的，与 for_train 无关。
    for_train 只标记"这个内容是否会被喂给模型"。
    
    为什么有些 content 的 text 和 audio 都有值但 for_train=False？
    - 这些内容不会被送入模型，只是给人看的 debug/展示信息
    - 例如：User 轮的 ICL 参考音频，text 字段存的是音频转录，
      方便 debug 时知道这段音频说的是什么，但不参与训练
    """
    text: Optional[str] = Field(
        default=None,
        description="文本内容（或 audio 的关联文本，如转录）"
    )
    audio_bytes: Optional[bytes] = Field(
        default=None,
        description="音频内容，wav 16bit 16khz mono"
    )
    
    # 训练用途标记
    text_for_train: bool = Field(
        default=False,
        description="text 是否用于训练"
    )
    audio_for_train: bool = Field(
        default=False,
        description="audio 是否用于训练（作为输出目标）"
    )
    
    # 词级时间戳（可选）
    word_timestamps: Optional[List[WordTimestamp]] = Field(
        default=None,
        description="词级时间戳列表（句内相对时间，从 0 开始）"
    )
    
    @model_validator(mode='after')
    def validate_content(self) -> Self:
        """验证内容有效性"""
        # 至少有一个槽位非空
        if self.text is None and self.audio_bytes is None:
            raise ValueError("ContentItem 至少需要 text 或 audio_bytes 之一")
        
        # 要训练 text，则 text 不能为 None
        if self.text_for_train and self.text is None:
            raise ValueError("text_for_train=True 但 text 为 None")
        
        # 要训练 audio，则 audio_bytes 不能为 None
        if self.audio_for_train and self.audio_bytes is None:
            raise ValueError("audio_for_train=True 但 audio_bytes 为 None")
        
        return self
    
    @property
    def is_text_only(self) -> bool:
        """是否为纯文本"""
        return self.text is not None and self.audio_bytes is None
    
    @property
    def is_audio_only(self) -> bool:
        """是否为纯音频"""
        return self.audio_bytes is not None and self.text is None
    
    @property
    def is_text_audio_pair(self) -> bool:
        """是否为音频+关联文本的配对"""
        return self.text is not None and self.audio_bytes is not None
    
    # === 工厂方法 ===
    
    @classmethod
    def make_text(cls, text: str, for_train: bool = True) -> "ContentItem":
        """创建纯文本内容"""
        return cls(text=text, text_for_train=for_train)
    
    @classmethod
    def make_audio(cls, audio_bytes: bytes, for_train: bool = False) -> "ContentItem":
        """创建纯音频内容（如 ref_audio）"""
        return cls(audio_bytes=audio_bytes, audio_for_train=for_train)
    
    @classmethod
    def make_pair(
        cls,
        text: str,
        audio_bytes: bytes,
        text_for_train: bool = True,
        audio_for_train: bool = True,
        word_timestamps: Optional[List["WordTimestamp"]] = None,
    ) -> "ContentItem":
        """创建音频+关联文本配对（如 AI 输出、ICL 示例）
        
        Args:
            text: 文本内容
            audio_bytes: 音频内容
            text_for_train: text 是否用于训练
            audio_for_train: audio 是否用于训练
            word_timestamps: 词级时间戳（句内相对时间）
        """
        return cls(
            text=text,
            audio_bytes=audio_bytes,
            text_for_train=text_for_train,
            audio_for_train=audio_for_train,
            word_timestamps=word_timestamps,
        )
    
    def __repr__(self) -> str:
        """自定义 repr，避免打印完整 audio_bytes"""
        audio_info = f"<{len(self.audio_bytes)} bytes>" if self.audio_bytes else "None"
        text_preview = self.text[:30] + "..." if self.text and len(self.text) > 30 else self.text
        return f"ContentItem(text={text_preview!r}, audio={audio_info}, text_for_train={self.text_for_train}, audio_for_train={self.audio_for_train})"


class MultiContentMessage(BaseModel):
    """支持 content list 的消息（三明治结构）
    
    与 AudioChatMessage 的区别：
    - AudioChatMessage: 单一 text + 单一 audio
    - MultiContentMessage: List[ContentItem]，支持三明治
    
    示例（三明治 System）：
        MultiContentMessage(
            role="system",
            contents=[
                ContentItem.text("你是一个 AI 助手"),
                ContentItem.audio(ref_audio),
                ContentItem.text("请用以上声音说话"),
            ]
        )
    """
    role: Literal["system", "user", "assistant"] = Field(
        ..., description="角色"
    )
    contents: List[ContentItem] = Field(
        ..., min_length=1,
        description="内容列表，按顺序排列"
    )
    
    # === 工厂方法 ===
    
    @classmethod
    def system(cls, contents: List[ContentItem]) -> "MultiContentMessage":
        """创建 system 消息"""
        return cls(role="system", contents=contents)
    
    @classmethod
    def user(cls, contents: List[ContentItem]) -> "MultiContentMessage":
        """创建 user 消息"""
        return cls(role="user", contents=contents)
    
    @classmethod
    def assistant(cls, contents: List[ContentItem]) -> "MultiContentMessage":
        """创建 assistant 消息"""
        return cls(role="assistant", contents=contents)
    
    # === 便捷属性 ===
    
    @property
    def all_text(self) -> str:
        """拼接所有文本内容"""
        return "".join(c.text or "" for c in self.contents)
    
    @property
    def all_audio(self) -> List[bytes]:
        """收集所有音频内容"""
        return [c.audio_bytes for c in self.contents if c.audio_bytes]
    
    @property
    def first_audio(self) -> Optional[bytes]:
        """获取第一个音频（如 ref_audio）"""
        for c in self.contents:
            if c.audio_bytes:
                return c.audio_bytes
        return None
    
    def __repr__(self) -> str:
        """自定义 repr，避免打印完整 audio_bytes"""
        return f"MultiContentMessage(role={self.role!r}, contents=[{len(self.contents)} items])"


class MultiContentConversation(BaseModel):
    """支持三明治结构的多模态对话数据结构
    
    与 UnifiedAudioChatTurnBasedTrainUnit 的区别：
    - 原结构：system_prompt (str) + ref_audio_bytes + messages (AudioChatMessage)
    - 新结构：messages (MultiContentMessage)，system 也是一个 message
    
    优势：
    - 统一处理：system/user/assistant 都是 MultiContentMessage
    - 支持三明治：每个 turn 可以有多个 content
    - 更灵活：ref_audio 可以在任意位置
    
    用途：
    - 作为通用数据结构，用于存储、序列化、传输
    - 不包含 unit_idx（迭代上下文），保持数据结构纯净
    """
    messages: List[MultiContentMessage] = Field(
        ..., min_length=1,
        description="消息列表"
    )
    sample_uid: str = Field(
        ..., description="样本 ID"
    )
    metadata: Optional[dict] = Field(
        default=None,
        description="元数据（如调试信息）"
    )
    
    @property
    def system_message(self) -> Optional[MultiContentMessage]:
        """获取 system 消息（如果有）"""
        for msg in self.messages:
            if msg.role == "system":
                return msg
        return None
    
    @property
    def dialogue_messages(self) -> List[MultiContentMessage]:
        """获取对话消息（user + assistant）"""
        return [msg for msg in self.messages if msg.role != "system"]
    
    def __repr__(self) -> str:
        """自定义 repr，避免打印完整 audio_bytes"""
        return f"MultiContentConversation(sample_uid={self.sample_uid!r}, messages=[{len(self.messages)} msgs])"


class MultiContentConversationTrainUnit(MultiContentConversation, BaseTrainUnit):
    """用于 dataloader 的训练单元（多继承）
    
    继承：
    - MultiContentConversation: 数据字段（messages, sample_uid, metadata）
    - BaseTrainUnit: unit_idx（迭代上下文）
    
    用途：
    - 作为 iterator 的输出，供 dataloader 消费
    - 满足框架的 isinstance(train_unit, BaseTrainUnit) 检查
    """
    
    def __repr__(self) -> str:
        """自定义 repr，避免打印完整 audio_bytes"""
        return f"MultiContentConversationTrainUnit(unit_idx={self.unit_idx}, sample_uid={self.sample_uid!r}, messages=[{len(self.messages)} msgs])"

