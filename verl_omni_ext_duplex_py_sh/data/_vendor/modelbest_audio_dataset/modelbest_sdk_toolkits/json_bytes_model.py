#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JsonBytesModel - 通用 Pydantic 模型序列化工具

将任意 Pydantic BaseModel 分离为：
- json_data: 不含 bytes 的 JSON 可序列化字典
- bytes_list: 所有 bytes 字段的值列表

用途：
- 存储到 SSTable（bytes 直接存，无需 base64）
- 配合 Pydantic Annotated[Union, Discriminator] 实现类型自动路由

使用示例：
    from typing import Annotated, Union
    from pydantic import Discriminator
    
    # 定义 Union 类型
    AnyData = Annotated[Union[ModelA, ModelB], Discriminator('cls_name')]
    
    # 序列化
    data = ModelA(cls_name="ModelA", audio=b"xxx")
    jb = JsonBytesModel.from_raw_dict(data.model_dump())
    # jb.json_data = {"cls_name": "ModelA", "audio": {"__bidx__": 0}}
    # jb.bytes_list = [b"xxx"]
    
    # 反序列化（配合 Discriminated Union）
    raw_dict = jb.to_raw_dict()
    restored = TypeAdapter(AnyData).validate_python(raw_dict)
"""
from __future__ import annotations

from typing import Any, Dict, List, TYPE_CHECKING
import json
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from modelbest_sdk.dataset.thrift_wrapper.messages import Messages

# bytes 字段占位符的 key
_BYTES_IDX_KEY = "__bidx__"


class JsonBytesModel(BaseModel):
    """将任意 dict 序列化为 JSON + bytes list 的中间格式
    
    解决问题：
    - bytes 字段无法 JSON 序列化 → 分离为 bytes_list
    - 类型还原 → 配合 Pydantic Annotated[Union, Discriminator] 使用
    
    典型用法：
        # 序列化
        jb = JsonBytesModel.from_raw_dict(model.model_dump())
        
        # 反序列化（配合 discriminated union）
        raw_dict = jb.to_raw_dict()
        model = TypeAdapter(AnyModelUnion).validate_python(raw_dict)
    """
    json_data: Dict[str, Any] = Field(..., description="JSON 可序列化数据，bytes 用 __bidx__ 替代")
    bytes_list: List[bytes] = Field(default_factory=list, description="所有 bytes 字段的值")
    
    @classmethod
    def from_raw_dict(cls, raw_dict: Dict[str, Any]) -> "JsonBytesModel":
        """从原始字典创建（递归提取 bytes 字段）"""
        bytes_list: List[bytes] = []
        
        def extract(obj: Any) -> Any:
            if isinstance(obj, bytes):
                idx = len(bytes_list)
                bytes_list.append(obj)
                
                return {_BYTES_IDX_KEY: idx}
            elif isinstance(obj, dict):
                return {k: extract(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [extract(item) for item in obj]
            else:
                return obj
        
        return cls(json_data=extract(raw_dict), bytes_list=bytes_list)
    
    def to_raw_dict(self) -> Dict[str, Any]:
        """还原为原始字典（递归还原 bytes 字段）"""
        def restore(obj: Any) -> Any:
            if isinstance(obj, dict):
                if _BYTES_IDX_KEY in obj and len(obj) == 1:
                    idx = obj[_BYTES_IDX_KEY]
                    if not isinstance(idx, int) or idx < 0 or idx >= len(self.bytes_list):
                        raise ValueError(f"Invalid bytes index: {idx}")
                    return self.bytes_list[idx]
                return {k: restore(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [restore(item) for item in obj]
            else:
                return obj
        
        return restore(self.json_data)
    
    def get_total_bytes_size(self) -> int:
        """获取所有 bytes 的总大小（字节）"""
        return sum(len(b) for b in self.bytes_list)
    
    def get_bytes_count(self) -> int:
        """获取 bytes 字段的数量"""
        return len(self.bytes_list)
    
    def to_messages(self) -> "Messages":
        """转为 Messages 格式（用于 SSTable 存储）
        
        存储方式：
        - json_data → reserved_column (JSON 字符串)
        - bytes_list → messages (每个 bytes 作为一个 Audio)
        """
        from modelbest_audio_dataset.modelbest_sdk_toolkits import (
            Messages, Audio, DocType, Metadata, Content, Msg
        )
        
        # bytes_list → messages
        msg_list = [
            Msg(role="", content=[Content(dtype=DocType.AUDIO, value=Audio(wav=b, text="", tokens=[]))])
            for b in self.bytes_list
        ]
        
        # json_data → reserved_column
        return Messages(msg_list, Metadata(), reserved_column=json.dumps(self.json_data, ensure_ascii=False))
    
    @classmethod
    def from_messages(cls, messages: "Messages") -> "JsonBytesModel":
        """从 Messages 还原
        
        还原方式：
        - reserved_column → json_data
        - messages → bytes_list
        """
        # reserved_column → json_data
        json_data = json.loads(messages.reserved_column)
        
        # messages → bytes_list
        bytes_list = [msg.content[0].value.wav for msg in messages.messages]
        
        return cls(json_data=json_data, bytes_list=bytes_list)
