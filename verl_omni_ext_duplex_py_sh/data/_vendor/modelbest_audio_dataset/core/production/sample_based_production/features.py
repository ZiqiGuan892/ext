#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: features.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-09-26
创建时间: 17:12:06
描述: 定义了样本基于的特征基类, 包括 BaseFeature, BaseFeatureJson, BaseFeatureBytes

用于构建样本基于的特征基类, 包括 BaseFeature, BaseFeatureJson, BaseFeatureBytes
BaseFeature 是所有特征类的抽象基类。
BaseFeatureJson 是用于JSON可序列化特征的基类，能自动处理 `bytes` 字段的Base64编解码。
BaseFeatureBytes 是用于表示纯二进制特征的基类。可以读写原始字节。
Copyright (c) 2025 Weiyue Sun
"""


from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationInfo,
    field_validator,
)


class BaseFeature(ABC, BaseModel):
    """所有特征类的抽象基类。"""

    @classmethod
    @abstractmethod
    def feature_name(cls) -> str:
        """返回特征的唯一名称，用于存储。"""
        raise NotImplementedError


class BaseFeatureJson(BaseFeature):
    """
    用于JSON可序列化特征的基类，能自动处理 `bytes` 字段的Base64编解码。

    任何需要自动进行Base64转换的嵌套Pydantic模型也应继承此类。
    """

    model_config = ConfigDict(
        json_encoders={
            # 在序列化为JSON时，将bytes编码为base64字符串
            bytes: lambda b: base64.b64encode(b).decode("utf-8")
        }
    )

    @field_validator("*", mode="before")
    @classmethod
    def _decode_b64_if_bytes_field(cls, v: Any, info: ValidationInfo) -> Any:
        """
        在验证之前，如果字段类型是 `bytes` 且值为字符串，则尝试从Base64解码。
        """
        # 检查此字段的注解是否为 `bytes`
        field_name = info.field_name
        if field_name is None:
            # 在某些验证上下文中，Pydantic 会将 field_name 设为 None
            return v
        field_name_str = cast(str, field_name)
        field_annotation = cls.model_fields[field_name_str].annotation
        if field_annotation is bytes and isinstance(v, str):
            try:
                return base64.b64decode(v)
            except Exception:
                # 如果解码失败，保持原样，让Pydantic的标准验证器抛出错误
                return v
        return v

    def save(self, path: Path) -> None:
        """将特征实例序列化为JSON文件。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls: type[BaseFeatureJson], path: Path) -> BaseFeatureJson:
        """从JSON文件加载并验证特征实例。"""
        if not path.is_file():
            raise FileNotFoundError(f"Feature file not found at {path}")
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class BaseFeatureBytes(BaseFeature):
    """
    用于表示纯二进制特征的基类。
    """

    data: bytes

    def save(self, path: Path) -> None:
        """将原始字节写入文件。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.data)

    @classmethod
    def load(cls: type[BaseFeatureBytes], path: Path) -> BaseFeatureBytes:
        """从文件加载原始字节。"""
        if not path.is_file():
            raise FileNotFoundError(f"Feature file not found at {path}")
        return cls(data=path.read_bytes())


def test_self_insistancy_of_BaseFeatureBytes() -> None:
    """测试数据自一致性"""
    import tempfile

    class TestFeatureBytes(BaseFeatureBytes):
        data: bytes

        @classmethod
        def feature_name(cls) -> str:
            return "test_feature_bytes"

    with tempfile.NamedTemporaryFile() as tmp:
        path = Path(tmp.name)
        data = TestFeatureBytes(data=b'1234')
        data.save(path)
        loaded_data = TestFeatureBytes.load(path)
        assert data == loaded_data
        print("test_self_insistancy of TestFeatureBytes passed")


def test_self_insistancy_of_BaseFeatureJson() -> None:
    class TestFeatureJson(BaseFeatureJson):
        data: str
        data_bin: bytes

        @classmethod
        def feature_name(cls) -> str:
            return "test_feature_json"

    data = TestFeatureJson(data="1234", data_bin=b'\xde\xad\xbe\xef')
    json_data = data.model_dump_json()
    print(json_data)
    loaded_data = TestFeatureJson.model_validate_json(json_data)
    assert data == loaded_data
    print("test_self_insistancy of TestFeatureJson passed")


if __name__ == "__main__":
    test_self_insistancy_of_BaseFeatureBytes()
    test_self_insistancy_of_BaseFeatureJson()
