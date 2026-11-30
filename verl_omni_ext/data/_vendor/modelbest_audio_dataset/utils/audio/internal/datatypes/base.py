#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: base_types.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-22
描述: 提供了音频后端所需的基础类型和接口。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Generic, TypeVar, Dict, Optional, Type, cast
from pydantic import BaseModel, ConfigDict

from modelbest_audio_dataset.utils.audio.schema import AudioMetaData


class DataType(ABC):
    """
    一个通用的标记基类，用于表示任何可以在 ProcessOperator 图中作为输入或输出的数据类型。
    """
    pass


TAudioDataType = TypeVar('TAudioDataType')


class BaseCarrier(DataType, BaseModel, Generic[TAudioDataType], ABC):
    """
    代表承载在内存中的实际音频数据。
    所有 Carrier 都必须能够提供其内容的元数据。
    """
    carrier_type: ClassVar[str]
    data: TAudioDataType
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @abstractmethod
    def get_metadata(self) -> AudioMetaData:
        """返回此 Carrier 所承载音频内容的核心物理属性。"""
        raise NotImplementedError


TCarrier = TypeVar('TCarrier', bound='BaseCarrier')


class CarrierCache:
    """一个类型安全的载体缓存，用于替代原始的字典。"""

    def __init__(self) -> None:
        self._cache: Dict[Type[BaseCarrier], BaseCarrier] = {}

    def get(self, carrier_cls: Type[TCarrier]) -> Optional[TCarrier]:
        """按类型安全地获取载体。"""
        carrier = self._cache.get(carrier_cls)
        if carrier is not None:
            # The cast is still needed here internally, but it's hidden
            # from the outside world, providing a type-safe interface.
            return cast(TCarrier, carrier)
        return None

    def set(self, carrier: TCarrier) -> None:
        """按类型安全地设置载体。"""
        self._cache[type(carrier)] = carrier

    def __contains__(self, carrier_cls: Type[BaseCarrier]) -> bool:
        return carrier_cls in self._cache

    def get_any(self) -> BaseCarrier:
        """获取缓存中的任意一个载体，用于启动转换。"""
        if not self._cache:
            raise RuntimeError("Cannot get a carrier from an empty cache.")
        return next(iter(self._cache.values()))
