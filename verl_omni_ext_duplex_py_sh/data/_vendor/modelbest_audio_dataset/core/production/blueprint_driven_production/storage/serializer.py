#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: serializer.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-20
创建时间: 22:00:00
描述: 数据序列化和反序列化

框架支持三种序列化方式：
1. bytes: 直接读写二进制（RawBytesSerializer）
2. BaseModel + JSON: JSON 格式存储（JSONSerializer）
3. BaseModel + msgpack: msgpack 二进制格式存储（MsgpackSerializer）

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

import base64
import inspect
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Type

import msgspec.msgpack
from pydantic import BaseModel


def _encode_bytes_to_base64(obj: Any) -> Any:
    """递归将 dict 中的 bytes 转为 base64 字符串（用于 JSON 序列化）

    用途：处理 Pydantic BaseModel 中的 bytes 字段，使其可以被 JSON 序列化
    """
    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode('ascii')
    elif isinstance(obj, dict):
        return {k: _encode_bytes_to_base64(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(_encode_bytes_to_base64(item) for item in obj)
    else:
        return obj


def _decode_base64_in_dict(obj: Any, dtype: Type[Any] | None) -> Any:
    """根据 Pydantic 模型的类型注解递归解码 dict 中的 base64 字符串为 bytes

    Args:
        obj: 要处理的对象（通常是 dict）
        dtype: Pydantic 模型类型（用于获取字段类型信息）

    策略：只对 bytes 类型的字段进行 base64 解码，避免误解码普通字符串
    """
    if isinstance(obj, dict) and dtype is not None and hasattr(dtype, 'model_fields'):
        # 处理 Pydantic BaseModel
        result: dict[str, Any] = {}
        for key, value in obj.items():
            field_info = dtype.model_fields.get(key)
            if field_info is not None:
                # 获取字段的注解类型
                field_type = field_info.annotation

                # 判断是否是 bytes 类型
                if field_type is bytes:
                    # 对 bytes 字段，将 base64 字符串解码
                    if isinstance(value, str):
                        try:
                            result[key] = base64.b64decode(value)
                        except Exception:
                            result[key] = value  # 解码失败，保持原样
                    else:
                        result[key] = value
                elif isinstance(value, dict) and hasattr(field_type, 'model_fields'):
                    # 嵌套的 BaseModel，递归处理
                    result[key] = _decode_base64_in_dict(value, field_type)
                elif isinstance(value, list):
                    # List 类型：提取元素类型并递归处理
                    # 判断是否是 List[BaseModel]
                    import typing
                    if hasattr(field_type, '__origin__') and field_type.__origin__ is list:
                        # 获取元素类型（如 List[AudioChatMessage] → AudioChatMessage）
                        args = typing.get_args(field_type)
                        if args and hasattr(args[0], 'model_fields'):
                            # List[BaseModel] 情况，递归处理每个元素
                            element_type = args[0]
                            result[key] = [_decode_base64_in_dict(
                                item, element_type) for item in value]
                        else:
                            # List[普通类型]，保持原样
                            result[key] = value
                    else:
                        # 非泛型 List，保持原样
                        result[key] = value
                else:
                    result[key] = value
            else:
                # 字段不在模型定义中，保持原样
                result[key] = value
        return result
    elif isinstance(obj, list):
        # List 类型，递归处理每个元素
        return [_decode_base64_in_dict(item, dtype) for item in obj]
    else:
        return obj


class Serializer(ABC):
    """
    序列化器抽象基类

    定义数据保存和加载的标准接口。
    """

    @abstractmethod
    def save(self, path: Path, data: Any) -> None:
        """
        保存数据到文件（原子写入）

        Args:
            path: 文件路径
            data: 要保存的数据

        Raises:
            Exception: 保存失败
        """
        pass

    @abstractmethod
    def load(self, path: Path, dtype: Type[Any]) -> Any:
        """
        从文件加载数据

        Args:
            path: 文件路径
            dtype: 数据类型（用于反序列化）

        Returns:
            加载的数据

        Raises:
            FileNotFoundError: 文件不存在
            Exception: 加载失败
        """
        pass

    def _atomic_write(self, path: Path, write_func) -> None:
        """
        原子写入：先写临时文件，再重命名

        Args:
            path: 目标文件路径
            write_func: 写入函数，接受临时文件路径作为参数
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + '.tmp')

        try:
            write_func(temp_path)
            temp_path.replace(path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise


class RawBytesSerializer(Serializer):
    """
    bytes 序列化器：直接读写二进制数据

    用途：
    - 音频文件（wav, mp3）
    - 图像文件（png, jpg）
    - 任意二进制数据
    """

    def save(self, path: Path, data: bytes) -> None:
        """保存 bytes 数据"""
        def write(temp_path: Path) -> None:
            with open(temp_path, 'wb') as f:
                f.write(data)

        self._atomic_write(path, write)

    def load(self, path: Path, dtype: Type[bytes]) -> bytes:
        """加载 bytes 数据"""
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        with open(path, 'rb') as f:
            return f.read()


class JSONSerializer(Serializer):
    """
    JSON 序列化器：BaseModel ↔ JSON

    用途：
    - 结构化数据（可读性优先）
    - 调试阶段
    - 小型数据集

    优势：
    - 人类可读，便于调试
    - 无需额外依赖

    劣势：
    - 文件较大（相比 msgpack）
    - 序列化速度较慢
    """

    def save(self, path: Path, data: BaseModel) -> None:
        """保存 BaseModel 为 JSON

        对于包含 bytes 字段的模型，自动转为 base64 编码
        """
        def write(temp_path: Path) -> None:
            # 导出为 dict，递归处理 bytes → base64
            data_dict = data.model_dump(mode='python')
            data_dict_encoded = _encode_bytes_to_base64(data_dict)

            # 序列化为 JSON
            json_str = json.dumps(
                data_dict_encoded, indent=2, ensure_ascii=False)
            with open(temp_path, 'w', encoding='utf-8') as f:
                f.write(json_str)

        self._atomic_write(path, write)

    def load(self, path: Path, dtype: Type[BaseModel]) -> BaseModel:
        """从 JSON 加载 BaseModel

        自动解码 base64 字符串为 bytes（对应 save 时的编码）
        """
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        with open(path, 'r', encoding='utf-8') as f:
            json_str = f.read()

        # 解析 JSON 并递归解码 base64 字符串
        data_dict = json.loads(json_str)
        data_dict_decoded = _decode_base64_in_dict(data_dict, dtype)

        return dtype.model_validate(data_dict_decoded)


class MsgpackSerializer(Serializer):
    """
    msgpack 序列化器：BaseModel ↔ msgpack (使用 msgspec 实现)

    用途：
    - 结构化数据（性能优先）
    - 生产环境
    - 大型数据集

    优势：
    - 文件小（比 JSON 节省 25-50%）
    - 序列化速度快（使用 msgspec 库，比 JSON 快 ~28%）

    劣势：
    - 二进制格式（需要工具查看）
    """

    def save(self, path: Path, data: BaseModel) -> None:
        """保存 BaseModel 为 msgpack"""
        def write(temp_path: Path) -> None:
            # BaseModel → dict → msgpack bytes
            data_dict = data.model_dump()
            packed = msgspec.msgpack.encode(data_dict)
            with open(temp_path, 'wb') as f:
                f.write(packed)

        self._atomic_write(path, write)

    def load(self, path: Path, dtype: Type[BaseModel]) -> BaseModel:
        """从 msgpack 加载 BaseModel"""
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        with open(path, 'rb') as f:
            packed = f.read()

        # msgpack bytes → dict → BaseModel
        data_dict = msgspec.msgpack.decode(packed)
        return dtype.model_validate(data_dict)


def get_serializer(suffix: str, dtype: Type[Any]) -> Serializer:
    """
    根据 suffix 和 dtype 选择合适的序列化器

    Args:
        suffix: 文件后缀（如 "wav", "json", "msgpack"）
        dtype: 数据类型（bytes 或 BaseModel 子类）

    Returns:
        对应的序列化器实例

    Raises:
        TypeError: 不支持的数据类型
        ValueError: 不支持的 suffix

    规则：
        - bytes: RawBytesSerializer（任意 suffix）
        - BaseModel + "json": JSONSerializer
        - BaseModel + "msgpack": MsgpackSerializer
        - 其他: 抛出异常

    Example:
        >>> serializer = get_serializer("json", AudioMetadata)
        >>> serializer.save(path, metadata)
        >>> loaded = serializer.load(path, AudioMetadata)
    """
    # 去除前导点
    clean_suffix = suffix.lstrip('.')

    # bytes 类型：直接读写
    if dtype == bytes:
        return RawBytesSerializer()

    # BaseModel 类型：根据 suffix 选择
    if inspect.isclass(dtype) and issubclass(dtype, BaseModel):
        if clean_suffix == "json":
            return JSONSerializer()
        elif clean_suffix == "msgpack":
            return MsgpackSerializer()
        else:
            raise ValueError(
                f"BaseModel 类型的 suffix 必须是 'json' 或 'msgpack'，得到 '{suffix}'。\n"
                f"提示：bytes 类型可以使用任意 suffix。"
            )

    # 不支持的类型
    raise TypeError(
        f"不支持的数据类型: {dtype}。\n"
        f"框架仅支持 bytes 和 BaseModel 类型。\n"
        f"对于结构化数据，请定义 Pydantic BaseModel。"
    )


# 向后兼容：保留旧的函数式接口
def save_data(path: Path, data: Any, dtype: Type[Any]) -> None:
    """
    保存数据到文件（向后兼容接口）

    Args:
        path: 文件路径
        data: 要保存的数据
        dtype: 数据类型

    Note:
        推荐使用 get_serializer() + serializer.save() 的面向对象接口
    """
    suffix = path.suffix.lstrip('.')
    serializer = get_serializer(suffix, dtype)
    serializer.save(path, data)


def load_data(path: Path, dtype: Type[Any]) -> Any:
    """
    从文件加载数据（向后兼容接口）

    Args:
        path: 文件路径
        dtype: 数据类型

    Returns:
        加载的数据

    Note:
        推荐使用 get_serializer() + serializer.load() 的面向对象接口
    """
    suffix = path.suffix.lstrip('.')
    serializer = get_serializer(suffix, dtype)
    return serializer.load(path, dtype)
