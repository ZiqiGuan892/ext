#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: feature.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: Feature 类定义（数据集生产的特征占位符）

Feature 对应原型中的 PlaceHolderRef，但更贴合数据集生产的语义。
它代表数据集中的一个特征，可以是源特征（输入）或派生特征（处理结果）。

关键概念：
- variable_name: 变量名（由元类自动捕获，如 "raw_text", "result"）
- alias: 别名（用户显式传入，如 "原始文本"）
- suffix: 文件后缀（如 ".txt", ".wav"）
- display_name: 显示名（优先级：alias > variable_name > 自动生成）

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, Generic, Type, Optional, Literal

if TYPE_CHECKING:
    from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.processor_call import ProcessorCall
    from pydantic import BaseModel
else:
    try:
        from pydantic import BaseModel
    except ImportError:
        BaseModel = None  # type: ignore

# 泛型类型变量，不设置 bound
# 允许自动类型推导，无需显式类型注解
T = TypeVar('T')


class Feature(Generic[T]):
    """
    特征占位符（记录层）

    代表数据集中的一个特征，在蓝图定义阶段作为占位符，
    在实际执行阶段会被替换为真实数据。

    泛型参数 T: 特征的数据类型

    示例:
        # bytes 类型：任意 suffix
        raw_audio = Feature(bytes, suffix="wav")
        raw_image = Feature(bytes, suffix="png")

        # BaseModel 类型：json 或 msgpack
        metadata = Feature(AudioMetadata, suffix="json")
        metadata = Feature(AudioMetadata, suffix="msgpack")  # 默认
    """

    def __init__(
        self,
        dtype: Type[T],
        name: Optional[str] = None,
        suffix: Optional[str] = None,
        description: Optional[str] = None,
        tag: Optional[str] = None,
        editable: bool = False
    ) -> None:
        """
        初始化特征占位符

        参数:
            dtype: 特征的数据类型（仅支持 bytes 和 BaseModel）
            name: 别名（用户显式传入）
            suffix: 文件后缀
                   - bytes: 任意后缀（如 "wav", "mp3", "png"），默认 "bin"
                   - BaseModel: 必须是 "json" 或 "msgpack"，默认 "json"
            description: 特征描述信息
            tag: 文件标签（如 "v1"），默认None时运行时使用feature_name
            editable: 是否可编辑（用于 Dataset Viewer），默认 False

        异常:
            TypeError: 不支持的数据类型（非 bytes 或 BaseModel）
            ValueError: BaseModel 类型使用了非 json/msgpack 的 suffix
        """
        self.dtype = dtype
        self.alias = name  # 用户显式传入的别名
        self.editable = editable  # Dataset Viewer 可编辑标记

        # 智能推断默认 suffix
        if suffix is None:
            if dtype == bytes:
                suffix = "bin"
            elif dtype == Path:
                # Path 类型（内部使用，Path 模式），不设置默认 suffix
                suffix = ""
            elif BaseModel is not None and inspect.isclass(dtype) and issubclass(dtype, BaseModel):
                suffix = "json"  # 默认 JSON（人类可读，调试友好；性能优化场景可手动指定 msgpack）
            else:
                raise TypeError(
                    f"不支持的数据类型: {dtype}。"
                    f"框架仅支持 bytes 和 BaseModel 类型。"
                    f"对于结构化数据，请定义 Pydantic BaseModel。"
                )

        # 统一去除前导点，确保suffix格式一致
        suffix = suffix.lstrip('.')

        # 运行时检查：BaseModel 类型必须使用 json 或 msgpack
        if dtype != bytes and dtype != Path and BaseModel is not None and inspect.isclass(dtype) and issubclass(dtype, BaseModel):
            if suffix not in ("json", "msgpack"):
                raise ValueError(
                    f"BaseModel 类型的 suffix 必须是 'json' 或 'msgpack'，得到 '{suffix}'。\n"
                    f"原因：BaseModel 需要序列化存储，框架仅支持 JSON 和 msgpack 两种格式。\n"
                    f"提示：bytes 类型可以使用任意 suffix。"
                )

        self.suffix = suffix
        self.description = description
        self.tag = tag  # 文件标签，用于区分不同版本或分组
        self.variable_name: Optional[str] = None  # 由元类自动捕获

        # 临时属性：携带所属的处理器调用（双赋值模式用）
        self._pending_call: Optional['ProcessorCall'] = None

        # Path 模式相关属性（方案 B：反向收集）
        # 生成此 Feature 的 ProcessorCall
        self._producer: Optional['ProcessorCall'] = None
        self._path_mode: Optional[Literal["input",
                                          "output"]] = None  # Path 模式标记
        # 原始 Feature（Path 视图时使用）
        self._original_feature: Optional['Feature'] = None

    @property
    def display_name(self) -> str:
        """显示名称：优先使用别名，其次变量名，最后自动生成"""
        if self.alias:
            return self.alias
        elif self.variable_name:
            return self.variable_name
        else:
            return f"feature@{id(self):x}"

    def as_path_input(self) -> "Feature[Path]":
        """
        将 Feature 标记为路径输入模式。

        用途：
        - 处理器接收文件路径（Path）而非数据本身
        - 零拷贝：框架不加载文件内容
        - 增量执行：检查文件存在性

        支持类型：
        - bytes: 任意二进制文件
        - BaseModel: JSON 文件
        - 其他类型：根据 Serializer 支持情况

        Returns:
            Feature[Path]: 类型推断用的占位符（实际仍引用原 Feature）

        Example:
            >>> audio = Feature(bytes, suffix="wav")
            >>> Processor_BP()(audio.as_path_input(), output.as_path_output())
        """
        # 创建 Path 视图（引用原始 Feature）
        path_view: Feature[Path] = Feature(
            Path, suffix=self.suffix, tag=self.tag)
        path_view._path_mode = "input"
        path_view._original_feature = self
        path_view.variable_name = self.variable_name
        path_view.alias = self.alias

        return path_view

    def as_path_output(self) -> "Feature[Path]":
        """
        将 Feature 标记为路径输出模式。

        用途：
        - 处理器接收输出文件路径（Path）
        - 零拷贝：处理器直接写入文件，框架不做额外保存
        - 增量执行：输出不需要预先存在

        支持类型：
        - bytes: 任意二进制文件
        - BaseModel: JSON 文件
        - 其他类型：根据 Serializer 支持情况

        Returns:
            Feature[Path]: 返回值占位符（语义上返回此 Feature）

        Example:
            >>> audio = Feature(bytes, suffix="wav")
            >>> output = Feature(bytes, suffix="wav")
            >>> Processor_BP()(audio.as_path_input(), output.as_path_output())
        """
        # 创建 Path 视图（引用原始 Feature）
        path_view: Feature[Path] = Feature(
            Path, suffix=self.suffix, tag=self.tag)
        path_view._path_mode = "output"
        path_view._original_feature = self
        path_view.variable_name = self.variable_name
        path_view.alias = self.alias

        return path_view

    def set_producer(self, processor_call: "ProcessorCall") -> None:
        """
        设置生成此 Feature 的 ProcessorCall（方案 B：反向收集）。

        由 as_blueprint_processor 生成的处理器在调用时自动设置。

        Args:
            processor_call: 生成此 Feature 的处理器调用

        Raises:
            ValueError: 如果 Feature 已有 producer（每个 Feature 只能有一个生产者）
        """
        # 如果是 Path 视图，设置到原始 Feature
        target = self._original_feature if hasattr(
            self, '_original_feature') and self._original_feature else self

        if target._producer is not None:
            raise ValueError(
                f"Feature '{target.display_name}' 已有生产者 ({target._producer.processor_name})。"
                f"每个 Feature 只能由一个 ProcessorCall 生成。"
            )
        target._producer = processor_call

    def __repr__(self) -> str:
        parts = []
        if self.variable_name:
            parts.append(f"var='{self.variable_name}'")
        if self.alias:
            parts.append(f"alias='{self.alias}'")
        if self.suffix:
            parts.append(f"suffix='{self.suffix}'")
        parts_str = f"({', '.join(parts)})" if parts else ""
        return f"Feature[{self.dtype.__name__}]{parts_str}"
