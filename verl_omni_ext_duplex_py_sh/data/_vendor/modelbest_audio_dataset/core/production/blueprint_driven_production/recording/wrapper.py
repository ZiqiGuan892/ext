#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: wrapper.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 处理器包装函数和基类

包含：
- DatasetProcessorBase: 蓝图处理器基类
- as_blueprint_processor: 包装函数，将原始处理器类转换为蓝图感知版本

核心职责：
- 在 __call__ 时构造完整的 ProcessorCall
- 创建输出 Feature（变量名待元类绑定）
- 让输出携带 ProcessorCall 信息

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Any, Type, List, Dict, Tuple, Callable, Optional, overload, TypeVar
import inspect
from typing import get_type_hints

try:
    from typing import ParamSpec
except ImportError:
    from typing_extensions import ParamSpec  # type: ignore[assignment]

from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.processor_call import ProcessorCall

# 类型变量（必须使用 TypeVar，不能是 Any！）
TInitP = ParamSpec("TInitP")
TOriArg1 = TypeVar("TOriArg1")
TOriArg2 = TypeVar("TOriArg2")
TOriArg3 = TypeVar("TOriArg3")
TOriArg4 = TypeVar("TOriArg4")
TOriArg5 = TypeVar("TOriArg5")
TOriArg6 = TypeVar("TOriArg6")
TOriArg7 = TypeVar("TOriArg7")
TOriArg8 = TypeVar("TOriArg8")
TOriArg9 = TypeVar("TOriArg9")
TOriArg10 = TypeVar("TOriArg10")
TReturn = TypeVar("TReturn")
TReturn1 = TypeVar("TReturn1")
TReturn2 = TypeVar("TReturn2")


class DatasetProcessorBase:
    """
    蓝图处理器基类

    核心职责：
    - 在 __call__ 时构造完整的 ProcessorCall
    - 创建输出 Feature（变量名待元类绑定）
    - 让输出携带 ProcessorCall 信息
    """

    def __init__(
        self,
        ori_processor_class: Type[object],
        python_executable_path: Optional[str] = None,
        gpu_per_worker: Optional[float] = None,
        *args: object,
        **kwargs: object
    ):
        """
        初始化蓝图处理器

        参数:
            ori_processor_class: 原始处理器类
            python_executable_path: 指定python解释器路径（可选）
            gpu_per_worker: 每个worker使用的GPU数量（可选，0=纯CPU）
            *args: 传递给原始处理器的位置参数
            **kwargs: 传递给原始处理器的关键字参数
        """
        self._ori_processor_class = ori_processor_class
        self._python_executable_path = python_executable_path
        self._gpu_per_worker = gpu_per_worker
        self._ori_processor_init_args: Tuple[object, ...] = args
        self._ori_processor_init_kwargs: Dict[str, object] = kwargs
        self._parse_signature()

    def _parse_signature(self) -> None:
        """解析返回类型"""
        try:
            type_hints = get_type_hints(self._ori_processor_class.__call__)
            self._return_annotation = type_hints.get('return')
        except Exception:
            sig = inspect.signature(self._ori_processor_class.__call__)
            self._return_annotation = sig.return_annotation

        if self._return_annotation is None or self._return_annotation is inspect.Signature.empty:
            raise TypeError(
                f"{self._ori_processor_class.__name__}.__call__ 必须有返回类型注解"
            )

        # 判断是否多返回值
        return_origin = getattr(self._return_annotation, '__origin__', None)
        return_type_args = getattr(self._return_annotation, '__args__', None)
        self._is_multi_return = (
            return_origin is tuple and return_type_args is not None)

        if self._is_multi_return:
            assert return_type_args is not None
            self._return_types = list(return_type_args)
        else:
            self._return_types = [self._return_annotation]

    def __call__(self, *args: Feature, **kwargs: object) -> Feature | Tuple[Feature, ...] | None:
        """
        调用处理器（构造 ProcessorCall）

        参数:
            *args: Feature 类型的输入（支持 Feature.as_path_input/output）
            **kwargs: 暂不支持关键字参数

        返回:
            - Data 模式：单个 Feature 或多个 Feature 的 tuple
            - Path 模式：None（通过 Feature.set_producer 反向收集）
        """
        # 0. 检查不支持的 kwargs
        if kwargs:
            raise TypeError(
                f"{self._ori_processor_class.__name__} 的蓝图版本暂不支持关键字参数，"
                f"但收到了: {list(kwargs.keys())}"
            )

        # 1. 解析参数：识别 Path 模式（as_path_input/output）
        input_features: List[Feature] = []
        output_features: List[Feature] = []
        input_path_modes: List[Optional[str]] = []
        output_path_modes: List[Optional[str]] = []

        for i, arg in enumerate(args):
            if not isinstance(arg, Feature):
                raise TypeError(
                    f"{self._ori_processor_class.__name__} 的蓝图版本只接受 Feature 类型参数，"
                    f"但第 {i+1} 个参数是 {type(arg).__name__}"
                )

            # 检查是否是 Path 视图
            if hasattr(arg, '_path_mode') and arg._path_mode is not None:
                # Path 模式
                original_feature = arg._original_feature
                path_mode = arg._path_mode

                if path_mode == "input":
                    # 路径输入
                    input_features.append(original_feature)  # type: ignore
                    input_path_modes.append("input")
                elif path_mode == "output":
                    # 路径输出
                    output_features.append(original_feature)  # type: ignore
                    output_path_modes.append("output")
            else:
                # Data 模式输入
                input_features.append(arg)
                input_path_modes.append(None)

        # 2. 判断模式并创建输出（如果是 Data 模式）
        output_refs: Feature | Tuple[Feature, ...] | None = None
        is_path_mode = len(output_features) > 0  # 有 as_path_output 就是 Path 模式

        if not is_path_mode:
            # Data 模式：创建输出 Feature
            if self._is_multi_return:
                output_features = [Feature(rt) for rt in self._return_types]
                output_refs = tuple(output_features)
            else:
                output_features = [Feature(self._return_types[0])]
                output_refs = output_features[0]
            output_path_modes = [None] * len(output_features)

        # 3. 验证：至少要有一个输出
        if not output_features:
            raise ValueError(
                f"{self._ori_processor_class.__name__} 必须至少有一个输出。"
                f"使用 Feature.as_path_output() 标记输出（Path 模式）"
                f"或通过双赋值接收返回值（Data 模式）。"
            )

        # 4. 构造完整的 ProcessorCall
        processor_call = ProcessorCall(
            processor_class=self._ori_processor_class,
            processor_init_args=self._ori_processor_init_args,
            processor_init_kwargs=self._ori_processor_init_kwargs,
            input_features=input_features,
            output_features=output_features,
            call_id=-1,  # 待元类分配
            python_executable_path=self._python_executable_path,
            gpu_per_worker=self._gpu_per_worker,
            input_path_modes=input_path_modes,
            output_path_modes=output_path_modes
        )

        # 5. 设置反向收集（Path 模式）或携带调用信息（Data 模式）
        if is_path_mode:
            # Path 模式：设置 _producer（方案 B：反向收集）
            for out_feat in output_features:
                out_feat.set_producer(processor_call)
        else:
            # Data 模式：让每个输出携带调用信息（双赋值用）
            for out_feat in output_features:
                out_feat._pending_call = processor_call

        return output_refs


# ============================================================================
# 包装工厂函数（带完整的类型注解）
# ============================================================================

# 1进2出（Tuple 自动解包）- 必须放在最前面！
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[TOriArg1], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 2进2出（Tuple 自动解包）
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[
        TOriArg1, TOriArg2], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 3进2出（Tuple 自动解包）
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2,
                                    TOriArg3], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 4进2出（Tuple 自动解包）
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 5进2出（Tuple 自动解包）
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 6进2出（Tuple 自动解包）
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 7进2出（Tuple 自动解包）
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6, TOriArg7], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6], Feature[TOriArg7]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 8进2出（Tuple 自动解包）
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6, TOriArg7, TOriArg8], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6], Feature[TOriArg7], Feature[TOriArg8]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 9进2出（Tuple 自动解包）
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6, TOriArg7, TOriArg8, TOriArg9], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6], Feature[TOriArg7], Feature[TOriArg8], Feature[TOriArg9]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 10进2出（Tuple 自动解包）
@overload
def as_blueprint_processor(  # type: ignore[overload-overlap]
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6, TOriArg7, TOriArg8, TOriArg9, TOriArg10], Tuple[TReturn1, TReturn2]]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6], Feature[TOriArg7], Feature[TOriArg8], Feature[TOriArg9], Feature[TOriArg10]], Tuple[Feature[TReturn1], Feature[TReturn2]]]]: ...


# 1进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1]], Feature[TReturn]]]: ...


# 2进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2]], Feature[TReturn]]]: ...


# 3进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3]], Feature[TReturn]]]: ...


# 4进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4]], Feature[TReturn]]]: ...


# 5进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5]], Feature[TReturn]]]: ...


# 6进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6]], Feature[TReturn]]]: ...


# 7进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6, TOriArg7], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6], Feature[TOriArg7]], Feature[TReturn]]]: ...


# 8进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6, TOriArg7, TOriArg8], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6], Feature[TOriArg7], Feature[TOriArg8]], Feature[TReturn]]]: ...


# 9进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6, TOriArg7, TOriArg8, TOriArg9], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6], Feature[TOriArg7], Feature[TOriArg8], Feature[TOriArg9]], Feature[TReturn]]]: ...


# 10进1出（非 Tuple）
@overload
def as_blueprint_processor(
    cls: Callable[TInitP, Callable[[TOriArg1, TOriArg2, TOriArg3, TOriArg4, TOriArg5, TOriArg6, TOriArg7, TOriArg8, TOriArg9, TOriArg10], TReturn]],
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> Callable[TInitP, Callable[[Feature[TOriArg1], Feature[TOriArg2], Feature[TOriArg3], Feature[TOriArg4], Feature[TOriArg5], Feature[TOriArg6], Feature[TOriArg7], Feature[TOriArg8], Feature[TOriArg9], Feature[TOriArg10]], Feature[TReturn]]]: ...


def as_blueprint_processor(  # type: ignore[misc]
    cls: type,
    python_executable_path: Optional[str] = None,
    gpu_per_worker: Optional[float] = None
) -> type:
    """
    创建蓝图处理器类（自动识别单/多返回值）

    通过 overload 提供完整的类型安全：
    - 1进1出、2进1出、3进1出、4进1出、5进1出、6进1出、7进1出、8进1出：返回单个 Feature
    - 1进2出、2进2出、3进2出：返回 Tuple[Feature, Feature]

    重要约定：
    - 返回类型为 Tuple[A, B, ...] 时，自动解包为多个 Feature
    - 如需返回单个复合对象，请使用 BaseModel/dataclass 而非 tuple

    参数:
        cls: 原始处理器类，其 __call__ 方法必须有返回类型注解
        python_executable_path: 指定python解释器路径（可选）
        gpu_per_worker: 每个worker使用的GPU数量（可选，0=纯CPU，默认0）

    返回:
        蓝图处理器类（继承自 DatasetProcessorBase），名称为 {原类名}_BP

    示例:
        class UppercaseProcessor:
            def __call__(self, text: str) -> str:
                return text.upper()

        UppercaseProcessor_BP = as_blueprint_processor(
            UppercaseProcessor,
            python_executable_path="/path/to/python",
            gpu_per_worker=0.5  # 每个worker使用0.5个GPU
        )
    """
    class SpecificDatasetProcessor(DatasetProcessorBase):
        def __init__(self, *args: object, **kwargs: object):
            super().__init__(cls, python_executable_path, gpu_per_worker, *args, **kwargs)

    SpecificDatasetProcessor.__name__ = f"{cls.__name__}_BP"
    SpecificDatasetProcessor.__qualname__ = f"{cls.__name__}_BP"
    SpecificDatasetProcessor.__module__ = cls.__module__
    SpecificDatasetProcessor.__doc__ = f"蓝图版本的 {cls.__name__}\n\n{cls.__doc__ or ''}"

    return SpecificDatasetProcessor
