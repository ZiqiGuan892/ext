#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: processor_call.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: ProcessorCall 类定义（处理器调用记录）

ProcessorCall 对应原型中的 OperationCall，记录一次处理器的调用信息。

核心理解：
- 一次 __call__ = 一个 ProcessorCall
- 在 __call__ 时完整构造（包含输入输出的对象引用）
- 同一个 processor 实例可以产生多个 ProcessorCall

示例：
    uppercase_op = UppercaseProcessor_BP()
    upper1 = uppercase_op(text1)  # ← ProcessorCall 1
    upper2 = uppercase_op(text2)  # ← ProcessorCall 2（同一个 op，不同的调用）

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Any, Type, List, Dict, Tuple, Optional
from dataclasses import dataclass, field

from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature


@dataclass
class ProcessorCall:
    """
    处理器调用（记录层）

    记录一次处理器调用的完整信息，包括：
    - 处理器类及其初始化参数
    - 输入特征列表（对象引用）
    - 输出特征列表（对象引用）
    - 调用序号（由元类分配）
    - 执行配置（python路径、并行度）
    - Path 模式信息（零拷贝优化）
    """
    # 处理器信息（类 + 初始化参数）
    processor_class: Type[object]  # 处理器类
    processor_init_args: Tuple[object, ...]  # 位置参数
    processor_init_kwargs: Dict[str, object]  # 关键字参数

    # 调用信息（直接持有对象引用，不用ID）
    input_features: List[Feature[Any]]   # 输入特征（已经有完整信息）
    output_features: List[Feature[Any]]  # 输出特征（已创建，变量名待绑定）

    # 调用序号（由元类分配）
    call_id: int = -1

    # 执行配置
    python_executable_path: Optional[str] = None  # 指定python解释器路径
    gpu_per_worker: Optional[float] = None  # 每个worker使用的GPU数量（0=纯CPU）

    # Path 模式信息（零拷贝优化）
    input_path_modes: List[Optional[str]] = field(
        default_factory=list)  # 输入模式列表（"input" | None）
    output_path_modes: List[Optional[str]] = field(
        default_factory=list)  # 输出模式列表（"output" | None）

    @property
    def processor_name(self) -> str:
        """处理器名称"""
        return self.processor_class.__name__

    def __repr__(self) -> str:
        input_names = ', '.join(
            feat.display_name for feat in self.input_features)
        output_names = [feat.display_name for feat in self.output_features]

        if len(output_names) > 1:
            outputs_str = f"({', '.join(output_names)})"
        else:
            outputs_str = output_names[0] if output_names else "<no output>"

        return f"[Call {self.call_id}] {outputs_str} = {self.processor_name}({input_names})"
