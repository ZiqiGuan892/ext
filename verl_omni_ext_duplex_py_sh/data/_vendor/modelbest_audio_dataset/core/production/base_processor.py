#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: base_processor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-14
创建时间: 21:04:41
描述: 

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

TInput = TypeVar("TInput")
TOutput = TypeVar("TOutput")


class BaseProcessor(ABC, Generic[TInput, TOutput]):
    """
    处理器基类
    """

    @abstractmethod
    def initialize(self) -> None:
        """加载资源，在每个进程中只调用一次"""
        raise NotImplementedError

    @abstractmethod
    def process(self, input_data: TInput) -> TOutput:
        """处理单个输入数据
        这个是增加列处理器需要实际开发的类型
        返回包含处理结果和日志信息的对象
        """
        raise NotImplementedError

    @classmethod
    def processor_name(cls) -> str:
        """处理器名称"""
        return cls.__name__
