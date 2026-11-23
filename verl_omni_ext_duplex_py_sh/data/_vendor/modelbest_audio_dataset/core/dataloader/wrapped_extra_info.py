#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: wrapped_extra_info.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-08
创建时间: 17:05:41
描述: 

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations


from typing import Literal
from pydantic import BaseModel, model_validator, Field
from typing import Any, Optional
from typing_extensions import Self


class RegisteredWrappedExtraInfo(BaseModel):
    user_extra_info: Any
    dataset_group: str
    iterator_type: Literal["static", "dynamic"]
    iterator_name: str
    dataset_name: str
    audio_root: Optional[str] = None


class OtherWrappedExtraInfo(BaseModel):
    user_extra_info: Any
    dataset_path: str
