#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: pipeline.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-09-01
创建时间: 00:00:00
描述: 
校验步骤流水线编排器，支持 fatal 步骤中止。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from modelbest_audio_dataset.core.validation.validation_schemas import (
    CheckStatus,
    StepResult,
)
from modelbest_audio_dataset.core.validation.steps import ValidationStep


@dataclass(frozen=True)
class PipelineStep:
    step: ValidationStep
    is_fatal: bool


class ValidationPipeline:
    """顺序执行校验步骤，遇到 fatal 失败即中止。"""

    def __init__(self, steps: Sequence[PipelineStep]) -> None:
        self._steps = list(steps)

    def run(self) -> List[StepResult]:
        all_results: List[StepResult] = []
        for wrapper in self._steps:
            results = wrapper.step.execute()
            all_results.extend(results)
            if wrapper.is_fatal and any(r.status == CheckStatus.FAILED for r in results):
                break
        return all_results


