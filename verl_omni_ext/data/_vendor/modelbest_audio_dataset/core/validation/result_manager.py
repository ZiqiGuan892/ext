#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: result_manager.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-09-01
创建时间: 00:00:00
描述: 
校验结果的读写与跳过判定。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from modelbest_audio_dataset.core.validation.validation_schemas import (
    ValidationInput,
    ValidationResult,
    ValidationStatus,
)


class RunMode(str):
    FORCE = "force"
    ABSENT = "absent"
    FAILED_OR_ABSENT = "failed_or_absent"


class ResultManager:
    """管理结果文件路径、加载、保存与跳过逻辑。"""

    def __init__(self, *, validation_base_dir: str) -> None:
        self._base_dir = validation_base_dir

    def get_result_path(self, v_input: ValidationInput) -> Path:
        return (
            Path(self._base_dir)
            / v_input.version
            / v_input.group_name
            / v_input.column_name
            / v_input.dataset_name
            / "validation_result.json"
        )

    def load_existing(self, path: Path) -> Optional[ValidationResult]:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                return ValidationResult.model_validate_json(f.read())
        return None

    def should_skip(self, existing: Optional[ValidationResult], *, mode: str) -> bool:
        if mode == RunMode.FORCE:
            return False
        if existing is None:
            return False
        if mode == RunMode.ABSENT:
            return True
        if mode == RunMode.FAILED_OR_ABSENT and existing.overall_status == ValidationStatus.READY:
            return True
        return False

    def save(self, *, path: Path, result: ValidationResult) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            f.write(result.model_dump_json(indent=2))


