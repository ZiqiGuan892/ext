"""Train Unit Export Toolkit core library.

提供一组通用的「把任意 BaseTrainUnit 子类序列化到 sstable」组件：

- `serialization`: train_unit pydantic 实例 <-> bytes
- `column`: SDK 静态列定义（一个 Messages 一个 train_unit）
- `group`: 数据集组定义
- `iterator`: 把 column_data 还原成 *原始* train_unit 类型，并透传给 packer
- `dump_packer`: 替代 packer，从 doc.udd.train_unit 序列化写 sstable
"""
from __future__ import annotations

from .serialization import (
    serialize_train_unit_to_messages,
    deserialize_messages_to_train_unit,
    TrainUnitEnvelope,
)
from .column import ExportedTrainUnitColumn, ExportedTrainUnitColumnData
from .group import ExportedTrainUnitGroup
from .iterator import ExportedTrainUnitIterator
from .dump_packer import DumpTrainUnitPackerV3, iter_payloads
from . import bootstrap  # noqa: F401  -- triggers auto monkey-patch via env flags
from .bootstrap import apply_exported_packer_patch
from .startup_caches import apply_dataset_info_yaml_cache_patch
from .token_estimator import estimate_vision_row_tokens
from .itembuilder_helper import (
    count_audio_input_ids_from_packed,
    count_vision_input_ids,
    get_audio_itembuilder,
    get_vision_itembuilder,
)

__all__ = [
    "serialize_train_unit_to_messages",
    "deserialize_messages_to_train_unit",
    "TrainUnitEnvelope",
    "ExportedTrainUnitColumn",
    "ExportedTrainUnitColumnData",
    "ExportedTrainUnitGroup",
    "ExportedTrainUnitIterator",
    "DumpTrainUnitPackerV3",
    "iter_payloads",
    "apply_exported_packer_patch",
    "apply_dataset_info_yaml_cache_patch",
    "estimate_vision_row_tokens",
    "count_audio_input_ids_from_packed",
    "count_vision_input_ids",
    "get_audio_itembuilder",
    "get_vision_itembuilder",
]
