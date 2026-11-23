"""Train unit serialization helpers.

策略：
1. 不重新定义 train_unit pydantic 类型，**从原仓库 import**。
2. 用 `pickle` 把 train_unit pydantic 实例序列化成 bytes
   - pickle 走 pydantic 的 `__getstate__/__setstate__`，本质上就是基于 pydantic 定义的序列化
   - 完全保留所有信息（含 `AudioContent.audio_buffer: bytes | AudioSegment`、嵌套 BaseModel、Any 字段）
   - 反序列化时 import 对应类型后 `pickle.loads` 即可
3. 把 metadata（cls_module / cls_name / trace_info / dataset 名 等）单独存成 JSON
   - 便于 dispatch、按 cls_name 统计、跳过当前训练不关心的类型
4. 用 SDK 的 `Messages` 容器装载，与现有 sstable 工具链兼容：
   - `Messages.reserved_column` = JSON metadata
   - `Messages.messages[0].content[0].value.wav` = pickle bytes

Wire format (per sample / per Messages):
```json
{
  "v": 1,
  "cls_module": "modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type",
  "cls_name":   "MMConvTurnTrainUnit",
  "trace_info": {
      "dataset_group": "mm_sstable",
      "iterator_type": "static",
      "iterator_name": "mm_sstable_iterator",
      "dataset_name":  "Wenetspeech4TTSBasic",
      "usage":         "DEFAULT_USAGE,asr_conv,...",
      "sample_idx":    1234,
      "unit_idx":      0
  },
  "original_dataset_info_name": "Wenetspeech4TTSBasic-mb_data_v3",
  "size_pickle_bytes": 123456
}
```
"""

from __future__ import annotations

import importlib
import json
import pickle
from typing import Any, Dict, List, Optional, Tuple, Type

from modelbest_audio_dataset.core.shared.base_train_unit_iterator import (
    BaseTrainUnit,
    ColumnDataTraceInfo,
)
from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    Audio,
    Content,
    DocType,
    Messages,
    Metadata,
    Msg,
)
from pydantic import BaseModel, Field

from .external_audio import ExternalAudioReference

SCHEMA_VERSION = 2


class TrainUnitEnvelope(BaseModel):
    """Metadata 信封。`train_unit` 不放在 pydantic 里（pickle bytes 单独走 Audio）。"""

    v: int = Field(default=SCHEMA_VERSION, description="schema 版本")
    cls_module: str = Field(..., description="train_unit 类型所在 module 全限定名")
    cls_name: str = Field(..., description="train_unit 类型名")
    trace_info: Dict[str, Any] = Field(default_factory=dict, description="ColumnDataTraceInfo dict")
    original_dataset_info_name: str = Field(..., description="原始 dataset_info 名（含 -mb_data_v3 后缀）")
    size_pickle_bytes: int = Field(default=0, description="train_unit pickle 后字节数")
    external_audio_refs: List[ExternalAudioReference] = Field(default_factory=list)


def _qualified_class_name(obj: Any) -> Tuple[str, str]:
    cls = type(obj)
    return cls.__module__, cls.__name__


def _trace_info_to_jsonable(trace_info: Optional[ColumnDataTraceInfo]) -> Dict[str, Any]:
    if trace_info is None:
        return {}
    # `column_kclass` is a Type, can't be JSON. Drop it; downstream cls_module/cls_name 已有足够信息。
    data = trace_info.model_dump(mode="python")
    if "column_kclass" in data:
        column_kclass = data["column_kclass"]
        if isinstance(column_kclass, type):
            data["column_kclass"] = f"{column_kclass.__module__}.{column_kclass.__name__}"
        else:
            data["column_kclass"] = str(column_kclass)
    return data


def serialize_train_unit_to_messages(
    train_unit: BaseTrainUnit,
    trace_info: Optional[ColumnDataTraceInfo],
    *,
    original_dataset_info_name: str,
    external_audio_refs: Optional[List[ExternalAudioReference]] = None,
) -> Messages:
    """把 (train_unit, trace_info) 打包成 SDK `Messages`，可直接喂给 MbTableBuilder.write。"""
    cls_module, cls_name = _qualified_class_name(train_unit)
    pickle_bytes = pickle.dumps(train_unit, protocol=pickle.HIGHEST_PROTOCOL)

    envelope = TrainUnitEnvelope(
        v=SCHEMA_VERSION,
        cls_module=cls_module,
        cls_name=cls_name,
        trace_info=_trace_info_to_jsonable(trace_info),
        original_dataset_info_name=original_dataset_info_name,
        size_pickle_bytes=len(pickle_bytes),
        external_audio_refs=external_audio_refs or [],
    )

    msg_list = [
        Msg(
            role="",
            content=[
                Content(
                    dtype=DocType.AUDIO,
                    value=Audio(wav=pickle_bytes, text="", tokens=[]),
                )
            ],
        )
    ]
    return Messages(
        msg_list,
        Metadata(),
        reserved_column=envelope.model_dump_json(),
    )


def _resolve_class(cls_module: str, cls_name: str) -> Type[BaseTrainUnit]:
    module = importlib.import_module(cls_module)
    cls = getattr(module, cls_name, None)
    if cls is None:
        raise ImportError(f"cannot import {cls_module}.{cls_name}")
    if not (isinstance(cls, type) and issubclass(cls, BaseTrainUnit)):
        raise TypeError(f"{cls_module}.{cls_name} is not a BaseTrainUnit subclass")
    return cls


def deserialize_messages_to_train_unit(
    messages: Messages,
    *,
    strict_cls_check: bool = True,
) -> Tuple[BaseTrainUnit, TrainUnitEnvelope]:
    """从 SDK `Messages` 还原 (train_unit_instance, envelope)。"""
    envelope = TrainUnitEnvelope.model_validate_json(messages.reserved_column)
    pickle_bytes = messages.messages[0].content[0].value.wav
    train_unit = pickle.loads(pickle_bytes)

    if strict_cls_check:
        expected_cls = _resolve_class(envelope.cls_module, envelope.cls_name)
        if not isinstance(train_unit, expected_cls):
            raise TypeError(
                f"deserialized object is {type(train_unit).__module__}.{type(train_unit).__name__}, "
                f"expected {envelope.cls_module}.{envelope.cls_name}"
            )

    return train_unit, envelope


def reconstruct_trace_info(envelope: TrainUnitEnvelope) -> Optional[ColumnDataTraceInfo]:
    """从 envelope 还原 ColumnDataTraceInfo（best-effort，column_kclass 改回字符串占位）。"""
    if not envelope.trace_info:
        return None
    data = dict(envelope.trace_info)
    # ColumnDataTraceInfo expects column_kclass: Type[...]; 用字符串无法直接还原。
    # 这里直接丢掉，留给调用方按需重建。
    data.pop("column_kclass", None)
    try:
        return ColumnDataTraceInfo.model_validate(data)
    except Exception:
        return None
