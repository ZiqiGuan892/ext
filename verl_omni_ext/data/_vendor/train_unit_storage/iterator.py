"""ExportedTrainUnit 迭代器：把 column_data 中已经反序列化的 train_unit 直接 yield 出去。

**关键点：恢复 envelope.trace_info.usage 到 trace_info / doc.usage**

YAML 里只能写一个固定的 usage 字段，但每条 exported sstable 记录其实带着
自己的「原始 usage」（envelope.trace_info.usage）。下游 packer / processor
强依赖 `doc.usage` 路由（has_usage_mode(doc.usage, ...)），所以必须按
sample 把 usage 恢复到 doc 上。

机制：
1. 我们在 `__next__` 里 mutate 入参 `column_data_trace_info`，让
   `MBDataloaderSegment` 在 yield 后做的 `copy.copy(trace_info)` 拷到正确的
   usage 字段。
2. `doc.usage` 是从 YAML 拿到的，无法在 iterator 里直接改。所以我们额外
   提供一个 monkey-patch（见 `train_unit_storage/bootstrap.py`），在
   `CustomAudioPackerV3.__call__` 入口处把 `doc.usage` 同步成
   `doc.udd.trace_info.usage`。两个手段缺一不可。
"""
from __future__ import annotations

from typing import Iterator, Type

from modelbest_audio_dataset.core.shared import (
    BaseTrainUnitIteratorFromStaticColumnData,
    ColumnDataTraceInfo,
)
from modelbest_audio_dataset.core.shared.base_train_unit_iterator import (
    BaseTrainUnit,
    FatalTrainUnitError,
)

from .column import ExportedTrainUnitColumn, ExportedTrainUnitColumnData
from .external_audio import materialize_external_audio
from .group import ExportedTrainUnitGroup


@ExportedTrainUnitGroup.register_static_iterator
class ExportedTrainUnitIterator(
    BaseTrainUnitIteratorFromStaticColumnData[
        ExportedTrainUnitColumnData, BaseTrainUnit
    ]
):
    """单 sample 单 unit 的「透传」迭代器。

    输入：`ExportedTrainUnitColumnData`，里面 `train_unit_obj` 已经是
    原仓库的 pydantic 实例（`MMConvTurnTrainUnit` 等），同时 `envelope`
    携带了原始 trace_info。
    输出：原样 yield train_unit；额外修改入参 `column_data_trace_info` 的
    usage / iterator_name / dataset_name，让下游拿到的 `trace_info_unit`
    匹配原始 schema。
    """

    def __init__(
        self,
        column_data_trace_info: ColumnDataTraceInfo,
        column_data: ExportedTrainUnitColumnData,
        **kwargs,
    ):
        super().__init__(column_data_trace_info, column_data)
        self._yielded = False

    @classmethod
    def column_kclass(cls) -> Type[ExportedTrainUnitColumn]:
        return ExportedTrainUnitColumn

    @classmethod
    def unit_kclass(cls) -> Type[BaseTrainUnit]:
        # 真实输出类型由 envelope 决定；这里只能填基类，
        # `MBDataloaderSegment` 仅校验 isinstance(train_unit, BaseTrainUnit)。
        return BaseTrainUnit

    @classmethod
    def iterator_name(cls) -> str:
        return "exported_train_unit_iterator"

    def __iter__(self) -> Iterator[BaseTrainUnit]:
        return self

    def __next__(self) -> BaseTrainUnit:
        if self._yielded:
            raise StopIteration
        self._yielded = True

        train_unit = self.column_data.train_unit_obj
        if train_unit is None:
            raise RuntimeError(
                "ExportedTrainUnitColumnData.train_unit_obj is None; deserialization failed"
            )
        if not isinstance(train_unit, BaseTrainUnit):
            raise TypeError(
                f"deserialized object is not a BaseTrainUnit: {type(train_unit)}"
            )

        envelope = self.column_data.envelope
        env_trace = envelope.trace_info or {}

        if envelope.external_audio_refs:
            try:
                materialize_external_audio(
                    train_unit,
                    envelope.external_audio_refs,
                    self.column_data_trace_info.audio_root,
                )
            except Exception as error:
                raise FatalTrainUnitError(f"external audio loading failed: {error}") from error

        # 1) 还原 train_unit.unit_idx（让下游 trace 与原始训练时一致）
        env_unit_idx = env_trace.get("unit_idx")
        if env_unit_idx is not None:
            try:
                train_unit.unit_idx = int(env_unit_idx)
            except Exception:
                pass

        # 2) mutate 入参 trace_info — segment 之后会对它做 shallow copy
        #    所以这里改的字段会传给 `doc.udd.trace_info`
        orig_usage = env_trace.get("usage")
        if orig_usage:
            self.column_data_trace_info.usage = orig_usage

        orig_iter_name = env_trace.get("iterator_name")
        if orig_iter_name:
            # 仅用作下游 trace 信息，不影响 segment 的 dispatch
            # （dispatch 已经在 segment 里发生，根据 YAML 上的 iterator_name 选了我们）
            self.column_data_trace_info.iterator_name = orig_iter_name

        orig_dataset_name = env_trace.get("dataset_name")
        if orig_dataset_name:
            self.column_data_trace_info.dataset_name = orig_dataset_name

        orig_dataset_group = env_trace.get("dataset_group")
        if orig_dataset_group:
            self.column_data_trace_info.dataset_group = orig_dataset_group

        return train_unit
