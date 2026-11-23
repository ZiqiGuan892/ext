"""ExportedTrainUnit 静态列定义。

每条 SStable 记录是一个 (envelope_json, pickle_bytes) 对，envelope 中说明了
原 train_unit 的 cls_module / cls_name / trace_info / 原始 dataset_info_name。

读取阶段（iterator）会按 cls_module/cls_name 还原成对应的 pydantic 实例。
"""

from __future__ import annotations

import os
import threading
from typing import List, Type

from typing_extensions import Self

from metadata_api_service.metadata_store import BaseMetadataStore
from modelbest_audio_dataset.core.shared import (
    BaseStaticColumn,
    BaseStaticColumnData,
    FileConfig,
    ValidationData,
)
from modelbest_audio_dataset.core.shared.schema import MBDatasetStaticColumnStorageSetting
from modelbest_audio_dataset.modelbest_sdk_toolkits import Messages, IdxTrace

from .group import ExportedTrainUnitGroup
from .serialization import (
    TrainUnitEnvelope,
    deserialize_messages_to_train_unit,
    serialize_train_unit_to_messages,
)


def _formal_storage_attested() -> bool:
    """Whether this process inherits a successful formal storage preflight."""
    return os.environ.get("FORMTRAIN_EXPORTED_STORAGE_ATTESTED", "").strip() == "1"


class ExportedTrainUnitColumnData(BaseStaticColumnData):
    """承载 (envelope, pickle_bytes, train_unit) 的列数据。

    数据从 SStable 读上来后立即反序列化为 train_unit pydantic 实例，
    iterator 直接透传这个实例（保持原始类型）。
    """

    envelope: TrainUnitEnvelope
    pickle_bytes: bytes
    # 反序列化后的 train_unit 实例。Any 类型以避免 pydantic 校验 BaseModel 嵌套时
    # 严格匹配 cls_module/cls_name 失败；下游消费方需要按 envelope.cls_name dispatch。
    train_unit_obj: object = None

    model_config = {"arbitrary_types_allowed": True}

    @classmethod
    def from_messages(cls, messages: Messages) -> Self:
        train_unit, envelope = deserialize_messages_to_train_unit(
            messages, strict_cls_check=False
        )
        pickle_bytes = messages.messages[0].content[0].value.wav
        return cls(
            envelope=envelope,
            pickle_bytes=pickle_bytes,
            train_unit_obj=train_unit,
        )

    def to_messages(self) -> Messages:
        # to_messages 一般用于回写；这里复用 train_unit + envelope 重新打包，
        # 避免 pickle_bytes 与 envelope 脱钩。
        if self.train_unit_obj is None:
            raise RuntimeError(
                "train_unit_obj is None; cannot rebuild Messages. "
                "If you only have pickle_bytes, construct envelope+messages manually via serialization helpers."
            )
        from modelbest_audio_dataset.core.shared.base_train_unit_iterator import ColumnDataTraceInfo

        trace_info = None
        # 重建 trace_info（best-effort），失败也无影响——column_kclass 字段在 envelope 里是字符串。
        try:
            data = dict(self.envelope.trace_info)
            data.pop("column_kclass", None)
            trace_info = ColumnDataTraceInfo.model_validate(data)
        except Exception:
            trace_info = None

        return serialize_train_unit_to_messages(
            self.train_unit_obj,  # type: ignore[arg-type]
            trace_info,
            original_dataset_info_name=self.envelope.original_dataset_info_name,
            external_audio_refs=self.envelope.external_audio_refs,
        )

    @property
    def file_config(self) -> FileConfig:
        sample_idx = self.envelope.trace_info.get("sample_idx", 0)
        unit_idx = self.envelope.trace_info.get("unit_idx", 0) or 0
        return FileConfig(file_name=f"{self.envelope.cls_name}_{sample_idx}_{unit_idx}.bin")

    @property
    def validation_data(self) -> ValidationData:
        return ValidationData(
            idx_trace=IdxTrace.mock(),
            duration=0.0,
            wav_file_path="",
            status="success",
            message=(
                f"cls={self.envelope.cls_module}.{self.envelope.cls_name} "
                f"original_dataset={self.envelope.original_dataset_info_name}"
            ),
        )


@ExportedTrainUnitGroup.register_static_column
class ExportedTrainUnitColumn(BaseStaticColumn[ExportedTrainUnitColumnData]):
    """`exported_train_unit_blob` 列：每个 partition 对应一个原始数据集。"""

    _load_lock = threading.Lock()
    _extra_column_dirs: List[str] = []

    @classmethod
    def data_kclass(cls) -> Type[ExportedTrainUnitColumnData]:
        return ExportedTrainUnitColumnData

    @classmethod
    def column_name(cls) -> str:
        return "exported_train_unit_blob"

    @classmethod
    def extend_column_dirs_from_env(cls) -> List[str]:
        """从环境变量补充 column_dirs（EXPORT_COLUMN_DIRS / DATA_ROOT 自动探测）。"""
        extra: List[str] = []

        explicit = os.environ.get("EXPORT_COLUMN_DIRS", "").strip()
        if explicit:
            extra.extend(p.strip() for p in explicit.split(",") if p.strip())

        for env_key in ("EXPORT_DATA_ROOT", "DATA_ROOT"):
            root = os.environ.get(env_key, "").strip()
            if not root:
                continue
            root = os.path.abspath(root)
            if not os.path.isdir(root):
                continue
            try:
                for entry in sorted(os.listdir(root)):
                    if entry.startswith("."):
                        continue
                    group_dir = os.path.join(root, entry)
                    merged = os.path.join(group_dir, "data_merged")
                    if os.path.isdir(merged):
                        extra.append(os.path.abspath(merged))
            except OSError:
                continue

        merged_unique = list(dict.fromkeys(os.path.abspath(p) for p in extra))
        cls._extra_column_dirs = list(
            dict.fromkeys(list(cls._extra_column_dirs) + merged_unique)
        )
        return cls._extra_column_dirs

    @classmethod
    def _all_column_dirs(cls, storage_setting: MBDatasetStaticColumnStorageSetting) -> List[str]:
        cls.extend_column_dirs_from_env()
        return list(
            dict.fromkeys(
                list(storage_setting.column_dirs) + list(cls._extra_column_dirs)
            )
        )

    @classmethod
    def _scan_column_dirs(cls, column_dirs: List[str]) -> dict[str, str]:
        found: dict[str, str] = {}
        for column_dir in column_dirs:
            if not os.path.exists(column_dir):
                print(
                    f"Warning: column_dir文件夹不存在: {column_dir}。请在storage_setting.yaml中检查配置。",
                    flush=True,
                )
                continue
            try:
                entries = os.listdir(column_dir)
            except OSError as exc:
                print(f"Warning: 无法列出 column_dir {column_dir}: {exc}", flush=True)
                continue
            for dataset_name in entries:
                if dataset_name.startswith("."):
                    continue
                partition_path = os.path.join(column_dir, dataset_name)
                if os.path.isdir(partition_path):
                    if dataset_name in found:
                        found[dataset_name] = cls._resolve_duplicate_partition_path(
                            dataset_name,
                            found[dataset_name],
                            partition_path,
                        )
                    else:
                        found[dataset_name] = partition_path
        return found

    @classmethod
    def load_storage_setting(
        cls,
        storage_setting: MBDatasetStaticColumnStorageSetting,
        metadata_store: BaseMetadataStore,
    ) -> None:
        """加载存储设置：合并多次 load 的扫描结果，并合并环境变量中的 column_dirs。"""
        if os.environ.get("OMNI_DATALOADER") != "1":
            return super().load_storage_setting(storage_setting, metadata_store)
        with cls._load_lock:
            if storage_setting.column_name != cls.column_name():
                raise ValueError(
                    f"静态列 {storage_setting.column_name} 与 {cls.column_name()} 不匹配"
                )

            all_dirs = cls._all_column_dirs(storage_setting)
            prev_map = dict(cls._dataset_name_to_partition_path)
            prev_validated = set(cls._validated_dataset_names)

            cls._metadata_store = metadata_store
            cls._column_dirs = all_dirs

            try:
                from train_unit_storage.startup_caches import (
                    load_partition_maps,
                    save_partition_maps,
                )
            except Exception:
                load_partition_maps = None
                save_partition_maps = None

            cached = (
                load_partition_maps(all_dirs) if load_partition_maps is not None else None
            )
            if cached is not None:
                cached_map, cached_validated = cached
                merged_map = dict(prev_map)
                for dataset_name, partition_path in cached_map.items():
                    if dataset_name in merged_map:
                        merged_map[dataset_name] = cls._resolve_duplicate_partition_path(
                            dataset_name,
                            merged_map[dataset_name],
                            partition_path,
                        )
                    else:
                        merged_map[dataset_name] = partition_path
                cls._dataset_name_to_partition_path = merged_map
                cls._validated_dataset_names = prev_validated | set(cached_validated)
                return

            new_entries = cls._scan_column_dirs(all_dirs)
            merged_map = dict(prev_map)
            for dataset_name, partition_path in new_entries.items():
                if dataset_name in merged_map:
                    merged_map[dataset_name] = cls._resolve_duplicate_partition_path(
                        dataset_name,
                        merged_map[dataset_name],
                        partition_path,
                    )
                else:
                    merged_map[dataset_name] = partition_path

            cls._dataset_name_to_partition_path = merged_map
            cls._validated_dataset_names = prev_validated
            if _formal_storage_attested():
                cls._validated_dataset_names.update(new_entries)
                print(
                    "[formtrain_storage] reused formal audio attestation: "
                    f"{len(new_entries)} exported datasets; "
                    "deep per-rank partition validation skipped",
                    flush=True,
                )
            else:
                for dataset_name, partition_path in new_entries.items():
                    if cls.check_if_dataset_available(partition_path, dataset_name):
                        cls._validated_dataset_names.add(dataset_name)
            if save_partition_maps is not None:
                save_partition_maps(
                    all_dirs,
                    cls._dataset_name_to_partition_path,
                    cls._validated_dataset_names,
                )

    @classmethod
    def register_partition_if_exists(cls, dataset_name: str) -> bool:
        """若磁盘上存在分区目录，则注册到列映射（供 dataset_info 校验前惰性发现）。"""
        with cls._load_lock:
            cls.extend_column_dirs_from_env()
            all_dirs = list(
                dict.fromkeys(list(cls._column_dirs) + list(cls._extra_column_dirs))
            )
            for column_dir in all_dirs:
                partition_path = os.path.join(column_dir, dataset_name)
                if not os.path.isdir(partition_path):
                    continue
                if dataset_name in cls._dataset_name_to_partition_path:
                    cls._dataset_name_to_partition_path[dataset_name] = (
                        cls._resolve_duplicate_partition_path(
                            dataset_name,
                            cls._dataset_name_to_partition_path[dataset_name],
                            partition_path,
                        )
                    )
                else:
                    cls._dataset_name_to_partition_path[dataset_name] = partition_path
                if _formal_storage_attested() or cls.check_if_dataset_available(
                    partition_path, dataset_name
                ):
                    cls._validated_dataset_names.add(dataset_name)
                return True
            return False

    @classmethod
    def format_partition_lookup_hint(cls, dataset_name: str) -> str:
        cls.extend_column_dirs_from_env()
        all_dirs = list(
            dict.fromkeys(list(cls._column_dirs) + list(cls._extra_column_dirs))
        )
        expected = [os.path.join(d, dataset_name) for d in all_dirs]
        return (
            f"dataset_name '{dataset_name}' 未在 exported_train_unit 组中发现。\n"
            f"  当前 column_dirs: {all_dirs or '(empty)'}\n"
            f"  期望分区路径（其一存在即可）: {expected or '(无)'}\n"
            f"  建议: export EXPORT_COLUMN_DIRS=/path/to/data_merged "
            f"或 export DATA_ROOT=/path/to/export输出根目录"
        )
