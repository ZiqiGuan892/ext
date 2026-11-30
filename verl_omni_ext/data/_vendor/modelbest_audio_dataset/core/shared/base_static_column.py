#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: base_static_column.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-13
创建时间: 19:58:37
描述: 定义一个抽象静态列
一个静态列从一个SStableFolder中读取若干条数据
SStable的结构是可以通过Messages进行序列化与反序列化的
与Message底层的数据结构的转换在此封装

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import os
import random
import threading
from contextlib import nullcontext

_LOAD_STORAGE_SETTING_LOCK = threading.Lock()
import time
import numpy as np
from abc import ABC, abstractmethod
import tqdm
from functools import partial
from typing import Type, Generic, TypeVar, List, Callable, overload, Tuple, Generator, Dict
from typing_extensions import Self
from pydantic import BaseModel, ConfigDict
from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    Messages, IdxTrace, MbTablePartition, MbTablePartitionIterator, ProcessPoolMbTablePartitionReader, MbTableIterator, MbTablePartitionBroadcastData)
from modelbest_audio_dataset.core.shared.schema import FileConfig, MBDatasetStaticColumnStorageSetting, ValidationData
from metadata_api_service.metadata_store import (
    BaseMetadataStore,
    MetadataQueryResponse,
    MetadataRevisionSummary,
    MetadataSnapshot,
    MetadataUpdateContext,
)
from modelbest_audio_dataset.utils.audio import save_bytes_to_mp3


class BaseStaticColumnData(ABC, BaseModel):
    """
    静态列数据，固化存储在磁盘上的单一数据格式
    一列数据存储在一个文件夹中
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    @abstractmethod
    def from_messages(cls, message: Messages) -> Self:
        raise NotImplementedError

    @abstractmethod
    def to_messages(self) -> Messages:
        raise NotImplementedError

    @classmethod
    def from_bin(cls, bin: bytes) -> Self:
        messages = Messages.deserialize(bin)
        return cls.from_messages(messages)

    def to_bin(self) -> bytes:
        messages = self.to_messages()
        return messages.serialize()

    @property
    def validation_data(self) -> ValidationData:
        raise NotImplementedError(
            "validation_data 需要子类实现 以验证数据的跨列对齐特性。除了原始列之外，最好都存储足够的信息以获取ValidationData")


TBaseStaticColumnData = TypeVar(
    "TBaseStaticColumnData", bound=BaseStaticColumnData)

TProcessFuncResult = TypeVar("TProcessFuncResult")


class BaseStaticColumn(ABC, Generic[TBaseStaticColumnData]):
    """静态列基类是一个泛型抽象基类

    本框架为列存储方案，列的概念在两个维度上
    1. 以数据组为一个表格
    行 = 数据集名（dataset_name）
    列 = 静态列子类 TBaseStaticColumn = 某一类数据结构
    单元格 = 静态列子类实例 TBaseStaticColumn.from_registered(dataset_name) = 某个数据集的某个特征的落盘存储
    2. 以一个数据集为一个表格
    行 = 单条数据的行号 (sample_idx)
    列 = 静态列子类绑定的数据结构 TBaseStaticColumnData
    单元格 = 某条某个数据特征的数据结构

    列分为动态列和静态列，先定义静态列再定义动态列，
    静态列是原子的不可再分的落盘的。
    动态列是静态列的组合，不会落盘，是动态构建的，并进行二次加工。
    本类仅讨论静态列。

    # 核心概念: 
    1. 静态列基类
        基类 = 基础契约 + 通用方法
        基础契约是必须遵守的规范:
            a. 某列某数据集的数据，以等价于 sdk 中 MbtablePartition 类的形式存储 (一个文件夹中若干SStable文件) 
            b. 使用 MbtablePartition 的 metadata 作为列的 metadata，进行行的编号。
            c. 某列数据的任何数据集的任何行，数据结构必须一样，定义为 TBaseStaticColumnData 范型
            d. 在子类中，必须实现 data_kclass 方法以定义 TBaseStaticColumnData 类型的具体类型
            e. 在子类中，必须实现 column_name 方法以定义列的自定义名称
            f. 一个数据组的一个数据集的不同静态列，是行对应的，他们的 metadata 是共享的，对于任何相同的行号，数据在列之间是配对的。
        通用方法: 当一个列遵守基础契约后，可以便捷的使用的方法, 例如，
            pick_one_sample 读取某列数据的某个数据集的某行数据到内存

    2. 静态列子类
    通过在子类中声明具体的 ColumnData 类型 和 column_name，来定义一个具体的一类静态列

    3. 子类实例
    子类实例 = 子类 + 数据集名称
    也可以理解为 这个数据集的这个列
    只有构建子类实例后，才接入具体的数据，才能使用基类的通用方法

    # 设计原则 (Design Principles)
    1. 使用范型保证了类型安全, 利于下游代码在开发阶段，可以通过静态推断，尽早发现类型错误
    2. 使用 OOP 而不是函数式编程，避免重复构建 MbTablePartition 对象
    3. 使用外观模式(Facade Pattern)，将 Column 实例作为统一入口提供语义化API功能

    # 例子 
    以下代码具有如下含义
    1. 定义了一种数据列，命名为 custom_column，且每个具体的数据集的每一行数据，都为 CustomColumnData 类型
    2. 加载这种数据列的 custom_dataset_name 数据集，从中取出第 0 行数据到内存，返回值会被静态推断为 CustomColumnData 类型

    ```python
    class CustomColumnData(BaseStaticColumnData):
        custom_key: CustomType = Field(..., description="一个自定义类型")

    class CustomColumn(BaseStaticColumn[CustomColumnData]):
        @classmethod
        def data_kclass(cls) -> Type[CustomColumnData]:
            return CustomColumnData

        @classmethod
        def column_name(cls) -> str:
            return "custom_column"

    column_obj = CustomColumn.from_registered("custom_dataset_name")
    data = column_obj.pick_one_sample(0)
    ```
    """
    _column_dirs: List[str] = []
    _dataset_name_to_partition_path: Dict[str, str] = {}
    _validated_dataset_names: set[str] = set()
    _metadata_store: BaseMetadataStore | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._column_dirs = []
        cls._dataset_name_to_partition_path = {}
        cls._validated_dataset_names = set()
        cls._metadata_store = None

    @classmethod
    @abstractmethod
    def data_kclass(cls) -> Type[TBaseStaticColumnData]:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def column_name(cls) -> str:
        raise NotImplementedError

    def __init__(self, partition_path: str, dataset_name: str | None = None) -> None:
        """
        本地临时partiion文件夹加载，建议只在dev模式使用
        不会基于metadata列构建,而是基于partition_path构建（如果已有sdk cache也会加速构建）
        若使用注册的，推荐使用from_registered方法
        Args:
            partition_path (str): 本地临时partiion文件夹路径
            dataset_name (str): 数据集名称 （用于存储命名）默认为None，此时使用 partition_path 的 basename 作为数据集名称
        """
        if dataset_name is None:
            dataset_name = os.path.basename(partition_path)
        self.partition_path = partition_path
        self.dataset_name = dataset_name
        try:
            self.partition = MbTablePartition(self.partition_path)
        except Exception as e:
            print(
                f"建立partition失败: partition_path=`{self.partition_path}`, dataset_name=`{self.dataset_name}`")
            raise e

    @classmethod
    def load_storage_setting(
        cls,
        storage_setting: MBDatasetStaticColumnStorageSetting,
        metadata_store: BaseMetadataStore,
    ) -> None:
        """
        加载存储设置
        会扫描所有column_dirs，将在磁盘上找到的所有数据集作为物理数据集列表。
        然后对它们进行一次性检查，将通过元数据校验的存入一个单独的验证数据集列表。
        """
        with _LOAD_STORAGE_SETTING_LOCK if os.environ.get("OMNI_DATALOADER") == "1" else nullcontext():
            cls._metadata_store = metadata_store
            if storage_setting.column_name != cls.column_name():
                raise ValueError(
                    f"静态列 {storage_setting.column_name} 与 {cls.column_name()} 不匹配")
            cls._column_dirs = storage_setting.column_dirs
            cls._dataset_name_to_partition_path = {}
            cls._validated_dataset_names = set()

            # 1. 扫描并记录所有物理上存在的数据集
            for column_dir in cls._column_dirs:
                if not os.path.exists(column_dir):
                    print(
                        f"Warning: column_dir文件夹不存在: {column_dir}。请在storage_setting.yaml中检查配置。")
                    continue
                for dataset_name in os.listdir(column_dir):
                    # 过滤掉隐藏目录（如 .sdk_metadata_cache）
                    if dataset_name.startswith('.'):
                        continue
                    partition_path = os.path.join(column_dir, dataset_name)
                    if os.path.isdir(partition_path):
                        if dataset_name in cls._dataset_name_to_partition_path:
                            cls._dataset_name_to_partition_path[dataset_name] = cls._resolve_duplicate_partition_path(
                                dataset_name,
                                cls._dataset_name_to_partition_path[dataset_name],
                                partition_path,
                            )
                        else:
                            cls._dataset_name_to_partition_path[dataset_name] = partition_path

            # 2. 对所有物理数据集进行一次性校验
            for dataset_name, partition_path in cls._dataset_name_to_partition_path.items():
                if cls.check_if_dataset_available(partition_path, dataset_name):
                    cls._validated_dataset_names.add(dataset_name)

    @classmethod
    def _list_partition_entries(cls, partition_path: str) -> List[str]:
        """列出分区下的非隐藏文件/目录名。"""
        try:
            return sorted(
                entry for entry in os.listdir(partition_path)
                if not entry.startswith('.')
            )
        except Exception:
            return []

    @classmethod
    def _is_available_partition_candidate(cls, dataset_name: str, partition_path: str) -> bool:
        """在扫描阶段安全地判断某个候选分区是否可用。"""
        try:
            return cls.check_if_dataset_available(partition_path, dataset_name)
        except Exception:
            return False

    @classmethod
    def _resolve_duplicate_partition_path(
        cls,
        dataset_name: str,
        existing_path: str,
        new_path: str,
    ) -> str:
        """
        处理同名数据集在多个根目录中重复出现的情况。

        迁移场景下，常见情况是：
        1. 一个路径只剩空壳目录，另一个路径是真实数据。
        2. 两个路径是同一份数据的镜像，文件名集合完全一致。
        这两种情况下可以自动消歧；其余有歧义的重复仍然报错。
        """
        existing_entries = cls._list_partition_entries(existing_path)
        new_entries = cls._list_partition_entries(new_path)

        if existing_entries and existing_entries == new_entries:
            print(
                f"Info: 静态列 {cls.column_name()} 数据集名称 {dataset_name} "
                f"在 {existing_path} 和 {new_path} 中重复，但文件集合一致，保留先扫描到的路径。",
                flush=True,
            )
            return existing_path

        if not existing_entries and new_entries:
            print(
                f"Info: 静态列 {cls.column_name()} 数据集名称 {dataset_name} "
                f"在 {existing_path} 中为空目录，切换到非空路径 {new_path}。",
                flush=True,
            )
            return new_path

        if existing_entries and not new_entries:
            print(
                f"Info: 静态列 {cls.column_name()} 数据集名称 {dataset_name} "
                f"在 {new_path} 中为空目录，保留非空路径 {existing_path}。",
                flush=True,
            )
            return existing_path

        existing_available = cls._is_available_partition_candidate(
            dataset_name, existing_path)
        new_available = cls._is_available_partition_candidate(
            dataset_name, new_path)

        if existing_available and not new_available:
            print(
                f"Info: 静态列 {cls.column_name()} 数据集名称 {dataset_name} "
                f"重复出现，但只有 {existing_path} 通过 metadata 校验，保留该路径。",
                flush=True,
            )
            return existing_path

        if new_available and not existing_available:
            print(
                f"Info: 静态列 {cls.column_name()} 数据集名称 {dataset_name} "
                f"重复出现，但只有 {new_path} 通过 metadata 校验，切换到该路径。",
                flush=True,
            )
            return new_path

        raise ValueError(
            f"静态列 {cls.column_name()} 数据集名称 {dataset_name} 在 {existing_path} 和 {new_path} 中重复，"
            "且无法自动判断应使用哪一个路径。请清理重复目录或收窄 storage_setting 配置。"
        )

    @classmethod
    def check_if_dataset_available(cls, partition_path: str, dataset_name: str) -> bool:
        """
        比较：
        A: partition_path 的文件夹下所有文件名
        B: dataset_name 的 metadata 列中 metadata.json 校验文件中的文件名
        如果A和B的文件名集合相同，则认为数据集可用。
        如果metadata不存在，则认为数据集不可用。
        """
        if not cls.metadata_exists(dataset_name):
            return False
        metadata = cls.get_metadata_from_column(dataset_name)
        if set(metadata.file_name_list) != set(os.listdir(partition_path)):
            return False
        return True

    @classmethod
    def available_dataset_names(cls, compare_metadata: bool = True) -> List[str]:
        """
        获取所有可用的数据集名称。

        Args:
            compare_metadata (bool):
                - True (默认): 只返回通过元数据校验的数据集 (快, 从缓存读取)。
                - False: 返回在磁盘上找到的所有数据集 (快, 从缓存读取)。
        """
        if compare_metadata:
            return sorted(list(cls._validated_dataset_names))
        else:
            return sorted(list(cls._dataset_name_to_partition_path.keys()))

    @classmethod
    def update_all_metadata(cls, forced: bool = False) -> None:
        """
        更新所有metadata
        forced 为True时，会强制更新metadata, 否则只会在metadata不存在时更新
        """
        for dataset_name in cls.available_dataset_names(compare_metadata=False):
            try:
                cls.update_metadata(dataset_name, forced)
            except Exception as e:
                print(
                    f"更新metadata失败: {dataset_name}, 错误: {e}", flush=True)

    @classmethod
    def _require_metadata_store(cls) -> BaseMetadataStore:
        if cls._metadata_store is None:
            raise ValueError(
                "metadata backend 未设置, 请确保已经正确加载 storage_setting YAML"
            )
        return cls._metadata_store

    @classmethod
    def metadata_path(cls, dataset_name: str) -> str:
        """
        获取metadataFile路径
        """
        return cls._require_metadata_store().ref(dataset_name)

    @classmethod
    def metadata_exists(cls, dataset_name: str) -> bool:
        return cls._require_metadata_store().exists(dataset_name)

    @classmethod
    def metadata_history(
        cls,
        dataset_name: str,
        limit: int = 20,
        offset: int = 0,
    ) -> List[MetadataRevisionSummary]:
        return cls._require_metadata_store().history(dataset_name, limit, offset)

    @classmethod
    def metadata_query(
        cls,
        *,
        dataset_name: str | None = None,
        dataset_name_contains: str | None = None,
        partition_path_contains: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> MetadataQueryResponse:
        return cls._require_metadata_store().query(
            dataset_name=dataset_name,
            dataset_name_contains=dataset_name_contains,
            partition_path_contains=partition_path_contains,
            limit=limit,
            offset=offset,
        )

    @classmethod
    def metadata_revision(cls, dataset_name: str, revision_id: int) -> MetadataSnapshot:
        metadata_store = cls._require_metadata_store()
        get_revision = getattr(metadata_store, "get_revision", None)
        if get_revision is None:
            raise NotImplementedError(
                f"metadata backend `{metadata_store.backend_name}` 不支持 revision 查询"
            )
        return get_revision(dataset_name, revision_id)

    @classmethod
    def update_metadata(cls, dataset_name: str, forced: bool = False) -> None:
        """
        更新metadata
        forced 为True时，会强制更新metadata, 否则只会在metadata不存在时更新
        """
        partition_path = cls._dataset_name_to_partition_path[dataset_name]
        metadata_ref = cls.metadata_path(dataset_name)
        metadata_exists = cls.metadata_exists(dataset_name)
        if not metadata_exists or forced:
            print(
                f"Column `{cls.column_name()}` dataset_name=`{dataset_name}`: 开始读取`{partition_path}`并写入 metadata 到`{metadata_ref}`, exist={metadata_exists}, forced={forced}",
                flush=True,
            )
            t = time.time()
            # 如果文件夹下为空则跳过提取
            if not os.listdir(partition_path):
                print(
                    f"Column `{cls.column_name()}` dataset_name=`{dataset_name}`: 文件夹为空, 跳过提取metadata", flush=True)
                return
            # TODO 这里目前需要先构建后再删除一下缓存 然后再构建 否则会直接读取到缓存，从而达不到更新的效果
            metadata = MbTablePartitionBroadcastData.from_partition_path(
                partition_path)
            metadata.delete_json_cache_for_partition(partition_path)
            metadata = MbTablePartitionBroadcastData.from_partition_path(
                partition_path)
            metadata.partition_path = partition_path
            summary = cls._require_metadata_store().save(
                dataset_name,
                metadata,
                MetadataUpdateContext.default(),
            )
            t = time.time() - t
            print(
                f"更新metadata成功: {dataset_name}, 耗时 {t:.2f}s, backend={cls._require_metadata_store().backend_name}, revision_id={summary.revision_id}, storage_ref={summary.storage_ref}",
                flush=True,
            )

    @classmethod
    def from_registered(cls, dataset_name: str, validation_mode: bool = False, forced_update_cache: bool = False) -> Self:
        """
        通过数据集名称初始化已注册的静态列
        需要先调用过MBDatasetCenter.load_storage_setting方法加载配置文件
        调用后会在.sdk_metadata_cache中的对应具体的partition路径中拷贝一份metadata.json，用于快速构建
        否则通常情况下，使用metadata列的缓存文件，会瞬间构建
        Args:
            dataset_name (str): 数据集名称
            validation_mode (bool): 是否为验证模式, 在验证模式下，从路径中读取partition获取metadata与缓存文件对比, 不一致会raise
                否则通常情况下，使用metadata列的缓存文件，会瞬间构建
            forced_update_cache (bool): 若sdk cache中json存在，是否使用metadata列的json覆盖。如果partition内容发生更改，可以使用覆盖模式。
        """
        if dataset_name not in cls._dataset_name_to_partition_path:
            raise ValueError(
                f"数据集名称 {dataset_name} 不存在于列 {cls.column_name()} 中, 请检查storage_setting YAML文件 是否配置正确，目前该列的目录为: {cls._column_dirs}, 并调用了MBDatasetCenter.load_storage_setting方法加载配置文件")
        partition_path = cls._dataset_name_to_partition_path[dataset_name]
        # 从metadata列的json中获取通用metadata
        metadata = cls.get_metadata_from_column(dataset_name)
        if validation_mode:
            # 实际读取partition和metadata对比
            metadata.validate_json_cache_by_reading_partition()

        # 把缓存json保存到sdk cache中
        metadata.save_json_cache_for_partition(
            partition_path, forced_update_cache)
        return cls(partition_path, dataset_name)

    def create_subset_using_ln(
        self,
        tgt_partition_path: str,
        ratio: float,
        dry_run: bool = True,
    ) -> None:
        """
        基于当前列实例所指向的数据集取子集，以sstable为单位，将其ln链接保存到tgt_partition_path目录下

        约束与行为：
        - 选择集合来自于 metadata.file_name_list 的字典序排序，固定取前 ratio 部分。
          （不支持其他的指定，因为只有这样才能保证sstable中的校验信息不需要更改）

        参数:
        - tgt_partition_path: 目标数据集路径
        - ratio: 选择比例 (0, 1)，例如 0.1 表示 10%. 0 和 1 均无实际意义会报错
        - dry_run: 仅打印计划，不实际创建与写 metadata

        示例:
        >>> # 假设当前列为某个具体列类，如 AudioRawColumn
        >>> col = AudioRawColumn.from_registered("full_202501")
        >>> # 选取前 10% 文件
        >>> col.create_ln_subset_of_column("/path/to/tgt/full_202501_head10pct", 0.1)
        """
        if not 0.0 < ratio < 1.0:
            raise ValueError(f"ratio 必须在 (0, 1) 区间内, 当前: {ratio}")

        src_partition_path = self.partition_path
        # 通过列的 metadata 获取确定性的文件名列表
        file_name_list = self.metadata.file_name_list
        if file_name_list != sorted(file_name_list):
            raise ValueError(f"文件名列表必须排序: {file_name_list}")
        if not file_name_list:
            raise ValueError(f"源数据集 {self.dataset_name} 文件列表为空，无法创建子集")

        total_files = len(file_name_list)
        pick_file_count = round(total_files * ratio)
        if not 0 < pick_file_count < total_files:
            raise ValueError(
                f"准备取的文件数量 {pick_file_count} 超出范围, 范围: [1, {total_files})")
        picked_files = file_name_list[:pick_file_count]

        # 防止误覆盖已有数据集
        if os.path.exists(tgt_partition_path):
            if os.listdir(tgt_partition_path):
                raise FileExistsError(
                    f"目标路径已存在且非空: {tgt_partition_path}")

        # 确认源文件存在
        for filename in picked_files:
            src_abs = os.path.join(src_partition_path, filename)
            if not os.path.exists(src_abs):
                raise FileNotFoundError(f"源文件不存在: {src_abs}")

        # 仅查看计划，不实际创建
        if dry_run:
            print(
                f"[dry_run] 将基于 {src_partition_path} 创建 ln 子集: {tgt_partition_path}, 选择 {pick_file_count}/{total_files} 个文件。若实际创建，使用 `dry_run=False` 参数", flush=True)
            return

        # 安全创建目标目录
        os.makedirs(tgt_partition_path, exist_ok=True)

        # 建立符号链接
        for file_name in picked_files:
            src_abs = os.path.join(src_partition_path, file_name)
            tgt_abs = os.path.join(tgt_partition_path, file_name)
            if os.path.exists(tgt_abs) or os.path.islink(tgt_abs):
                raise FileExistsError(f"目标文件已存在: {tgt_abs}")
            os.symlink(os.path.abspath(src_abs), os.path.abspath(tgt_abs))

        print(
            f"创建子集成功: {tgt_partition_path}, 选择 {pick_file_count} 个文件", flush=True)

    def is_partition_exist(self) -> bool:
        """
        检查文件夹是否存在
        """
        return os.path.exists(self.partition_path)

    def is_partition_empty(self) -> bool:
        """
        检查文件夹是否为空
        """
        return not os.listdir(self.partition_path)

    def raise_if_file_not_exist(self) -> None:
        """
        检查文件是否存在
        """
        if not os.path.exists(self.partition_path):
            raise FileNotFoundError(
                f"文件夹不存在: {self.partition_path}")
        ls_files = self.ls()
        metadata_files = self.metadata.file_name_list
        for file in metadata_files:
            if file not in ls_files:
                raise FileNotFoundError(
                    f"文件不存在: {os.path.join(self.partition_path, file)}")

    def ls(self) -> List[str]:
        """
        通过ls获取文件夹下所有sstable的文件名
        """
        return os.listdir(self.partition_path)

    @classmethod
    def get_metadata_from_column(cls, dataset_name: str) -> MbTablePartitionBroadcastData:
        """从metadata列的json中获取通用metadata"""
        metadata = cls._require_metadata_store().load(dataset_name)
        metadata.partition_path = cls._dataset_name_to_partition_path[dataset_name]
        return metadata

    @property
    def metadata(self) -> MbTablePartitionBroadcastData:
        """从metadata列的json中获取通用metadata"""
        return self.get_metadata_from_column(self.dataset_name)

    @property
    def metadata_from_partition(self) -> MbTablePartitionBroadcastData:
        """实际读取metadata"""
        return MbTablePartitionBroadcastData.from_partition_path(self.partition_path)

    @property
    def total_num_samples(self) -> int:
        """
        获取文件夹级别总样本数
        """
        return self.partition.get_total_count()

    def pick_one_sample(self, sample_idx: int) -> TBaseStaticColumnData:
        """
        通过文件夹级别样本索引sample_idx，读取数据
        """
        if sample_idx < 0 or sample_idx >= self.total_num_samples:
            raise ValueError(
                f"sample_idx 超出范围: {sample_idx}, 范围: [0, {self.total_num_samples})")
        with MbTablePartitionIterator(self.partition, start_index=sample_idx, max_iterations=1) as iterator:
            for bin in iterator:
                data = self.data_kclass().from_bin(bin)
                break
        return data

    def pick_by_idx_in_file(self, filename: str, idx_in_file: int) -> TBaseStaticColumnData:
        """
        通过文件名和文件内索引，读取数据
        """
        sstable_path = os.path.join(self.partition_path, filename)
        with MbTableIterator(sstable_path, start_index=idx_in_file, max_iterations=1) as iterator:
            for bin in iterator:
                data = self.data_kclass().from_bin(bin)
                break
        return data

    def pick_all_samples(self, num_workers: int = 32, show_progress: bool = True) -> List[TBaseStaticColumnData]:
        """
        读取文件夹级别所有样本。注意audio列不要使用，会爆内存
        """
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers, show_progress=show_progress)
        results_bytes = reader.read(process_func=self._pick_process_func_bytes)
        return [self.data_kclass().from_bin(bin) for bin in results_bytes]

    def pick_all_samples_with_custom_process_func_from_column_data(self, process_func: Callable[[IdxTrace, TBaseStaticColumnData], TProcessFuncResult], num_workers: int = 32, show_progress: bool = True) -> List[TProcessFuncResult]:
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers, show_progress=show_progress)
        results = reader.read(process_func=partial(
            self._pick_process_func_custom_from_column_data, custom_process_func=process_func))
        return results

    def pick_multi_samples_with_custom_process_func_from_bin(self, sample_idxs: List[int], process_func: Callable[[IdxTrace, bytes], TProcessFuncResult], num_workers: int = 32, show_progress: bool = True) -> List[TProcessFuncResult]:
        """
        读取文件夹级别，指定的一些sample_idx的多个样本，并使用自定义的process_func处理
        """
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers, show_progress=show_progress)
        results = reader.read_by_idxs(
            idxs=sample_idxs, process_func=partial(
                self._pick_process_func_custom_from_bin, custom_process_func=process_func))
        return results

    def pick_random_samples_with_custom_process_func_from_bin(self, num_samples: int, process_func: Callable[[IdxTrace, bytes], TProcessFuncResult], num_workers: int = 32) -> List[TProcessFuncResult]:
        """
        随机读取文件夹级别，指定的一些sample_idx的多个样本，并使用自定义的process_func处理
        """
        sample_idxs = random.sample(range(self.total_num_samples), num_samples)
        return self.pick_multi_samples_with_custom_process_func_from_bin(sample_idxs, process_func, num_workers)

    def pick_multi_samples_with_custom_process_func_from_column_data(
            self,
            sample_idxs: List[int],
            process_func: Callable[[IdxTrace, TBaseStaticColumnData], TProcessFuncResult],
            num_workers: int = 32,
            show_progress: bool = True) -> List[TProcessFuncResult]:
        """
        读取文件夹级别，指定的一些sample_idx的多个样本，并使用自定义的process_func处理
        """
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers, show_progress=show_progress)
        results = reader.read_by_idxs(
            idxs=sample_idxs, process_func=partial(
                self._pick_process_func_custom_from_column_data, custom_process_func=process_func))
        return results

    def pick_random_samples_with_custom_process_func_from_column_data(self, num_samples: int, process_func: Callable[[IdxTrace, TBaseStaticColumnData], TProcessFuncResult], num_workers: int = 32) -> List[TProcessFuncResult]:
        """
        随机读取文件夹级别，指定的一些sample_idx的多个样本，并使用自定义的process_func处理
        """
        sample_idxs = random.sample(range(self.total_num_samples), num_samples)
        return self.pick_multi_samples_with_custom_process_func_from_column_data(sample_idxs, process_func, num_workers)

    def _pick_process_func_custom_from_column_data(self, idx_trace: IdxTrace, bin: bytes, custom_process_func: Callable[[IdxTrace, TBaseStaticColumnData], TProcessFuncResult]) -> TProcessFuncResult:
        data = self.data_kclass().from_bin(bin)
        return custom_process_func(idx_trace, data)

    def _pick_process_func_custom_from_bin(self, idx_trace: IdxTrace, bin: bytes, custom_process_func: Callable[[IdxTrace, bytes], TProcessFuncResult]) -> TProcessFuncResult:
        return custom_process_func(idx_trace, bin)

    def _pick_process_func_bytes(self, idx_trace: IdxTrace, bin: bytes) -> bytes:
        return bin

    def _pick_process_func_schema(self, idx_trace: IdxTrace, bin: bytes) -> TBaseStaticColumnData:
        return self.data_kclass().from_bin(bin)

    def pick_multi_samples(self, sample_idxs: List[int], num_workers: int = 32, show_progress: bool = True) -> List[TBaseStaticColumnData]:
        """
        读取文件夹级别，指定的一些sample_idx的多个样本
        """
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers, show_progress=show_progress)
        results_bytes = reader.read_by_idxs(
            idxs=sample_idxs, process_func=self._pick_process_func_bytes)
        return [self.data_kclass().from_bin(bin) for bin in results_bytes]

    def pick_random_samples(self, num_samples: int, num_workers: int = 32) -> List[TBaseStaticColumnData]:
        """
        随机读取文件夹级别，指定的一些sample_idx的多个样本
        """
        total_num_samples = self.total_num_samples
        sample_idxs = random.sample(range(total_num_samples), num_samples)
        return self.pick_multi_samples(sample_idxs, num_workers)

    def save_random_samples(self, num_samples: int, save_func: Callable[[FileConfig, IdxTrace, TBaseStaticColumnData], None] | None = None, num_workers: int = 32) -> None:
        """
        随机保存文件夹级别，指定的一些sample_idx的多个样本
        """
        sample_idxs = random.sample(range(self.total_num_samples), num_samples)
        self.save_multi_samples(sample_idxs, save_func, num_workers)

    def search_one(
            self,
            query_func: Callable[[TBaseStaticColumnData], bool],
            num_workers: int = 32,
            print_info: bool = True,
            show_progress: bool = True) -> List[int]:
        """
        搜索文件夹级别，指定搜索函数(输入ColumnData, 返回bool)，返回符合条件的sample_idx列表
        """
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers, show_progress=show_progress)
        results = reader.read(process_func=partial(
            self._search_one_process_func, query_func=query_func))
        return self._search_post_process(results, print_info)

    def _search_post_process(self, results: List[Tuple[bool, int]], print_info: bool = True) -> List[int]:
        """
        搜索后处理，输入每一个sample的搜索结果和sample_idx，返回符合条件的sample_idx列表
        Args:
            results (List[Tuple[bool, int]]): 每一个sample的搜索结果和sample_idx
            print_info (bool): 是否打印信息
        Returns:
            List[int]: 符合条件的sample_idx列表
        """
        success_sample_idxs = [sample_idx for success,
                               sample_idx in results if success]
        if print_info:
            print(
                f"column_name: {self.column_name()}, dataset_name: {self.dataset_name}, 搜索成功: {len(success_sample_idxs)} / {len(results)}", flush=True)
            print(f"success_sample_idxs: {success_sample_idxs}", flush=True)

        return success_sample_idxs

    def _search_one_process_func(self, idx_trace: IdxTrace, bin: bytes, query_func: Callable[[TBaseStaticColumnData], bool]) -> Tuple[bool, int]:
        """
        搜索函数，输入ColumnData, 返回bool, 以及sample_idx
        """
        data = self.data_kclass().from_bin(bin)
        return query_func(data), idx_trace.sample_idx

    def search_batch(
            self,
            query_func_list: List[Callable[[TBaseStaticColumnData], bool]],
            num_workers: int = 32,
            print_info: bool = True,
            show_progress: bool = True) -> List[List[int]]:
        """
        批量搜索文件夹级别，指定搜索函数列表(输入ColumnData, 返回bool)，对于每一个搜索函数，返回每一个符合条件的sample_idx列表，整体返回一个列表，列表中每个元素是每个搜索函数的返回结果
        返回一个列表，列表中每个元素是每个搜索函数的返回结果
        Args:
            query_func_list (List[Callable[[TBaseStaticColumnData], bool]]): 搜索函数列表
            num_workers (int): 多进程数量
            print_info (bool): 是否打印信息
        Returns:
            List[List[int]]: 每个搜索函数的返回结果
        """
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers, show_progress=show_progress)
        results_list: List[List[Tuple[bool, int]]] = reader.read(process_func=partial(
            self._search_batch_process_func, query_func_list=query_func_list))  # n_sample x n_query x (flag, sample_idx)

        if not results_list:
            return [[] for _ in query_func_list]

        # The following list comprehension is a more efficient way to transpose the results list.
        # It changes the structure from List[sample][query] to List[query][sample].
        query_first_results = [list(query_results)
                               for query_results in zip(*results_list)]

        return [self._search_post_process(results, print_info) for results in query_first_results]

    def _search_batch_process_func(self, idx_trace: IdxTrace, bin: bytes, query_func_list: List[Callable[[TBaseStaticColumnData], bool]]) -> List[Tuple[bool, int]]:
        """
        批量搜索的核心并发函数，输入query_func_list, 和当前的ColumnData, 返回bool, 以及sample_idx
        返回一个列表，列表中每个元素是每个搜索函数的返回结果和sample_idx
        Args:
            idx_trace (IdxTrace): 当前的sample_idx
            bin (bytes): 当前的ColumnData
            query_func_list (List[Callable[[TBaseStaticColumnData], bool]]): 搜索函数列表
        Returns:
            List[Tuple[bool, int]]: 每个搜索函数的返回结果和sample_idx
        """
        data = self.data_kclass().from_bin(bin)
        return [(query_func(data), idx_trace.sample_idx) for query_func in query_func_list]

    def iter_with_sample_idx_range(self, start_sample_idx: int, end_sample_idx: int) -> Generator[Tuple[IdxTrace, TBaseStaticColumnData], None, None]:
        """
        迭代器，迭代start_sample_idx到end_sample_idx之间的所有样本
        返回 (sample_idx, data) 的元组
        包含start_sample_idx， 不包含end_sample_idx
        """
        with MbTablePartitionIterator(self.partition, start_index=start_sample_idx, max_iterations=end_sample_idx - start_sample_idx) as iterator:
            for idx, bin in enumerate(iterator):
                sample_idx = start_sample_idx + idx
                idx_trace = IdxTrace.construct_from_sample_idx(
                    partition=self.partition,
                    sample_idx=sample_idx
                )
                yield idx_trace, self.data_kclass().from_bin(bin)

    def _save_process_func(self, idx_trace: IdxTrace, bin: bytes, save_func: Callable[[FileConfig, IdxTrace, TBaseStaticColumnData], None]) -> None:
        file_config = FileConfig(
            column_name=self.column_name(), dataset_name=self.dataset_name)
        data = self.data_kclass().from_bin(bin)
        save_func(file_config, idx_trace, data)

    def _default_save_func_audio(self, file_config: FileConfig, idx_trace: IdxTrace, wav_bytes: bytes | None, video_path: str | None = None, wav_file_path: str | None = None) -> None:
        COLUMN_PICK_SAVE_FOLDER = os.environ.get(
            "COLUMN_PICK_SAVE_FOLDER", ".temp/column_data_pick")
        save_folder = os.path.join(
            COLUMN_PICK_SAVE_FOLDER, file_config.dataset_name)
        os.makedirs(save_folder, exist_ok=True)
        save_name = f"{file_config.dataset_name}_{idx_trace.sample_idx}.{file_config.column_name}.mp3"
        save_path = os.path.join(save_folder, save_name)
        
        if wav_bytes is not None: # will not save mp3
            save_bytes_to_mp3(wav_bytes, save_path)
        
        if video_path is not None:
            save_name_video_path = f"{file_config.dataset_name}_{idx_trace.sample_idx}.video_path.txt"
            save_path_video_path = os.path.join(save_folder, save_name_video_path)
            with open(save_path_video_path, 'w') as f:
                f.write(video_path)
        
        if wav_file_path is not None:
            save_name_wav_file_path = f"{file_config.dataset_name}_{idx_trace.sample_idx}.audio_wav_path.txt"
            save_path_wav_file_path = os.path.join(save_folder, save_name_wav_file_path)
            with open(save_path_wav_file_path, 'w') as f:
                f.write(wav_file_path)

    @staticmethod
    def set_column_default_pick_save_folder(column_pick_save_folder: str) -> None:
        os.environ["COLUMN_PICK_SAVE_FOLDER"] = column_pick_save_folder

    def _default_save_func_json(self, file_config: FileConfig, idx_trace: IdxTrace, data: BaseModel) -> None:
        COLUMN_PICK_SAVE_FOLDER = os.environ.get(
            "COLUMN_PICK_SAVE_FOLDER", ".temp/column_data_pick")
        save_folder = os.path.join(
            COLUMN_PICK_SAVE_FOLDER, file_config.dataset_name)
        os.makedirs(save_folder, exist_ok=True)
        save_name = f"{file_config.dataset_name}_{idx_trace.sample_idx}.{file_config.column_name}.json"
        save_path = os.path.join(save_folder, save_name)
        with open(save_path, 'w') as f:
            f.write(data.model_dump_json(indent=4))

    def default_save_func(self, file_config: FileConfig, idx_trace: IdxTrace, data: TBaseStaticColumnData) -> None:
        raise NotImplementedError(
            "default_save_func 需要子类实现 以保存数据。可以复用 _default_save_func_audio 和 _default_save_func_json")

    def save_multi_samples(self,
                           sample_idxs: List[int],
                           save_func: Callable[[
                               FileConfig, IdxTrace, TBaseStaticColumnData], None] | None = None,
                           num_workers: int = 32) -> None:
        """
        保存文件夹级别，指定的一些sample_idx的多个样本
        注意，save_func的参数是FileConfig, IdxTrace, TBaseStaticColumnData, 用于自定义保存方式
        """
        if save_func is None:
            save_func = self.default_save_func
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers)
        reader.read_by_idxs(
            idxs=sample_idxs, process_func=partial(self._save_process_func, save_func=save_func))

    def _parse_process_func(self, idx_trace: IdxTrace, bin: bytes) -> bool:
        """
        解析sstable中的数据，尝试从sstable读取Messages并解析成ColumnData
        如果没有报错说明成功，否则会打印错误信息
        """
        messages = Messages.deserialize(bin)
        try:
            self.data_kclass().from_messages(messages)
        except Exception as e:
            print("-" * 100 + "\n", flush=True)
            print(
                f"column_name: {self.column_name()}, dataset_name: {self.dataset_name}, 解析失败: idx_trace: {idx_trace}\nMessages: {messages}\n 错误信息: {e}\n", flush=True)
            print("-" * 100 + "\n", flush=True)
            return False
        return True

    def parse_random_samples(self, num_samples: int, num_workers: int = 32, show_progress: bool = True) -> None:
        """
        随机解析num_samples个样本
        """
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers, show_progress=show_progress)
        num_samples = min(num_samples, self.total_num_samples)
        sample_idxs = random.sample(range(self.total_num_samples), num_samples)
        results = reader.read_by_idxs(
            idxs=sample_idxs, process_func=self._parse_process_func)
        success_count = sum(results)
        fail_idxs = [i for i, result in enumerate(results) if not result]
        print(
            f"column_name: {self.column_name()}, dataset_name: {self.dataset_name}, 解析成功: {success_count} / {len(results)}", flush=True)
        if fail_idxs:
            print(
                f"column_name: {self.column_name()}, dataset_name: {self.dataset_name}, 解析失败的sample_idxs: {fail_idxs}", flush=True)

    def parse_all_samples(self, num_workers: int = 32, show_progress: bool = True) -> None:
        """
        解析所有样本,不会保存和返回，尝试从sstable读取Messages并解析成ColumnData
        如果没有报错说明成功，否则打印错误信息
        """
        reader = ProcessPoolMbTablePartitionReader(
            self.partition, num_workers=num_workers, show_progress=show_progress)
        results = reader.read(process_func=self._parse_process_func)
        success_count = sum(results)
        fail_idxs = [i for i, result in enumerate(results) if not result]
        print(
            f"column_name: {self.column_name()}, dataset_name: {self.dataset_name}, 解析成功: {success_count} / {len(results)}", flush=True)
        if fail_idxs:
            print(
                f"column_name: {self.column_name()}, dataset_name: {self.dataset_name}, 解析失败的sample_idxs: {fail_idxs}", flush=True)
