#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: mb_dataset_group.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-04-13
创建时间: 11:41:59
描述: MBDatasetGroup 是管理一组"列存储"数据的数据组
所谓列存储，是指同名数据集的每一条数据，包含若干列，他们存在不同的Partition中，但在其中的顺序一致，于是形成了一个表格
MBDatasetGroup 下分为若干 StaticColumn 和 DynamicColumn
Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import os
from typing import Dict, Type, Any, List, Callable
from typing_extensions import Self
import pandas as pd
from collections import defaultdict
from enum import Enum, auto
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn, BaseStaticColumnData, TBaseStaticColumnData
from modelbest_audio_dataset.core.shared.base_dynamic_column import BaseDynamicColumn, BaseDynamicColumnData, TBaseDynamicColumnData
from abc import ABC, abstractmethod, ABCMeta
from modelbest_audio_dataset.utils.singleton import SingletonMeta
from modelbest_audio_dataset.core.shared.schema import (
    MBDatasetGroupStorageSetting,
    MBDataloaderGroupLevelOverview, MBDataloaderDatasetLevelOverview, MBDatasetMetadataStorageSetting
)
from modelbest_audio_dataset.modelbest_sdk_toolkits import MbTablePartitionBroadcastData
from modelbest_audio_dataset.core.shared.metadata import PathMetadataColumn, PathGroup
from metadata_api_service.metadata_store import (
    BaseMetadataStore,
    MetadataQueryResponse,
    MetadataRevisionSummary,
    MetadataSnapshot,
    build_metadata_store,
)
from modelbest_audio_dataset.core.shared.schema import ColumnValidationStatus
from modelbest_audio_dataset.core.shared.base_train_unit_iterator import (
    BaseTrainUnitIteratorFromStaticColumnData,
    BaseTrainUnitIteratorFromDynamicColumnData,
    TBaseTrainUnit
)


class ABCSingletonMeta(ABCMeta, SingletonMeta):
    """
    结合ABCMeta和SingletonMeta的元类，
    允许一个类同时成为抽象基类和单例
    """
    pass


class BaseMBDatasetGroup(metaclass=ABCSingletonMeta):
    """
    MBDatasetGroup 是一组列存储数据集"""

    def __init__(self) -> None:
        """
        初始化数据组
        """
        self.static_columns: Dict[str, Type[BaseStaticColumn]] = {}
        self.dynamic_columns: Dict[str, Type[BaseDynamicColumn]] = {}
        self.static_iterators: Dict[str,
                                    Type[BaseTrainUnitIteratorFromStaticColumnData]] = {}
        self.dynamic_iterators: Dict[str,
                                     Type[BaseTrainUnitIteratorFromDynamicColumnData]] = {}
        self._metadata_setting: MBDatasetMetadataStorageSetting | None = None
        self._metadata_store: BaseMetadataStore | None = None
        self._group_setting: MBDatasetGroupStorageSetting | None = None
        self._load_callback_funcs: List[Callable[[], None]] = []

    @property
    def metadata_derive_column_kclass(self) -> Type[BaseStaticColumn]:
        column_name = self.metadata_setting.derived_from_column
        return self.get_static_column(column_name)

    def register_static_column(self, kclass: Type[BaseStaticColumn[TBaseStaticColumnData]]) -> Type[BaseStaticColumn[TBaseStaticColumnData]]:
        """
        注册静态列
        """
        if kclass.__module__ == '__main__' and not self.__class__.__module__ == '__main__':
            print(f"skip registering kclass in __main__: {kclass}")
            return kclass
        if kclass.column_name() in self.static_columns:
            raise ValueError(
                f"Column name {kclass.column_name()} already registered by {self.static_columns[kclass.column_name()]}, incoming class: {kclass}")
        if not issubclass(kclass, BaseStaticColumn):
            raise ValueError(
                f"Class {kclass.__name__} is not a subclass of BaseStaticColumn")
        self.static_columns[kclass.column_name()] = kclass
        return kclass

    def register_dynamic_column(self, kclass: Type[BaseDynamicColumn[TBaseDynamicColumnData]]) -> Type[BaseDynamicColumn[TBaseDynamicColumnData]]:
        """
        注册动态列
        """
        if kclass.__module__ == '__main__' and not self.__class__.__module__ == '__main__':
            print(f"skip registering kclass in __main__: {kclass}")
            return kclass
        if kclass.column_name() in self.dynamic_columns:
            raise ValueError(
                f"Column name {kclass.column_name()} already registered by {self.dynamic_columns[kclass.column_name()]}, incoming class: {kclass}")
        if not issubclass(kclass, BaseDynamicColumn):
            raise ValueError(
                f"Class {kclass.__name__} is not a subclass of BaseDynamicColumn")
        if len(kclass.static_column_types()) < 2:
            raise ValueError(
                f"Dynamic column {kclass.column_name()} 绑定了的静态列过少, 请至少绑定2个静态列，否则没有必要使用动态列: {kclass.static_column_types()}")
        self.dynamic_columns[kclass.column_name()] = kclass
        return kclass

    def register_static_iterator(
            self,
            kclass: Type[BaseTrainUnitIteratorFromStaticColumnData[
                TBaseStaticColumnData, TBaseTrainUnit]]
    ) -> Type[BaseTrainUnitIteratorFromStaticColumnData[TBaseStaticColumnData, TBaseTrainUnit]]:
        """
        注册静态迭代器
        """
        if kclass.__module__ == '__main__' and not self.__class__.__module__ == '__main__':
            print(f"skip registering kclass in __main__: {kclass}")
            return kclass
        if kclass.iterator_name() in self.static_iterators:
            raise ValueError(f"静态迭代器 {kclass.iterator_name()} 已注册")
        if not issubclass(kclass, BaseTrainUnitIteratorFromStaticColumnData):
            raise ValueError(
                f"Class {kclass.__name__} is not a subclass of BaseTrainUnitIteratorFromStaticColumnData")
        self.static_iterators[kclass.iterator_name()] = kclass
        return kclass

    def register_dynamic_iterator(
            self,
            kclass: Type[BaseTrainUnitIteratorFromDynamicColumnData[
                TBaseDynamicColumnData, TBaseTrainUnit]]
    ) -> Type[BaseTrainUnitIteratorFromDynamicColumnData[TBaseDynamicColumnData, TBaseTrainUnit]]:
        """
        注册动态迭代器
        """
        if kclass.__module__ == '__main__' and not self.__class__.__module__ == '__main__':
            print(f"skip registering kclass in __main__: {kclass}")
            return kclass
        if kclass.iterator_name() in self.dynamic_iterators:
            raise ValueError(f"动态迭代器 {kclass.iterator_name()} 已注册")
        if not issubclass(kclass, BaseTrainUnitIteratorFromDynamicColumnData):
            raise ValueError(
                f"Class {kclass.__name__} is not a subclass of BaseTrainUnitIteratorFromDynamicColumnData")
        self.dynamic_iterators[kclass.iterator_name()] = kclass
        return kclass

    def register_load_callback_func(self, callback_func: Callable[[], None]) -> Callable[[], None]:
        """
        注册加载回调函数
        """
        self._load_callback_funcs.append(callback_func)
        return callback_func

    def get_static_column(self, column_name: str) -> Type[BaseStaticColumn]:
        """
        获取静态列
        """
        if column_name not in self.static_columns:
            raise ValueError(
                f"Column name {column_name} not found in registry")
        return self.static_columns[column_name]

    def get_dynamic_column(self, column_name: str) -> Type[BaseDynamicColumn]:
        """
        获取动态列
        """
        if column_name not in self.dynamic_columns:
            raise ValueError(
                f"Column name {column_name} not found in registry")
        return self.dynamic_columns[column_name]

    def get_static_iterator(self, iterator_name: str) -> Type[BaseTrainUnitIteratorFromStaticColumnData]:
        """
        获取静态迭代器
        """
        if iterator_name not in self.static_iterators:
            raise ValueError(
                f"Iterator name {iterator_name} not found in registry")
        return self.static_iterators[iterator_name]

    def get_dynamic_iterator(self, iterator_name: str) -> Type[BaseTrainUnitIteratorFromDynamicColumnData]:
        """
        获取动态迭代器
        """
        if iterator_name not in self.dynamic_iterators:
            raise ValueError(
                f"Iterator name {iterator_name} not found in registry")
        return self.dynamic_iterators[iterator_name]

    @property
    def metadata_setting(self) -> MBDatasetMetadataStorageSetting:
        """
        获取元数据设置
        """
        if self._metadata_setting is None:
            raise ValueError(
                "metadata_setting 未设置, 请使用 `@MBDatasetCenter.register_dataset_group`装饰你实现的Group类, 并配置了storage_setting YAML文件, 并调用了MBDatasetCenter.load_storage_setting方法加载配置文件")
        return self._metadata_setting

    @property
    def metadata_store(self) -> BaseMetadataStore:
        if self._metadata_store is None:
            raise ValueError(
                "metadata_store 未设置, 请先加载 storage_setting"
            )
        return self._metadata_store

    @property
    def group_setting(self) -> MBDatasetGroupStorageSetting:
        """
        获取组设置
        """
        if self._group_setting is None:
            raise ValueError(
                "group_setting 未设置, 请使用 `@MBDatasetCenter.register_dataset_group`装饰你实现的Group类, 并配置了storage_setting YAML文件, 并调用了MBDatasetCenter.load_storage_setting方法加载配置文件")
        return self._group_setting

    def load_storage_setting(self, storage_setting: MBDatasetGroupStorageSetting) -> None:
        """
        加载存储设置
        """
        if storage_setting.group_name != self.group_name:
            raise RuntimeError(
                f"数据集组 {storage_setting.group_name} 与 {self.group_name} 不匹配")
        metadata_store = build_metadata_store(
            group_name=storage_setting.group_name,
            metadata_setting=storage_setting.metadata,
        )
        for column in storage_setting.static_columns:
            if column.column_name not in self.static_columns:
                raise ValueError(
                    f"静态列 {column.column_name} 未注册, 请使用 `@my_dataset_group.register_static_column`装饰你实现的`BaseStaticColumn`的具体类, 并确保其column_name()方法返回值与存储设置中的column_name一致, my_dataset_group 是你的数据组的实例")
            self.static_columns[column.column_name].load_storage_setting(
                column, metadata_store)
        self._group_setting = storage_setting
        self._metadata_setting = storage_setting.metadata
        self._metadata_store = metadata_store
        if storage_setting.metadata.derived_from_column not in self.static_columns:
            raise ValueError(
                f"metadata.derived_from_column `{storage_setting.metadata.derived_from_column}` 不在静态列的声明中，请正确配置 storage YAML 文件")
        for callback_func in self._load_callback_funcs:
            callback_func()

    def create_unique_partition_path(self, column_kclass: Type[BaseStaticColumn], dataset_name: str) -> str:
        """
        创建唯一的分区路径, 若column_dirs中存在多个元素，则抛出异常
        """
        setting = self.group_setting.find_setting_by_unique_column_name(
            column_kclass.column_name())
        if len(setting.column_dirs) != 1:
            raise ValueError(
                f"静态列 {column_kclass.column_name()} 的设置中，column_dirs 必须且只能有一个元素, got {setting.column_dirs}")
        column_dir = setting.column_dirs[0]
        return os.path.join(column_dir, dataset_name)

    def update_all_metadata(self, forced: bool = False) -> None:
        """
        更新所有metadata
        """
        column_name = self.metadata_setting.derived_from_column
        column_kclass = self.static_columns[column_name]
        column_kclass.update_all_metadata(forced)

    def get_metadata_history(
        self,
        dataset_name: str,
        limit: int = 20,
        offset: int = 0,
    ) -> List[MetadataRevisionSummary]:
        return self.metadata_derive_column_kclass.metadata_history(
            dataset_name, limit, offset
        )

    def get_metadata_revision(
        self,
        dataset_name: str,
        revision_id: int,
    ) -> MetadataSnapshot:
        return self.metadata_derive_column_kclass.metadata_revision(
            dataset_name, revision_id
        )

    def query_metadata(
        self,
        *,
        dataset_name: str | None = None,
        dataset_name_contains: str | None = None,
        partition_path_contains: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> MetadataQueryResponse:
        return self.metadata_store.query(
            dataset_name=dataset_name,
            dataset_name_contains=dataset_name_contains,
            partition_path_contains=partition_path_contains,
            limit=limit,
            offset=offset,
        )

    def get_static_column_kclasses_required_by_all_iterators(self) -> List[Type[BaseStaticColumn]]:
        """
        获取所有迭代器需要的静态列类型
        """
        static_column_kclasses: List[Type[BaseStaticColumn]] = []
        # 通过所有静态迭代器获取需要的静态列类型
        static_column_kclasses.extend([
            iterator.column_kclass() for iterator in self.static_iterators.values()])
        # 通过所有动态迭代器获取需要的静态列类型
        for dynamic_iterator in self.dynamic_iterators.values():
            static_column_kclasses.extend(
                dynamic_iterator.get_static_column_kclasses())
        # 去重
        return list(set(static_column_kclasses))

    def get_dataloader_group_level_overview(self) -> MBDataloaderGroupLevelOverview:
        """
        获取数据加载器组级别配置
        """
        available_datasets_dict: Dict[str, List[str]] = defaultdict(list)
        for column_name, column_kclass in self.static_columns.items():
            if column_kclass.column_name() != column_name:
                raise ValueError(
                    f"静态列 {column_name} 未注册, 请使用 `@my_dataset_group.register_static_column`装饰你实现的`BaseStaticColumn`的具体类, 并确保其column_name()方法返回值与存储设置中的column_name一致, my_dataset_group 是你的数据组的实例")
            for dataset_name in column_kclass.available_dataset_names():
                available_datasets_dict[dataset_name].append(column_name)
        available_datasets = [
            MBDataloaderDatasetLevelOverview(
                dataset_name=dataset_name, available_static_columns=column_names
            )
            for dataset_name, column_names in available_datasets_dict.items()
        ]
        return MBDataloaderGroupLevelOverview(
            group_name=self.group_name, available_datasets=available_datasets
        )

    @property
    @abstractmethod
    def group_name(self) -> str:
        raise NotImplementedError

    def all_dataset_names(self) -> List[str]:
        """
        获取所有数据集名称
        """
        dataset_names = []
        for column_name, column_kclass in self.static_columns.items():
            dataset_names.extend(column_kclass.available_dataset_names())
        return sorted(list(set(dataset_names)))

    def validate(self, dataset_name: str, column_name: str, num_workers: int = 32, parse_sample_num: int | None = None) -> ColumnValidationStatus:
        """
        对指定数据集和列进行验证

        Args:
            parse_sample_num (int | None): 解析样本数量，如果为None，则解析所有; 如果大于0，则随机解析指定数量的样本
        """

        column_kclass = self.get_static_column(column_name)
        if not column_kclass.metadata_exists(dataset_name):
            print(
                f"validate for dataset`{dataset_name}`, column`{column_name}`: metadata不存在")
            return ColumnValidationStatus.METADATA_NOT_EXIST
        metadata = column_kclass.get_metadata_from_column(dataset_name)

        if dataset_name not in column_kclass.available_dataset_names():
            print(
                f"validate for dataset`{dataset_name}`, column`{column_name}`: 数据集名未注册")
            return ColumnValidationStatus.DATASET_UNREGISTERED
        try:
            column = column_kclass.from_registered(dataset_name)
        except Exception as e:
            print(
                f"validate for dataset`{dataset_name}`, column`{column_name}`: 从注册数据集构建column失败: {e}")
            return ColumnValidationStatus.OTHER_ERROR
        if not column.is_partition_exist():
            print(
                f"validate for dataset`{dataset_name}`, column`{column_name}`: partition不存在")
            return ColumnValidationStatus.FOLDER_NOT_EXIST
        if column.is_partition_empty():
            print(
                f"validate for dataset`{dataset_name}`, column`{column_name}`: partition为空")
            return ColumnValidationStatus.EMPTY_FOLDER
        if not metadata.cross_column_equal(column.metadata_from_partition):
            print(
                f"validate for dataset`{dataset_name}`, column`{column_name}`: metadata与partition不一致")
            return ColumnValidationStatus.METADATA_UNMATCH_PARTITION
        try:
            if parse_sample_num is not None:
                if parse_sample_num > 0:
                    column.parse_random_samples(parse_sample_num, num_workers)
            else:
                column.parse_all_samples(num_workers)
            print(
                f"validate for dataset`{dataset_name}`, column`{column_name}`: 解析列数据成功")
            return ColumnValidationStatus.READY
        except Exception as e:
            print(
                f"validate for dataset`{dataset_name}`, column`{column_name}`: 解析列数据失败: {e}")
            return ColumnValidationStatus.PARSE_ERROR

    def validate_all_columns(self, num_workers: int = 32, save_csv_path: str | None = None, parse_sample_num: int | None = 32) -> None:
        """
        对所有列所有数据进行验证
        1. 基础校验
        使用validation模式构建column实例，并与metadata比对
        这保证了一个dataset_name的不同列之间，sstable名一致，数量一致，每个sstable的行数一致，总数一致
        2. 尝试解析数据, 随机抽样解析

        Args:
            save_csv_path (str | None): 保存csv文件路径，如果为None，则不保存
            parse_sample_num (int | None): 解析样本数量，如果为None，则解析所有; 如果大于0，则随机解析指定数量的样本
        """
        status_dict: Dict[str, List[ColumnValidationStatus]
                          ] = defaultdict(list)
        dataset_names = self.all_dataset_names()
        sorted_column_names = sorted(self.static_columns.keys())
        for dataset_name in dataset_names:
            for column_name in sorted_column_names:
                column_kclass = self.static_columns[column_name]
                status = self.validate(
                    dataset_name, column_name, num_workers, parse_sample_num)
                status_dict[column_name].append(status)

        # 将枚举值转换为字符串
        status_dict_str: Dict[str, List[str]] = {}
        for column_name in sorted_column_names:
            if column_name in status_dict:
                status_dict_str[column_name] = [
                    status.name for status in status_dict[column_name]]
        if save_csv_path is not None:
            df = pd.DataFrame(status_dict_str)
            df.insert(0, 'dataset_name', dataset_names)  # 将dataset_name插入为第一列
            df.to_csv(save_csv_path, index=False)

    def archive_dataset(self, dataset_name: str, mb_trash_root_folder: str) -> None:
        """
        归档数据集
        将数据集组下这个数据集的所有静态列，和metadata列，都移动到组垃圾桶中（而不是删除）
        移动的时候先给出所有要mv的清单(从哪mv到哪)，交互式的让用户确认（整体确认一次即可）
        Args:
            dataset_name (str): 数据集名称
            mb_trash_root_folder (str): 总垃圾桶路径
        """
        moves_to_confirm: List[tuple[str, str]] = []
        group_trash_folder = os.path.join(
            mb_trash_root_folder, self.group_name)

        # 1. 收集静态列的路径
        for column_name, column_kclass in self.static_columns.items():
            # 检查数据集是否存在于该列中
            if dataset_name in column_kclass.available_dataset_names(compare_metadata=False):
                try:
                    # 通过构建列实例来获取其确切的 partition_path
                    column_instance = column_kclass.from_registered(
                        dataset_name, validation_mode=False)
                    source_path = column_instance.partition_path

                    if os.path.exists(source_path):
                        dest_path = os.path.join(
                            group_trash_folder, column_name, dataset_name)
                        moves_to_confirm.append((source_path, dest_path))
                    else:
                        raise RuntimeError(
                            f"source path {source_path} 不存在, 但数据集 {dataset_name} 存在于列 {column_name} 中")
                except Exception as e:
                    print(
                        f"无法获取列 '{column_name}' 的数据集 '{dataset_name}' 路径, error: {e}")

        # 2. 收集单个数据集的 metadata 目录路径
        if self.metadata_setting.backend == "directory":
            source_dataset_metadata_dir = PathMetadataColumn(
                self.metadata_setting.metadata_dir).dataset(dataset_name).path
            if not os.path.exists(source_dataset_metadata_dir):
                raise RuntimeError(
                    f"数据集 '{dataset_name}' 的 metadata 目录不存在, 路径: {source_dataset_metadata_dir}")
            # 在垃圾桶中，同样保持 metadata/<dataset_name> 的结构
            dest_dataset_metadata_dir = PathGroup(
                group_trash_folder).metadata_column().dataset(dataset_name).path
            moves_to_confirm.append(
                (source_dataset_metadata_dir, dest_dataset_metadata_dir))
        else:
            raise NotImplementedError(
                "archive_dataset 暂不支持 api metadata backend"
            )

        if not moves_to_confirm:
            print(f"没有找到数据集 '{dataset_name}' 的任何文件或目录，无需归档。")
            return

        for src, dst in moves_to_confirm:
            if os.path.exists(dst):
                raise ValueError(f"目标路径 {dst} 已存在，无法归档")

        # 3. 交互式确认
        print(f"即将归档数据集 '{dataset_name}' 到 '{group_trash_folder}'.")
        print("以下是计划的移动操作:")
        for src, dst in moves_to_confirm:
            print(f"  - 从: {src}")
            print(f"    到: {dst}")

        try:
            # 在生产环境中，可以考虑添加更鲁棒的确认机制
            confirm = input("你确定要执行以上所有移动操作吗? (请输入 'yes' 确认): ")
        except EOFError:
            # 在非交互式环境中（如脚本重定向输入），input会触发EOFError
            print("\n非交互式环境，自动取消操作。")
            confirm = "no"

        if confirm.lower() != 'yes':
            print("操作已取消。")
            return

        # 4. 执行移动
        print("开始执行移动操作...")
        for src, dst in moves_to_confirm:
            try:
                # 确保目标目录存在
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.rename(src, dst)
                print(f"成功移动: {src} -> {dst}")
            except Exception as e:
                print(f"移动 '{src}' 到 '{dst}' 失败: {e}")
                # 此处可以选择是停止还是继续
        print("归档操作完成。")


def test_abc_singleton() -> None:
    """
    测试抽象基类和单例功能
    """
    # 测试无法实例化抽象基类
    try:
        # 这应该失败，因为BaseMBDatasetGroup是抽象的
        _ = BaseMBDatasetGroup()  # type: ignore
        assert False, "BaseMBDatasetGroup不应该能被直接实例化"
    except TypeError as e:
        # 验证错误信息是关于抽象方法的
        assert str(
            e) == "Can't instantiate abstract class BaseMBDatasetGroup with abstract method group_name", f"错误信息: {e}"

    # 测试单例功能
    class TestGroup(BaseMBDatasetGroup):
        @property
        def group_name(self) -> str:
            return "test_group"

    instance1 = TestGroup()
    instance2 = TestGroup()
    assert instance1 is instance2, "应该返回相同的单例实例"
    print("ABC和Singleton测试通过")


def test_register_and_get_static_column() -> None:
    """
    测试注册和获取静态列
    """
    class TestGroup(BaseMBDatasetGroup):
        @property
        def group_name(self) -> str:
            return "test_group"

    group = TestGroup()

    # 创建一个测试列数据类
    class TestStaticColumnData(BaseStaticColumnData):
        value: str

        @classmethod
        def from_messages(cls, message: Any) -> Self:
            raise NotImplementedError

        def to_messages(self) -> Any:
            raise NotImplementedError

    # 注册测试列

    @group.register_static_column
    class TestStaticColumn(BaseStaticColumn[TestStaticColumnData]):
        @classmethod
        def data_kclass(cls) -> Type[TestStaticColumnData]:
            return TestStaticColumnData

        @classmethod
        def column_name(cls) -> str:
            return "test_static_column"

    # 测试获取注册的列
    retrieved_column = group.get_static_column("test_static_column")
    assert retrieved_column == TestStaticColumn
    print("注册和获取静态列测试通过")

    # 测试获取未注册的列
    try:
        group.get_static_column("non_existent_column")
        assert False, "应该抛出错误，因为列不存在"
    except ValueError as e:
        assert "not found" in str(e)
        print("获取不存在的列测试通过")


if __name__ == "__main__":
    test_abc_singleton()
    test_register_and_get_static_column()
