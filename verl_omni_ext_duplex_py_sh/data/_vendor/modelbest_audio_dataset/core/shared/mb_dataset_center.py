#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: data_center.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-04-13
创建时间: 11:33:38
描述: MBDatasetCenter 是管理一切数据集的中心
在一次运行中，配置好所在物理位置、注册的Group等， MBDatasetCenter 是一个单例
MBDatasetCenter 下分为若干 MBDatasetGroup，需要注册进去。
Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import Dict, Type, List, TypeVar
from pydantic import BaseModel
import yaml
from modelbest_audio_dataset.utils.singleton import SingletonMeta
from modelbest_audio_dataset.core.shared.base_dataset_group import BaseMBDatasetGroup
from metadata_api_service.metadata_store import (
    MetadataQueryResponse,
    MetadataRevisionSummary,
    MetadataSnapshot,
)
from modelbest_audio_dataset.core.shared.schema import MBDatasetCenterStorageSetting, MBDataloaderCenterLevelOverview, MBDataloaderGroupLevelOverview

TBaseMBDatasetGroup = TypeVar("TBaseMBDatasetGroup", bound=BaseMBDatasetGroup)


class _MBDatasetCenter(metaclass=SingletonMeta):
    """
    MBDatasetCenter 是管理一切数据集的中心
    """

    def __init__(self) -> None:
        self._dataset_groups: Dict[str, BaseMBDatasetGroup] = {}

    def register_dataset_group(self, dataset_group: TBaseMBDatasetGroup) -> TBaseMBDatasetGroup:
        """类装饰器，用于注册数据集组"""
        group_name = dataset_group.group_name
        if group_name in self._dataset_groups:
            raise ValueError(
                f"数据集组 '{group_name}' 已被注册！"
                f"先前注册：{self._dataset_groups[group_name].__class__.__module__}.{self._dataset_groups[group_name].__class__.__name__}"
                f"，当前尝试：{dataset_group.__class__.__module__}.{dataset_group.__class__.__name__}"
            )
        self._dataset_groups[group_name] = dataset_group
        return dataset_group

    def get_dataset_group(self, group_name: str) -> BaseMBDatasetGroup:
        return self._dataset_groups[group_name]

    @property
    def dataset_group_names(self) -> List[str]:
        return list(self._dataset_groups.keys())

    def load_storage_setting(self, path: str) -> None:
        """
        加载存储设置
        """
        with open(path, "r") as f:
            self.storage_setting = MBDatasetCenterStorageSetting.model_validate(
                yaml.safe_load(f))

        for group_setting in self.storage_setting.dataset_groups:
            print(f"加载数据集组: {group_setting.group_name}")
            if group_setting.group_name not in self._dataset_groups:
                raise ValueError(
                    f"数据集组 {group_setting.group_name} 未注册, 请使用 `@MBDatasetCenter.register_dataset_group`装饰你实现的`BaseMBDatasetGroup`的具体类, 并确保其group_name()方法返回值与存储设置中的group_name一致")
            group = self._dataset_groups[group_setting.group_name]
            group.load_storage_setting(group_setting)

    def get_dataloader_center_level_overview(self) -> MBDataloaderCenterLevelOverview:
        """
        获取数据加载器中心级别配置
        """
        available_groups = []
        for group_setting in self.storage_setting.dataset_groups:
            group_name = group_setting.group_name
            group = self.get_dataset_group(group_name)
            group_level_overview = group.get_dataloader_group_level_overview()
            if group_level_overview.group_name != group_name:
                raise ValueError(
                    f"数据集组 {group_name} 与 {group_level_overview.group_name} 不匹配")
            available_groups.append(group_level_overview)
        return MBDataloaderCenterLevelOverview(
            available_groups=available_groups
        )

    def dump_dataloader_center_level_overview(self, path: str) -> None:
        """
        将数据加载器中心级别配置写入文件
        """
        with open(path, "w") as f:
            yaml.dump(self.get_dataloader_center_level_overview(
            ).model_dump(), f, sort_keys=False)

    def update_all_metadata(self, forced: bool = False) -> None:
        """
        更新所有metadata
        """
        for group_name, group in self._dataset_groups.items():
            group.update_all_metadata(forced)

    def query_metadata(
        self,
        *,
        group_name: str,
        dataset_name: str | None = None,
        dataset_name_contains: str | None = None,
        partition_path_contains: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> MetadataQueryResponse:
        return self.get_dataset_group(group_name).query_metadata(
            dataset_name=dataset_name,
            dataset_name_contains=dataset_name_contains,
            partition_path_contains=partition_path_contains,
            limit=limit,
            offset=offset,
        )

    def get_metadata_history(
        self,
        *,
        group_name: str,
        dataset_name: str,
        limit: int = 20,
        offset: int = 0,
    ) -> List[MetadataRevisionSummary]:
        return self.get_dataset_group(group_name).get_metadata_history(
            dataset_name,
            limit,
            offset,
        )

    def get_metadata_revision(
        self,
        *,
        group_name: str,
        dataset_name: str,
        revision_id: int,
    ) -> MetadataSnapshot:
        return self.get_dataset_group(group_name).get_metadata_revision(
            dataset_name,
            revision_id,
        )


MBDatasetCenter = _MBDatasetCenter()
