#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: dataset_info_yaml.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-04
创建时间: 19:11:52
描述: 生成dataset_info.yaml文件的工具，用于生成dataset_info.yaml文件的模板，并生成每个数据组的CSV报告。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


import tqdm
import yaml
import pandas as pd
from collections import defaultdict
from pydantic import BaseModel
from typing import List, Dict, Set, Tuple, Type
from typing_extensions import Self

from modelbest_audio_dataset.core.shared import MBDatasetCenter
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn
from modelbest_audio_dataset.core.dataloader.registered_dataset_info import RegisteredDatasetInfoList, RegisteredDatasetInfo
from modelbest_audio_dataset.core.dataloader.other_dataset_info import OtherDatasetInfoList


class DatasetInfoYaml(BaseModel):
    registered_dataset_info_list: RegisteredDatasetInfoList
    other_dataset_info_list: OtherDatasetInfoList

    @classmethod
    def load_dataset_info_yaml(cls, yaml_path: str) -> Self:
        with open(yaml_path, 'r') as f:
            return cls.model_validate(yaml.safe_load(f))


def _collect_and_cache_available_datasets() -> Dict[Type[BaseStaticColumn], Set[str]]:
    """
    步骤1&2: 收集所有组依赖的所有静态列，然后一次性从缓存中读取它们的可用(已验证)数据集。
    """
    print("步骤 1: 正在从所有数据组收集所需的静态列...")
    all_required_static_columns: Set[Type[BaseStaticColumn]] = set()

    if not hasattr(MBDatasetCenter, 'storage_setting') or not MBDatasetCenter.storage_setting:
        print("警告: MBDatasetCenter.storage_setting 未加载。")
        return {}

    sorted_group_settings = sorted(
        MBDatasetCenter.storage_setting.dataset_groups, key=lambda g: g.group_name)

    for group_setting in sorted_group_settings:
        group = MBDatasetCenter.get_dataset_group(group_setting.group_name)
        required_kclasses = group.get_static_column_kclasses_required_by_all_iterators()
        all_required_static_columns.update(required_kclasses)

    print(f"共发现 {len(all_required_static_columns)} 个独立的静态列需要查询。")

    print("\n步骤 2: 正在从缓存中读取每个静态列的可用(已验证)数据集...")
    cache: Dict[Type[BaseStaticColumn], Set[str]] = {}

    sorted_columns = sorted(
        list(all_required_static_columns), key=lambda c: c.column_name())

    pbar = tqdm.tqdm(
        sorted_columns,
        desc="查询静态列",
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]'
    )
    for static_column_kclass in pbar:
        pbar.set_postfix_str(
            f"retrieving: {static_column_kclass.column_name()}")
        # 因为检查已在启动时完成，这里是快速的缓存读取。
        # 对于生成报告，我们总是使用通过元数据校验的数据集。
        available_names = static_column_kclass.available_dataset_names(
            compare_metadata=True)
        cache[static_column_kclass] = set(available_names)
        pbar.set_postfix_str(
            f"retrieved: {static_column_kclass.column_name()} ({len(available_names)} datasets)")

    print("数据集信息检索完毕。")
    return cache


def _build_report_from_cache(
    static_column_cache: Dict[Type[BaseStaticColumn], Set[str]]
) -> Tuple[List[RegisteredDatasetInfo], Dict[str, Dict[str, Dict[str, Set[str]]]]]:
    """
    步骤 3: 使用缓存的结果，为每个迭代器计算可用数据集并生成报告所需的数据结构。
    """
    print("\n步骤 3: 正在根据缓存数据生成报告...")
    registered_dataset_info_list: List[RegisteredDatasetInfo] = []
    all_groups_discovery_results: Dict[str, Dict[str, Dict[str, Set[str]]]] = {
    }

    if not hasattr(MBDatasetCenter, 'storage_setting') or not MBDatasetCenter.storage_setting:
        return [], {}

    sorted_group_settings = sorted(
        MBDatasetCenter.storage_setting.dataset_groups, key=lambda g: g.group_name)

    for group_setting in sorted_group_settings:
        group_name = group_setting.group_name
        group = MBDatasetCenter.get_dataset_group(group_name)

        group_iterator_info: Dict[str, Dict[str, Set[str]]] = {
            "static": {}, "dynamic": {}}

        # 静态迭代器
        for iterator_name, static_iterator_kclass in group.static_iterators.items():
            column_kclass = static_iterator_kclass.column_kclass()
            available_datasets = static_column_cache.get(column_kclass, set())
            group_iterator_info["static"][iterator_name] = available_datasets
            for dataset_name in sorted(list(available_datasets)):
                info = RegisteredDatasetInfo(
                    dataset_group=group_name, iterator_type="static", iterator_name=iterator_name,
                    dataset_name=dataset_name, weight=1, max_epoch=None, usage="DEFAULT_USAGE",
                    extra_info="NO_EXTRA_INFO", ckpt_name=None
                )
                registered_dataset_info_list.append(info)

        # 动态迭代器
        for iterator_name, dynamic_iterator_kclass in group.dynamic_iterators.items():
            static_column_types = dynamic_iterator_kclass.get_static_column_kclasses()

            if not static_column_types:
                available_for_dynamic = set()
            else:
                # 初始化为第一个静态列的数据集集合的副本
                available_for_dynamic = static_column_cache.get(
                    static_column_types[0], set()).copy()
                # 与其余静态列的数据集集合取交集
                for static_column_kclass in static_column_types[1:]:
                    available_for_dynamic.intersection_update(
                        static_column_cache.get(static_column_kclass, set()))

            group_iterator_info["dynamic"][iterator_name] = available_for_dynamic
            for dataset_name in sorted(list(available_for_dynamic)):
                info = RegisteredDatasetInfo(
                    dataset_group=group_name, iterator_type="dynamic", iterator_name=iterator_name,
                    dataset_name=dataset_name, weight=1, max_epoch=None, usage="DEFAULT_USAGE",
                    extra_info="NO_EXTRA_INFO", ckpt_name=None
                )
                registered_dataset_info_list.append(info)

        all_groups_discovery_results[group_name] = group_iterator_info

    return registered_dataset_info_list, all_groups_discovery_results


def _generate_and_write_yaml(
    registered_dataset_info_list: List[RegisteredDatasetInfo],
    yaml_path: str,
    dump_other: bool,
    ckpt_name_use_none: bool
) -> None:
    """
    根据收集到的信息生成并写入总览YAML文件。
    """
    if not ckpt_name_use_none:
        for info in registered_dataset_info_list:
            info.ckpt_name = "CKPT_NAME"

    registered_dataset_info_list.sort(
        key=lambda x: (x.dataset_group, x.iterator_type, x.iterator_name, x.dataset_name))

    registered_dataset_info = RegisteredDatasetInfoList(
        dataset_info_list=registered_dataset_info_list)
    other_dataset_info_template_dict = OtherDatasetInfoList.template_dict(
    ) if dump_other else OtherDatasetInfoList(dataset_info_list=[])

    template_dict = {
        "registered_dataset_info_list": registered_dataset_info.model_dump(),
        "other_dataset_info_list": other_dataset_info_template_dict.model_dump()
    }

    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(template_dict, f, sort_keys=False, allow_unicode=True)

    print(f"\n✅ YAML模板已生成: {yaml_path}")


def _generate_and_write_csv_reports(
    yaml_path: str,
    all_groups_discovery_results: Dict[str, Dict[str, Dict[str, Set[str]]]]
) -> None:
    """
    为每个数据组生成独立的迭代器可用性CSV报告。
    """
    print("\n开始为每个数据组生成独立的迭代器可用性报告...")
    base_path = yaml_path.rsplit(".yaml", 1)[0]

    for group_name, group_discovery in all_groups_discovery_results.items():
        # 收集该组所有可用数据集
        datasets_in_group: Set[str] = set()
        for iter_type in group_discovery.values():
            for datasets in iter_type.values():
                datasets_in_group.update(datasets)

        if not datasets_in_group:
            print(f"组 '{group_name}' 中没有发现可用的数据集，跳过生成报告。")
            continue

        sorted_datasets_in_group = sorted(list(datasets_in_group))

        # 处理静态迭代器
        static_iterators_info = group_discovery.get("static", {})
        static_iter_names = sorted(static_iterators_info.keys())
        if static_iter_names:
            static_csv_path = f"{base_path}.{group_name}.static_iterators.csv"
            availability_data: Dict[str, List[bool]] = defaultdict(list)
            for dataset_name in sorted_datasets_in_group:
                for iter_name in static_iter_names:
                    is_available = dataset_name in static_iterators_info.get(
                        iter_name, set())
                    availability_data[iter_name].append(is_available)

            df = pd.DataFrame(availability_data)
            df.insert(0, 'dataset_name', sorted_datasets_in_group)
            df.to_csv(static_csv_path, index=False)
            print(f"  ✅ [静态] {group_name}: {static_csv_path}")

        # 处理动态迭代器
        dynamic_iterators_info = group_discovery.get("dynamic", {})
        dynamic_iter_names = sorted(dynamic_iterators_info.keys())
        if dynamic_iter_names:
            dynamic_csv_path = f"{base_path}.{group_name}.dynamic_iterators.csv"
            availability_data_dyn: Dict[str, List[bool]] = defaultdict(list)
            for dataset_name in sorted_datasets_in_group:
                for iter_name in dynamic_iter_names:
                    is_available = dataset_name in dynamic_iterators_info.get(
                        iter_name, set())
                    availability_data_dyn[iter_name].append(is_available)

            df_dyn = pd.DataFrame(availability_data_dyn)
            df_dyn.insert(0, 'dataset_name', sorted_datasets_in_group)
            df_dyn.to_csv(dynamic_csv_path, index=False)
            print(f"  ✅ [动态] {group_name}: {dynamic_csv_path}")


def generate_dataset_info_yaml_template(
    yaml_path: str,
    dump_other: bool = False,
    ckpt_name_use_none: bool = True
) -> None:
    """
    一次性生成所有数据概览文件。
    会根据 MBDatasetCenter 中注册的所有数据组，生成一个包含所有可用数据集的总览YAML模板文件。
    同时，会为每一个数据组(group)单独生成两个CSV报告，分别展示其下静态和动态迭代器对各个数据集的可用性。
    CSV报告的路径会根据输入的`yaml_path`自动推导。
    生成的报告只包含那些通过元数据校验的数据集。

    Args:
        yaml_path (str): 生成的yaml文件路径。例如：/path/to/report.yaml
        dump_other (bool): 是否dump other_dataset_info_list的模板, 默认为 False
        ckpt_name_use_none (bool): 是否将ckpt_name设置为None, 默认为 True
    """
    # 步骤 1 & 2: 收集所有依赖并一次性查询和缓存
    static_column_cache = _collect_and_cache_available_datasets()

    # 步骤 3: 使用缓存数据生成报告
    registered_dataset_info_list, all_groups_discovery_results = _build_report_from_cache(
        static_column_cache)

    # 步骤 4: 生成总览YAML文件
    _generate_and_write_yaml(
        registered_dataset_info_list,
        yaml_path,
        dump_other,
        ckpt_name_use_none
    )

    # 步骤 5: 使用缓存的数据生成每个组的CSV报告
    _generate_and_write_csv_reports(yaml_path, all_groups_discovery_results)
