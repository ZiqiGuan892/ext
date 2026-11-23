#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: constructor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-12
创建时间: 16:23:10
描述: 

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import re
import secrets
from typing import Type, Optional, Any, List

from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    BatchPacker,
    BatchPackerRegistry,
    RangedDatasetInfo,
    RangedDatasetInfoList,
    DatasetContext,
    RangedModelbestDataloader,
    WEIGHTED_MEGATRON_SAMPLER,
    MESSAGES,
    BASE_DOC,
    ZIP,
    MM_DOC_SEQ
)
from modelbest_audio_dataset.core.dataloader.registered_dataset_info import RegisteredDatasetInfoList
from modelbest_audio_dataset.core.dataloader.other_dataset_info import OtherDatasetInfoList
from modelbest_audio_dataset.core.dataloader.mb_dataloader_segment import (
    MB_DATALOADER_SEGMENT_TYPE,
)
from modelbest_audio_dataset.core.dataloader.dataset_info_yaml import DatasetInfoYaml
from modelbest_audio_dataset.core.dataloader.dataset_info_adjuster import DatasetInfoAdjuster

import logging

logger = logging.getLogger(__name__)


def check_name_is_unique(names: List[str]) -> None:
    set_names = set()
    for name in names:
        if name in set_names:
            raise ValueError(f"Name {name} is not unique.")
        set_names.add(name)


def check_dataset_infos(dataset_infos: List[RangedDatasetInfo]) -> None:
    for info in dataset_infos:
        if info.weight is None:
            raise ValueError(f"Weight of dataset {info.name} is None.")
        if info.weight < 0:
            raise ValueError(
                f"Weight of dataset {info.name} is negative: {info.weight}.")
        if info.max_epoch is not None and info.max_epoch < 0:
            raise ValueError(
                f"Max epoch of dataset {info.name} is negative: {info.max_epoch}.")
        if info.proto_type not in [ZIP, MESSAGES, BASE_DOC]:
            raise ValueError(
                f"Proto type of dataset {info.name} is invalid: {info.proto_type}.")


def unify_weight(dataset_infos: List[RangedDatasetInfo]) -> List[RangedDatasetInfo]:
    total_weight = sum(info.weight for info in dataset_infos)
    for info in dataset_infos:
        info.weight /= total_weight
    return dataset_infos


def merge_dataset_info_list(
        registered_dataset_info_list: Optional[RegisteredDatasetInfoList],
        other_dataset_info_list: Optional[OtherDatasetInfoList] = None,
        weight_apply_multiply_row_count: bool = False
) -> RangedDatasetInfoList:
    registered_dataset_infos = registered_dataset_info_list.dataset_info_list if registered_dataset_info_list else []
    other_dataset_infos = other_dataset_info_list.dataset_info_list if other_dataset_info_list else []

    if not registered_dataset_infos and not other_dataset_infos:
        raise ValueError("No dataset info provided.")

    converted_registered_dataset_infos = [info.to_dataset_info()
                                          for info in registered_dataset_infos]

    # 在统一归一化之前，权重乘以行数；仅对 registered_dataset_info_list 生效
    print(f"Weight apply multiply row count: {weight_apply_multiply_row_count}")
    # 统计各数据集类型的权重分布
    dataset_type_weight_stats = {}
    total_weight = 0
    
    for info in converted_registered_dataset_infos:
        if info.row_range is not None:
            # 提取第一个尖括号内的内容作为数据集类型
            match = re.match(r'<([^>]+)>', info.name)
            dataset_type = match.group(1) if match else "UNKNOWN"
            
            # 如果需要应用权重倍数
            if weight_apply_multiply_row_count:
                info.weight *= info.row_range.total_num_rows
                # 只打印 @ 前面的部分
                name_display = info.name.split('@')[0] if '@' in info.name else info.name
                print(f"Name: {name_display}, nrows: {info.row_range.total_num_rows}, weight: {info.weight}")
            
            # 统计权重数据（在应用权重倍数之后）
            if dataset_type not in dataset_type_weight_stats:
                dataset_type_weight_stats[dataset_type] = 0
            dataset_type_weight_stats[dataset_type] += info.weight
            total_weight += info.weight
        else:
            raise RuntimeError(
                "row_range is None, not possible")  # pragma: no cover
    
    # 打印数据集类型的权重百分比分布
    print("\n数据集类型权重分布:")
    for dataset_type, weight in sorted(dataset_type_weight_stats.items()):
        percentage = (weight / total_weight * 100) if total_weight > 0 else 0
        print(f"  {dataset_type}: weight={weight:.2f} ({percentage:.2f}%)")

    converted_other_dataset_infos = [info.to_dataset_info()
                                     for info in other_dataset_infos]
    merged_dataset_infos = converted_registered_dataset_infos + \
        converted_other_dataset_infos

    check_name_is_unique([info.name for info in merged_dataset_infos])
    check_dataset_infos(merged_dataset_infos)
    merged_dataset_infos = unify_weight(merged_dataset_infos)
    return RangedDatasetInfoList(dataset_info_list=merged_dataset_infos)


def construct_dataloader(
        packer_kclass: Type[BatchPacker],
        dataset_context: DatasetContext,
        registered_dataset_info_list: Optional[RegisteredDatasetInfoList] = None,
        other_dataset_info_list: Optional[OtherDatasetInfoList] = None,
        dataset_info_yaml_path: str | None = None,
        max_len: int = 4096,
        batch_size: int = 1,
        chunk_size: int = 64,
        prefetch_chunk_cnt: int = 2,
        prefetch_factor: int = 2,
        num_workers: int = 1,
        sampler_type: str = WEIGHTED_MEGATRON_SAMPLER,
        cuda_prefetch: bool = False,
        dp_group: Any = None,
        packer_name: Optional[str] = None,
        weight_apply_multiply_row_count: bool = False,
        allow_empty_partition: bool = False,
        auto_adjust_weight_for_small_datasets: bool = False,
        chunk_seed: Optional[int] = None,
        sampler_seed: Optional[int] = None,
        **kwargs
) -> RangedModelbestDataloader:
    """
    函数名: construct_dataloader
    描述: 构建并返回一个ModelbestDataloader实例，使用指定的packer类和数据集信息。

    必传参数:
        packer_kclass (Type[BatchPacker]): 自定义的packer类型，传类而不是实例。
        registered_dataset_info_list (Optional[AudioDatasetInfoList]): 本项目已注册的数据集信息。
        other_dataset_info_list (Optional[OtherDatasetInfoList]): 其他数据集信息，主要用于同时支持文本数据。
        dataset_info_yaml_path (str | None): 数据集配置文件路径，文件内容为yaml格式。传了就可以不传registered_dataset_info_list和other_dataset_info_list。
        dataset_context (DatasetContext): 数据集环境配置，同sdk。
    默认参数:
        batch_size (int, default=1): 透传到packer的init中, 在使用flash-attn时通常为1。
        chunk_size (int, default=64): PrefetchChunkDataset中，从sstable预取的每个trunk的sample数。
        max_len (int): 透传到packer的init中，通常用来表示一个batch的最大token长度。是否有用取决于你的packer
        prefetch_chunk_cnt (int, default=2): PrefetchChunkDataset中，从sstable预取的trunk数。
        prefetch_factor (int, default=2): pytorch的DataLoader参数，每个worker的预取多少个batch, 若内存不够，可以适当减小。
        num_workers (int, default=1): pytorch的DataLoader参数，多进程加载数据。
        sampler_type (str, default=WEIGHTED_MEGATRON_SAMPLER): 通常使用这个sampler，用于WeightedDataset采样时，每次会固定选择使得采样最均匀的那个dataset。
        cuda_prefetch (bool, default=False): 已弃用，无效果
        dp_group (Any, default=None): PrefetchChunkDataset 的某个高级设置，建议不要随意使用。
        segment_config (AudioSegmentConfig, default=DEFAULT_AUDIO_SEGMENT_CONFIG): 用于切分长音频和合并asr segment的配置。在类定义中查看详细配置。建议设置最大最小长度。
        filter_config (AudioSegmentFilterConfig, default=DEFAULT_FILTER_CONFIG): 用于过滤segment单位的数据，在类定义中查看详细配置。建议不动。
        packer_name (Optional[str], default=None): 用于注册自定义的packer，仅在出现冲突时使用。
        weight_apply_multiply_row_count (bool, default=False): 在统一归一化之前，权重乘以行数（row_range范围内）；仅对 registered_dataset_info_list 生效
        allow_empty_partition (bool, default=False): 当 world_size > 数据集行数时，允许部分 rank 分到空 partition。
            - False（默认）：raise ValueError，要求数据量 >= world_size
            - True：不 raise，空 partition 的 rank 立即 exhausted，不会死锁
            注意：启用时可能导致权重配比偏离配置值，详见 weight_adjuster 模块。
        auto_adjust_weight_for_small_datasets (bool, default=False): 自动调整小数据集的权重。
            - False（默认）：不调整，使用用户配置的权重
            - True：自动调整 row < world_size 的数据集的权重，使实际全局采样比例更接近配置
            注意：建议与 allow_empty_partition=True 配合使用。使用近似方法调整，适用于小占比数据集。
            如需精确调整，请使用 DatasetInfoAdjuster.adjust_yaml_file() 离线调整。
        chunk_seed (Optional[int], default=None): chunk 迭代顺序的 seed（默认使用 dataset_context.seed）。
            分离此 seed 可以在 resume 时改变 chunk 顺序，同时保持 sampler state 有效。
            使用场景：希望改变未来训练数据的 chunk 顺序，但不影响已训练进度。
            对所有 sampler 类型有效。
        sampler_seed (Optional[int], default=None): 数据集采样顺序的 seed（默认使用 dataset_context.seed）。
            注意：仅对 WEIGHTED_SAMPLER 有效。WEIGHTED_MEGATRON_SAMPLER 是确定性算法，会忽略此参数。
        clear_sampler_state (bool, default=False): 通过 **kwargs 传递。强制清空 sampler state。
            详见下方「Sampler State 与 Resume」章节。
        **kwargs: 其他参数，透传给 Packer 的 init 方法和 RangedWeightedDataset。

    返回:
        ModelbestDataloader: 构建好的数据加载器实例。

    ================================================================================
    Sampler State 与 Resume（重要）
    ================================================================================

    什么是 Sampler State:
        WeightedMegatronSampler 使用误差校正算法决定下一个采样哪个数据集：
            errors = weights × sample_idx - current_samples
            next_dataset = argmax(errors)  # 选择"欠采样"最多的数据集
        
        Sampler state 包含：
            - sample_idx: 全局采样计数
            - current_samples: 各数据集的实际采样次数
        
        Resume 时会恢复这些状态，使采样从断点继续。

    自动 Reset Sampler State 的场景（resume 时自动检测）:
        - world_size 变化（如 8 卡 → 16 卡）
        - dataset 数量变化（增加或删除数据集）

    需要手动 clear_sampler_state=True 的场景:
        - weight 配比变化（系统不会自动检测！）
        - seed 变化（chunk_seed 或 sampler_seed）
        
        为什么 weight 变化需要 clear:
            误差校正算法依赖 current_samples 历史。如果 weight 变了但 current_samples 是旧的：
            - 旧配置：weights=[0.5, 0.5], 训练 100 步, current_samples=[50, 50]
            - 新配置：weights=[0.8, 0.2]
            - Resume 后：errors = [0.8×100-50, 0.2×100-50] = [30, -30]
            - 结果：算法认为数据集 0 "欠采样" 30 次，会疯狂补采样！

    weight=0 不删的特殊场景:
        设置 weight=0 但不删除数据集，可以保留 checkpoint 信息，适用于：
        - 暂时禁用某数据集，未来恢复原权重时可以正确续训
        
        但如果权重配比真的改变了（不是暂时禁用），仍需 clear_sampler_state=True。

    使用示例:
        # 场景 1：扩容（自动处理）
        dataloader = construct_dataloader(...)  # world_size 变化，自动 reset

        # 场景 2：调整权重（需手动 clear）
        dataloader = construct_dataloader(
            ...,
            clear_sampler_state=True,  # 权重变了，必须 clear！
        )

        # 场景 3：暂时禁用某数据集（不 clear，保留状态）
        # 设置 weight=0，之后恢复原权重时可以正确续训
        dataloader = construct_dataloader(...)  # 不传 clear_sampler_state
    """
    random_packer_name = "custom_audio_batch_packer" + secrets.token_hex(16)
    packer_name = packer_name or random_packer_name

    if dataset_info_yaml_path:
        dataset_info_yaml = DatasetInfoYaml.load_dataset_info_yaml(
            dataset_info_yaml_path)
        print(f"从{dataset_info_yaml_path}加载数据集信息成功, 将覆盖registered_dataset_info_list和other_dataset_info_list的输入")
        registered_dataset_info_list = dataset_info_yaml.registered_dataset_info_list
        other_dataset_info_list = dataset_info_yaml.other_dataset_info_list

    BatchPackerRegistry.register_batch_packer(
        packer_name, packer_kclass)

    dataset_info_list = merge_dataset_info_list(
        registered_dataset_info_list,
        other_dataset_info_list,
        weight_apply_multiply_row_count=weight_apply_multiply_row_count)

    # 自动调整小数据集权重
    if auto_adjust_weight_for_small_datasets:
        adjuster = DatasetInfoAdjuster(world_size=dataset_context.world_size)
        result = adjuster.adjust_weights(dataset_info_list, method="approximate")
        if result.adjusted_count > 0:
            logger.warning(
                f"自动调整了 {result.adjusted_count} 个小数据集的权重:\n"
                f"{result.summary()}"
            )
            # 检查是否可行（期望比例是否超过理论上限）
            if result.detail and not result.detail.is_feasible:
                raise ValueError(
                    f"小数据集权重调整不可行：某些数据集的期望占比超过理论上限 (row/world_size)。\n"
                    f"详情:\n{result.summary()}\n\n"
                    f"解决方案:\n"
                    f"1. 降低这些小数据集的权重配比\n"
                    f"2. 增加数据量\n"
                    f"3. 减小 world_size\n"
                    f"4. 如果可以接受偏差，请禁用 auto_adjust_weight_for_small_datasets 并手动配置权重"
                )

    return RangedModelbestDataloader(context=dataset_context,
                                     dataset_info_list=dataset_info_list,
                                     batch_size=batch_size,
                                     max_len=max_len,
                                     prefetch_chunk_cnt=prefetch_chunk_cnt,
                                     chunk_size=chunk_size,
                                     num_workers=num_workers,
                                     prefetch_factor=prefetch_factor,
                                     cuda_prefetch=cuda_prefetch,
                                     segment_type=MB_DATALOADER_SEGMENT_TYPE,
                                     sampler_type=sampler_type,
                                     batch_packer_type=packer_name,
                                     dp_group=dp_group,
                                     allow_empty_partition=allow_empty_partition,
                                     chunk_seed=chunk_seed,
                                     sampler_seed=sampler_seed,
                                     **kwargs)
