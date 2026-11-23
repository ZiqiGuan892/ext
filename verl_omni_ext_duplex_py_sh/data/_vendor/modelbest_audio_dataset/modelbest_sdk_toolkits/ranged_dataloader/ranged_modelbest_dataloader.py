#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ranged_modelbest_dataloader.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-04-24
创建时间: 16:28:05
描述: 基于原始的sdk进行改进 添加了范围加载的功能

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import os

from modelbest_sdk.dataset.modelbest_dataloader import *

from modelbest_audio_dataset.modelbest_sdk_toolkits.ranged_dataloader.ranged_weighted_dataset import RangedWeightedDataset
from modelbest_audio_dataset.modelbest_sdk_toolkits.ranged_dataloader.ranged_dataset_checkpoint import RangedDatasetCheckpointList, RangedDatasetInfoList, RowRange, RangedDatasetInfo
from modelbest_audio_dataset.utils.stats_heartbeat import initialize_dataloader_worker_heartbeat


def _stats_worker_init_fn(worker_id: int) -> None:
    os.environ["MB_DATALOADER_WORKER_ID"] = str(worker_id)
    try:
        from torch.utils.data import get_worker_info

        worker_info = get_worker_info()
        if worker_info is not None:
            os.environ["MB_DATALOADER_NUM_WORKERS"] = str(worker_info.num_workers)
    except Exception:
        pass

    initialize_dataloader_worker_heartbeat(
        "worker_init",
        extra={"worker_id": worker_id},
    )


class RangedModelbestDataloader():
    def __init__(
        self,
        context: DatasetContext,
        dataset_info_list: RangedDatasetInfoList,
        batch_size=1,
        max_len=4096,
        prefetch_chunk_cnt=2,
        chunk_size=1024,
        num_workers=1,
        prefetch_factor=4,
        cuda_prefetch=False,  # @deprecated
        segment_type=NO_SEGMENT,
        sampler_type=WEIGHTED_SAMPLER,
        batch_packer_type=CPM_FLASH_ATTN_BATCH_PACKER,
        dp_group=None,
        allow_empty_partition: bool = False,
        chunk_seed: int = None,
        sampler_seed: int = None,
        **kwargs
    ):
        """
        Args:
            context: 分布式上下文（包含 seed）
            dataset_info_list: 数据集配置列表
            batch_size: batch 大小
            max_len: 最大长度
            prefetch_chunk_cnt: 预取 chunk 数量
            chunk_size: chunk 大小
            num_workers: DataLoader worker 数量
            prefetch_factor: DataLoader prefetch factor
            cuda_prefetch: 已废弃
            segment_type: 分段类型
            sampler_type: 采样器类型（WEIGHTED_SAMPLER 或 WEIGHTED_MEGATRON_SAMPLER）
            batch_packer_type: batch 打包类型
            dp_group: 数据并行组
            allow_empty_partition: 是否允许空分区
            chunk_seed: chunk 迭代顺序的 seed（默认使用 context.seed）。
                分离此 seed 可以在 resume 时改变 chunk 顺序，同时保持 sampler state 有效。
                使用场景：希望改变未来训练数据的 chunk 顺序，但不影响已训练进度。
                对所有 sampler 类型有效。
            sampler_seed: 数据集采样顺序的 seed（默认使用 context.seed）。
                分离此 seed 可以独立控制 sampler 的采样序列。
                
                注意 - 不同 sampler 的行为差异：
                - WEIGHTED_MEGATRON_SAMPLER（推荐）：
                  * 确定性算法（误差校正），完全不使用 seed，此参数无效
                  * 不同 rank 取全局序列的不同位置，每个 step 数据分布均衡
                - WEIGHTED_SAMPLER：
                  * 使用 np.random.seed(seed)，此参数有效
                  * 相同 seed 会导致所有 rank 每个 step 选择同一个 dataset
                  * 可能造成单 step 内数据分布不均衡（梯度偏向单一 dataset）
        """
        self.context = context
        self.context.num_workers = num_workers

        self.weighted_dataset = RangedWeightedDataset(
            context=context,
            dataset_info_list=dataset_info_list,
            segment_type=segment_type,
            sampler_type=sampler_type,
            max_len=max_len,
            prefetch_chunk_cnt=prefetch_chunk_cnt,
            chunk_size=chunk_size,
            dp_group=dp_group,
            allow_empty_partition=allow_empty_partition,
            chunk_seed=chunk_seed,
            sampler_seed=sampler_seed,
            dataloader=self,
            **kwargs
        )

        self.batched_dataset = BatchedDataset(
            context=context,
            weighted_dataset=self.weighted_dataset,
            batch_size=batch_size,
            max_len=max_len,
            batch_packer_type=batch_packer_type,
            drop_last=False,
            **kwargs
        )

        self.batch_size = 1 if batch_packer_type == CPM_FLASH_ATTN_BATCH_PACKER else batch_size
        # 不要传 multiprocessing_context：留空（None）时 msadapter DataLoader 才会用
        # msadapter.multiprocessing 的顶层 fork-safe Process；传 'fork' 反而会绕到未被
        # mindspore 重写的 get_context('fork') → 原生 Process → 子进程卡死。
        # 见 docs/MiniCPM-O音频多进程取数与模态num_workers踩坑记录.md
        self.dataloader = torch.utils.data.DataLoader(
            dataset=self.batched_dataset,
            batch_size=self.batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=True,
            collate_fn=self.batched_dataset.collate_fn,
            worker_init_fn=_stats_worker_init_fn if num_workers > 0 else None,
        )

        self.iterator = None

    def __iter__(self):
        self.iterator = iter(self.dataloader)
        return self

    def __next__(self):
        if self.iterator is None:
            self.__iter__()
        return next(self.iterator)

    def checkpoint(self):
        return self.weighted_dataset.checkpoint()

    def load_checkpoint(self, checkpoint):
        self.weighted_dataset.load_checkpoint(checkpoint)

    def update(self, dataset_entries, last_samples={}):
        self.weighted_dataset.update(dataset_entries, last_samples)

    def save(self, sub_dir=''):
        if self.context.tp_rank != 0 or self.context.pp_rank != 0:
            logger.warning("Only tp/pp rank 0 can save dataloader")
            return
        path = os.path.join(self.context.dataset_checkpoint_path,
                            sub_dir, "dataset_ckpt", f"rank_{self.context.rank}.mbt")
        self.checkpoint().save_to_file(path)

    def resume(self, dir):
        # if dir empty, return
        resume_dir = os.path.join(dir, "dataset_ckpt")
        if not os.path.exists(resume_dir):
            logger.warning(f'{resume_dir} not exists, skip resume')
            return
        if os.listdir(resume_dir) == []:
            logger.warning(f'{resume_dir} is empty, skip resume')
            return
        logger.info(f'Resuming dataloader from {dir}')
        all_dataset_ckpt_dict: Dict[str, RangedDatasetCheckpointList] = {}
        for path in os.listdir(resume_dir):
            abs_path = os.path.join(resume_dir, path)
            all_dataset_ckpt_dict[path] = RangedDatasetCheckpointList.load_from_file(
                abs_path)

        final_ckpt = None
        first_rank_ckpt_path = f"rank_0.mbt"
        cur_rank_ckpt_name = f"rank_{self.context.rank}.mbt"

        # 1. check if world size change
        new_world_size = self.context.world_size
        old_world_size = all_dataset_ckpt_dict[first_rank_ckpt_path].world_size
        if new_world_size == old_world_size:
            final_ckpt = all_dataset_ckpt_dict[cur_rank_ckpt_name]
        else:
            logger.warning(
                f"World size changed from {old_world_size} to {new_world_size}, resuming from scratch")
            chunk_size_map = self.weighted_dataset.get_chunk_size_map()
            all_dataset_ckpt_list = [
                dataset_ckpt_list for dataset_ckpt_list in all_dataset_ckpt_dict.values()]
            final_ckpt = all_dataset_ckpt_list[0]
            for ckpt in final_ckpt.checkpoint_list:
                ckpt.used = Used()
            for other_dataset_ckpt in all_dataset_ckpt_list:
                final_ckpt.merge_my_chunk(
                    other_dataset_ckpt, self.context.rank, new_world_size, chunk_size_map)

        # 2. check if dataset count change
        # 注意：这里只检测 dataset 数量变化，不检测 weight 变化！
        # 如果 weight 配比改变了（但数据集数量不变），需要用户手动传 clear_sampler_state=True
        # 原因：WeightedMegatronSampler 的误差校正依赖 current_samples 历史，weight 变化会导致采样偏离
        new_dataset_cnt = len(self.weighted_dataset.datasets)
        old_dataset_cnt = len(
            all_dataset_ckpt_dict[first_rank_ckpt_path].checkpoint_list)
        if new_dataset_cnt == old_dataset_cnt and new_world_size == old_world_size:
            global_sample_index = 0
            global_current_samples_list = []
            for dataset_ckpt_list in all_dataset_ckpt_dict.values():
                global_sample_index += dataset_ckpt_list.sample_idx
                global_current_samples_list.append(
                    dataset_ckpt_list.current_samples)
            global_current_samples = [
                sum(x) for x in zip(*global_current_samples_list)]
            final_ckpt.global_sample_idx = global_sample_index
            final_ckpt.global_current_samples = global_current_samples
        else:
            logger.warning(
                "Dataset count or world size change detected, reset sampler state")
            final_ckpt.global_sample_idx = 0
            final_ckpt.global_current_samples = [0] * new_dataset_cnt
            final_ckpt.sample_idx = 0
            final_ckpt.current_samples = [0] * new_dataset_cnt

        self.weighted_dataset.load_checkpoint(final_ckpt)
        logger.info(f'Successfully resume dataloader from {dir}')

    def progress(self, global_checkpoint: List[RangedDatasetCheckpointList]):
        # This is a approximate progress calculation
        # This is used after:
        #   global_ckpt_list = [_ for _ in range(world_size)]
        #   dist.all_gather_object(global_ckpt_list, dataloader.checkpoint())
        #   dataloader.progress(global_ckpt_list)
        # or other all gather functions

        merged_ckpt = None
        for ckpt in global_checkpoint:
            if merged_ckpt is None:
                merged_ckpt = ckpt
            else:
                merged_ckpt.merge(ckpt)

        path_len_map = self.weighted_dataset.get_path_len_map()
        progress_dict = {}

        for checkpoint in merged_ckpt.checkpoint_list:
            dataset_info = checkpoint.dataset_info
            used = checkpoint.used
            total_samples_per_epoch = path_len_map[dataset_info.path]
            consumed_samples = 0

            for chunk, index_set in list(used.active.items()):
                consumed_samples += len(index_set)
            min_epoch = 2048 if used.done else 0
            for epoch, chunk_set in list(used.done.items()):
                min_epoch = min(min_epoch, epoch)
                for chunk in list(chunk_set):
                    consumed_samples += (chunk.stop - chunk.start)
            if min_epoch > 0:
                consumed_samples += total_samples_per_epoch * min_epoch

            progress_percentage = consumed_samples / total_samples_per_epoch

            progress_dict[dataset_info.name] = {
                "samples_per_epoch": total_samples_per_epoch,
                "samples_consumed": consumed_samples,
                "progress": progress_percentage
            }
        return progress_dict
