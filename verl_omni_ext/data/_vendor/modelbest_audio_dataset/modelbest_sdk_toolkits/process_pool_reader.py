#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: process_pool_reader.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-13
创建时间: 16:05:26
描述: 基于ThreadPoolExecutor，对MbTablePartition进行多线程读取,并使用指定函数进行加工返回

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import time
import tqdm
from typing import Callable, TypeVar, List, Tuple, Any, Iterator, Union, cast, Iterable
from concurrent.futures import ProcessPoolExecutor, Future
from modelbest_audio_dataset.utils.fold_distribution import FoldDistribution
from modelbest_audio_dataset.modelbest_sdk_toolkits import MbTablePartitionIterator, MbTablePartition
from modelbest_audio_dataset.modelbest_sdk_toolkits.zip_mbtable_partition_iterator import ZipMbTablePartitionIterator
from modelbest_audio_dataset.modelbest_sdk_toolkits.idx_trace import IdxTrace
from modelbest_audio_dataset.utils.consecutive_grouper import ConsecutiveGroup, group_consecutive_indices
TReturn = TypeVar('TReturn')


def _split_work(total_count: int, num_workers: int) -> List[Tuple[int, int]]:
    fold_dist = FoldDistribution.get_fold_distribution(
        total_items=total_count, total_fold=num_workers)
    """为每个worker分配等长的start_idx和end_idx
    返回每一份的开始结束idx
    """
    return [(fold.start, fold.end) for fold in fold_dist.fold_range_list]


def _split_idxs(idxs: List[int], num_workers: int) -> List[Tuple[int, List[int]]]:
    idxs_count = len(idxs)
    work_list = _split_work(idxs_count, num_workers)
    split_idxs = [idxs[start_idx:end_idx]
                  for start_idx, end_idx in work_list]
    assert set(sum(split_idxs, [])) == set(idxs)
    return [(i, fold_idxs) for i, fold_idxs in enumerate(split_idxs)]


class ProcessPoolMbTablePartitionReader:
    def __init__(self, mbtable_partition: MbTablePartition, num_workers: int = 32, show_progress: bool = True):
        self.mbtable_partition = mbtable_partition
        self.num_workers = num_workers
        self.total_count = mbtable_partition.get_total_count()
        self.work_list = _split_work(self.total_count, self.num_workers)
        self.show_progress = show_progress

    def read(self, process_func: Callable[[IdxTrace, bytes], TReturn]) -> List[TReturn]:
        """多线程读取MbTablePartition中的数据，并使用process_func进行加工
        Args:
            process_func: 处理函数，接受两个参数，第一个是sample_idx，第二个是record，返回值会被append到结果列表中
        Returns:
            List[TReturn]: 处理后的结果列表
        """
        results: List[TReturn] = []
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = []
            for worker_id, (start_idx, end_idx) in enumerate(self.work_list):
                future: Future = executor.submit(
                    self._read_one_worker, worker_id, start_idx, end_idx, process_func)
                futures.append(future)
            for future in futures:
                results.extend(future.result())
        return results

    def _read_one_worker(self, worker_id: int, start_idx: int, end_idx: int, process_func: Callable[[IdxTrace, bytes], TReturn]) -> List[TReturn]:
        print(f"start worker {worker_id} from {start_idx} to {end_idx}")
        t = time.time()
        results: List[TReturn] = []
        with MbTablePartitionIterator(self.mbtable_partition, start_idx, end_idx - start_idx) as iterator:
            iter_with_idx: Iterator[Tuple[int, bytes]] = enumerate(iterator)
            if self.show_progress:
                iter_with_idx = cast(Iterator[Tuple[int, bytes]], tqdm.tqdm(
                    iter_with_idx, total=end_idx - start_idx))

            for idx, record in iter_with_idx:
                sample_idx = start_idx + idx
                trace_info = IdxTrace.construct_from_sample_idx(
                    self.mbtable_partition, sample_idx)
                result = process_func(trace_info, record)
                results.append(result)
        print(
            f"end worker {worker_id} from {start_idx} to {end_idx}, time: {time.time() - t}")
        return results

    def read_by_idxs(self, idxs: List[int], process_func: Callable[[IdxTrace, bytes], TReturn]) -> List[TReturn]:
        results: List[TReturn] = []
        split_idxs = _split_idxs(idxs, self.num_workers)
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = []
            for worker_id, fold_idxs in split_idxs:
                future: Future = executor.submit(
                    self._read_one_worker_idxs, worker_id, fold_idxs, process_func)
                futures.append(future)
            for future in futures:
                results.extend(future.result())
        return results

    def _read_one_worker_idxs(self, worker_id: int, fold_idxs: List[int], process_func: Callable[[IdxTrace, bytes], TReturn]) -> List[TReturn]:
        if not fold_idxs:
            return []
        print(
            f"start worker {worker_id} from with {len(fold_idxs)} samples, from {fold_idxs[0]} to {fold_idxs[-1]}", flush=True)
        t = time.time()
        results: List[TReturn] = []

        consecutive_blocks = group_consecutive_indices(fold_idxs)

        iter_blocks: Iterable[ConsecutiveGroup] = consecutive_blocks
        if self.show_progress:
            iter_blocks = tqdm.tqdm(consecutive_blocks, total=len(
                consecutive_blocks), desc=f"Worker {worker_id} blocks")

        for group in iter_blocks:
            with MbTablePartitionIterator(self.mbtable_partition, group.start, group.count) as iterator:
                for i, record in enumerate(iterator):
                    sample_idx = group.start + i
                    trace_info = IdxTrace.construct_from_sample_idx(
                        self.mbtable_partition, sample_idx)
                    result = process_func(trace_info, record)
                    results.append(result)

        print(
            f"end worker {worker_id} from with {len(fold_idxs)} samples, from {fold_idxs[0]} to {fold_idxs[-1]}, time: {time.time() - t}", flush=True)
        return results


class ProcessPoolZipMbTablePartitionReader:
    """对于 zip 形式 的 MbTablePartition 对象，使用多线程读取"""

    def __init__(self, mbtable_partitions: List[MbTablePartition], num_workers: int = 32, show_progress: bool = True):
        """初始化多个 MbTablePartition 的并行读取器

        Args:
            mbtable_partitions: 多个需要同时读取的 MbTablePartition 对象列表
            num_workers: 并行工作进程数
            show_progress: 是否显示进度条
        """
        self.mbtable_partitions = mbtable_partitions
        self.num_workers = num_workers
        self.show_progress = show_progress

        # 验证所有分区的总数必须相同
        total_counts = [partition.get_total_count()
                        for partition in mbtable_partitions]
        if len(set(total_counts)) != 1:
            raise ValueError(f"所有分区对象的总数必须相同, 当前分区对象总数为: {total_counts}")

        self.total_count = total_counts[0]
        self.work_list = _split_work(self.total_count, self.num_workers)

    def read(self, process_func: Callable[[List[Tuple[IdxTrace, bytes]]], TReturn]) -> List[TReturn]:
        """多线程读取多个MbTablePartition中的数据，并使用process_func进行加工

        Args:
            process_func: 处理函数，接受一个参数，这个参数是一个列表，
                         列表中的每个元素是一个元组 (IdxTrace, bytes)，
                         分别对应各个分区的索引跟踪信息和记录，
                         函数返回值会被追加到结果列表中

        Returns:
            List[TReturn]: 处理后的结果列表
        """
        results: List[TReturn] = []
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = []
            for worker_id, (start_idx, end_idx) in enumerate(self.work_list):
                future: Future = executor.submit(
                    self._read_one_worker, worker_id, start_idx, end_idx, process_func)
                futures.append(future)
            for future in futures:
                results.extend(future.result())
        return results

    def _read_one_worker(self, worker_id: int, start_idx: int, end_idx: int, process_func: Callable[[List[Tuple[IdxTrace, bytes]]], TReturn]) -> List[TReturn]:
        """单个工作进程读取指定范围的数据

        Args:
            worker_id: 工作进程ID
            start_idx: 开始索引
            end_idx: 结束索引
            process_func: 处理函数

        Returns:
            List[TReturn]: 处理后的结果列表
        """
        print(f"start worker {worker_id} from {start_idx} to {end_idx}")
        t = time.time()
        results: List[TReturn] = []

        # 使用 ZipMbTablePartitionIterator 同时迭代多个分区
        with ZipMbTablePartitionIterator(self.mbtable_partitions, start_idx, end_idx - start_idx) as zip_iterator:
            enum_iterator: Iterator[Tuple[int, List[bytes]]] = enumerate(
                zip_iterator)
            if self.show_progress:
                enum_iterator = cast(Iterator[Tuple[int, List[bytes]]], tqdm.tqdm(
                    enum_iterator, total=end_idx - start_idx))

            for idx, record_list in enum_iterator:
                sample_idx = start_idx + idx

                # 为每个分区构建 IdxTrace 对象
                trace_record_pairs = []
                for partition_idx, record in enumerate(record_list):
                    partition = self.mbtable_partitions[partition_idx]
                    trace_info = IdxTrace.construct_from_sample_idx(
                        partition, sample_idx)
                    trace_record_pairs.append((trace_info, record))

                # 使用处理函数处理结果
                result = process_func(trace_record_pairs)
                results.append(result)

        print(
            f"end worker {worker_id} from {start_idx} to {end_idx}, time: {time.time() - t}")
        return results

    def read_by_idxs(self, idxs: List[int], process_func: Callable[[List[Tuple[IdxTrace, bytes]]], TReturn]) -> List[TReturn]:
        """根据指定的索引列表读取多个MbTablePartition中的数据

        Args:
            idxs: 要读取的索引列表
            process_func: 处理函数，与read方法相同

        Returns:
            List[TReturn]: 处理后的结果列表
        """
        results: List[TReturn] = []
        split_idxs = _split_idxs(idxs, self.num_workers)

        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = []
            for worker_id, fold_idxs in split_idxs:
                future: Future = executor.submit(
                    self._read_one_worker_idxs, worker_id, fold_idxs, process_func)
                futures.append(future)
            for future in futures:
                results.extend(future.result())

        return results

    def _read_one_worker_idxs(self, worker_id: int, fold_idxs: List[int], process_func: Callable[[List[Tuple[IdxTrace, bytes]]], TReturn]) -> List[TReturn]:
        """单个工作进程根据指定的索引列表读取数据

        Args:
            worker_id: 工作进程ID
            fold_idxs: 要读取的索引列表
            process_func: 处理函数

        Returns:
            List[TReturn]: 处理后的结果列表
        """
        if not fold_idxs:
            return []

        print(
            f"start worker {worker_id} with {len(fold_idxs)} samples, from {fold_idxs[0]} to {fold_idxs[-1]}", flush=True)
        t = time.time()
        results: List[TReturn] = []

        consecutive_blocks = group_consecutive_indices(fold_idxs)

        iter_blocks: Iterable[ConsecutiveGroup] = consecutive_blocks
        if self.show_progress:
            iter_blocks = tqdm.tqdm(consecutive_blocks, total=len(
                consecutive_blocks), desc=f"Worker {worker_id} blocks")

        for group in iter_blocks:
            # 使用 ZipMbTablePartitionIterator 同时读取多个分区的单条记录
            with ZipMbTablePartitionIterator(self.mbtable_partitions, group.start, group.count) as zip_iterator:
                for i, record_list in enumerate(zip_iterator):
                    sample_idx = group.start + i

                    # 为每个分区构建 IdxTrace 对象
                    trace_record_pairs = []
                    for partition_idx, record in enumerate(record_list):
                        partition = self.mbtable_partitions[partition_idx]
                        trace_info = IdxTrace.construct_from_sample_idx(
                            partition, sample_idx)
                        trace_record_pairs.append((trace_info, record))

                    # 使用处理函数处理结果
                    result = process_func(trace_record_pairs)
                    results.append(result)

        print(
            f"end worker {worker_id} with {len(fold_idxs)} samples, from {fold_idxs[0]} to {fold_idxs[-1]}, time: {time.time() - t}", flush=True)
        return results
