#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ranged_weighted_dataset.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-04-24
创建时间: 16:30:30
描述: 基于原始的sdk进行改进 添加了范围加载的功能

================================================================================
核心概念
================================================================================

1. 多数据集加权采样
   - 支持多个数据集，每个有独立的权重
   - 使用 Sampler 按权重随机选择从哪个数据集取数据
   - 各 rank 使用相同的 sampler seed，选中相同数据集的次数相同

2. 数据集耗尽处理
   - 当某个数据集在当前 rank 耗尽时，从 sampler 移除
   - 所有数据集都耗尽时，结束迭代
   - 不会死锁：耗尽的数据集会被 remove_index()

3. 各 rank 独立迭代
   - 各 rank 使用相同的 sampler，选中数据集的次数相同
   - 但各 rank 分到的数据子集不同（由 RangedPrefetchChunkDataset 划分）
   - 因此，即使选中次数相同，实际 yield 的数据不同

4. 小数据集的问题
   - 如果某数据集只有 2 条，world_size=4
   - Rank 0, 1 各分到 1 条，Rank 2, 3 分到 0 条
   - 假设各 rank 都选中这个数据集 10 次：
     - Rank 0: 这 1 条数据被 yield 10 次
     - Rank 2: 什么都取不到（立即 exhausted）
   - 这导致数据分布严重不均衡

================================================================================
已知限制（Known Limitations）
================================================================================

1. 小数据集 yield 不均衡（设计特性，不修复）
   
   原因：各 rank 分到的数据子集大小不同，但选中该数据集的次数相同
   
   为什么不修复：
   - 修复需要 Scale 方案（逻辑放大数据集）
   - Scale 方案与 checkpoint 机制冲突（world_size 变化时无法映射）
   - 权衡后决定保持当前行为
   
   详见 ranged_prefetch_chunk_dataset.py 的 "已知限制" 章节

================================================================================
相关测试
================================================================================

- tests/.../ranged_dataloader/test_small_dataset_yield_imbalance.py
  验证小数据集 yield 不均衡问题

- tests/.../ranged_dataloader/test_small_dataset_edge_cases.py
  测试边界场景

最后更新: 2025-12-28
Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import os
import json
import logging
import threading
import time as time_module
from typing import Dict, List, Optional, Any
from collections import defaultdict
from modelbest_sdk.dataset.weighted_dataset import *
from modelbest_audio_dataset.modelbest_sdk_toolkits.ranged_dataloader.ranged_dataset_checkpoint import *
from modelbest_audio_dataset.modelbest_sdk_toolkits.ranged_dataloader.ranged_prefetch_chunk_dataset import *
from modelbest_audio_dataset.modelbest_sdk_toolkits.ranged_dataloader.ranged_segment_dataset import RangedSegmentDataset
from modelbest_audio_dataset.utils.stats_heartbeat import (
    detect_hostname,
    detect_job_id,
    detect_world_size,
    record_dataloader_worker_event,
)

# 覆盖 SDK 的 logger，使用自己的 logger 以便控制日志级别
logger = logging.getLogger(__name__)


# ============== WeightedDataset 统计功能 ==============
# 
# 环境变量:
#   MB_DATALOADER_WEIGHTED_STATS: 设置为 '1' 启用统计功能，设置为 '0' 或不设置则禁用
#   MB_STATS_REDIS_HOST: Redis 主机地址（默认 localhost）
#   MB_STATS_REDIS_PORT: Redis 端口（默认 6379）
#   MB_STATS_REDIS_DB: Redis 数据库（默认 0）
#   MB_STATS_PRINT_INTERVAL: 定期打印间隔，每 N 个成功样本打印一次摘要（默认 1000，设为 0 禁用）
#

REDIS_SOCKET_TIMEOUT = 2.0
REDIS_SOCKET_CONNECT_TIMEOUT = 2.0

def _get_rank_for_stats() -> int:
    """获取当前 rank"""
    try:
        import torch.distributed as dist
        if dist.is_initialized():
            return dist.get_rank()
    except:
        pass
    return int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))


def _get_master_addr_for_stats() -> str:
    """获取 master 地址（用于区分不同训练实例）"""
    return os.environ.get('MASTER_ADDR', 'localhost')


def _get_redis_client_for_weighted_stats():
    """获取 Redis 客户端（带超时设置）"""
    try:
        import redis
    except ImportError:
        return None
    try:
        host = os.environ.get('MB_STATS_REDIS_HOST', 'localhost')
        port = int(os.environ.get('MB_STATS_REDIS_PORT', '6379'))
        db = int(os.environ.get('MB_STATS_REDIS_DB', '0'))
        client = redis.Redis(
            host=host,
            port=port,
            db=db,
            decode_responses=True,
            socket_timeout=REDIS_SOCKET_TIMEOUT,
            socket_connect_timeout=REDIS_SOCKET_CONNECT_TIMEOUT,
        )
        client.ping()
        return client
    except Exception as e:
        logger.warning(f"[WeightedDatasetStats] Redis 连接失败: {e}")
        return None


class WeightedDatasetStats:
    """
    WeightedDataset 统计 - 追踪数据集采样和 timeout 情况
    
    记录内容:
    - 采样统计（每个数据集被选中多少次、成功多少次、None 多少次、StopIteration 多少次）
    - timeout 事件（哪个数据集 timeout 了）
    - 问题数据集检测（成功率低于 50% 的数据集）
    - 当前正在等待的数据集
    
    每秒写入 Redis，key 为 mbdataset:weighted:{master_addr}:rank:{rank}
    """
    
    REPORT_INTERVAL = 1.0  # 写入间隔（秒）
    KEY_EXPIRE_SECONDS = 3600  # Key 过期时间（1小时）
    MAX_TIMEOUT_HISTORY = 10  # 最多保留的 timeout 历史记录
    # 打印间隔：通过环境变量 MB_STATS_PRINT_INTERVAL 设置，默认 100（每 100 个成功样本打印一次）
    # 设置为 0 表示不定期打印（仅在结束时打印）
    DEFAULT_PRINT_INTERVAL = 100
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.rank = _get_rank_for_stats()
        self.world_size = detect_world_size()
        self.master_addr = _get_master_addr_for_stats()
        self.job_id = detect_job_id()
        self.hostname = detect_hostname()
        
        self._lock = threading.Lock()
        
        # 采样统计：{dataset_name: {'sampled': int, 'success': int, 'none': int, 'stop_iter': int, 'total_wait_time': float}}
        self._dataset_stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {'sampled': 0, 'success': 0, 'none': 0, 'stop_iter': 0, 'total_wait_time': 0.0}
        )
        
        # Timeout 历史记录
        self._timeout_history: List[Dict[str, Any]] = []
        
        # 当前正在等待的数据集
        self._current_waiting: Optional[str] = None
        self._current_waiting_start: Optional[float] = None
        self._last_progress_time: float = time_module.time()
        self._last_success_time: Optional[float] = None
        
        # 总体统计
        self._total_timeout_count = 0
        self._iteration_stopped = False
        self._stop_reason: Optional[str] = None
        
        # 定期打印配置
        self._print_interval = int(os.environ.get('MB_STATS_PRINT_INTERVAL', str(self.DEFAULT_PRINT_INTERVAL)))
        self._last_print_count = 0  # 上次打印时的成功样本数
        
        # Redis 客户端
        self._redis_client = None
        self._redis_key = f"mbdataset:weighted:{self.master_addr}:rank:{self.rank}"
        
        # 写入线程
        self._stop_event = threading.Event()
        self._write_thread: Optional[threading.Thread] = None
        
        if self.enabled:
            self._init_redis()
            self._start_writing()
    
    def _init_redis(self):
        """初始化 Redis 连接"""
        self._redis_client = _get_redis_client_for_weighted_stats()
        if self._redis_client:
            host = os.environ.get('MB_STATS_REDIS_HOST', 'localhost')
            port = os.environ.get('MB_STATS_REDIS_PORT', '6379')
            logger.info(f"[WeightedStats] 统计已启用: rank={self.rank}, master={self.master_addr}")
            logger.info(f"[WeightedStats] Redis: {host}:{port}, key={self._redis_key}")
        else:
            logger.info(f"[WeightedStats] Redis 不可用，仅本地打印")
    
    def _start_writing(self):
        """启动写入线程"""
        self._write_thread = threading.Thread(target=self._write_loop, daemon=True)
        self._write_thread.start()
    
    def _write_loop(self):
        """写入循环"""
        while not self._stop_event.is_set():
            try:
                data = self._build_report_data()
                self._write_to_redis(data)
            except Exception:
                pass
            self._stop_event.wait(self.REPORT_INTERVAL)
    
    def _build_report_data(self) -> dict:
        """构建统计数据"""
        with self._lock:
            # 找出问题数据集（有采样但成功率低）
            problem_datasets: List[Dict] = []
            for name, stats in self._dataset_stats.items():
                if stats['sampled'] > 0:
                    success_rate = stats['success'] / stats['sampled'] if stats['sampled'] > 0 else 0
                    if success_rate < 0.5:  # 成功率低于 50%
                        problem_datasets.append({
                            'name': name,
                            'sampled': stats['sampled'],
                            'success': stats['success'],
                            'none': stats['none'],
                            'stop_iter': stats['stop_iter'],
                            'success_rate': round(success_rate, 3),
                        })
            
            # 按成功率升序排序
            problem_datasets.sort(key=lambda x: x['success_rate'])
            
            # 当前等待信息
            current_waiting_info = None
            if self._current_waiting and self._current_waiting_start:
                waiting_seconds = time_module.time() - self._current_waiting_start
                current_waiting_info = {
                    'dataset': self._current_waiting,
                    'waiting_seconds': round(waiting_seconds, 1),
                }
            
            # 时间统计：计算每个数据集的平均等待时间
            time_stats: List[Dict] = []
            total_wait_time = 0.0
            total_success_count = 0
            for name, stats in self._dataset_stats.items():
                if stats['success'] > 0:
                    avg_time = stats['total_wait_time'] / stats['success']
                    time_stats.append({
                        'name': name,
                        'avg_time': round(avg_time, 4),
                        'total_time': round(stats['total_wait_time'], 2),
                        'success_count': stats['success'],
                    })
                    total_wait_time += stats['total_wait_time']
                    total_success_count += stats['success']
            
            # 按平均时间降序排序（最慢的在前）
            time_stats.sort(key=lambda x: x['avg_time'], reverse=True)
            
            # 总体平均时间
            overall_avg_time = total_wait_time / total_success_count if total_success_count > 0 else 0.0
        
        return {
            'rank': self.rank,
            'world_size': self.world_size,
            'job_id': self.job_id,
            'hostname': self.hostname,
            'timestamp': time_module.time(),
            'total_timeout_count': self._total_timeout_count,
            'timeout_history': self._timeout_history[-self.MAX_TIMEOUT_HISTORY:],
            'problem_datasets': problem_datasets[:5],  # 最多 5 个问题数据集
            'slowest_datasets': time_stats[:5],  # 最慢的 5 个数据集
            'overall_avg_time': round(overall_avg_time, 4),
            'total_wait_time': round(total_wait_time, 2),
            'current_waiting': current_waiting_info,
            'current_waiting_start_time': self._current_waiting_start,
            'last_progress_time': self._last_progress_time,
            'last_success_time': self._last_success_time,
            'iteration_stopped': self._iteration_stopped,
            'stop_reason': self._stop_reason,
            'key_expire_seconds': self.KEY_EXPIRE_SECONDS,
        }
    
    def _write_to_redis(self, data: dict):
        """写入 Redis"""
        if not self._redis_client:
            return
        try:
            json_data = json.dumps(data, ensure_ascii=False)
            self._redis_client.set(self._redis_key, json_data, ex=self.KEY_EXPIRE_SECONDS)
        except Exception:
            pass
    
    def record_sample_start(self, dataset_name: str):
        """记录开始采样某个数据集"""
        if not self.enabled:
            return
        now = time_module.time()
        with self._lock:
            self._dataset_stats[dataset_name]['sampled'] += 1
            self._current_waiting = dataset_name
            self._current_waiting_start = now
            self._last_progress_time = now

        record_dataloader_worker_event(
            "weighted_sample_start",
            dataset_name=dataset_name,
            state="sample_waiting",
            marks_progress=True,
        )
    
    def record_sample_success(self, dataset_name: str):
        """记录采样成功，并累加等待时间"""
        if not self.enabled:
            return
        
        should_print = False
        now = time_module.time()
        with self._lock:
            self._dataset_stats[dataset_name]['success'] += 1
            # 计算并累加等待时间
            if self._current_waiting_start is not None:
                elapsed = now - self._current_waiting_start
                self._dataset_stats[dataset_name]['total_wait_time'] += elapsed
            self._current_waiting = None
            self._current_waiting_start = None
            self._last_progress_time = now
            self._last_success_time = now
            
            # 检查是否需要定期打印
            if self._print_interval > 0:
                total_success = sum(s['success'] for s in self._dataset_stats.values())
                if total_success - self._last_print_count >= self._print_interval:
                    should_print = True
                    self._last_print_count = total_success
        
        # 在锁外打印，避免阻塞
        if should_print:
            self.print_summary()

        record_dataloader_worker_event(
            "weighted_sample_success",
            dataset_name=dataset_name,
            state="sample_ready",
            marks_progress=True,
            marks_output=True,
        )
    
    def record_sample_none(self, dataset_name: str):
        """记录采样返回 None"""
        if not self.enabled:
            return
        with self._lock:
            self._dataset_stats[dataset_name]['none'] += 1
            self._last_progress_time = time_module.time()
            # 这次取样已经返回，不应再继续显示为“当前仍在等待这个 dataset”
            if self._current_waiting == dataset_name:
                self._current_waiting = None
                self._current_waiting_start = None

        record_dataloader_worker_event(
            "weighted_sample_none",
            dataset_name=dataset_name,
            state="sample_none",
            marks_progress=True,
        )
    
    def record_sample_stop_iter(self, dataset_name: str):
        """记录采样遇到 StopIteration"""
        if not self.enabled:
            return
        with self._lock:
            self._dataset_stats[dataset_name]['stop_iter'] += 1
            self._last_progress_time = time_module.time()
            # StopIteration 说明这次等待已经结束，只是结果为耗尽。
            if self._current_waiting == dataset_name:
                self._current_waiting = None
                self._current_waiting_start = None

        record_dataloader_worker_event(
            "weighted_sample_stop_iter",
            dataset_name=dataset_name,
            state="sample_exhausted",
            marks_progress=True,
        )
    
    def record_timeout(self, dataset_name: str, timeout_seconds: float, reason: str = ""):
        """记录 timeout 事件"""
        if not self.enabled:
            return
        with self._lock:
            self._total_timeout_count += 1
            self._timeout_history.append({
                'dataset': dataset_name,
                'timeout_seconds': timeout_seconds,
                'reason': reason,
                'timestamp': time_module.strftime('%Y-%m-%d %H:%M:%S'),
            })
            self._current_waiting = None
            self._current_waiting_start = None
            
            # 同时打印到日志
            logger.warning(
                f"[WeightedStats] TIMEOUT: dataset={dataset_name}, "
                f"timeout={timeout_seconds}s, reason={reason}"
            )

        record_dataloader_worker_event(
            "weighted_timeout",
            dataset_name=dataset_name,
            state="timeout",
            extra={
                "timeout_seconds": timeout_seconds,
                "reason": reason,
            },
            marks_progress=False,
        )
    
    def record_iteration_stopped(self, reason: str):
        """记录迭代停止"""
        if not self.enabled:
            return
        with self._lock:
            self._iteration_stopped = True
            self._stop_reason = reason
            logger.warning(f"[WeightedStats] Iteration stopped: {reason}")

        record_dataloader_worker_event(
            "weighted_iteration_stopped",
            state="stopped",
            extra={"reason": reason},
            marks_progress=False,
        )
    
    def print_summary(self):
        """打印统计摘要"""
        with self._lock:
            total_sampled = sum(s['sampled'] for s in self._dataset_stats.values())
            total_success = sum(s['success'] for s in self._dataset_stats.values())
            total_none = sum(s['none'] for s in self._dataset_stats.values())
            total_wait_time = sum(s['total_wait_time'] for s in self._dataset_stats.values())
            overall_success_rate = total_success / total_sampled if total_sampled > 0 else 0
            overall_avg_time = total_wait_time / total_success if total_success > 0 else 0
            
            logger.info(
                f"[WeightedStats] Rank {self.rank} Summary: "
                f"sampled={total_sampled}, success={total_success}, none={total_none}, "
                f"success_rate={overall_success_rate:.1%}, timeouts={self._total_timeout_count}, "
                f"total_time={total_wait_time:.2f}s, avg_time={overall_avg_time:.4f}s"
            )
            
            # 打印最慢的 5 个数据集
            time_stats = []
            for name, stats in self._dataset_stats.items():
                if stats['success'] > 0:
                    avg_time = stats['total_wait_time'] / stats['success']
                    time_stats.append((name, avg_time, stats['total_wait_time'], stats['success']))
            
            if time_stats:
                time_stats.sort(key=lambda x: x[1], reverse=True)  # 按平均时间降序
                logger.info(f"[WeightedStats] Slowest datasets (top 5):")
                for name, avg_time, total_time, count in time_stats[:5]:
                    logger.info(f"  - {name}: avg={avg_time:.4f}s, total={total_time:.2f}s, count={count}")
    
    def stop(self):
        """停止写入"""
        self._stop_event.set()
        if self._write_thread:
            self._write_thread.join(timeout=2)
    
    def __del__(self):
        self.stop()


# 全局 WeightedDatasetStats 实例管理
_global_weighted_stats: Optional[WeightedDatasetStats] = None
_weighted_stats_lock = threading.Lock()


def get_weighted_dataset_stats() -> Optional[WeightedDatasetStats]:
    """获取或创建全局 WeightedDatasetStats 实例"""
    global _global_weighted_stats
    
    if os.environ.get('MB_DATALOADER_WEIGHTED_STATS', '0') != '1':
        return None
    
    with _weighted_stats_lock:
        if _global_weighted_stats is None:
            _global_weighted_stats = WeightedDatasetStats(enabled=True)
        return _global_weighted_stats


class RangedWeightedDataset(torch.utils.data.IterableDataset):
    """
    支持多数据集加权采样的可迭代数据集。
    
    核心特性:
    1. 多数据集加权采样：按权重随机选择从哪个数据集取数据
    2. 支持范围加载：通过 RangedDatasetInfo.row_range 指定加载范围
    3. 支持 checkpoint：保存/恢复所有数据集的状态
    4. 数据集耗尽处理：自动从 sampler 移除耗尽的数据集
    
    数据流:
        RangedWeightedDataset
            ├── RangedPrefetchChunkDataset (数据集 A)
            │       └── 按 world_size 和 num_workers 划分
            ├── RangedPrefetchChunkDataset (数据集 B)
            │       └── 按 world_size 和 num_workers 划分
            └── ...
    
    采样机制:
    1. Sampler 按权重选择数据集 index
    2. 从对应 dataset 的迭代器取下一条数据
    3. 如果该数据集 exhausted，从 sampler 移除，重新选
    4. 所有数据集都 exhausted 时，结束迭代
    
    各 rank 行为:
    - 使用相同的 sampler seed → 选中数据集的次数相同
    - 但各 rank 分到的数据子集不同
    - 导致：同一数据集在不同 rank 上 yield 的数据不同
    
    Attributes:
        context: DatasetContext，包含分布式信息
        prefetch_chunk_datasets: 各数据集的 RangedPrefetchChunkDataset
        dataset_weights: 归一化后的权重
        sampler: 加权采样器
    """
    def __init__(
        self,
        context: DatasetContext,
        dataset_info_list: RangedDatasetInfoList,
        segment_type=NO_SEGMENT,
        sampler_type=WEIGHTED_SAMPLER,
        max_len=1024,
        prefetch_chunk_cnt=2,
        chunk_size=1024,
        dp_group=None,
        allow_empty_partition: bool = False,
        chunk_seed: int = None,
        sampler_seed: int = None,
        **kwargs
    ):
        """
        Args:
            context: 分布式上下文
            dataset_info_list: 数据集配置列表
            segment_type: 分段类型
            sampler_type: 采样器类型（WEIGHTED_SAMPLER 或 WEIGHTED_MEGATRON_SAMPLER）
            max_len: 最大长度
            prefetch_chunk_cnt: 预取 chunk 数量
            chunk_size: chunk 大小
            dp_group: 数据并行组
            allow_empty_partition: 是否允许空分区。
                当某个数据集的 total_workers > dataset_length 时：
                - False（默认）：raise ValueError（向后兼容）
                - True：允许空分区，某些 rank 分到 0 条数据，不死锁但权重配比可能偏离
            chunk_seed: chunk 迭代顺序的 seed（默认使用 context.seed）。
                分离此 seed 可以在 resume 时改变 chunk 顺序，同时保持 sampler state 有效。
                对所有 sampler 类型有效。
            sampler_seed: 数据集采样顺序的 seed（默认使用 context.seed）。
                注意：仅对 WEIGHTED_SAMPLER 有效。
                WEIGHTED_MEGATRON_SAMPLER 是确定性算法，会忽略此参数。
        """
        self.context = context
        self.chunk_seed = chunk_seed  # 传递给 RangedPrefetchChunkDataset
        self.sampler_seed = sampler_seed  # 用于 create_sampler
        self.dataset_info_list = dataset_info_list.dataset_info_list
        self.allow_empty_partition = allow_empty_partition

        self.dataset_weights = []
        self.datasets: List[SegmentDataset] = []
        self.prefetch_chunk_datasets: List[RangedPrefetchChunkDataset] = []
        self.datasets_iter = []
        self.name_to_datasets: Dict[str, SegmentDataset] = {}
        weights = []

        def process_dataset_info(dataset_info: RangedDatasetInfo):
            if dataset_info.weight == 0:
                # 如果设置 weight = 0，我们认为只是暂时不参与采样，但是之后可能会继续使用，所以我们要保留其 checkpoint 信息
                # 如果直接删掉了某条数据集，那么之前的 checkpoint 信息也会丢失
                logger.warning(
                    f"Dataset {dataset_info.path} has weight 0, won't sample, but will initialize it")
                # continue
            prefetch_chunk_dataset = RangedPrefetchChunkDataset(
                context=context,
                dataset_info=dataset_info,
                prefetch_chunk_cnt=prefetch_chunk_cnt,
                chunk_size=chunk_size,
                dp_group=dp_group,
                allow_empty_partition=allow_empty_partition,
                chunk_seed=chunk_seed,  # 传递 chunk_seed
                **kwargs
            )
            # 从 kwargs 中提取 dataloader，避免重复传参
            filtered_kwargs = {k: v for k, v in kwargs.items() if k != 'dataloader'}
            dataset = RangedSegmentDataset(
                prefetch_chunk_dataset=prefetch_chunk_dataset,
                segment_type=segment_type,
                max_len=max_len,
                dataloader=kwargs.get('dataloader'),
                **filtered_kwargs
            )
            return dataset, prefetch_chunk_dataset, dataset_info.weight

        with concurrent.futures.ThreadPoolExecutor() as executor:
            results = list(executor.map(
                process_dataset_info, self.dataset_info_list))

        for dataset, prefetch_chunk_dataset, weight in results:
            self.datasets.append(dataset)
            self.prefetch_chunk_datasets.append(prefetch_chunk_dataset)
            weights.append(weight)
            self.name_to_datasets[prefetch_chunk_dataset.dataset_info.name] = dataset

        weights = np.array(weights)
        self.dataset_weights = weights / weights.sum()
        self.sampler_type = sampler_type

        self.current_samples = np.zeros(
            len(self.dataset_weights), dtype=np.int64)
        self.sample_idx = 0
        self.global_current_samples = np.zeros(
            len(self.dataset_weights), dtype=np.int64)
        self.global_sample_idx = 0

        self.kwargs = kwargs

        if dp_group is not None:
            self.init_broadcast(dp_group)

    def init_broadcast(self, dp_group):
        def get_broadcast_data(prefetch_chunk_dataset: RangedPrefetchChunkDataset):
            prefetch_chunk_dataset.init_from_local()
            return prefetch_chunk_dataset.mbtable_partition.to_broadcast_data()

        broadcast_list = [0]*len(self.datasets)
        if self.context.rank == 0:
            start_time = time.time()
            with ThreadPoolExecutor() as executor:
                futures = {executor.submit(get_broadcast_data, dataset): i for i, dataset in enumerate(
                    self.prefetch_chunk_datasets)}
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        broadcast_list[idx] = future.result()
                    except Exception as e:
                        logger.error(
                            f"Dataset initialization failed at path {self.prefetch_chunk_datasets[idx].dataset_info.path} with error: {e}")
            elapsed_time = time.time() - start_time
            logger.debug(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Initialized mbtable partitions. Time taken: {elapsed_time:.2f} seconds")
            logger.debug(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Broadcasting mbtable partitions to other ranks: {broadcast_list}")
        broadcast_start_time = time.time()
        try:
            import bmtrain
            bmt_init = bmtrain.init.is_initialized()
        except:
            bmt_init = False
        if bmt_init:
            for idx in range(len(broadcast_list)):
                broadcast_list[idx] = bmtrain.store.broadcast_object(
                    broadcast_list[idx], bmtrain.config['comm'], src=0)
        else:
            torch.distributed.broadcast_object_list(broadcast_list, src=0)
        broadcast_elapsed_time = time.time() - broadcast_start_time
        logger.debug(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Broadcast completed. Time taken: {broadcast_elapsed_time:.2f} seconds")

        reconstruction_start_time = time.time()
        for i, dataset in enumerate(self.prefetch_chunk_datasets):
            dataset.init_from_broadcast(broadcast_list[i])
        reconstruction_elapsed_time = time.time() - reconstruction_start_time
        logger.debug(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Reconstructed datasets from broadcast. Time taken: {reconstruction_elapsed_time:.2f} seconds")

    def __iter__(self):
        """
        迭代器：按权重从多个数据集中采样数据。
        
        采样流程:
        1. 创建 sampler（各 rank 使用相同 seed）
        2. 初始化各数据集的迭代器
        3. 循环：
           a. 检查是否所有数据集都 exhausted → 结束
           b. sampler 选择一个数据集 index
           c. 如果该数据集 exhausted → 从 sampler 移除，continue
           d. 从该数据集取下一条数据（带超时保护）
           e. 如果取到 None 或 StopIteration → continue
           f. yield 数据
        
        耗尽处理机制:
        - 当某个数据集 exhausted 时，调用 sampler.remove_index()
        - 这样后续不会再选中这个数据集
        - 不会死锁：空数据集会被自动移除
        
        超时保护机制（v2025-12，可选功能）:
        - 设置环境变量 MB_DATALOADER_NEXT_TIMEOUT=<秒数> 启用
        - 使用 ThreadPoolExecutor 对 next() 调用设置超时
        - 如果 next() 超过指定时间没有返回，从 sampler 移除
        - 打印 error 日志，避免某个有问题的数据集卡住整个 dataloader
        - 默认不启用（保持原有行为）
        
        各 rank 行为差异:
        - sampler 使用相同 seed → 各 rank 选中数据集的次数相同
        - 但各 rank 分到的数据子集不同
        - 因此：
          - Rank 0 选中数据集 A 10 次 → yield 它分到的 A 的数据
          - Rank 1 选中数据集 A 10 次 → yield 它分到的 A 的数据（不同的子集）
        
        小数据集问题示例:
        - 数据集 C 只有 2 条，world_size=4
        - Rank 0 分到 1 条，Rank 2 分到 0 条
        - 各 rank 都选中 C 10 次时：
          - Rank 0: 这 1 条被 yield 10 次
          - Rank 2: 立即 exhausted，C 被移除
        """
        
        # ============ 超时保护配置（可选功能，默认不启用）============
        # 
        # 设置环境变量 MB_DATALOADER_NEXT_TIMEOUT=<秒数> 启用
        # 
        # 检测两种问题：
        # 1. 单次 next() 阻塞（如 iterator 内部死循环、IO 等待）
        # 2. 连续不产出有效数据（sampler 不停选择，但每次都返回 None）
        #
        # 原理：把整个"获取下一个有效数据"的逻辑（sampler 选择 + next() + None 检查）
        # 包装成函数，对函数设置超时。如果超时内没有产出有效数据，报错。
        
        timeout_env = os.environ.get('MB_DATALOADER_NEXT_TIMEOUT')
        TIMEOUT_ENABLED = timeout_env is not None
        NEXT_TIMEOUT_SECONDS = int(timeout_env) if TIMEOUT_ENABLED else 0
        
        # 获取 weighted stats（通过环境变量 MB_DATALOADER_WEIGHTED_STATS 启用）
        weighted_stats = get_weighted_dataset_stats()
        
        # 创建 sampler，各 rank 使用相同 seed 保证一致性
        # 使用 sampler_seed（如果指定），否则使用 context.seed
        sampler_seed = self.sampler_seed if self.sampler_seed is not None else self.context.seed
        if self.sampler_seed is not None and self.sampler_seed != self.context.seed:
            sampler_effect = (
                "这会改变 WeightedSampler 的数据集采样顺序（各 rank 需保持相同 sampler_seed）。"
                if self.sampler_type != WEIGHTED_MEGATRON_SAMPLER else
                "注意：WeightedMegatronSampler 使用确定性算法，sampler_seed 不影响其采样顺序。"
            )
            logger.info(
                f"[sampler_seed 覆盖] sampler_type={self.sampler_type}, "
                f"sampler_seed={self.sampler_seed} 覆盖了 context.seed={self.context.seed}. "
                f"{sampler_effect}"
            )
        self.sampler = SamplerFactory.create_sampler(self.sampler_type, weights=self.dataset_weights,
                                                     rank=self.context.rank, world_size=self.context.world_size, seed=sampler_seed, **self.kwargs)
        if self.sampler_type == WEIGHTED_MEGATRON_SAMPLER:
            self.sampler.resume(self.global_sample_idx,
                                self.global_current_samples)
        # 初始化各数据集的迭代器
        for dataset in self.datasets:
            self.datasets_iter.append(iter(dataset))
        
        # 记录初始化时就已经 exhausted 的数据集（如空 partition）
        # 这些数据集在迭代时不需要再 warn（已经在初始化时警告过了）
        initially_exhausted = {idx for idx, pcd in enumerate(self.prefetch_chunk_datasets) if pcd.exhausted}
        
        # 特殊标记
        _ALL_EXHAUSTED = object()
        
        # 辅助函数：获取数据集名称
        def _get_dataset_name(idx: int) -> str:
            return self.dataset_info_list[idx].name if idx < len(self.dataset_info_list) else f"dataset_{idx}"
        
        def get_next_valid_data():
            """
            循环调用 sampler + next，直到获取到有效数据。
            
            返回：
            - (data, idx): 有效数据和对应的数据集索引
            - _ALL_EXHAUSTED: 所有数据集耗尽
            
            如果一直没有有效数据（单次 next 阻塞或连续返回 None），函数不会返回，会被外层超时检测到。
            """
            while True:
                # 检查是否所有数据集都耗尽
                if all(d.exhausted for d in self.prefetch_chunk_datasets):
                    return _ALL_EXHAUSTED
                
                # sampler 按权重选择数据集
                idx = self.sampler()
                dataset_name = _get_dataset_name(idx)
                
                # 记录开始采样
                if weighted_stats:
                    weighted_stats.record_sample_start(dataset_name)
                
                # 如果选中的数据集已耗尽，从 sampler 移除
                if self.prefetch_chunk_datasets[idx].exhausted:
                    # 只对迭代过程中耗尽的数据集 warn
                    if idx not in initially_exhausted:
                        logger.warning(
                            f"Dataset '{dataset_name}' (idx={idx}) exhausted on rank {self.context.rank} in TIMEOUT_ENABLED")
                    self.sampler.remove_index(idx)
                    continue
                
                # 从选中的数据集取下一条数据
                chosen_iter = self.datasets_iter[idx]
                
                try:
                    data: DetailedDoc = next(chosen_iter)
                except StopIteration:
                    # 数据集的迭代器耗尽，下次循环会被检测到并移除
                    if weighted_stats:
                        weighted_stats.record_sample_stop_iter(dataset_name)
                    continue
                
                if data is None:
                    if weighted_stats:
                        weighted_stats.record_sample_none(dataset_name)
                    continue
                
                # 记录采样成功
                if weighted_stats:
                    weighted_stats.record_sample_success(dataset_name)
                
                data.dataset_idx = idx
                return (data, idx)
        
        if TIMEOUT_ENABLED:
            from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
            executor = ThreadPoolExecutor(max_workers=1)
            logger.info(f"[TIMEOUT] Enabled with timeout={NEXT_TIMEOUT_SECONDS}s on rank {self.context.rank}")
        else:
            executor = None
        
        try:
            while True:
                if TIMEOUT_ENABLED:
                    # 使用 ThreadPoolExecutor 对"获取下一个有效数据"设置超时
                    future = executor.submit(get_next_valid_data)
                    try:
                        result = future.result(timeout=NEXT_TIMEOUT_SECONDS)
                    except FuturesTimeoutError:
                        # 记录 timeout 事件
                        if weighted_stats:
                            weighted_stats.record_timeout(
                                dataset_name="unknown (in get_next_valid_data)",
                                timeout_seconds=NEXT_TIMEOUT_SECONDS,
                                reason="get_next_valid_data timed out"
                            )
                            weighted_stats.record_iteration_stopped("timeout in get_next_valid_data")
                        
                        logger.error(
                            f"[TIMEOUT] Failed to get valid data within {NEXT_TIMEOUT_SECONDS}s on rank {self.context.rank}. "
                            f"This could indicate: 1) iterator blocking, 2) all iterators returning None, 3) data issues. "
                            f"Stopping iteration."
                        )
                        break
                    
                    if result is _ALL_EXHAUSTED:
                        if weighted_stats:
                            weighted_stats.record_iteration_stopped("all datasets exhausted")
                        logger.warning(f"All datasets exhausted on rank {self.context.rank} in TIMEOUT_ENABLED")
                        break
                    
                    data, idx = result
                    yield data
                else:
                    # 默认行为：直接调用原始逻辑
                    # 检查是否所有数据集都耗尽
                    if all(d.exhausted for d in self.prefetch_chunk_datasets):
                        if weighted_stats:
                            weighted_stats.record_iteration_stopped("all datasets exhausted")
                        logger.warning(
                            f"All datasets exhausted on rank {self.context.rank} in TIMEOUT_DISABLED")
                        break
                    # sampler 按权重选择数据集
                    idx = self.sampler()
                    dataset_name = _get_dataset_name(idx)
                    
                    # 记录开始采样
                    if weighted_stats:
                        weighted_stats.record_sample_start(dataset_name)
                    
                    # 如果选中的数据集已耗尽，从 sampler 移除
                    if self.prefetch_chunk_datasets[idx].exhausted:
                        if idx not in initially_exhausted:
                            logger.warning(
                                f"Dataset '{dataset_name}' (idx={idx}) exhausted on rank {self.context.rank}")
                        self.sampler.remove_index(idx)
                        continue
                    
                    # 从选中的数据集取下一条数据
                    chosen_iter = self.datasets_iter[idx]
                    
                    try:
                        data: DetailedDoc = next(chosen_iter)
                    except StopIteration:
                        if weighted_stats:
                            weighted_stats.record_sample_stop_iter(dataset_name)
                        continue
                    
                    if data is None:
                        if weighted_stats:
                            weighted_stats.record_sample_none(dataset_name)
                        continue
                    
                    # 记录采样成功
                    if weighted_stats:
                        weighted_stats.record_sample_success(dataset_name)
                    
                    data.dataset_idx = idx
                    yield data
        finally:
            # 打印统计摘要
            if weighted_stats:
                weighted_stats.print_summary()
            
            if executor is not None:
                executor.shutdown(wait=False)

    def checkpoint(self):
        # checkpoint_list = []
        # for weight, dataset in zip(self.dataset_weights, self.datasets):
        #     if weight == 0:
        #         checkpoint_list.append(dataset.empty_checkpoint())
        #     else:
        #         checkpoint_list.append(dataset.checkpoint())
        checkpoint_list = [dataset.checkpoint() for dataset in self.datasets]
        return RangedDatasetCheckpointList(
            checkpoint_list=checkpoint_list,
            world_size=self.context.world_size,
            tp_size=self.context.tp_size,
            sample_idx=self.sample_idx,
            current_samples=self.current_samples.tolist()
        )

    def load_checkpoint(self, dataset_checkpoint_list: RangedDatasetCheckpointList):
        for i, checkpoint in enumerate(dataset_checkpoint_list.checkpoint_list):
            # checkpoint 中保留的顺序，可以和本次 dataset info list 不一致，我们通过 name_to_datasets 进行映射
            # 前提：dataset_info_list 中 name 不能重复；checkpoint 中 name 必须存在于 dataset_info_list 中
            self.name_to_datasets[checkpoint.dataset_info.name].load_checkpoint(
                checkpoint)
        if not self.kwargs.get('clear_sampler_state', False):
            # Sampler state 恢复的注意事项：
            # 
            # 自动检测并 reset 的场景（在 RangedModelbestDataloader.resume() 中处理）：
            #   - world_size 变化
            #   - dataset 数量变化
            #
            # 需要手动设置 clear_sampler_state=True 的场景：
            #   - weight 配比变化（系统不会自动检测！）
            #   - seed 变化（chunk_seed 或 sampler_seed）
            #
            # 为什么 weight 变化需要 clear：
            #   WeightedMegatronSampler 使用误差校正：errors = weights × sample_idx - current_samples
            #   如果 weight 变了但 current_samples 是旧的，误差计算会错误，导致采样严重偏离配置。
            #
            # weight=0 不删的特殊场景：
            #   设置 weight=0 但不删除数据集，可以保留 checkpoint 信息。
            #   适用于暂时禁用某数据集，未来恢复原权重时可以正确续训。
            #   但如果权重配比真的改变了（不是暂时禁用），仍需 clear_sampler_state=True。
            self.sample_idx = dataset_checkpoint_list.sample_idx
            self.current_samples = np.array(
                dataset_checkpoint_list.current_samples)
            self.global_sample_idx = dataset_checkpoint_list.global_sample_idx
            # global_current_samples 可能为空（旧版本 checkpoint 或单机场景）
            # 此时使用 current_samples 作为 fallback
            if dataset_checkpoint_list.global_current_samples:
                self.global_current_samples = np.array(
                    dataset_checkpoint_list.global_current_samples)
            else:
                # Fallback: 使用 current_samples 作为 global_current_samples
                self.global_current_samples = self.current_samples.copy()

    def update(self, consumed_sample_indexes: List[Tuple[int, Dict[Chunk, List[int]]]], last_samples: Dict[int, LastSample] = {}):
        '''
        Update dataset checkpoint with consumed samples and last samples in this batch.

        Args:
            consumed_samples: [(dataset_idx, samples), ...]
                - A list where each element represents a sampling action that contributes to a batch.
                - Each element is a tuple:
                    - dataset_idx: The index of the dataset from which samples are taken.
                    - samples: A dictionary where:
                        - key: The Chunk(epoch, start, stop) within the dataset.
                        - value: A list of indexes within the chunk.
                        - EXAMPLE: {Chunk(0, 0, 16): [0, 1, 2], Chunk(0, 16, 32): [16, 17, 18]}

            last_samples: {dataset_idx: LastSample, ...}
                - A dictionary mapping each dataset index to its last partially read sample.
                - LastSample represents the last sample that was not fully consumed in the batch.

                # NOTE: last_samples are used only in scenarios where the raw data is segmented 
                # into multiple lines. This ensures that during resumption, each batch can be 
                # exactly reproduced.
        '''
        for dataset_idx, indexes in consumed_sample_indexes:
            self.datasets[dataset_idx].update(
                indexes, last_samples.get(dataset_idx, None))
            self.sample_idx += 1
            self.current_samples[dataset_idx] += 1

    def __len__(self):
        return sum(len(dataset) for dataset in self.datasets)

    def get_path_len_map(self):
        return {dataset.path: len(dataset) for dataset in self.prefetch_chunk_datasets}

    def get_chunk_size_map(self):
        return {self.prefetch_chunk_datasets[i].path: self.prefetch_chunk_datasets[i].chunk_size for i, weight in enumerate(self.dataset_weights)}


if __name__ == '__main__':
    context = DatasetContext(world_size=1, rank=0, num_workers=1)

    dataset_infos = [
        RangedDatasetInfo(
            path="modelbest_audio_dataset/datasets/passage_level/scripts/small_set_for_dev/resources/sstable/v0.1-0331/asr_whisper_from_raw/voice.netdisk_part2_2024-09-26-1001-to-2000/part-00000",
            weight=1,
            max_epoch=1,
            proto_type=MESSAGES,
            row_range=RowRange(start=0, end=27)
        )
    ]

    dataset_info_list = RangedDatasetInfoList(
        dataset_info_list=dataset_infos)

    dataset = RangedWeightedDataset(
        context=context,
        dataset_info_list=dataset_info_list,
        segment_type=NO_SEGMENT,
        sampler_type=WEIGHTED_SAMPLER,
    )
    total = 0
    for data in dataset:
        messages = data.messages
        total += 1
    print(total)
