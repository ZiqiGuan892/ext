#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DataLoader 统计客户端（Redis 版）

只统计从未有输出的数据集，计算在 rank 端完成。
每秒写入 Redis，key 为 mbdataset:{master_addr}:rank:{rank}

时间戳说明:
    客户端不记录时间戳，服务端通过 Redis TTL 机制计算写入时间。
    key 过期时间为 KEY_EXPIRE_SECONDS (3600秒)，服务端通过以下公式计算:
    写入时间 = 当前时间 - (KEY_EXPIRE_SECONDS - 剩余TTL)

环境变量:
    MB_DATALOADER_STATS: 启用统计功能
    MB_STATS_REDIS_HOST: Redis 主机地址（默认 localhost）
    MB_STATS_REDIS_PORT: Redis 端口（默认 6379）
    MB_STATS_REDIS_DB: Redis 数据库（默认 0）
    MASTER_ADDR: 训练 master 地址（用于区分不同训练实例）
    RANK: 当前节点 rank
"""
from __future__ import annotations

import os
import json
import time
import threading
from typing import Dict, List, Optional
from collections import defaultdict
from modelbest_audio_dataset.utils.stats_heartbeat import (
    detect_hostname,
    detect_job_id,
    record_dataloader_worker_event,
)

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

# Redis 操作超时时间（秒）
# 统计客户端不能阻塞主线程；当远端 Redis 不可达时，应快速退回本地模式。
REDIS_SOCKET_TIMEOUT = 2.0
REDIS_SOCKET_CONNECT_TIMEOUT = 2.0


def _get_rank() -> int:
    """获取当前 rank"""
    try:
        import torch.distributed as dist
        if dist.is_initialized():
            return dist.get_rank()
    except:
        pass
    return int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))


def _get_world_size() -> int:
    """获取 world size"""
    try:
        import torch.distributed as dist
        if dist.is_initialized():
            return dist.get_world_size()
    except:
        pass
    return int(os.environ.get('WORLD_SIZE', '1'))


def _get_master_addr() -> str:
    """获取 master 地址（用于区分不同训练实例）"""
    return os.environ.get('MASTER_ADDR', 'localhost')


def _get_redis_timeout_seconds(env_key: str, default: float) -> float:
    """读取 Redis 超时配置，非法值回退到默认值。"""
    raw_value = os.environ.get(env_key)
    if raw_value is None:
        return default
    try:
        timeout = float(raw_value)
        if timeout <= 0:
            raise ValueError
        return timeout
    except Exception:
        print(f"[Stats] 非法 {env_key}={raw_value!r}，回退到 {default}s")
        return default


def _get_redis_client():
    """获取 Redis 客户端（带超时设置）"""
    if not REDIS_AVAILABLE:
        return None
    try:
        host = os.environ.get('MB_STATS_REDIS_HOST', 'localhost')
        port = int(os.environ.get('MB_STATS_REDIS_PORT', '6379'))
        db = int(os.environ.get('MB_STATS_REDIS_DB', '0'))
        connect_timeout = _get_redis_timeout_seconds(
            'MB_STATS_REDIS_CONNECT_TIMEOUT', 1.0
        )
        socket_timeout = _get_redis_timeout_seconds(
            'MB_STATS_REDIS_SOCKET_TIMEOUT', connect_timeout
        )
        client = redis.Redis(
            host=host,
            port=port,
            db=db,
            decode_responses=True,
            socket_connect_timeout=connect_timeout,
            socket_timeout=socket_timeout,
        )
        client.ping()  # 测试连接
        return client
    except Exception as e:
        print(f"[Stats] Redis 连接失败: {e}")
        return None


class SegmentStats:
    """
    简化的 Segment 统计 - 追踪零输出数据集和高 ratio 数据集
    
    计算逻辑在 rank 端完成。
    1. 记录前3个零输出数据集（有输入但无输出）
    2. 记录前5个高 ratio 数据集（output > 0 且 ratio=input/output > 5）
    每秒写入 Redis，key 为 mbdataset:{master_addr}:rank:{rank}
    """
    
    REPORT_INTERVAL = 10.0  # 写入间隔（秒）
    MAX_ZERO_OUTPUT_TO_REPORT = 3  # 最多记录的零输出数据集数量
    MAX_HIGH_RATIO_TO_REPORT = 5  # 最多记录的高 ratio 数据集数量
    HIGH_RATIO_THRESHOLD = 5.0  # ratio 阈值（input/output > 5 才记录）
    KEY_EXPIRE_SECONDS = 3600  # Key 过期时间（1小时）
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.rank = _get_rank()
        self.world_size = _get_world_size()
        self.master_addr = _get_master_addr()
        self.job_id = detect_job_id()
        self.hostname = detect_hostname()
        
        self._lock = threading.Lock()
        
        # 统计数据：{dataset_key: {'input': int, 'output': int}}
        # dataset_key 优先使用 ckpt_name，便于区分同名 dataset 的不同 iterator / usage。
        self._dataset_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {'input': 0, 'output': 0})
        self._current_dataset: Optional[str] = None
        self._last_input_time: float = 0.0
        self._last_output_time: float = 0.0
        
        # Redis 客户端和 key（用 master_addr 区分不同训练实例）
        self._redis_client = None
        self._redis_key = f"mbdataset:{self.master_addr}:rank:{self.rank}"
        
        # 写入线程
        self._stop_event = threading.Event()
        self._write_thread: Optional[threading.Thread] = None
        
        if self.enabled:
            self._init_redis()
            if self._redis_client:
                self._start_writing()
    
    def _init_redis(self):
        """初始化 Redis 连接"""
        self._redis_client = _get_redis_client()
        if self._redis_client:
            host = os.environ.get('MB_STATS_REDIS_HOST', 'localhost')
            port = os.environ.get('MB_STATS_REDIS_PORT', '6379')
            print(f"[Stats] 统计已启用: rank={self.rank}, master={self.master_addr}")
            print(f"[Stats] Redis: {host}:{port}, key={self._redis_key}")
        else:
            # 本地统计仍然可用，只是不会写入 Redis
            print(f"[Stats] 统计已启用（本地模式，Redis 不可用）")
    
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
            # 找出零输出数据集（有输入但无输出）
            zero_output_datasets: List[Dict] = []
            # 找出高 ratio 数据集（output > 0 且 ratio=input/output > 阈值）
            high_ratio_datasets: List[Dict] = []
            total_with_input = 0
            
            for name, stats in self._dataset_stats.items():
                if stats['input'] > 0:
                    total_with_input += 1
                    if stats['output'] == 0:
                        zero_output_datasets.append({
                            'name': name,
                            'input': stats['input'],
                            'output': stats['output'],
                        })
                    elif stats['output'] > 0:
                        ratio = stats['input'] / stats['output']
                        if ratio > self.HIGH_RATIO_THRESHOLD:
                            high_ratio_datasets.append({
                                'name': name,
                                'input': stats['input'],
                                'output': stats['output'],
                                'ratio': round(ratio, 2),
                            })
            
            # 按输入量降序排序，取前3个
            zero_output_datasets.sort(key=lambda x: x['input'], reverse=True)
            top_zero_output = zero_output_datasets[:self.MAX_ZERO_OUTPUT_TO_REPORT]
            total_zero_output = len(zero_output_datasets)
            
            # 按 ratio 降序排序，取前5个
            high_ratio_datasets.sort(key=lambda x: x['ratio'], reverse=True)
            top_high_ratio = high_ratio_datasets[:self.MAX_HIGH_RATIO_TO_REPORT]
            total_high_ratio = len(high_ratio_datasets)
        
        total_input_samples = sum(stats['input'] for stats in self._dataset_stats.values())
        total_output_units = sum(stats['output'] for stats in self._dataset_stats.values())

        return {
            'rank': self.rank,
            'world_size': self.world_size,
            'job_id': self.job_id,
            'hostname': self.hostname,
            'timestamp': time.time(),
            'current_dataset': self._current_dataset,
            'last_input_time': self._last_input_time,
            'last_output_time': self._last_output_time,
            'total_input_samples': total_input_samples,
            'total_output_units': total_output_units,
            'zero_output_datasets': top_zero_output,
            'total_zero_output_count': total_zero_output,
            'high_ratio_datasets': top_high_ratio,
            'total_high_ratio_count': total_high_ratio,
            'total_datasets_with_input': total_with_input,
            'key_expire_seconds': self.KEY_EXPIRE_SECONDS,  # 告诉服务端过期时间，用于计算写入时间
        }
    
    def _write_to_redis(self, data: dict):
        """写入 Redis（每秒覆盖，带过期时间）"""
        if not self._redis_client:
            return
        try:
            json_data = json.dumps(data, ensure_ascii=False)
            self._redis_client.set(self._redis_key, json_data, ex=self.KEY_EXPIRE_SECONDS)
        except Exception:
            pass
    
    def record_input(self, dataset_key: str):
        """记录输入样本（按 dataset key 聚合，优先 ckpt_name）"""
        if not self.enabled:
            return
        
        with self._lock:
            self._current_dataset = dataset_key
            self._dataset_stats[dataset_key]['input'] += 1
            self._last_input_time = time.time()

        record_dataloader_worker_event(
            "segment_input",
            dataset_name=dataset_key,
            state="segment_processing",
            marks_progress=True,
        )
    
    def record_output(self):
        """记录输出单元"""
        if not self.enabled:
            return
        
        dataset_key = None
        with self._lock:
            if self._current_dataset:
                self._dataset_stats[self._current_dataset]['output'] += 1
                self._last_output_time = time.time()
                dataset_key = self._current_dataset

        if dataset_key:
            record_dataloader_worker_event(
                "segment_output",
                dataset_name=dataset_key,
                state="segment_ready",
                marks_progress=True,
                marks_output=True,
            )
    
    def print_stats(self):
        """打印当前统计"""
        with self._lock:
            total_input = len(self._dataset_stats)
            zero_output = sum(1 for s in self._dataset_stats.values() if s['input'] > 0 and s['output'] == 0)
            print(f"[STATS] Rank {self.rank} | 有输入: {total_input}, 零输出: {zero_output}")
    
    def reset(self):
        """重置统计"""
        with self._lock:
            self._dataset_stats = defaultdict(lambda: {'input': 0, 'output': 0})
            self._current_dataset = None
    
    def stop(self):
        """停止写入"""
        self._stop_event.set()
        if self._write_thread:
            self._write_thread.join(timeout=2)
    
    def __del__(self):
        self.stop()


# ============== 全局实例管理 ==============

_global_stats: Optional[SegmentStats] = None
_stats_lock = threading.Lock()


def get_stats() -> Optional[SegmentStats]:
    """获取或创建全局统计实例"""
    global _global_stats
    
    if os.environ.get('MB_DATALOADER_STATS') is None:
        return None
    
    with _stats_lock:
        if _global_stats is None:
            _global_stats = SegmentStats(enabled=True)
        return _global_stats


def create_stats() -> SegmentStats:
    """创建新的统计实例"""
    enabled = os.environ.get('MB_DATALOADER_STATS') is not None
    return SegmentStats(enabled=enabled)
