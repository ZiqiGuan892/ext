#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练/数据加载心跳与元信息工具。

用途：
1. 为 watcher 提供统一的 job_id / rank / worker_id / hostname 元信息。
2. 为 dataloader worker 提供独立 heartbeat key，区分：
   - 进程还活着（heartbeat 仍在刷新）
   - 进程活着但没有吞吐（progress 长时间不更新）
   - 进程硬卡死/退出（heartbeat 也不再刷新）

Redis Key:
    mbworkerhb:{master_addr}:rank:{rank}:worker:{worker_id}
"""

from __future__ import annotations

import atexit
import json
import os
import re
import socket
import threading
import time
from collections import defaultdict
from typing import Any, Dict, Optional

try:
    import redis

    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


REDIS_SOCKET_TIMEOUT = 2.0
REDIS_SOCKET_CONNECT_TIMEOUT = 2.0


def _get_dist_value(name: str) -> Optional[int]:
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            if name == "rank":
                return int(dist.get_rank())
            if name == "world_size":
                return int(dist.get_world_size())
    except Exception:
        pass
    return None


def detect_rank() -> int:
    value = _get_dist_value("rank")
    if value is not None:
        return value
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))


def detect_world_size() -> int:
    value = _get_dist_value("world_size")
    if value is not None:
        return value
    return int(os.environ.get("WORLD_SIZE", "1"))


def detect_master_addr() -> str:
    return os.environ.get("MASTER_ADDR", "localhost")


def parse_job_id_from_master_addr(master_addr: str) -> Optional[str]:
    if not master_addr:
        return None
    match = re.search(r"-(\d+)-master-\d+$", master_addr)
    if match:
        return match.group(1)
    return None


def detect_job_id() -> str:
    for env_name in ("JOB_ID", "CYBERTRON_JOB_ID", "CT_JOB_ID"):
        value = os.environ.get(env_name)
        if value:
            return value
    return parse_job_id_from_master_addr(detect_master_addr()) or "unknown"


def detect_hostname() -> str:
    return os.environ.get("HOSTNAME", socket.gethostname())


def detect_worker_id(default: int = 0) -> int:
    worker_id = os.environ.get("MB_DATALOADER_WORKER_ID")
    if worker_id is not None:
        try:
            return int(worker_id)
        except ValueError:
            return default

    try:
        from torch.utils.data import get_worker_info

        info = get_worker_info()
        if info is not None:
            return int(info.id)
    except Exception:
        pass

    return default


def detect_num_workers(default: int = 1) -> int:
    num_workers = os.environ.get("MB_DATALOADER_NUM_WORKERS")
    if num_workers is not None:
        try:
            return max(1, int(num_workers))
        except ValueError:
            return default

    try:
        from torch.utils.data import get_worker_info

        info = get_worker_info()
        if info is not None:
            return max(1, int(info.num_workers))
    except Exception:
        pass

    return default


def build_runtime_metadata(*, include_worker: bool = False) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "rank": detect_rank(),
        "world_size": detect_world_size(),
        "master_addr": detect_master_addr(),
        "job_id": detect_job_id(),
        "hostname": detect_hostname(),
        "pid": os.getpid(),
    }
    if include_worker:
        metadata["worker_id"] = detect_worker_id()
        metadata["num_workers"] = detect_num_workers()
    return metadata


def _sanitize_extra(extra: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not extra:
        return None

    sanitized: Dict[str, Any] = {}
    for key, value in extra.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            sanitized[key] = value
        elif isinstance(value, (list, tuple)):
            sanitized[key] = [str(item) for item in value[:10]]
        elif isinstance(value, dict):
            sanitized[key] = {
                str(sub_key): str(sub_value)
                for sub_key, sub_value in list(value.items())[:10]
            }
        else:
            sanitized[key] = str(value)
    return sanitized


class DataloaderWorkerHeartbeat:
    """
    DataLoader worker 心跳。

    heartbeat:
        定期刷新，表示进程仍在运行。
    progress:
        只有发生真实事件时才刷新，用于判断是否仍有吞吐。
    """

    KEY_EXPIRE_SECONDS = 1800
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 10.0

    def __init__(self) -> None:
        self.rank = detect_rank()
        self.world_size = detect_world_size()
        self.master_addr = detect_master_addr()
        self.job_id = detect_job_id()
        self.worker_id = detect_worker_id()
        self.num_workers = detect_num_workers()
        self.hostname = detect_hostname()
        self.pid = os.getpid()
        self.enabled = (
            REDIS_AVAILABLE
            and os.environ.get("MB_DATALOADER_WORKER_HEARTBEAT", "1") == "1"
            and bool(os.environ.get("MB_STATS_REDIS_HOST"))
        )

        self._redis_client = None
        self._redis_key = (
            f"mbworkerhb:{self.master_addr}:rank:{self.rank}:worker:{self.worker_id}"
        )
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._writer_thread: Optional[threading.Thread] = None
        self._heartbeat_interval_seconds = float(
            os.environ.get(
                "MB_DATALOADER_WORKER_HEARTBEAT_INTERVAL",
                str(self.DEFAULT_HEARTBEAT_INTERVAL_SECONDS),
            )
        )

        now = time.time()
        self._start_time = now
        self._last_heartbeat_time = now
        self._last_progress_time = now
        self._last_output_time: Optional[float] = None
        self._last_event = "worker_init"
        self._last_event_time = now
        self._last_dataset: Optional[str] = None
        self._current_state = "starting"
        self._current_state_since = now
        self._last_extra: Optional[Dict[str, Any]] = None
        self._event_counts: Dict[str, int] = defaultdict(int)
        self._event_counts["worker_init"] = 1

        if self.enabled:
            self._init_redis()
            if self._redis_client:
                self._start_writer()
                atexit.register(self.stop)

    def _init_redis(self) -> None:
        try:
            host = os.environ.get("MB_STATS_REDIS_HOST", "localhost")
            port = int(os.environ.get("MB_STATS_REDIS_PORT", "6379"))
            db = int(os.environ.get("MB_STATS_REDIS_DB", "0"))
            self._redis_client = redis.Redis(
                host=host,
                port=port,
                db=db,
                decode_responses=True,
                socket_timeout=REDIS_SOCKET_TIMEOUT,
                socket_connect_timeout=REDIS_SOCKET_CONNECT_TIMEOUT,
            )
            self._redis_client.ping()
        except Exception:
            self._redis_client = None

    def _start_writer(self) -> None:
        if self._writer_thread is not None:
            return
        self._writer_thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"DataloaderWorkerHeartbeat-r{self.rank}-w{self.worker_id}",
            daemon=True,
        )
        self._writer_thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._write_snapshot()
            except Exception:
                pass
            self._stop_event.wait(self._heartbeat_interval_seconds)

    def _build_payload(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            self._last_heartbeat_time = now
            return {
                "rank": self.rank,
                "world_size": self.world_size,
                "master_addr": self.master_addr,
                "job_id": self.job_id,
                "hostname": self.hostname,
                "pid": self.pid,
                "worker_id": self.worker_id,
                "num_workers": self.num_workers,
                "timestamp": now,
                "start_time": self._start_time,
                "last_heartbeat_time": self._last_heartbeat_time,
                "last_progress_time": self._last_progress_time,
                "last_output_time": self._last_output_time,
                "last_event": self._last_event,
                "last_event_time": self._last_event_time,
                "last_dataset": self._last_dataset,
                "current_state": self._current_state,
                "current_state_since": self._current_state_since,
                "last_extra": self._last_extra,
                "event_counts": dict(self._event_counts),
                "heartbeat_interval_seconds": self._heartbeat_interval_seconds,
                "key_expire_seconds": self.KEY_EXPIRE_SECONDS,
            }

    def _write_snapshot(self) -> None:
        if not self._redis_client:
            return
        payload = self._build_payload()
        self._redis_client.set(
            self._redis_key,
            json.dumps(payload, ensure_ascii=False),
            ex=self.KEY_EXPIRE_SECONDS,
        )

    def record_event(
        self,
        event: str,
        *,
        dataset_name: Optional[str] = None,
        state: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
        marks_progress: bool = False,
        marks_output: bool = False,
    ) -> None:
        now = time.time()
        with self._lock:
            self._last_event = event
            self._last_event_time = now
            self._event_counts[event] += 1

            if dataset_name:
                self._last_dataset = dataset_name

            if state and state != self._current_state:
                self._current_state = state
                self._current_state_since = now

            if marks_progress:
                self._last_progress_time = now

            if marks_output:
                self._last_output_time = now

            sanitized = _sanitize_extra(extra)
            if sanitized:
                self._last_extra = sanitized

        if self._redis_client:
            try:
                self._write_snapshot()
            except Exception:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        if self._writer_thread and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=1.0)


_global_worker_heartbeat: Optional[DataloaderWorkerHeartbeat] = None
_global_worker_heartbeat_lock = threading.Lock()


def get_dataloader_worker_heartbeat() -> Optional[DataloaderWorkerHeartbeat]:
    global _global_worker_heartbeat

    if os.environ.get("MB_DATALOADER_WORKER_HEARTBEAT", "1") != "1":
        return None

    with _global_worker_heartbeat_lock:
        if _global_worker_heartbeat is None:
            _global_worker_heartbeat = DataloaderWorkerHeartbeat()
        return _global_worker_heartbeat


def initialize_dataloader_worker_heartbeat(
    event: str = "worker_init",
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    heartbeat = get_dataloader_worker_heartbeat()
    if heartbeat is not None:
        heartbeat.record_event(
            event,
            state="idle",
            extra=extra,
            marks_progress=True,
        )


def record_dataloader_worker_event(
    event: str,
    *,
    dataset_name: Optional[str] = None,
    state: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    marks_progress: bool = False,
    marks_output: bool = False,
) -> None:
    heartbeat = get_dataloader_worker_heartbeat()
    if heartbeat is not None:
        heartbeat.record_event(
            event,
            dataset_name=dataset_name,
            state=state,
            extra=extra,
            marks_progress=marks_progress,
            marks_output=marks_output,
        )
