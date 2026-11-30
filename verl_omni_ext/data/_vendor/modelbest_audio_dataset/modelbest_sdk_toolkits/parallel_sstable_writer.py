#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: parallel_sstable_writer.py
作者: Weiyue Sun
创建日期: 2025-01-04
描述: 多进程并行 sstable 写入器（共享内存优化版）

设计原理：
- write() 先放入内存缓冲区
- 缓冲区满（samples_per_sstable）时，通过共享内存传递给后台 worker
- 每个 worker 独立写一个 sstable 文件
- 最多 max_workers 个并行 worker

性能优化：
- 使用共享内存传输数据（~0.75 GB/s），比 pickle（~0.27 GB/s）快 2.8x
- 适合大数据量（每个 sstable > 1GB）场景

API 与 MbTablePartitionWriter 兼容：
    writer = ParallelMbTablePartitionWriter(
        folder="output/",
        samples_per_sstable=100,
        max_workers=8,
    )
    
    for messages in data:
        writer.write(messages)  # 异步，满一批自动提交
    
    writer.finish()  # 等待所有 worker 完成
"""
from __future__ import annotations

import os
import struct
from concurrent.futures import ProcessPoolExecutor, Future
from multiprocessing import shared_memory
from typing import List, Tuple, Union

from modelbest_sdk.file_format.mbtable_builder import MbTableBuilder
from modelbest_sdk.dataset.thrift_wrapper.messages import Messages


def _write_single_sstable_shm(
    sstable_path: str,
    shm_name: str,
    total_size: int,
    num_samples: int,
) -> Tuple[int, str]:
    """在子进程中从共享内存读取数据并写入 sstable
    
    数据格式（在共享内存中）：
    [4字节长度][数据][4字节长度][数据]...
    
    Args:
        sstable_path: sstable 文件路径
        shm_name: 共享内存名称
        total_size: 共享内存总大小
        num_samples: 样本数量
    
    Returns:
        (写入的样本数, 共享内存名称)
    """
    # 连接共享内存
    shm = shared_memory.SharedMemory(name=shm_name)
    
    try:
        builder = MbTableBuilder(sstable_path)
        offset = 0
        
        for _ in range(num_samples):
            # 读取长度（4字节，little endian）
            length = struct.unpack('<I', bytes(shm.buf[offset:offset+4]))[0]
            offset += 4
            
            # 读取数据
            data = bytes(shm.buf[offset:offset+length])
            offset += length
            
            builder.write(data)
        
        builder.flush()
        return num_samples, shm_name
    finally:
        shm.close()


class ParallelMbTablePartitionWriter:
    """多进程并行 sstable 写入器（共享内存优化版）
    
    API 与 MbTablePartitionWriter 兼容，但内部使用多进程并行写入。
    
    设计原理：
    - write() 先放入内存缓冲区（不阻塞）
    - 缓冲区满（samples_per_sstable）时，通过共享内存传递给后台 worker
    - 每个 worker 独立写一个 sstable 文件
    - 最多 max_workers 个并行 worker
    
    共享内存优化：
    - 使用共享内存传输数据（~0.75 GB/s），比 pickle（~0.27 GB/s）快 2.8x
    - 数据格式：[4字节长度][数据][4字节长度][数据]...
    - Worker 完成后自动释放共享内存
    
    使用示例：
        writer = ParallelMbTablePartitionWriter(
            folder="output/",
            samples_per_sstable=100,
            max_workers=8,
        )
        
        for messages in data:
            writer.write(messages)
        
        writer.finish()
    
    注意事项：
    - finish() 必须调用，否则最后一批数据可能丢失
    - 不支持 get_next_idx_trace()（多进程下语义不明确）
    """
    
    def __init__(
        self,
        folder: str,
        samples_per_sstable: int = 1000,
        max_workers: int = 8,
        filename_digital_pad_width: int = 5,
    ) -> None:
        """初始化并行写入器
        
        Args:
            folder: sstable 文件夹路径
            samples_per_sstable: 每个 sstable 文件的样本数
            max_workers: 最大并行 worker 数
            filename_digital_pad_width: 文件名数字部分的补零宽度
        """
        os.makedirs(folder, exist_ok=True)
        
        self.folder = folder
        self.samples_per_sstable = samples_per_sstable
        self.max_workers = max_workers
        self.filename_digital_pad_width = filename_digital_pad_width
        
        # 内部状态
        self._buffer: List[bytes] = []  # 当前缓冲区
        self._sstable_idx = 0  # 下一个 sstable 的索引
        self._executor = ProcessPoolExecutor(max_workers=max_workers)
        self._futures: List[Future] = []
        self._shm_list: List[shared_memory.SharedMemory] = []  # 追踪所有共享内存
        self._finished = False
        
        # 统计
        self._total_submitted = 0  # 已提交的样本数
    
    def _get_sstable_path(self, idx: int) -> str:
        """获取指定索引的 sstable 文件路径"""
        filename = f"part-{str(idx).zfill(self.filename_digital_pad_width)}"
        return os.path.join(self.folder, filename)
    
    def _flush_buffer(self) -> None:
        """将缓冲区数据通过共享内存传递给 worker"""
        if not self._buffer:
            return
        
        data_to_write = self._buffer.copy()
        self._buffer.clear()
        num_samples = len(data_to_write)
        
        # 计算共享内存大小：每个样本 4字节长度 + 数据
        total_size = sum(4 + len(d) for d in data_to_write)
        
        # 创建共享内存
        shm = shared_memory.SharedMemory(create=True, size=total_size)
        self._shm_list.append(shm)
        
        # 写入数据到共享内存
        offset = 0
        for data in data_to_write:
            # 写入长度（4字节，little endian）
            struct.pack_into('<I', shm.buf, offset, len(data))
            offset += 4
            # 写入数据
            shm.buf[offset:offset+len(data)] = data
            offset += len(data)
        
        # 提交任务
        sstable_path = self._get_sstable_path(self._sstable_idx)
        future = self._executor.submit(
            _write_single_sstable_shm,
            sstable_path,
            shm.name,
            total_size,
            num_samples,
        )
        self._futures.append(future)
        
        self._total_submitted += num_samples
        self._sstable_idx += 1
    
    def write(self, data: Union[Messages, bytes]) -> None:
        """写入数据
        
        数据先放入缓冲区，缓冲区满时自动提交给 worker。
        
        Args:
            data: Messages 对象或已序列化的 bytes
        
        Raises:
            ValueError: 如果 writer 已经 finish
            TypeError: 如果数据类型不支持
        """
        if self._finished:
            raise ValueError("writer has been finished")
        
        # 序列化为 bytes
        if isinstance(data, Messages):
            data = data.serialize()
        elif isinstance(data, bytes):
            pass
        else:
            raise TypeError(f"data should be Messages or bytes, but got {type(data)}")
        
        self._buffer.append(data)
        
        # 缓冲区满时提交
        if len(self._buffer) >= self.samples_per_sstable:
            self._flush_buffer()
    
    def finish(self) -> int:
        """完成写入，等待所有 worker，释放共享内存
        
        Returns:
            总共写入的样本数
        
        Raises:
            Exception: 如果任何 worker 失败
        """
        if self._finished:
            return self._total_submitted
        
        # 处理剩余数据
        self._flush_buffer()
        
        # 等待所有 worker 完成
        total_written = 0
        errors = []
        shm_names_to_unlink: List[str] = []
        
        for i, future in enumerate(self._futures):
            try:
                count, shm_name = future.result()
                total_written += count
                shm_names_to_unlink.append(shm_name)
            except Exception as e:
                errors.append(f"sstable {i}: {e}")
        
        # 释放所有共享内存
        for shm in self._shm_list:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass  # 忽略释放错误
        self._shm_list.clear()
        
        # 关闭进程池
        self._executor.shutdown(wait=True)
        self._finished = True
        
        if errors:
            raise RuntimeError(f"写入失败:\n" + "\n".join(errors))
        
        print(f"ParallelMbTablePartitionWriter finished: {total_written} samples, {self._sstable_idx} sstables")
        
        return total_written
    
    @property
    def total_submitted(self) -> int:
        """已提交的样本数（包括缓冲区中的）"""
        return self._total_submitted + len(self._buffer)
    
    @property
    def pending_count(self) -> int:
        """缓冲区中待提交的样本数"""
        return len(self._buffer)
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self._finished:
            self.finish()
        return False


# ============ 测试 ============

def _run_basic_test():
    """基本测试：对比 1/2/4 worker 的速度，验证结果一致性
    
    Usage:
        cd /user/sunweiyue/lib/modelbest-audio-dataset
        PYTHONPATH=. .venv/base/bin/python modelbest_audio_dataset/modelbest_sdk_toolkits/parallel_sstable_writer.py
    """
    import shutil
    import time
    from pathlib import Path
    
    from modelbest_sdk.file_format.mbtable_partition import MbTablePartition, MbTablePartitionIterator
    
    # 测试参数（增加数据量以展示共享内存优势）
    NUM_SAMPLES = 500  # 样本数
    SAMPLES_PER_SSTABLE = 100  # 每个 sstable 的样本数
    DATA_SIZE = 1024 * 1024 * 2  # 每个样本约 2MB（模拟大音频）
    
    # 输出目录
    results_dir = Path(__file__).parent / "results"
    if results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True)
    
    print("=" * 70)
    print("ParallelMbTablePartitionWriter 基本测试")
    print("=" * 70)
    print(f"样本数: {NUM_SAMPLES}")
    print(f"每个样本: {DATA_SIZE / 1024:.0f} KB")
    print(f"每个 sstable: {SAMPLES_PER_SSTABLE} 条")
    print(f"预期 sstable 数: {NUM_SAMPLES // SAMPLES_PER_SSTABLE}")
    print()
    
    # 生成测试数据（固定内容，确保可对拍）
    print("生成测试数据...")
    test_data = []
    for i in range(NUM_SAMPLES):
        # 使用固定模式生成数据，确保可重现
        data = f"sample_{i:06d}_".encode() + bytes([i % 256] * (DATA_SIZE - 20))
        test_data.append(data)
    print(f"  生成 {len(test_data)} 条数据，总大小: {sum(len(d) for d in test_data) / 1024 / 1024:.1f} MB")
    print()
    
    # 测试不同 worker 数（包括 5 worker）
    worker_counts = [1, 2, 4, 5]
    results = {}
    NUM_RUNS = 3  # 每个配置运行多次取平均
    
    for num_workers in worker_counts:
        print(f"--- 测试 {num_workers} worker(s) ({NUM_RUNS} 次取平均) ---")
        
        run_times = []
        for run_idx in range(NUM_RUNS):
            output_dir = results_dir / f"workers_{num_workers}_run{run_idx}"
            
            writer = ParallelMbTablePartitionWriter(
                folder=str(output_dir),
                samples_per_sstable=SAMPLES_PER_SSTABLE,
                max_workers=num_workers,
            )
            
            # 分阶段计时
            t_write_start = time.time()
            for data in test_data:
                writer.write(data)
            t_write_end = time.time()
            
            total = writer.finish()
            t_finish_end = time.time()
            
            write_time = t_write_end - t_write_start
            finish_time = t_finish_end - t_write_end
            total_time = t_finish_end - t_write_start
            
            run_times.append({
                "write": write_time,
                "finish": finish_time,
                "total": total_time,
            })
            
            print(f"  Run {run_idx + 1}: write={write_time:.2f}s, finish={finish_time:.2f}s, total={total_time:.2f}s")
        
        # 计算平均值（排除最高最低）
        if NUM_RUNS >= 3:
            sorted_times = sorted(run_times, key=lambda x: x["total"])
            avg_times = sorted_times[1:-1] if NUM_RUNS > 3 else sorted_times[1:]  # 排除最高
        else:
            avg_times = run_times
        
        avg_total = sum(t["total"] for t in avg_times) / len(avg_times)
        avg_write = sum(t["write"] for t in avg_times) / len(avg_times)
        avg_finish = sum(t["finish"] for t in avg_times) / len(avg_times)
        
        results[num_workers] = {
            "avg_total": avg_total,
            "avg_write": avg_write,
            "avg_finish": avg_finish,
            "output_dir": results_dir / f"workers_{num_workers}_run0",  # 用于对拍
            "total_samples": total,
        }
        
        print(f"  平均: write={avg_write:.2f}s, finish={avg_finish:.2f}s, total={avg_total:.2f}s")
        print()
    
    # 性能对比
    print("=" * 70)
    print("性能对比（平均值）")
    print("=" * 70)
    baseline = results[1]["avg_total"]
    for num_workers in worker_counts:
        avg_total = results[num_workers]["avg_total"]
        avg_write = results[num_workers]["avg_write"]
        avg_finish = results[num_workers]["avg_finish"]
        speedup = baseline / avg_total
        print(f"  {num_workers} worker(s): {avg_total:.2f}s (write={avg_write:.2f}s, finish={avg_finish:.2f}s) [{speedup:.2f}x]")
    print()
    
    # 对拍验证
    print("=" * 70)
    print("对拍验证")
    print("=" * 70)
    
    # 读取所有结果
    all_data = {}
    for num_workers in worker_counts:
        output_dir = results[num_workers]["output_dir"]
        partition = MbTablePartition(str(output_dir))
        
        data_list = []
        with MbTablePartitionIterator(partition) as iterator:
            for record in iterator:
                data_list.append(record)
        
        # 排序（因为多进程写入顺序可能不同）
        data_list.sort()
        all_data[num_workers] = data_list
        print(f"  {num_workers} worker(s): 读取 {len(data_list)} 条")
    
    # 对比
    print()
    baseline_data = all_data[1]
    all_match = True
    for num_workers in [2, 4, 5]:
        if all_data[num_workers] == baseline_data:
            print(f"  ✅ {num_workers} worker(s) vs 1 worker: 完全一致")
        else:
            print(f"  ❌ {num_workers} worker(s) vs 1 worker: 不一致!")
            all_match = False
    
    print()
    if all_match:
        print("✅ 所有测试通过！")
    else:
        print("❌ 测试失败！")
    
    # 清理
    print()
    print(f"测试结果保留在: {results_dir}")
    
    return all_match


if __name__ == "__main__":
    _run_basic_test()

