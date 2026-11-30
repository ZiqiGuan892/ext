#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件锁实现，支持多线程和多进程环境下对文件的互斥访问。
使用平台特定的文件锁机制，在Windows上使用msvcrt.locking，在Unix/Linux上使用fcntl.flock。
"""
from __future__ import annotations

import os
import time
import threading
import platform
from typing import Optional, Any, Union

if platform.system() == 'Windows':
    import msvcrt
else:
    import fcntl


class FileLock:
    """
    文件锁实现，支持多线程/多进程环境下安全访问同一文件。

    使用上下文管理器（with语句）可以自动获取和释放锁。
    """

    def __init__(self, filename: str, timeout: int = -1, delay: float = 0.1):
        """
        初始化文件锁

        Args:
            filename: 要锁定的文件路径
            timeout: 获取锁的超时时间(秒)，-1表示一直尝试直到成功
            delay: 每次尝试获取锁失败后的等待时间(秒)
        """
        self.filename = filename
        self.timeout = timeout
        self.delay = delay
        self.file: Optional[Any] = None
        self.is_locked = False

        # 确保锁文件所在目录存在
        lock_dir = os.path.dirname(filename)
        if lock_dir and not os.path.exists(lock_dir):
            os.makedirs(lock_dir, exist_ok=True)

        # 确保文件存在，如果不存在则创建
        if not os.path.exists(filename):
            with open(filename, 'w', encoding='utf-8') as f:
                pass

    def acquire(self) -> bool:
        """
        获取文件锁

        Returns:
            bool: 是否成功获取锁

        Raises:
            TimeoutError: 超时未能获取锁时抛出
        """
        start_time = time.time()

        while True:
            try:
                if platform.system() == 'Windows':
                    # Windows系统使用msvcrt.locking
                    self.file = open(self.filename, 'r+')
                    msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
                    self.is_locked = True
                    return True
                else:
                    # Unix/Linux系统使用fcntl.flock
                    self.file = open(self.filename, 'r+')
                    fcntl.flock(self.file.fileno(),
                                fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.is_locked = True
                    return True
            except (IOError, BlockingIOError):
                # 如果文件已被锁定，关闭文件并重试
                if self.file:
                    self.file.close()
                    self.file = None

                # 检查是否超时
                if self.timeout >= 0 and time.time() - start_time > self.timeout:
                    raise TimeoutError(f"获取文件锁超时: {self.filename}")

                # 等待一段时间后重试
                time.sleep(self.delay)

    def release(self) -> None:
        """释放文件锁"""
        if self.is_locked:
            try:
                if platform.system() == 'Windows':
                    msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
                self.file.close()
            except Exception as e:
                print(f"释放锁时出错: {e}")
            finally:
                self.file = None
                self.is_locked = False

    def __enter__(self) -> 'FileLock':
        """支持上下文管理器协议（with语句）"""
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """退出上下文管理器时释放锁"""
        self.release()

    def __del__(self) -> None:
        """析构函数，确保锁被释放"""
        self.release()


# 简单的使用示例
def test_write_to_file(filename: str, data: str) -> None:
    """
    线程安全地写入数据到文件

    Args:
        filename: 目标文件路径
        data: 要写入的数据
    """
    with FileLock(filename):
        with open(filename, 'a', encoding='utf-8') as f:
            f.write(data + '\n')
        print(f"数据已写入到 {filename} 由 {threading.current_thread().name}")
        time.sleep(1)  # 模拟耗时操作


if __name__ == "__main__":
    # 简单的多线程测试
    test_file = 'thread_test.txt'
    threads = []

    # 创建多个线程模拟并发写入
    for i in range(5):
        thread = threading.Thread(
            target=test_write_to_file,
            args=(test_file, f"线程 {i} 的数据")
        )
        threads.append(thread)
        thread.start()

    # 等待所有线程完成
    for thread in threads:
        thread.join()

    print("所有线程已完成文件写入。")
