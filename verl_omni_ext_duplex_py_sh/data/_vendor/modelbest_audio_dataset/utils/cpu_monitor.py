#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: cpu_monitor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-02
创建时间: 15:40:45
描述: 检测全部cpu以及当前进程的cpu使用率

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations


import asyncio
import os
import psutil
import time
import threading


def monitor_cpu(interval=1):
    """
    Monitor and print CPU usage periodically.

    Args:
        interval (int): Time interval in seconds between CPU usage checks.
    """
    try:
        print("Starting CPU monitoring...")
        while True:
            cpu_usage = psutil.cpu_percent(interval=interval)
            print(f"CPU Usage: {cpu_usage}%")
    except KeyboardInterrupt:
        print("Stopping CPU monitoring.")


async def monitor_current_process_cpu(interval=1):
    """
    Asynchronously monitor and print the CPU usage of the current Python process.

    Args:
        interval (int): Time interval in seconds between CPU usage checks.
    """
    process = psutil.Process(os.getpid())
    print("Starting async CPU monitoring for the current process...")
    try:
        while True:
            # Get CPU usage for this process
            cpu_usage = process.cpu_percent(interval=None)
            print(f"Current process CPU Usage: {cpu_usage}%")
            await asyncio.sleep(interval)  # Asynchronous sleep
    except asyncio.CancelledError:
        print("Async CPU monitoring stopped.")


def start_monitor_current_process_cpu(interval=1):
    monitor_task = asyncio.create_task(monitor_current_process_cpu(interval))
