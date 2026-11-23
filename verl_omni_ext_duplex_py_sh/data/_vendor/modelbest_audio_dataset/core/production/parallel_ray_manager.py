#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: parallel_ray_manager.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-11
创建时间: 21:02:33
描述: 构建一个并行任务管理器，用于管理多个任务
传入n个iterator、processor、writer
构建n个TaskManager并并行执行

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import Iterator, List, Optional

from ray import logger

from modelbest_audio_dataset.core.production.ray_manager import (
    TaskManager,
    TaskConfig,
    TaskWriterBase,
    BaseProcessor,
    TInput,
    TOutput,
    RayRemoteActor,
)
from modelbest_audio_dataset.core.production.ray_utils import wait_and_get, RayRemoteActorConfig


class ParallelTaskManager:
    def __init__(self, config: TaskConfig,
                 n_tasks: int,
                 data_iterators: List[Iterator[TInput]],
                 processors: List[BaseProcessor[TInput, TOutput]],
                 writers: List[TaskWriterBase[TOutput]]):
        self.config = config
        self.n_tasks = n_tasks
        if len(data_iterators) != n_tasks:
            raise ValueError(
                f"data_iterators length must be equal to n_tasks, {len(data_iterators)} != {n_tasks}")
        if len(processors) != n_tasks:
            raise ValueError(
                f"processors length must be equal to n_tasks, {len(processors)} != {n_tasks}")
        if len(writers) != n_tasks:
            raise ValueError(
                f"writers length must be equal to n_tasks, {len(writers)} != {n_tasks}")
        self.data_iterators = data_iterators
        self.processors = processors
        self.writers = writers

    def run(self) -> None:
        manager_config = RayRemoteActorConfig(num_cpus=0.1, num_gpus=0)
        task_manager_actors = [RayRemoteActor(TaskManager, TaskManager.__init__, self.config, self.data_iterators[i],
                                              self.processors[i], self.writers[i], actor_config=manager_config) for i in range(self.n_tasks)]

        # for task_manager_actor in task_manager_actors:
        #     task_manager_actor.call_func(TaskManager.run)

        task_manager_run_remotes = [task_manager_actor.call_func(
            TaskManager.run) for task_manager_actor in task_manager_actors]

        # 等待所有任务完成，如果任意任务提前返回并且raise，停止所有任务并退出
        results = wait_and_get(task_manager_run_remotes)
        logger.info(f"all task manager run finished, results: {results}")


if __name__ == "__main__":
    import ray
    from typing import Iterator, List
    from dataclasses import dataclass

    # 初始化Ray
    ray.init()

    # 1. 定义简单的数据迭代器
    class NumberIterator(Iterator[int]):
        def __init__(self, start: int, end: int):
            self.current = start
            self.end = end

        def __iter__(self) -> Iterator[int]:
            return self

        def __next__(self) -> int:
            if self.current >= self.end:
                raise StopIteration
            result = self.current
            self.current += 1
            return result

    # 2. 定义处理器
    class NumberProcessor(BaseProcessor[int, str]):
        def initialize(self) -> None:
            """初始化处理器"""
            print("Initializing NumberProcessor")

        def process(self, item: int) -> str:
            # 将数字转换为字符串，并添加前缀
            return f"Processed-{item}"

    # 3. 定义写入器
    class NumberWriter(TaskWriterBase[str]):
        def __init__(self, task_id: int):
            self.task_id = task_id
            self.results: List[str] = []

        def save(self, item: str) -> None:
            self.results.append(item)
            print(f"Task {self.task_id} saved: {item}")

        def finish(self) -> None:
            print(
                f"Task {self.task_id} finished, total results: {len(self.results)}")

        def log(self) -> None:
            print(
                f"Task {self.task_id} current results count: {len(self.results)}")

    # 创建配置
    config = TaskConfig()

    # 创建3个任务的数据
    n_tasks = 2
    iterators: List[Iterator[int]] = [NumberIterator(
        i*5, (i+1)*5) for i in range(n_tasks)]  # 每个迭代器产生5个数字
    processors: List[BaseProcessor[int, str]] = [
        NumberProcessor() for _ in range(n_tasks)]
    writers: List[TaskWriterBase[str]] = [
        NumberWriter(i) for i in range(n_tasks)]

    # 创建并运行ParallelTaskManager
    manager = ParallelTaskManager(
        config=config,
        n_tasks=n_tasks,
        data_iterators=iterators,
        processors=processors,
        writers=writers
    )

    manager.run()

    # 关闭Ray
    ray.shutdown()
