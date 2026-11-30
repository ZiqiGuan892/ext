#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ray_manager.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-27
创建时间: 18:07:03
描述: 对ray进行封装，实现数据处理manager。主要包含以下组件：

主要组件:

1. TaskReader:
   - 负责从数据迭代器读取数据并放入input_queue
   - 支持自定义数据迭代器
   - 读取完成后发送结束信号

2. TaskProcessor:
   - 从input_queue中取出数据进行处理
   - 处理后的结果放入output_queue
   - 支持初始化操作
   - 可配置CPU和GPU资源
   - 检测控制器停止信号

3. TaskWriter:
   - 从output_queue中取出数据进行保存
   - 支持自定义save方法
   - 提供finish和log接口
   - 检测控制器停止信号

4. TaskMonitor:
   - 每10秒监控一次所有组件状态
   - 打印input_queue和output_queue的大小
   - 检测Reader、Processor、Writer是否存活
   - 发现异常时通知Controller关闭

5. TaskController:
   - 维护全局停止标志
   - 提供shutdown接口关闭所有组件
   - 处理异常情况

工作流程:
1. TaskManager初始化Controller、队列和各组件
2. 并行启动Monitor、Reader、Writer和Processor
3. Reader完成后发送结束信号给Processor
4. Processor完成后发送结束信号给Writer
5. Writer处理完所有数据后结束
6. Controller关闭所有组件
7. Monitor确保整个过程正常运行

使用方式:
1. 实现自定义的Processor类(继承BaseProcessor)
2. 创建数据迭代器
3. 实现自定义的Writer类(继承TaskWriterBase)
4. 配置TaskConfig(CPU、GPU、队列大小等)
5. 创建TaskManager并调用run()启动任务

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Generic, TypeVar, Any, Union, Iterator, Dict
from dataclasses import dataclass
import ray
from ray.util.state import get_actor
from ray.util.state.common import ActorState

from modelbest_audio_dataset.core.production.ray_utils import RayRemoteActor, RayQueue, RayRemoteActorConfig
from modelbest_audio_dataset.core.production.base_processor import BaseProcessor, TInput, TOutput

from ray import logger


class FinishSignal:
    """队列的结束信号，用于表示任务完成，或者出错导致任务提前结束"""
    pass


class ActorBase:
    """所有Actor的基类，提供基本的生命周期管理方法"""

    def health_check(self) -> bool:
        """检查actor是否存活的方法"""
        return True


TQueueItem = TypeVar('TQueueItem')
TProcessor = TypeVar('TProcessor', bound=ActorBase)


class RayManagerQueueBase(Generic[TQueueItem]):
    """Ray队列包装类，支持FinishSignal"""

    def __init__(self, maxsize: int = 0, name: str = "default"):
        self.maxsize = maxsize
        self.name = name
        # 使用Union类型来支持FinishSignal
        self._queue = RayQueue[Union[TQueueItem, FinishSignal]](maxsize)

    def put(self, item: Union[TQueueItem, FinishSignal]) -> None:
        self._queue.put(item)
        logger.debug(f"put {item} to {self.name} queue")

    def get(self) -> Union[TQueueItem, FinishSignal]:
        return self._queue.get()

    def get_nowait(self) -> Union[TQueueItem, FinishSignal]:
        return self._queue.get_nowait()

    def qsize(self) -> int:
        return self._queue.qsize()

    def empty(self) -> bool:
        return self._queue.empty()

    def full(self) -> bool:
        return self._queue.full()

    @property
    def raw_queue(self) -> RayQueue[Union[TQueueItem, FinishSignal]]:
        """获取原始Ray队列，仅用于内部实现"""
        return self._queue


class RayInputQueue(RayManagerQueueBase[TInput]):
    def __init__(self, maxsize: int = 0, name: str = "input"):
        super().__init__(maxsize, name)


class RayOutputQueue(RayManagerQueueBase[TOutput]):
    def __init__(self, maxsize: int = 0, name: str = "output"):
        super().__init__(maxsize, name)


class TaskController(ActorBase):
    """控制在异常状态下，强制关闭queue以结束任务
    这是因为有时异常会导致queue的阻塞，从而无法正常结束任务，
    例如queue的consumer死了但producer还在写，导致producer阻塞无法结束
    这时调用shutdown()方法可以强制queue清空，producer可以正常结束
    """

    def __init__(self, input_queue: RayInputQueue[TInput], output_queue: RayOutputQueue[TOutput]):
        super().__init__()
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.on_stop = False

    def is_on_stop(self) -> bool:
        return self.on_stop

    def clear_queue(self, queue: RayManagerQueueBase[Any]) -> None:
        while True:
            try:
                queue.get_nowait()
            except:
                break

    def shutdown(self) -> None:
        self.on_stop = True
        logger.info("manager is clearing queues")
        self.clear_queue(self.input_queue)
        self.clear_queue(self.output_queue)

        logger.info("manager is shutting down, put finish signal to queues")
        self.input_queue.put(FinishSignal())
        self.output_queue.put(FinishSignal())


class TaskReader(ActorBase, Generic[TInput]):
    """负责读取数据并放入输入队列"""

    def __init__(self, controller: RayRemoteActor[TaskController], data_iterator: Iterator[TInput], input_queue: RayInputQueue[TInput]):
        super().__init__()
        self.controller = controller
        self.data_iterator = data_iterator
        self.input_queue = input_queue

    def run(self) -> bool:
        try:
            for item in self.data_iterator:
                if self.controller.call_func(TaskController.is_on_stop).get():
                    return False
                self.input_queue.put(item)
            logger.info("Reader finish, put FinishSignal")
            self.input_queue.put(FinishSignal())
            return True
        except Exception as e:
            logger.error(f"Reader got exception: {e}")
            self.input_queue.put(FinishSignal())
            self.controller.call_func(TaskController.shutdown).get()
            raise e


class TaskWriterBase(ABC, Generic[TOutput]):
    @abstractmethod
    def save(self, item: TOutput) -> None:
        """保存一条记录"""
        pass

    @abstractmethod
    def finish(self) -> None:
        """任务结束时调用"""
        pass

    @abstractmethod
    def log(self) -> None:
        """记录日志"""
        pass


class TaskWriter(ActorBase, Generic[TOutput]):
    """负责从输出队列获取数据并写入"""

    def __init__(self, controller: RayRemoteActor[TaskController], writer: TaskWriterBase[TOutput], output_queue: RayOutputQueue[TOutput]):
        super().__init__()
        self.controller = controller
        self.writer = writer
        self.output_queue = output_queue

    def run(self) -> bool:
        while True:
            if self.controller.call_func(TaskController.is_on_stop).get():
                return False

            try:
                item = self.output_queue.get()
                if isinstance(item, FinishSignal):
                    self.writer.finish()
                    logger.info("Writer finish and exit")
                    return True

                self.writer.save(item)
                self.writer.log()

            except Exception as e:
                logger.error(f"Writer got exception: {e}")
                self.controller.call_func(TaskController.shutdown).get()
                raise e


class TaskProcessor(ActorBase, Generic[TInput, TOutput]):
    def __init__(
            self,
            controller: RayRemoteActor[TaskController],
            processor: BaseProcessor[TInput, TOutput],
            input_queue: RayInputQueue[TInput],
            output_queue: RayOutputQueue[TOutput]):
        self.controller = controller
        self.processor = processor
        self.input_queue = input_queue
        self.output_queue = output_queue
        # 在Actor初始化时调用initialize
        self.processor.initialize()

    def run(self) -> bool:
        while True:
            try:
                if self.controller.call_func(TaskController.is_on_stop).get():
                    logger.error(
                        "Process Actor: forced stop from controller, stop processing and put finish signal")
                    self.output_queue.put(FinishSignal())
                    return True
                input_item = self.input_queue.get()
                if isinstance(input_item, FinishSignal):
                    logger.info(
                        "Processor Actor: detected stop signal from input queue, put finish signal")
                    self.output_queue.put(FinishSignal())
                    return True

                output_item = self.processor.process(input_item)

                self.output_queue.put(output_item)
            except Exception as e:
                logger.error(f"Processor Actor got exception: {e}")
                self.controller.call_func(TaskController.shutdown).get()
                raise e


class TaskMonitor(ActorBase):
    """监控任务的执行状态"""

    def __init__(self,
                 input_queue: RayInputQueue,
                 output_queue: RayOutputQueue,
                 controller: RayRemoteActor[TaskController],
                 reader_actor_id: str,
                 writer_actor_id: str,
                 processor_actor_id: str):
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.controller = controller
        self.reader_actor_id = reader_actor_id
        self.writer_actor_id = writer_actor_id
        self.processor_actor_id = processor_actor_id
        self.actors: Dict[str, str] = {
            "reader": reader_actor_id,
            "writer": writer_actor_id,
            "processor": processor_actor_id,
        }

    def run(self) -> bool:
        while True:
            try:
                if self.controller.call_func(TaskController.is_on_stop).get():
                    logger.info(
                        "Monitor: forced stop from controller, stop monitor")
                    return True
                # 检查队列状态
                input_size = self.input_queue.qsize()
                output_size = self.output_queue.qsize()
                logger.info(
                    f"Monitor: input_queue size: {input_size}, output_queue size: {output_size}")

                # 检查actor状态
                dead_actors = []
                for actor_type, actor_id in self.actors.items():
                    # TODO is it work?
                    actor_state: ActorState = get_actor(actor_id)
                    # logger.info(
                    #     f"Monitor: {actor_type} actor_state: {actor_state}")
                    if actor_state is None or actor_state.state == "DEAD":
                        dead_actors.append(actor_type)

                if dead_actors:
                    logger.error(
                        f"Monitor: detected dead actors: {', '.join(dead_actors)}")
                    self.controller.call_func(TaskController.shutdown).get()
                    logger.error("Monitor: controller shutdown; end monitor")
                    return False

                logger.info("Monitor: all actors are healthy")

            except Exception as e:
                self.controller.call_func(TaskController.shutdown).get()
                logger.error(f"Monitor got exception: {e}")
                raise e

            time.sleep(10)


@dataclass
class TaskConfig:
    """任务配置"""
    worker_cpus: float = 1
    worker_gpus: float = 0
    reader_cpus: float = 1
    writer_cpus: float = 1
    input_queue_size: int = 10
    output_queue_size: int = 100


class TaskManager(Generic[TInput, TOutput]):
    """任务管理器


    用法示例:
    ```python
    # 定义worker类
    @dataclass
    class WorkerConfig:
        batch_size: int = 32
        device: str = "cpu"

    class MyWorker(ActorBase):
        def __init__(self, config: WorkerConfig):
            super().__init__()
            self.config = config

        def process(self, input_queue: RayInputQueue[str], output_queue: RayOutputQueue[int]) -> bool:
            while True:
                item = input_queue.get()
                if isinstance(item, FinishSignal):
                    return True
                result = len(item)  # 处理数据
                output_queue.put(result)
            return True

    # 创建数据迭代器
    class MyDataIterator(DataIterator[str]):
        def __init__(self, start: int, end: int):
            self.current = start
            self.end = end

        def __iter__(self):
            return self

        def __next__(self) -> str:
            if self.current >= self.end:
                raise StopIteration
            result = f"item_{self.current}"
            self.current += 1
            return result

    # 创建writer
    class MyWriter(TaskWriterBase[int]):
        def save(self, item: int) -> None:
            logger.info(f"saving {item}")

        def finish(self) -> None:
            logger.info("finished")

        def log(self) -> None:
            logger.info("logging")

    # 使用TaskManager
    task_config = TaskConfig(num_workers=4)
    worker_config = WorkerConfig(batch_size=32, device="cpu")

    manager = TaskManager[str, int, MyWorker](
        config=task_config,
        data_iterator=MyDataIterator(0, 100),
        worker_class=MyWorker,
        worker_init_args=(worker_config,),
        worker_process_method=MyWorker.process,
        writer=MyWriter()
    )

    manager.run()
    ```
    """

    def __init__(self,
                 config: TaskConfig,
                 data_iterator: Iterator[TInput],
                 processor: BaseProcessor[TInput, TOutput],
                 writer: TaskWriterBase[TOutput]):
        """
        Args:
            config: 任务配置
            data_iterator: 数据迭代器
            processor: 处理器, 未进行initialize
            writer: 数据写入器
        """
        self.config = config
        self.data_iterator = data_iterator
        self.processor = processor
        self.raw_writer = writer

    def run(self) -> None:
        # 初始化队列
        input_queue = RayInputQueue[TInput](
            maxsize=self.config.input_queue_size)
        output_queue = RayOutputQueue[TOutput](
            maxsize=self.config.output_queue_size)

        # 初始化controller为Ray Actor
        controller_config = RayRemoteActorConfig(num_cpus=0.01)
        controller = RayRemoteActor(TaskController, TaskController.__init__,
                                    input_queue,
                                    output_queue,
                                    actor_config=controller_config)

        # 初始化reader
        reader_config = RayRemoteActorConfig(num_cpus=self.config.reader_cpus)
        reader = RayRemoteActor(TaskReader, TaskReader.__init__,
                                controller,
                                self.data_iterator,
                                input_queue,
                                actor_config=reader_config)

        # 初始化writer
        writer_config = RayRemoteActorConfig(num_cpus=self.config.writer_cpus)
        writer = RayRemoteActor(TaskWriter, TaskWriter.__init__,
                                controller,
                                self.raw_writer,
                                output_queue,
                                actor_config=writer_config)

        # 初始化workers
        processor_config = RayRemoteActorConfig(
            num_cpus=self.config.worker_cpus,
            num_gpus=self.config.worker_gpus
        )
        processor = RayRemoteActor(TaskProcessor, TaskProcessor.__init__,
                                   controller,
                                   self.processor,
                                   input_queue,
                                   output_queue,
                                   actor_config=processor_config)

        # 初始化monitor
        monitor_config = RayRemoteActorConfig(num_cpus=0.01)
        monitor = RayRemoteActor(TaskMonitor, TaskMonitor.__init__,
                                 input_queue,
                                 output_queue,
                                 controller,
                                 reader.actor_id,
                                 writer.actor_id,
                                 processor.actor_id,
                                 actor_config=monitor_config)

        # 启动各个组件
        monitor_run_remote = monitor.call_func(TaskMonitor.run)
        reader_run_remote = reader.call_func(TaskReader.run)
        writer_run_remote = writer.call_func(TaskWriter.run)
        processor_run_remote = processor.call_func(
            TaskProcessor.run)

        # 等待reader完成
        if reader_run_remote.get():
            logger.info("reader run finished, and success")
        else:
            logger.error("reader run finished, and failed")

        # 发送结束信号给processor
        if processor_run_remote.get():
            logger.info("processor run finished, and success")
        else:
            logger.error("processor run finished, and failed")

        # 等待writer完成
        if writer_run_remote.get():
            logger.info("writer run finished, and success")
        else:
            logger.error("writer run finished, and failed")

        controller.call_func(TaskController.shutdown).get()
        logger.info("controller shutdown")

        if monitor_run_remote.get():
            logger.info("monitor run finished, and success")
        else:
            logger.error("monitor run finished, and failed")


def example():
    # 定义处理器
    import time

    class MyProcessor(BaseProcessor):
        def process(self, input_data: str) -> int:
            # parse value from input_data
            value = int(input_data[5:])
            time.sleep(0.2)
            logger.debug(f"process {input_data} to {value}")
            # if value == 10:
            #     raise ValueError("test error")
            return value

        def initialize(self) -> None:
            logger.info("initialize processor")

    # 定义数据迭代器
    class MyDataIterator:
        def __init__(self, start: int, end: int):
            self.current = start
            self.end = end

        def __iter__(self):
            return self

        def __next__(self) -> str:
            if self.current >= self.end:
                raise StopIteration
            result = f"item_{self.current}"
            self.current += 1
            # if self.current == 10:
            #     raise ValueError("test error")
            return result

    # 定义writer
    class MyWriter(TaskWriterBase[int]):
        def __init__(self):
            super().__init__()
            self.count = 0

        def save(self, item: int) -> None:
            logger.debug(f"saving {item}")
            # if item == 10:
            #     raise ValueError("test error")
            self.count += 1

        def finish(self) -> None:
            logger.info("finished")

        def log(self) -> None:
            pass

    # 使用TaskManager
    config = TaskConfig(worker_cpus=1, input_queue_size=5,
                        output_queue_size=100)
    data_iterator = MyDataIterator(0, 100)
    processor = MyProcessor()
    writer = MyWriter()

    manager = TaskManager(
        config=config,
        data_iterator=data_iterator,
        processor=processor,
        writer=writer
    )
    manager.run()


if __name__ == "__main__":
    ray.init(address='auto')
    example()
    ray.shutdown()
