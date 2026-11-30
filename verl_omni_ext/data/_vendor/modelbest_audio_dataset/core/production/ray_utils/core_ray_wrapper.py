#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: core_ray_wrapper.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-07
创建时间: 12:21:08
描述: 对ray进行封装，目的是可以准确的进行类型注释

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations


from typing import Tuple, ParamSpec, Concatenate
from typing import Dict
from dataclasses import dataclass
from ray.util.queue import Queue
from typing import TypeVar, Generic, Callable, Type, List, overload, Any, Optional
import ray
from ray import ObjectRef

# from modelbest_audio_dataset.passage_level_audio_dataset.writer.ray.log import logger
from ray import logger

T = TypeVar('T')
U = TypeVar('U')
U1 = TypeVar('U1')
U2 = TypeVar('U2')
U3 = TypeVar('U3')
U4 = TypeVar('U4')
U5 = TypeVar('U5')
U6 = TypeVar('U6')

P = ParamSpec('P')


class RayRemote(Generic[T]):
    _cached_remote_funcs: Dict[Callable[..., Any], Any] = {}  # 类级别缓存

    @overload
    def __init__(self, func: Callable[[], T], ref: Optional[ObjectRef]):
        ...

    @overload
    def __init__(self, func: Callable[[U], T], ref: Optional[ObjectRef], arg: U):
        ...

    @overload
    def __init__(self, func: Callable[[U1, U2], T], ref: Optional[ObjectRef], arg1: U1, arg2: U2):
        ...

    @overload
    def __init__(self, func: Callable[[U1, U2, U3], T], ref: Optional[ObjectRef], arg1: U1, arg2: U2, arg3: U3):
        ...

    def __init__(self, func: Callable[..., T], ref: Optional[ObjectRef], *args, **kwargs):
        if ref is not None:
            self.obj_ref = ref
        else:
            if func not in self._cached_remote_funcs:
                self._cached_remote_funcs[func] = ray.remote(func)
            self.remote_func = self._cached_remote_funcs[func]
            self.obj_ref = self.remote_func.remote(*args, **kwargs)

    @property
    def ref(self) -> ObjectRef:
        return self.obj_ref

    def get(self) -> T:
        """获取远程调用的结果, 阻塞的"""
        return ray.get(self.obj_ref)


@dataclass
class RayRemoteActorConfig:
    num_cpus: float = 1
    num_gpus: float = 0


class RayRemoteActor(Generic[T]):
    _cached_remote_cls: Dict[Tuple[Type[T], float, float], Any] = {}  # 类级别缓存

    @staticmethod
    def _inject_actor_id_method(cls: Type[T]) -> Type[T]:
        """在运行时注入get_actor_id方法"""
        if not hasattr(cls, 'get_actor_id'):
            def get_actor_id(self) -> str:
                return ray.get_runtime_context().get_actor_id()
            setattr(cls, 'get_actor_id', get_actor_id)
        return cls

    @overload
    def __init__(self, cls: Type[T], init_func: Callable[[T], None], actor_config: Optional[RayRemoteActorConfig] = None):
        ...

    @overload
    def __init__(self, cls: Type[T], init_func: Callable[[T, U1], None], arg1: U1, actor_config: Optional[RayRemoteActorConfig] = None):
        ...

    @overload
    def __init__(self, cls: Type[T], init_func: Callable[[T, U1, U2], None], arg1: U1, arg2: U2, actor_config: Optional[RayRemoteActorConfig] = None):
        ...

    @overload
    def __init__(self, cls: Type[T], init_func: Callable[[T, U1, U2, U3], None], arg1: U1, arg2: U2, arg3: U3, actor_config: Optional[RayRemoteActorConfig] = None):
        ...

    @overload
    def __init__(self, cls: Type[T], init_func: Callable[[T, U1, U2, U3, U4], None], arg1: U1, arg2: U2, arg3: U3, arg4: U4, actor_config: Optional[RayRemoteActorConfig] = None):
        ...

    @overload
    def __init__(self, cls: Type[T], init_func: Callable[[T, U1, U2, U3, U4, U5], None], arg1: U1, arg2: U2, arg3: U3, arg4: U4, arg5: U5, actor_config: Optional[RayRemoteActorConfig] = None):
        ...

    @overload
    def __init__(self, cls: Type[T], init_func: Callable[[T, U1, U2, U3, U4, U5, U6], None], arg1: U1, arg2: U2, arg3: U3, arg4: U4, arg5: U5, arg6: U6, actor_config: Optional[RayRemoteActorConfig] = None):
        ...

    def __init__(self, cls: Type[T], init_func: Callable[..., None], *args, actor_config: Optional[RayRemoteActorConfig] = None, **kwargs):
        if actor_config is None:
            actor_config = RayRemoteActorConfig()

        # 注入get_actor_id方法
        cls = self._inject_actor_id_method(cls)

        # 使用配置作为缓存键
        cache_key = (cls, actor_config.num_cpus, actor_config.num_gpus)
        if cache_key not in self._cached_remote_cls:
            self._cached_remote_cls[cache_key] = ray.remote(
                num_cpus=actor_config.num_cpus,
                num_gpus=actor_config.num_gpus)(cls)

        self.remote_cls = self._cached_remote_cls[cache_key]
        self._actor = self.remote_cls.remote(*args, **kwargs)
        self.cls = cls
        # 通过远程调用获取actor_id
        self._actor_id = ray.get(self._actor.get_actor_id.remote())
        logger.info(
            f"create actor with cls {cls.__name__} and id {self._actor_id}")

    def get(self) -> T:
        """获取actor的实例, 阻塞的"""
        return ray.get(self._actor)

    @property
    def actor_id(self) -> str:
        return self._actor_id

    @overload
    def call_func(self, func: Callable[[T], U]) -> RayRemote[U]:
        ...

    @overload
    def call_func(self, func: Callable[[T, U1], U], arg1: U1) -> RayRemote[U]:
        ...

    @overload
    def call_func(self, func: Callable[[T, U1, U2], U], arg1: U1, arg2: U2) -> RayRemote[U]:
        ...

    @overload
    def call_func(self, func: Callable[[T, U1, U2, U3], U], arg1: U1, arg2: U2, arg3: U3) -> RayRemote[U]:
        ...

    @overload
    def call_func(self, func: Callable[[T, U1, U2, U3, U4], U], arg1: U1, arg2: U2, arg3: U3, arg4: U4) -> RayRemote[U]:
        ...

    def call_func(self, func: Callable[..., U], *args, **kwargs) -> RayRemote[U]:
        # 获取方法名
        method_name = func.__name__ if hasattr(
            func, "__name__") else func.__class__.__name__

        ref: ObjectRef = getattr(
            self._actor, method_name).remote(*args, **kwargs)
        remote = RayRemote(func, ref, *args, **kwargs)
        return remote

    # def __getattr__(self, name: str) -> Any:
    #     """动态代理actor的方法调用"""
    #     # 检查原始类是否有这个方法
    #     if hasattr(self.cls, name):
    #         attr = getattr(self.cls, name)
    #         if callable(attr):
    #             # 如果是方法，返回actor的remote方法
    #             return getattr(self._actor, name).remote
    #     # 如果不是方法或者原始类没有这个属性，尝试从actor获取
    #     return getattr(self._actor, name)


class RayQueue(Generic[T]):
    def __init__(self, maxsize: int = 0):
        self.maxsize = maxsize
        self._queue = Queue(maxsize)

    def put(self, item: T, block: bool = True, timeout: Optional[float] = None) -> None:
        """
        将元素放入队列中
        """
        self._queue.put(item, block=block, timeout=timeout)

    def get(self, block: bool = True, timeout: Optional[float] = None) -> T:
        """
        从队列中获取元素
        """
        return self._queue.get(block=block, timeout=timeout)

    def get_nowait(self) -> T:
        """
        从队列中获取元素，不阻塞
        """
        return self._queue.get_nowait()

    def qsize(self) -> int:
        """
        获取队列当前大小
        """
        return self._queue.size()

    def empty(self) -> bool:
        """
        检查队列是否为空
        """
        return self._queue.empty()

    def full(self) -> bool:
        """
        检查队列是否已满
        """
        return self._queue.full()


def _example_func() -> None:
    def local_func1() -> str:
        return "Hello, Ray!"

    def local_func2(x: int) -> List[int]:
        return [i for i in range(x)]

    # 使用 Ray 类型
    result_ref = RayRemote(local_func1, None)
    result = result_ref.get()  # result 的类型为 str
    print(result)

    result_ref2 = RayRemote(local_func2, None, 10)
    result2 = result_ref2.get()  # result 的类型为 List[int]
    print(result2)


def _example_actor() -> None:
    class MyActor:
        def __init__(self, name: str) -> None:
            self.name = name

        def get_name(self, x: int) -> str:
            return self.name + str(x)

    actor = RayRemoteActor(MyActor, MyActor.__init__, "Alice")
    remote = actor.call_func(MyActor.get_name, 10)  # 返回 "Alice10"
    result = remote.get()
    print(result)
    try:
        actor = RayRemoteActor(MyActor, MyActor.__init__, "Alice", 1)
        # 错误: Argument 1 to "call_func" of "RayRemoteActor" has incompatible type "Callable[[MyActor, str], str]"; expected "Callable[[MyActor, str, int], str]"
        remote = actor.call_func(MyActor.get_name, 10)  # 返回 "Alice10"
        result = remote.get()
        print(result)
    except Exception as e:
        print(e)  # too many positional arguments

    actor2 = RayRemoteActor(MyActor, MyActor.__init__,
                            "Bob", actor_config=RayRemoteActorConfig(num_cpus=2))
    remote2 = actor2.call_func(MyActor.get_name, 1)  # 返回 "Bob10"
    result2 = remote2.get()
    print(result2)

    # error: Argument 1 to "call_func" of "RayRemoteActor" has incompatible type "Callable[[MyActor, str], str]"; expected "Callable[[Any, str], str]"
    remote3 = actor2.call_func(MyActor.get_name, "1")
    result3 = remote3.get()
    print(result3)


def _example_queue() -> None:
    queue = RayQueue[int]()
    queue.put(1)
    item = queue.get()
    print(item)
    queue2 = RayQueue[str](maxsize=10)
    queue2.put("Hello, Ray!")
    item2 = queue2.get()
    print(item2)
    # error: Argument 1 to "put" of "RayQueue" has incompatible type "int"; expected "str"
    queue2.put(1)


if __name__ == '__main__':
    _example_func()
    _example_actor()
    _example_queue()
