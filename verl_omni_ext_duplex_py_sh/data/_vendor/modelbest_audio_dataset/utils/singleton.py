#!/usr/bin/env python3
# -*- coding: utf-8 -*-
""" 单例模式
文件名: singleton.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-10-26
创建时间: 20:44:58
描述: 单例模式

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import Dict, Type, TypeVar

T = TypeVar('T')


class SingletonMeta(type):
    _instances: Dict[Type[T], T] = {}

    def __call__(cls: Type[T], *args: tuple, **kwargs: dict) -> T:
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


def test_singleton():
    class MyClass(metaclass=SingletonMeta):
        def __init__(self):
            self.value = 42

    instance1 = MyClass()
    instance1.value = 100
    instance2 = MyClass()
    print(instance1.value)  # 输出: 100
    print(instance2.value)  # 输出: 100


def test_singleton_inheritance():
    """
    测试继承单例类后的行为
    """
    class BaseClass(metaclass=SingletonMeta):
        def __init__(self):
            self.base_value = 10

    class DerivedClass(BaseClass):
        def __init__(self):
            super().__init__()
            self.derived_value = 20

    base1 = BaseClass()
    base2 = BaseClass()
    derived1 = DerivedClass()
    derived2 = DerivedClass()

    # 验证基类是单例
    assert base1 is base2
    # 验证派生类是单例
    assert derived1 is derived2
    # 验证基类和派生类是不同的单例
    assert base1 is not derived1

    # 修改值测试
    base1.base_value = 100
    derived1.derived_value = 200

    assert base2.base_value == 100
    assert derived2.derived_value == 200

    print("单例继承测试通过")


if __name__ == '__main__':
    test_singleton()
    test_singleton_inheritance()
