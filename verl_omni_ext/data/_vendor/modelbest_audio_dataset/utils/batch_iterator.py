#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: batch_iterator.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-03-22
创建时间: 01:37:47
描述: 批量迭代器

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


from typing import List, Iterator, TypeVar

T = TypeVar("T")


def batch_iterator(items: List[T], batch_size: int) -> Iterator[List[T]]:
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def test_batch_iterator() -> None:
    items = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    batch_size = 3
    for batch in batch_iterator(items, batch_size):
        print(batch)


if __name__ == "__main__":
    test_batch_iterator()
