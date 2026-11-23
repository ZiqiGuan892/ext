#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: zip_mbtable_partition_iterator.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-03-25
创建时间: 13:09:08
描述: 将多个相同总数的配对的 MbTablePartition 对象进行 zip 式的迭代，每次迭代返回一个列表，列表中每个元素为对应分区迭代器返回的元素

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


from modelbest_sdk.file_format.mbtable_partition import MbTablePartition
from modelbest_sdk.file_format.mbtable_partition import MbTablePartitionIterator
from typing import List, Optional, Union


class ZipMbTablePartitionIterator:
    """
    将多个相同总数的配对的 MbTablePartition 对象进行 zip 式的迭代，每次迭代返回一个列表，列表中每个元素为对应分区迭代器返回的元素
    """

    def __init__(self, partitions: List[MbTablePartition], start_index: int = 0, max_iterations: Optional[int] = None):
        """
        Args:
            partitions: 需要合并的 MbTablePartition 对象列表
            start_index: 开始索引
            max_iterations: 最大迭代次数
        """
        total_count_dict = {
            partition.partition_path: partition.get_total_count() for partition in partitions}
        if len(set(total_count_dict.values())) != 1:
            raise ValueError(f"所有分区对象的总数必须相同, 当前分区对象总数为: {total_count_dict}")

        self.partitions = partitions
        self.start_index = start_index
        self.max_iterations = max_iterations
        self.current_iteration_count = 0

        # 在初始化时就创建迭代器对象
        self.iterators: List[MbTablePartitionIterator] = [
            MbTablePartitionIterator(
                partition, self.start_index, self.max_iterations)
            for partition in self.partitions
        ]

    def __iter__(self):
        return self

    def __next__(self) -> List[bytes]:
        if self.max_iterations is not None and self.current_iteration_count >= self.max_iterations:
            raise StopIteration

        try:
            # 从所有迭代器获取数据
            results = []
            for iterator in self.iterators:
                record = next(iterator)
                results.append(record)

            self.current_iteration_count += 1
            return results
        except StopIteration:
            raise StopIteration
        except Exception as e:
            raise RuntimeError(f"迭代数据时出错: {e}")

    def __enter__(self):
        # 只负责调用各个迭代器的 __enter__ 方法
        for iterator in self.iterators:
            iterator.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 退出上下文时关闭所有迭代器
        for iterator in self.iterators:
            iterator.__exit__(exc_type, exc_val, exc_tb)
        # 不清空迭代器列表，以便可以重新进入上下文


def test() -> None:
    from modelbest_sdk.file_format.mbtable_builder import MbTableBuilder
    from modelbest_sdk.dataset.thrift_wrapper.base_doc import MmDocSeq, MmDoc, DocType
    builder = MbTableBuilder(
        '.tmp/test_zip_mbtable_partition_iterator/src1/part-1')
    for i in range(10):
        bytes_data = bytes(i)
        builder.write(bytes_data)
    builder.flush()

    builder = MbTableBuilder(
        '.tmp/test_zip_mbtable_partition_iterator/src2/part-1')
    for i in range(10):
        bytes_data = bytes(i)
        builder.write(bytes_data)
    builder.flush()

    zip_iterator = ZipMbTablePartitionIterator([
        MbTablePartition('.tmp/test_zip_mbtable_partition_iterator/src1'),
        MbTablePartition('.tmp/test_zip_mbtable_partition_iterator/src2')
    ], start_index=0, max_iterations=None)
    with zip_iterator:
        for i, record_list in enumerate(zip_iterator):
            assert record_list[0] == record_list[1]
            assert record_list[0] == bytes(i)

    print('测试通过')


if __name__ == '__main__':
    test()
