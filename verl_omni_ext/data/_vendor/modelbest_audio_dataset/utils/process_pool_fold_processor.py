#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: process_pool_fold_processor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-20
创建时间: 17:33:06
描述: 传入任意任务函数，设置num_workers, 将任务划分为worker数量的fold，使用ProcessPoolExecutor并行处理，最后合并，原顺序返回

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Any, TypeVar, Callable
import tqdm
import time
from concurrent.futures import ProcessPoolExecutor, Future

TInput = TypeVar("TInput")
TOutput = TypeVar("TOutput")


def _worker_process_func(process_func: Callable[[TInput], TOutput], inputs: List[TInput], fold: int) -> List[TOutput]:
    print(f"Worker {fold} start")
    t = time.time()
    results = [process_func(input) for input in tqdm.tqdm(inputs)]
    print(f"Worker {fold} end, time: {time.time() - t}")
    return results


def process_pool_fold_processor(process_func: Callable[[TInput], TOutput], input_data_list: List[TInput], num_workers: int = 32) -> List[TOutput]:
    """
    传入任意任务函数，设置num_workers, 将任务划分为worker数量的fold，使用ProcessPoolExecutor并行处理，最后合并，原顺序返回
    :param process_func: 任务函数
    :param inputs: 任务函数的输入
    :param num_workers: worker数量
    :return: 任务函数的输出
    """
    total_num = len(input_data_list)
    fold_size = total_num // num_workers
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures: List[Future] = []
        for fold in range(num_workers):
            start_idx = fold * fold_size
            end_idx = (fold + 1) * \
                fold_size if fold != num_workers - 1 else total_num
            fold_data_list = input_data_list[start_idx:end_idx]
            future = executor.submit(
                _worker_process_func, process_func, fold_data_list, fold)
            futures.append(future)

        results: List[TOutput] = []
        for future in futures:
            results.extend(future.result())
        if not len(results) == total_num:
            raise ValueError(
                f"Results length {len(results)} not equal to total_num {total_num}")

    return results


def _test_func(x: int) -> int:
    time.sleep(1)
    return x


if __name__ == '__main__':
    import time

    input_data_list = list(range(100))
    num_workers = 10
    results = process_pool_fold_processor(
        _test_func, input_data_list, num_workers)
    print(results)
    print(len(results))
