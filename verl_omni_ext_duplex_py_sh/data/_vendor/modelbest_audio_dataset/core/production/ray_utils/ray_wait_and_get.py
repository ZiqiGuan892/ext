#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ray_wait_and_get.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-11
创建时间: 21:30:17
描述: 持续的将一些ref wait，发现有done的就get出来，直到所有的都done
维护idx和ref的映射，每次get的时候，根据idx找到对应的ref，然后get

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import time
from typing import List, Any
import ray
from ray import logger
import copy

from modelbest_audio_dataset.core.production.ray_utils.core_ray_wrapper import RayRemote


def wait_and_get(remotes: List[RayRemote]) -> List[Any]:
    results = [None] * len(remotes)  # 预分配结果列表
    remaining_indices = list(range(len(remotes)))  # 跟踪未完成的索引
    remaining_refs = [copy.copy(remote.ref) for remote in remotes]  # 跟踪未完成的引用

    while remaining_refs:
        done, remaining = ray.wait(remaining_refs, num_returns=1)  # 每次等待一个完成
        if done:
            done_ref = done[0]
            ref_index = remaining_refs.index(done_ref)
            done_idx = remaining_indices[ref_index]
            results[done_idx] = ray.get(done_ref)  # 按原始索引存储结果
            print(f"get result idx {done_idx} done, {results[done_idx]}")

            # 使用相同的索引移除对应元素
            remaining_refs.remove(done_ref)
            remaining_indices.pop(ref_index)

        time.sleep(0.1)

    return results


def example():
    def create_remote_with_time_cost(time_cost: float) -> RayRemote:
        def remote_func():
            time.sleep(time_cost)
            return time_cost
        return RayRemote(remote_func, ref=None)

    remotes = [create_remote_with_time_cost(
        3), create_remote_with_time_cost(2), create_remote_with_time_cost(1)]
    results = wait_and_get(remotes)
    print(results)


if __name__ == "__main__":
    example()
