#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: tensor.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-02-03
创建时间: 13:25:12
描述: 
python pytorch 写一个函数，用于对拍不同实现的tensor，并print出来。
也就是程序A过程中有一个tensor，程序B过程中有一个tensor。tensor可能很大，形状也不确定，需要随机的选取其中一部分。但是还需要保证A和B选取的是相同的。A和B不能同时运行，只能分别运行，分别print

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations


import torch
import hashlib


def shape_to_seed(shape: tuple) -> int:
    """将Tensor的形状转换为一个固定的随机种子。"""
    shape_str = ','.join(map(str, shape))
    hash_bytes = hashlib.sha256(shape_str.encode()).digest()
    seed = int.from_bytes(hash_bytes[:4], byteorder='big')  # 取前4字节作为种子
    return seed


def sample_tensor(tensor: torch.Tensor, num_samples: int = 100000000, is_print: bool = True, random_seed: int | None = None, print_tag: str = "UnNamed") -> torch.Tensor:
    """
    对输入的Tensor进行随机采样并打印结果。
    将tensor展平后随机采样固定数量的元素。

    参数:
        tensor (torch.Tensor): 要采样的输入Tensor
        num_samples (int): 要采样的元素数量，默认为10
        random_seed (int | None): 随机种子，如果为None，则根据tensor的形状生成一个确定性的随机种子
        is_print (bool): 是否打印采样结果
        print_tag (str): 打印标签，用于区分不同的采样结果
    """
    # 根据形状生成确定性的随机种子
    if random_seed is None:
        seed = shape_to_seed(tensor.shape)
    else:
        seed = random_seed
    torch.manual_seed(seed)

    # 展平tensor
    flattened = tensor.reshape(-1)
    total_elements = flattened.numel()

    # 确保采样数量不超过总元素数量
    num_samples = min(num_samples, total_elements)

    # 随机采样
    indices = torch.randperm(total_elements)[:num_samples]
    sampled_values = flattened[indices]

    # 打印采样结果
    if is_print:
        # 设置打印选项，确保显示所有元素
        torch.set_printoptions(profile="full")
        print(f"[{print_tag}]")
        print(f"[Original Tensor Shape: {tensor.shape}]")
        print(f"Sampled {num_samples} values:")
        print(f"Values: {sampled_values}\n")
        # 恢复默认打印选项
        torch.set_printoptions(profile="default")
    return sampled_values


if __name__ == "__main__":
    import numpy as np
    data = np.arange(100).reshape(10, 10)
    tensor = torch.from_numpy(data)
    sample_tensor(tensor, 200)
    data = np.arange(100).reshape(10, 10)
    tensor = torch.from_numpy(data)
    sample_tensor(tensor, 5)
    data = np.arange(100).reshape(10, 10)
    tensor = torch.from_numpy(data)
    sample_tensor(tensor, 5)
