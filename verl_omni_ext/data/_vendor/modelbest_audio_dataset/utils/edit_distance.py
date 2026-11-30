#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: edit_distance.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-11
创建时间: 17:47:37
描述: 

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List


def edit_distance(array1: list, array2: list) -> int:
    """两个序列的编辑距离，插入、删除、替换的最小次数。每项字符串完全相同才视为相等"""
    len1 = len(array1)
    len2 = len(array2)
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            if array1[i - 1] == array2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j - 1], dp[i - 1]
                               [j], dp[i][j - 1]) + 1
    return dp[len1][len2]


def wer(reference: list, hypo: list) -> float:
    """计算word error rate"""
    dist = edit_distance(reference, hypo)
    return dist / len(reference)


if __name__ == "__main__":
    array1 = ["a", "b", "c", "d"]
    array2 = ["a", "b", "c", "e"]
    print(edit_distance(array1, array2))  # 1

    array1 = ["a", "b", "c", "d"]
    array2 = ["a", "b", "c", "d"]
    print(edit_distance(array1, array2))  # 0

    array1 = ["a", "b", "c", "d"]
    array2 = ["a", "b", "c"]
    print(edit_distance(array1, array2))  # 1

    array1 = ["a", "c", "d"]
    array2 = ["a", "b", "c", "d", "e"]
    print(edit_distance(array1, array2))  # 2
