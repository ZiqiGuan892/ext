#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: dup_text.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-10-30
创建时间: 12:15:23
描述: 文本filter，检查是否有重复幻觉文本

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations


from collections import Counter


def calculate_kgram_frequencies(s, k):
    kgrams = [s[i:i+k] for i in range(len(s) - k + 1)]
    return Counter(kgrams)


def calculate_coverage(s, kgram):
    k = len(kgram)
    count = 0
    i = 0
    while i <= len(s) - k:
        if s[i:i+k] == kgram:
            count += 1
            i += k
        else:
            i += 1
    if count <= 2:
        # not dup if only dup 1 times
        count = 0
    return count * k / len(s)


def is_string_dirty(s: str) -> bool:
    if len(s) < 10:
        return False
    max_gram = min(len(s), 10)
    for k in range(1, max_gram):
        kgram_frequencies = calculate_kgram_frequencies(s, k)
        top_kgram, _ = kgram_frequencies.most_common(1)[0]
        coverage = calculate_coverage(s, top_kgram)
        if coverage > 0.5:
            return True
    return False


if __name__ == "__main__":
    # 示例字符串
    strings = [
        "ababababab",
        "abcdefghij",
        "aaaabbbbcccc",
        "abcdabcdabcdabcd",
        "为什么不能够啊锕锕锕锕锕锕锕锕锕锕锕锕锕",
        "G G G G G G G g per ad ad ad adертв g ad ad ad ad ad ad ad ad ad ad d ",
        "对？对？对？对？对？对？对？对？",
        "说﹑别走﹑咱们吓他们去﹑想玩个突然袭击﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对﹑对",
        "武侠庄的这个怎么说是武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武侠庄的武",
        "哇这么厉害她是我校友她是北宫大的哦不是说嫁男不嫁北宫男娶女不娶传媒女哦我没感伤但是北宫大就是挺厉害的就这样哪方面厉害就各方面都厉害吹牛逼比较厉害不就是下一位下一位她这个写的名字是请匿名大家可以猜一猜",
        "1到2月10号",
        "2月9号﹚- 1到2月10号﹚- 2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月10号﹚- 1到2月",
        "我觉得现在很多人都有这样的想法对不对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对对你给我多少钱﹚我干多少工作﹚对",
        "mememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememememe",
        "但為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何你會剪一個為何",
        "如果你不喜欢看书籍那你就不配看漫画了- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊- 好啊",
        "金饼﹖- 对金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金饼﹖- 金�",
    ]

    # 检查每个字符串是否被标记弃用
    for s in strings:
        if is_string_dirty(s):
            print(f"String '{s}' is marked as dirty.")
        else:
            print(f"String '{s}' is clean.")
