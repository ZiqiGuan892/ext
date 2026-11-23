#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: pinyin.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-14
创建时间: 23:43:39
描述:

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from typing import List
from pypinyin import pinyin, Style

# 定义声母和韵母列表
initials = ['b', 'p', 'm', 'f', 'd', 't', 'n', 'l',
            'g', 'k', 'h', 'j', 'q', 'x', 'y', 'w',
            'zh', 'ch', 'sh', 'r', 'z', 'c', 's', '']

finals = ['a', 'o', 'e', 'i', 'u', 'v',
          'ai', 'ei', 'ui',
          'ao', 'ou', 'iu',
          'ie', 'ue', 've',
          'er',
          'an', 'en', 'in', 'un', 'vn',
          'ang', 'eng', 'ing', 'ong',
          'ia', 'ian', 'iang', 'iao', 'iong', 'ua', 'uai', 'uan', 'uang', 'uo']

independents = ['n', 'ng', 'm']

# 生成所有可能的拼音组合
ALL_POSSIBLE_PINYIN_TONE3 = [
    f"{initial}{final}{tone}" for initial in initials for final in finals for tone in ['', '1', '2', '3', '4']
    if not (initial in ['j', 'q', 'x', 'y'] and final in ["v", "vn", 've'])]
ALL_POSSIBLE_PINYIN_TONE3 += [
    f"{independent}{tone}" for independent in independents for tone in ['', '1', '2', '3', '4']]


def get_chinese_pinyin(s: str, heteronym: bool = False) -> List[List[str]]:
    """获取中文的拼音,分析时会考虑词组的发音
    非汉字字符会被切分作为一项返回
    :param s: 中文字符
    :param heteronym: 是否启用多音字, 默认为False; 如果为True, 则返回多音字的所有拼音
    :return: 拼音列表
    """
    result: List[List[str]] = pinyin(s, style=Style.TONE3, heteronym=heteronym)

    if any([len(item) == 0 for item in result]):
        raise ValueError(f"Cannot get pinyin for {s}")
    return result
