#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: punc.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-05-12
创建时间: 23:07:38
描述: 

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import string
from enum import Enum


class PuncType(str, Enum):
    prefix = "prefix"  # 作为文字的前缀，如 《
    suffix = "suffix"  # 作为文字的后缀，如 》
    adjacent = "adjacent"  # 作为文字的邻接，如 I'm 中的 '
    not_punc = "not_punc"  # 不是标点，通常是字母或数字
    space = "space"  # 空格
    other = "other"  # 其他 未在考虑范围内的字符

    @classmethod
    def analyze(cls, text: str) -> 'PuncType':
        """判断一个字符的标点类型

        Args:
            text (str): 需要分析的单个字符。

        Returns:
            PuncType: 字符的标点类型。
        """
        if not text or len(text) != 1:
            # 如果输入为空或多于一个字符，则认为是other
            return cls.other

        char = text[0]

        if char == ' ':
            return cls.space

        # 定义常见的前缀和后缀标点
        # 使用 Unicode 转义避免字符编码问题（中文引号容易被误解析为三引号）
        prefix_punctuations = {
            '《', '(', '[', '{', '（', '【', '「',
            '\u2018', '\u201C',  # 中文左引号 ' "
        }
        suffix_punctuations = {
            '》', ')', ']', '}', '）', '】', '」',
            '\u2019', '\u201D',  # 中文右引号 ' "
            ',', '.', '!', '?', ';', ':',
            '、', '。', '！', '？', '；', '：', '，',
        }
        adjacent_punctuations = {"'", "-"}

        if char in prefix_punctuations:
            return cls.prefix
        if char in suffix_punctuations:
            return cls.suffix
        if char in adjacent_punctuations:
            return cls.adjacent
        if char.isalnum():  # isalnum() 检查是否所有字符都是字母或数字
            return cls.not_punc

        return cls.other


# 常用中文标点（含全角、CJK、各类引号）
# U+2018-U+201F: 中文引号系列 '' "" ‛ „ ‟
chinese_punc = (
    "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｢｣､、〃"
    "《》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—"
    "\u2018\u2019\u201C\u201D"  # 中文引号 '' ""（必须用转义，避免编辑器误解析）
    "‛„‟…‧﹏."
)
english_punc = string.punctuation
# 中点号（MIDDLE DOT, U+00B7）常用于中文人名间隔
middle_dot = "·"

all_punc = chinese_punc + english_punc + middle_dot


def is_punc(text: str) -> bool:
    """判断一个字符是否是标点符号"""
    return all(char in all_punc for char in text)


def split_punctuation(word: str) -> tuple[str, str, str]:
    """分离单词的前缀标点和后缀标点
    
    将一个单词分解为：(前缀标点, 核心文本, 后缀标点)
    
    Args:
        word: 可能包含标点的单词，如 "timer?" 或 "(example)"
        
    Returns:
        (punc_prefix, core, punc_suffix) 三元组
        
    Examples:
        >>> split_punctuation("timer?")
        ('', 'timer', '?')
        >>> split_punctuation("V.Kriechmayr.")
        ('', 'V.Kriechmayr', '.')
        >>> split_punctuation("(example)")
        ('(', 'example', ')')
        >>> split_punctuation("don't")
        ('', "don't", '')
        >>> split_punctuation("self-driving")
        ('', 'self-driving', '')
        >>> split_punctuation("...really...")
        ('...', 'really', '...')
    """
    if not word:
        return '', '', ''
    
    # 直接定义前缀和后缀字符集（某些字符如 . 和 " 可以同时作为前缀和后缀）
    prefix_chars = {
        '《', '(', '[', '{', '（', '【', '「',  # 左括号类
        '\u2018', '\u201C',  # 中文左引号 ' "
        '"',  # 英文引号
        '…', '.',  # 省略号
    }
    suffix_chars = {
        '》', ')', ']', '}', '）', '】', '」',  # 右括号类
        '\u2019', '\u201D',  # 中文右引号 ' "
        '"',  # 英文引号
        ',', '.', '!', '?', ';', ':',  # 英文标点
        '、', '。', '！', '？', '；', '：', '，',  # 中文标点
        '…',  # 省略号
    }
    # adjacent 字符（单词内部的连接符）不分离
    adjacent_chars = {"'", "-"}
    
    punc_prefix = ''
    punc_suffix = ''
    core = word
    
    # 分离前缀标点
    while core and core[0] in prefix_chars:
        punc_prefix += core[0]
        core = core[1:]
    
    # 分离后缀标点
    # 注意：adjacent 类型（如 ' 和 -）不应该分离，因为它们可能是单词内部的
    # 例如：don't, self-driving
    while core and core[-1] in suffix_chars and core[-1] not in adjacent_chars:
        punc_suffix = core[-1] + punc_suffix
        core = core[:-1]
    
    return punc_prefix, core, punc_suffix
