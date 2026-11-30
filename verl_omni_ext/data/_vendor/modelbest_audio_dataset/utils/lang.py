#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: lang.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-28
创建时间: 21:19:13
描述: 

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

from collections import Counter
import re
from enum import Enum
from typing import List


def is_chinese_char(char: str) -> bool:
    # 获取字符的Unicode编码
    if len(char) != 1:
        raise ValueError(f"char must be a single character, but got {char}")

    codepoint = ord(char)

    # 判断是否在中文字符的Unicode范围内
    if (0x4E00 <= codepoint <= 0x9FA5) or \
       (0x3400 <= codepoint <= 0x4DBF) or \
       (0x20000 <= codepoint <= 0x2A6DF) or \
       (0x2A700 <= codepoint <= 0x2B73F) or \
       (0x2B740 <= codepoint <= 0x2B81F) or \
       (0x2B820 <= codepoint <= 0x2CEAF) or \
       (0x2CEB0 <= codepoint <= 0x2EBEF):
        return True

    return False


def is_contains_chinese(s: str) -> bool:
    for char in s:
        if is_chinese_char(char):
            return True
    return False


def is_contains_english(text: str) -> bool:
    # 使用正则表达式判断是否包含英文字符
    return bool(re.search(r'[a-zA-Z]', text))


def is_contains_jp(text: str) -> bool:
    # 使用正则表达式判断是否包含日文字符
    hiragana_pattern = re.compile(r'[\u3040-\u309F]')  # 平假名
    katakana_pattern = re.compile(r'[\u30A0-\u30FF]')  # 片假名

    return bool(hiragana_pattern.search(text)) or bool(katakana_pattern.search(text))


def is_contains_korean(text: str) -> bool:
    hangul_jamo_pattern = re.compile(r'[\u1100-\u11FF]')  # 韩文音节
    hangul_compatibility_pattern = re.compile(r'[\u3130-\u318F]')  # 兼容音节
    hangul_syllables_pattern = re.compile(r'[\uAC00-\uD7A3]')  # 完整音节

    return bool(hangul_jamo_pattern.search(text)) or bool(hangul_compatibility_pattern.search(text)) or bool(hangul_syllables_pattern.search(text))


def is_contains_russian(text: str) -> bool:
    return bool(re.search(r'[А-Яа-я]', text))


def is_contains_french(text: str) -> bool:
    # 西欧变音拉丁字母（排除 × ÷），补齐法语常见：Œ œ Ÿ
    return bool(re.search(r'[À-ÖØ-öø-ÿ\u0152\u0153\u0178]', text))


class LangType(Enum):
    EN = 'en'
    ZH = 'zh'
    ZH_EN = 'zh_en'
    OTHER = 'other'
    MISSING = 'missing'

    @classmethod
    def merge_lang_types(cls, lang_types: List['LangType']) -> 'LangType':
        if not lang_types:
            return cls.MISSING

        cnt = Counter(lang_types)
        if cnt[LangType.OTHER] > 0:
            return LangType.OTHER
        if cnt[LangType.EN] > 0 and cnt[LangType.ZH] > 0:
            return LangType.ZH_EN
        if cnt[LangType.ZH] > 0:
            return LangType.ZH
        if cnt[LangType.EN] > 0:
            return LangType.EN
        return LangType.MISSING


class DetailedLangType(Enum):
    """细粒度语言类型（内部使用，用于精细过滤）"""
    EN = 'en'
    ZH = 'zh'
    ZH_EN = 'zh_en'
    JA = 'ja'           # 日语
    KO = 'ko'           # 韩语
    OTHER = 'other'     # 其他语言（法语、俄语等）
    MISSING = 'missing'


def detect_lang(text: str) -> LangType:
    """检测文本语言类型（粗粒度，ja/ko 归入 OTHER）"""
    if not text:
        return LangType.MISSING
    if is_contains_jp(text) or is_contains_korean(text) or is_contains_french(text) or is_contains_russian(text):
        return LangType.OTHER
    has_cn = is_contains_chinese(text)
    has_en = is_contains_english(text)
    if has_cn and has_en:
        return LangType.ZH_EN
    elif has_cn:
        return LangType.ZH
    elif has_en:
        return LangType.EN
    else:
        return LangType.OTHER


def detect_lang_detailed(text: str) -> DetailedLangType:
    """检测文本语言类型（细粒度，区分 ja/ko）
    
    内部使用，用于 sft_all_lang 等需要区分日韩的场景。
    """
    if not text:
        return DetailedLangType.MISSING
    
    # 检测日语（平假名/片假名）
    if is_contains_jp(text):
        return DetailedLangType.JA
    
    # 检测韩语
    if is_contains_korean(text):
        return DetailedLangType.KO
    
    # 检测其他语言（法语、俄语等）
    if is_contains_french(text) or is_contains_russian(text):
        return DetailedLangType.OTHER
    
    # 检测中英文
    has_cn = is_contains_chinese(text)
    has_en = is_contains_english(text)
    if has_cn and has_en:
        return DetailedLangType.ZH_EN
    elif has_cn:
        return DetailedLangType.ZH
    elif has_en:
        return DetailedLangType.EN
    else:
        return DetailedLangType.OTHER


def test_lang_type_merge() -> None:
    test_cases = [
        "=missing",
        "missing=missing",
        "other=other",
        "zh=zh",
        "en=en",
        "zh+en=zh_en",
        "zh+other=other",
        "en+other=other",
        "zh+en+other=other",
        "zh+en+other+missing=other",
        "zh+missing=zh",
        "en+missing=en",
        "other+missing=other",
    ]

    for lang_types_str in test_cases:
        input_str, output_str = lang_types_str.split("=")
        input_lang_types = [LangType(lang_type.strip())
                            for lang_type in input_str.split("+") if lang_type.strip()]
        expected = LangType(output_str.strip())
        assert LangType.merge_lang_types(input_lang_types) == expected

    print("test_lang_type_merge passed")


def test_lang_type_detect() -> None:
    all_unicode_chars = [chr(i) for i in range(0x0000, 0x10FFFF + 1)]
    for char in all_unicode_chars:
        if is_contains_russian(char) and not is_contains_chinese(char) and not is_contains_english(char):
            print(char)
    print(ord('H'), ord('Н'))


def get_word_type(text: str) -> str:
    """
    判断一个词的类型
    
    Returns:
        'zh': 中文词
        'en': 英文词
        'punc': 纯标点
        'other': 其他
    """
    if not text:
        return 'other'
    
    has_cn = is_contains_chinese(text)
    has_en = is_contains_english(text)
    
    if has_cn:
        return 'zh'
    elif has_en:
        return 'en'
    elif all(not c.isalnum() for c in text):
        return 'punc'
    else:
        return 'other'


def need_space_between(prev_text: str, curr_text: str) -> bool:
    """
    判断两个词之间是否需要空格
    
    规则：
    - 中文 + 中文 → 不需要
    - 英文 + 英文 → 需要
    - 中文 + 英文 → 需要（中英交界）
    - 英文 + 中文 → 需要（英中交界）
    - 标点相关 → 不需要（标点会紧跟前词或后词）
    """
    if not prev_text or not curr_text:
        return False
    
    prev_type = get_word_type(prev_text)
    curr_type = get_word_type(curr_text)
    
    # 标点不加空格
    if prev_type == 'punc' or curr_type == 'punc':
        return False
    
    # 中文 + 中文：不加空格
    if prev_type == 'zh' and curr_type == 'zh':
        return False
    
    # 英文 + 英文：加空格
    if prev_type == 'en' and curr_type == 'en':
        return True
    
    # 中英交界：加空格
    if (prev_type == 'zh' and curr_type == 'en') or \
       (prev_type == 'en' and curr_type == 'zh'):
        return True
    
    # 其他情况：英文相关加空格，中文相关不加
    if prev_type == 'en' or curr_type == 'en':
        return True
    
    return False


def join_words_smart(words: List[str]) -> str:
    """
    智能拼接词列表，根据语种自动决定是否加空格
    
    Args:
        words: 词列表（每个词可能包含前缀标点和后缀标点）
    
    Returns:
        拼接后的字符串
        
    Examples:
        >>> join_words_smart(["Hello", "world"])
        'Hello world'
        >>> join_words_smart(["你好", "世界"])
        '你好世界'
        >>> join_words_smart(["Hello,", "你好", "world"])
        'Hello, 你好 world'
    """
    if not words:
        return ""
    
    result = [words[0]]
    for i in range(1, len(words)):
        prev_word = words[i - 1]
        curr_word = words[i]
        
        # 检查前一个词的结尾和当前词的开头
        # 提取前词的实际文本（去掉后缀标点）
        prev_text = prev_word.rstrip('.,!?;:，。！？；：、）】》"\'')
        # 提取当前词的实际文本（去掉前缀标点）
        curr_text = curr_word.lstrip('（【《"\'')
        
        if need_space_between(prev_text, curr_text):
            result.append(' ')
        
        result.append(curr_word)
    
    return ''.join(result)


if __name__ == '__main__':
    test_lang_type_merge()
    
    # 测试 join_words_smart
    print("\n测试 join_words_smart:")
    test_cases = [
        (["Hello", "world"], "Hello world"),
        (["你好", "世界"], "你好世界"),
        (["Hello,", "你好"], "Hello, 你好"),
        (["你好,", "world"], "你好, world"),
        (["I", "love", "你"], "I love 你"),
        (["我", "love", "you"], "我 love you"),
    ]
    for words, expected in test_cases:
        result = join_words_smart(words)
        status = "✅" if result == expected else "❌"
        print(f"  {status} {words} -> '{result}' (expected: '{expected}')")
