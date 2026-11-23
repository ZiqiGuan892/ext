#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: text_norm.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-11-20
创建时间: 18:53:10
描述:

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations


import opencc
from modelbest_audio_dataset.utils.chinese import is_contains_chinese, is_chinese_char
from modelbest_audio_dataset.utils.lang import is_contains_english, is_contains_jp, is_contains_korean, is_contains_french, LangType, detect_lang


def replace_special_if_giga(text: str, dataset_name: str) -> str:
    # https://github.com/SpeechColab/GigaSpeech
    if 'GigaSpeech' not in dataset_name:
        return text
    drop_tags = ['<SIL>', '<MUSIC>', '<NOISE>', '<OTHER>']
    if text in drop_tags:
        return ''

    mapping = {
        ' <COMMA>': ',',
        ' <PERIOD>': '.',
        ' <QUESTIONMARK>': '?',
        ' <EXCLAMATIONPOINT>': '!',
        '<COMMA>': ',',
        '<PERIOD>': '.',
        '<QUESTIONMARK>': '?',
        '<EXCLAMATIONPOINT>': '!',
    }

    for special, normal in mapping.items():
        text = text.replace(special, normal)

    text = text.lower()
    return text


EN_TO_ZH_PUNCTUATION_REPLACEMENT = [
    ('.', '。'),
    (',', '，'),
    ('?', '？'),
    ('!', '！'),
    (';', '；'),
    (':', '：'),
]

ZH_TO_EN_PUNCTUATION_REPLACEMENT = [
    ('。', '.'),
    ('，', ','),
    ('？', '?'),
    ('！', '!'),
    ('；', ';'),
    ('：', ':'),
    ('“', '"'),
    ('”', '"'),
    ('‘', "'"),
    ('’', "'"),
]


def convert_cn_to_simplified(text: str) -> str:
    # 创建 OpenCC 转换器
    converter = opencc.OpenCC('t2s')  # 繁体到简体
    # 进行转换
    simplified_text = converter.convert(text)
    return simplified_text


def text_norm(text: str, dataset_name: str) -> str:
    text = replace_special_if_giga(text, dataset_name)
    lang = detect_lang(text)
    if lang in [LangType.ZH, LangType.ZH_EN]:
        text = convert_cn_to_simplified(text)

    if not 'tts_liu_all' in dataset_name:
        if lang in [LangType.ZH, LangType.ZH_EN]:
            for en_punc, zh_punc in EN_TO_ZH_PUNCTUATION_REPLACEMENT:
                text = text.replace(en_punc, zh_punc)
        elif lang == LangType.EN:
            for zh_punc, en_punc in ZH_TO_EN_PUNCTUATION_REPLACEMENT:
                text = text.replace(zh_punc, en_punc)

    # 将whisper产出的英文的第一个空格去除
    text = text.strip()

    return text


def add_space_before_and_after_digit(text: str) -> str:
    result = ''
    for char in text:
        if char.isdigit():
            result += f' {char} '
        else:
            result += char
    return result


def add_space_before_and_after_chinese(text: str) -> str:
    # 在中文前后添加空格
    result = ''
    for char in text:
        if is_chinese_char(char):
            result += f' {char} '
        else:
            result += char
    return result


def num_words_for_normed_text(text: str) -> int:
    # only support en, zh, zh_en
    lang = detect_lang(text)
    if lang == LangType.EN:
        words = [word for word in text.split(' ') if is_contains_english(word)]
        return len(words)
    elif lang == LangType.ZH:
        words = [word for word in text if is_contains_chinese(word)]
        return len(words)
    elif lang == LangType.ZH_EN:
        # 在中文前后添加空格
        text = add_space_before_and_after_chinese(text)
        words = [word for word in text.split(' ') if is_contains_chinese(
            word) or is_contains_english(word)]
        return len(words)

    else:
        raise ValueError(f"unsupported lang type: {lang}")


def concat_text(text1: str, text2: str) -> str:
    if not text1:
        return text2
    if not text2:
        return text1
    if is_chinese_char(text1[-1]) and is_chinese_char(text2[0]):
        return text1 + '，' + text2
    if is_contains_english(text1[-1]) and is_contains_english(text2[0]):
        return text1 + ' ' + text2
    return text1 + text2


def concat_texts(texts: list[str]) -> str:
    text = ''
    for t in texts:
        text = concat_text(text, t)
    return text


if __name__ == '__main__':
    print(num_words_for_normed_text('你好，hello world!'))
    print(num_words_for_normed_text('你好，!'))
    print(num_words_for_normed_text(' hello world!'))
    print(replace_special_if_giga('I <COMMA> like Beijing <PERIOD>', 'GigaSpeech'))
