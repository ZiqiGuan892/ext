#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: tokenizer_util.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-01-23
创建时间: 15:28:58
描述: 

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

from typing import List, Tuple, Dict, Any
from transformers import LlamaTokenizerFast


def decode_with_unk(codes: List[int], unk_info: List[Dict[str, Any]], tokenizer: LlamaTokenizerFast) -> str:
    parts: List[str] = []

    curr_part: List[int] = []
    for c in codes:
        if c < 0:
            parts.append(tokenizer.decode([0] + curr_part)[3:])
            parts.append(unk_info[-c - 1]["text"])
            curr_part = []
        else:
            curr_part.append(c)
    if len(curr_part) > 0:
        parts.append(tokenizer.decode([0] + curr_part)[3:])
    return "".join(parts)


def align_cpm_tokenizer(
        orig_text: str,
        align_result: List[Tuple[int, int]],
        whisper_tokenizer: LlamaTokenizerFast,
        cpm_tokenizer: LlamaTokenizerFast,
        unk_info: List[Dict[str, Any]],
) -> List[Tuple[int, int]]:
    src_token_pos: List[Tuple[int, int]] = [(i, t) for t, i in align_result]

    tgt_token: List[int] = cpm_tokenizer.encode(
        orig_text, add_special_tokens=False)
    assert cpm_tokenizer.decode(tgt_token) == orig_text, RuntimeError(
        "Error: bad cpm tokenizer '{}'".format(orig_text))
    assert decode_with_unk([t for _, t in src_token_pos], unk_info, whisper_tokenizer) == orig_text, RuntimeError(
        "Error: bad whisper tokenizer '{}'".format(orig_text))

    src_pos = 0
    src_length = 0
    tgt_length = 0
    last_pos = 0
    bpe_tokens: List[int] = []

    tgt_token_pos: List[Tuple[int, int]] = []
    for i, t in enumerate(tgt_token):
        tmp_text = cpm_tokenizer.decode(tgt_token[:i + 1])
        bpe_tokens.append(t)

        if orig_text.startswith(tmp_text):
            while tgt_length >= src_length:
                assert src_pos < len(src_token_pos), RuntimeError(
                    "Error: {}".format(tmp_text))
                last_pos = src_token_pos[src_pos][0]
                src_pos += 1
                tmp_src_text = decode_with_unk(
                    [t for _, t in src_token_pos[:src_pos]],
                    unk_info,
                    whisper_tokenizer
                )
                if orig_text.startswith(tmp_src_text):
                    src_length = len(tmp_src_text)
            for bpe_t in bpe_tokens:
                tgt_token_pos.append((last_pos, bpe_t))
            bpe_tokens = []

            tgt_length = len(tmp_text)

    pulled_pos: List[Tuple[int, int]] = []
    for p, t in reversed(tgt_token_pos):
        this_pos = p
        if len(pulled_pos) > 0:
            this_pos = min(pulled_pos[-1][1] - 1, this_pos)
        pulled_pos.append((t, this_pos))
    pulled_pos = list(reversed(pulled_pos))

    if pulled_pos[0][1] < 0:
        for i in range(len(pulled_pos)):
            t, p = pulled_pos[i]
            if i == 0:
                p = max(0, p)
            else:
                p = max(pulled_pos[i - 1][1] + 1, p)
            pulled_pos[i] = (t, p)

    return pulled_pos


def get_clean_tokens(codes: List[int], orig_text: str, tokenizer: LlamaTokenizerFast) -> List[int]:
    clean_tokens = [t for t in codes if t != 0]
    return clean_tokens


def cleanup_unk_token(codes: List[int], orig_text: str, tokenizer: LlamaTokenizerFast) -> Tuple[List[int], List[Dict[str, Any]]]:
    clean_tokens = [t for t in codes if t != 0]
    clean_text = tokenizer.decode(clean_tokens)

    p = 0
    unk_piece: str = ""
    all_unk_parts: List[str] = []
    for i in range(len(orig_text)):
        if orig_text[i] == clean_text[p]:
            p += 1
            if len(unk_piece) > 0:
                all_unk_parts.append(unk_piece)
                unk_piece = ""
        else:
            unk_piece += orig_text[i]

    if len(unk_piece) > 0:
        all_unk_parts.append(unk_piece)

    unk_token_pos: List[int] = [i for i, t in enumerate(codes) if t == 0]

    assert len(unk_token_pos) == len(
        all_unk_parts), "Unexpected unk in data `{}`".format(repr(orig_text))

    unk_info: List[Dict[str, Any]] = []
    for i in range(len(unk_token_pos)):
        unk_info.append({
            "pos": unk_token_pos[i] - i,
            "text": all_unk_parts[i]
        })
    return clean_tokens, unk_info
