"""
通用的评估指标相关工具函数
"""
from __future__ import annotations
import kaldialign


def split_mixed_text(text: str) -> list:
    """将混合文本拆分：中文字符级，英文单词级
    
    用于 WER 计算时正确处理中英文混合文本。
    
    Args:
        text: 输入文本
        
    Returns:
        list: 分割后的 token 列表
    """
    result = []
    current_word = ''
    for char in text:
        is_chinese = '\u4e00' <= char <= '\u9fff'
        if is_chinese:
            if current_word:
                result.append(current_word.lower())
                current_word = ''
            result.append(char)
        else:
            if char.isspace():
                if current_word:
                    result.append(current_word.lower())
                    current_word = ''
            else:
                current_word += char
    if current_word:
        result.append(current_word.lower())
    return result


def calculate_alignment_errors(ref_list: list, hyp_list: list) -> tuple:
    """使用 kaldialign 计算对齐错误（C++实现，性能更优）
    
    Args:
        ref_list: 参考文本的 token 列表
        hyp_list: 假设文本的 token 列表
        
    Returns:
        tuple: (insertions, deletions, substitutions)
    """
    ERR = "*"
    alignment = kaldialign.align(ref_list, hyp_list, ERR)
    
    insertions = deletions = substitutions = 0
    for ref_word, hyp_word in alignment:
        if ref_word == ERR:
            insertions += 1
        elif hyp_word == ERR:
            deletions += 1
        elif ref_word != hyp_word:
            substitutions += 1
    
    return insertions, deletions, substitutions

