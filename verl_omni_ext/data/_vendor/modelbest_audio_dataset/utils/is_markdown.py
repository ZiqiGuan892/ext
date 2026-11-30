#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 markdown-it-py 的 Markdown 文本检测工具
核心功能：判断文本是否为 Markdown 格式
"""
from __future__ import annotations

from typing import Tuple, Dict, Any

try:
    from markdown_it import MarkdownIt
except ImportError:
    print("请安装 markdown-it-py: pip install markdown-it-py，这是提醒，不会退出程序。")

class MarkdownDetector:
    """基于 markdown-it-py 的 Markdown 格式检测器"""
    
    def __init__(self):
        self.md = MarkdownIt('commonmark', {'typographer': True})
        self.md.enable(['table', 'strikethrough'])
    
    def parse_tokens(self, text: str) -> list:
        return self.md.parse(text)
    
    def analyze_tokens(self, tokens: list) -> Dict[str, Any]:
        """分析 tokens 并提取 Markdown 特征"""
        features = {
            'has_headings': False,
            'has_lists': False,
            'has_code_blocks': False,
            'has_inline_code': False,
            'has_links': False,
            'has_images': False,
            'has_tables': False,
            'has_blockquotes': False,
            'has_emphasis': False,
            'has_hr': False,
            'has_html': False,
            'heading_count': 0,
            'list_count': 0,
            'code_block_count': 0,
            'inline_code_count': 0,
            'link_count': 0,
            'image_count': 0,
            'table_count': 0,
            'blockquote_count': 0,
            'emphasis_count': 0,
            'hr_count': 0,
            'total_tokens': len(tokens),
            'paragraph_count': 0,
        }
        
        def process_token(token):
            token_type = token.type
            
            if token_type.startswith('heading_open'):
                features['has_headings'] = True
                features['heading_count'] += 1
            elif token_type in ['bullet_list_open', 'ordered_list_open']:
                features['has_lists'] = True
                features['list_count'] += 1
            elif token_type in ['code_block', 'fence']:
                features['has_code_blocks'] = True
                features['code_block_count'] += 1
            elif token_type == 'code_inline':
                features['has_inline_code'] = True
                features['inline_code_count'] += 1
            elif token_type == 'link_open':
                features['has_links'] = True
                features['link_count'] += 1
            elif token_type == 'image':
                features['has_images'] = True
                features['image_count'] += 1
            elif token_type == 'table_open':
                features['has_tables'] = True
                features['table_count'] += 1
            elif token_type == 'blockquote_open':
                features['has_blockquotes'] = True
                features['blockquote_count'] += 1
            elif token_type in ['strong_open', 'em_open', 's_open']:
                features['has_emphasis'] = True
                features['emphasis_count'] += 1
            elif token_type == 'hr':
                features['has_hr'] = True
                features['hr_count'] += 1
            elif token_type in ['html_block', 'html_inline']:
                features['has_html'] = True
            elif token_type == 'paragraph_open':
                features['paragraph_count'] += 1
            
            if hasattr(token, 'children') and token.children:
                for child in token.children:
                    process_token(child)
        
        for token in tokens:
            process_token(token)
        
        return features
    
    def apply_rules(self, features: Dict[str, Any]) -> Tuple[bool, str, list]:
        """应用规则判定是否为 Markdown"""
        matched_rules = []
        
        if features['has_headings']:
            matched_rules.append('包含 Markdown 标题')
        if features['has_tables']:
            matched_rules.append('包含 Markdown 表格')
        if features['has_code_blocks']:
            matched_rules.append('包含代码块')
        if features['has_lists']:
            matched_rules.append('包含列表')
        if features['has_blockquotes']:
            matched_rules.append('包含引用块')
        if features['has_images']:
            matched_rules.append('包含图片')
        if features['has_hr']:
            matched_rules.append('包含水平线')
        if features['has_links']:
            matched_rules.append('包含链接')
        if features['has_inline_code']:
            matched_rules.append('包含行内代码')
        if features['has_emphasis']:
            matched_rules.append('包含强调格式（粗体/斜体）')
        
        feature_count = len(matched_rules)
        if feature_count >= 1:
            return True, f"检测到 {feature_count} 个 Markdown 特征", matched_rules
        else:
            return False, "未检测到 Markdown 特征", matched_rules
    
    def is_markdown(self, text: str) -> Tuple[bool, str, Dict[str, Any]]:
        """
        判断文本是否为 Markdown
        
        Returns:
            tuple: (是否为 Markdown, 判定原因, 详细信息)
        """
        if not text or not text.strip():
            return False, "文本为空", {}
        
        tokens = self.parse_tokens(text)
        if not tokens:
            return False, "无法解析文本", {}
        
        features = self.analyze_tokens(tokens)
        is_md, reason, matched_rules = self.apply_rules(features)
        
        details = {
            'features': features,
            'matched_rules': matched_rules,
            'reason': reason
        }
        
        return is_md, reason, details
