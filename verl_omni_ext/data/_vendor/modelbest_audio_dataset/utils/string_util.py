#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: string_util.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-05-12
创建时间: 13:01:33
描述: 字符串处理相关的工具函数，例如忽略特定字符进行前缀匹配。

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import unittest
import time

# --- 测试用例数据 ---
# 这些测试用例主要基于忽略空格 ' ' 设计
# 在调用测试时，会显式传入 special_chars=' '
TEST_AND_BENCHMARK_CASES_SPACE = [
    # s, prefix, expected_result (True for startswith, index for match)
    # 基础测试 (startswith=True, match=expected_index)
    ("ab cd ef", "ab cd", True, 5),      # "abcdef" vs "abcd"
    ("ab cd ef", "abcd", True, 5),       # "abcdef" vs "abcd"
    ("  ab cd ef", "ab cd", True, 7),  # "abcdef" vs "abcd" -> s[:7]="  ab cd"
    ("ab   cd ef", "ab cd", True, 7),  # "abcdef" vs "abcd" -> s[:7]="ab   cd"
    ("ab cd   ef", "ab cd", True, 5),  # "abcdef" vs "abcd" -> s[:5]="ab cd"
    ("ab cd", "ab cd", True, 5),         # "abcd" vs "abcd"
    ("abcd", "abcd", True, 4),           # "abcd" vs "abcd"
    ("ab cd", "abcd", True, 5),          # "abcd" vs "abcd"
    ("abcd", "ab cd", True, 4),          # "abcd" vs "abcd"
    # "abcd" vs "abcd" -> s[:8]=" a b c d "
    (" a b c d ", "abcd", True, 8),
    (" a b c d ", "a b c d", True, 8),  # "abcd" vs "abcd" -> s[:8]=" a b c d "

    # 预期为 False / -1 的情况
    ("ab cd ef", "ab ce", False, -1),     # "abcdef" vs "abce"
    ("ab", "ab c", False, -1),            # "ab" vs "abc"
    ("ab c", "ab cd", False, -1),         # "abc" vs "abcd"
    ("ax cd", "ab cd", False, -1),        # "axcd" vs "abcd"
    ("ax cd", "abcd", False, -1),         # "axcd" vs "abcd"
    ("ab cd ef", "ab cd efg", False, -1),  # "abcdef" vs "abcdefg"
    ("ab cd ef", "abcdefg", False, -1),   # "abcdef" vs "abcdefg"
    # "abcdef" vs "abcde" -> s[:6]="ab cd e"
    ("ab cd ef", "ab cde", True, 7),

    # 空 prefix / 特殊字符 only prefix (startswith=True, match=0)
    ("abc", "", True, 0),
    ("  abc", "", True, 0),
    ("", "", True, 0),
    ("   ", "", True, 0),
    ("abc", " ", True, 0),
    ("  abc", "  ", True, 0),
    ("  abc", "   ", True, 0),
    ("a bc", " ", True, 0),

    # 空字符串 s (非空 prefix)
    ("", "a", False, -1),
    (" ", "a", False, -1),

    # s 和 prefix 都是特殊字符
    (" ", " ", True, 0),
    ("  ", " ", True, 0),
    (" ", "  ", True, 0),

    # 更多边界情况
    ("a", "a", True, 1),
    ("a", "b", False, -1),
    (" a", "a", True, 2),  # s[:2]=" a"
    ("a ", "a", True, 1),  # s[:1]="a"
    ("  a  ", "a", True, 3),  # s[:3]="  a"
    # "ab_cd" vs "abcd" (assuming '_' is not special)
    ("ab_cd", "ab cd", False, -1),
    ("ab cd", "abcd", True, 5),  # s[:5]="ab cd"

    # s 比 prefix 短 (非特殊字符比较)
    ("ab", "abc", False, -1),
    ("a b", "a b c", False, -1),
    ("a ", "a b", False, -1),

    # 包含其他非空格字符
    ("a-b c", "a-b c", True, 5),  # "a-bc" vs "a-bc"
    ("a-b c", "a-bc", True, 5),  # "a-bc" vs "a-bc"
    ("a-b c", "a b c", False, -1),  # "a-bc" vs "abc"
    ("a c", "abc", False, -1),  # "ac" vs "abc"
]

TEST_AND_BENCHMARK_CASES_SPACE = [
    (s + 'xxxxx ' * 100, prefix, expected_bool, expected_idx)
    for s, prefix, expected_bool, expected_idx in TEST_AND_BENCHMARK_CASES_SPACE
]

# --- 函数实现 ---


def startswith_ignore_special_chars(
    s: str, prefix: str, special_chars: str
) -> bool:
    """判断字符串 `s` 是否以 `prefix` 开头，比较时忽略两者中所有在 `special_chars` 中的字符。

    Args:
        s (str): 要检查的字符串。
        prefix (str): 要匹配的前缀。
        special_chars (str): 包含所有应在比较时忽略的特殊字符的字符串，例如 " .-"。

    Returns:
        bool: 如果 `s` (忽略特殊字符后) 以 `prefix` (忽略特殊字符后) 开头，则返回 `True`。
    """
    s_ptr = 0
    p_ptr = 0
    len_s = len(s)
    len_p = len(prefix)
    special_set = set(special_chars)  # 使用 set 以提高查找效率

    while True:
        # 跳过 s 中的特殊字符
        while s_ptr < len_s and s[s_ptr] in special_set:
            s_ptr += 1

        # 跳过 prefix 中的特殊字符
        while p_ptr < len_p and prefix[p_ptr] in special_set:
            p_ptr += 1

        # 如果 prefix 耗尽 (所有非特殊字符都已匹配)
        if p_ptr == len_p:
            return True

        # 如果 s 耗尽但 prefix 未耗尽 (意味着 prefix 有剩余的非特殊字符)
        if s_ptr == len_s:
            return False

        # 比较当前的非特殊字符
        if s[s_ptr] != prefix[p_ptr]:
            return False

        # 字符匹配，两者都前进
        s_ptr += 1
        p_ptr += 1


def startswith_ignore_special_chars_benchmark(
    s: str, prefix: str, special_chars: str
) -> bool:
    """startswith_ignore_special_chars 的基准实现。
    使用 translate 方法移除特殊字符后进行比较。
    """
    # 构建 translate 使用的删除映射
    # 创建一个包含所有特殊字符 ASCII 码的字典，值为 None
    translation_table = str.maketrans("", "", special_chars)

    s_cleaned = s.translate(translation_table)
    prefix_cleaned = prefix.translate(translation_table)
    return s_cleaned.startswith(prefix_cleaned)


def match_prefix_ignore_special_chars(
    s: str, prefix: str, special_chars: str
) -> int:
    """在忽略 s 和 prefix 中所有 `special_chars` 内字符的条件下，查找 prefix 在 s 中的匹配。

    如果匹配成功，返回 s 中匹配部分的结束索引 k，使得 s[:k] (忽略特殊字符后) 等于 prefix (忽略特殊字符后)。
    如果 prefix 为空或仅由 `special_chars` 中的字符组成，则返回 0。
    如果不匹配，则返回 -1。
    """
    s_ptr = 0  # Current position in s
    p_ptr = 0  # Current position in prefix
    len_s = len(s)
    len_p = len(prefix)
    special_set = set(special_chars)  # 使用 set 以提高查找效率

    # s_match_raw_end_ptr 跟踪原始字符串 's' 中匹配部分的结束位置。
    # 当 's' 中的一个字符被消耗时（无论是用于匹配还是被跳过），它都会更新。
    s_match_raw_end_ptr = 0

    # 首先处理有效的空前缀。
    is_prefix_all_special = True
    for char_idx in range(len_p):
        if prefix[char_idx] not in special_set:
            is_prefix_all_special = False
            break

    if is_prefix_all_special:
        return 0  # 如果 prefix 有效为空，它在 s 的索引 0 处匹配。

    # 主要匹配逻辑
    while s_ptr < len_s and p_ptr < len_p:
        # 阶段 1: 在 prefix 中跳过特殊字符。
        if prefix[p_ptr] in special_set:
            p_ptr += 1
            continue

        # 此时，prefix[p_ptr] 是一个非特殊字符。
        # 阶段 2: 在 s 中跳过特殊字符。
        if s[s_ptr] in special_set:
            s_ptr += 1
            # 每当 s 中的字符被消耗时更新原始结束指针
            s_match_raw_end_ptr = s_ptr
            continue

        # 此时，s[s_ptr] 和 prefix[p_ptr] 都是非特殊字符。
        # 阶段 3: 比较非特殊字符。
        if s[s_ptr] == prefix[p_ptr]:
            s_ptr += 1
            p_ptr += 1
            # 每当 s 中的字符被消耗时更新原始结束指针
            s_match_raw_end_ptr = s_ptr
        else:
            return -1  # 非特殊字符不匹配

    # 主循环后，检查 prefix 的剩余部分是否都是特殊字符。
    while p_ptr < len_p and prefix[p_ptr] in special_set:
        p_ptr += 1

    if p_ptr == len_p:  # prefix 的所有非特殊字符都已匹配
        return s_match_raw_end_ptr
    else:  # s 已耗尽，但 prefix 仍有剩余的非特殊字符
        return -1


# --- 单元测试 ---

class TestStringUtil(unittest.TestCase):
    def test_startswith_ignoring_special_chars_consistency(self):
        """测试 startswith_ignore_special_chars 和 benchmark 版本的一致性，主要使用空格作为特殊字符。"""
        special_chars_to_test = ' '
        for s, prefix, expected_bool, _ in TEST_AND_BENCHMARK_CASES_SPACE:
            with self.subTest(s=s, prefix=prefix, special=special_chars_to_test, expected=expected_bool):
                result_impl = startswith_ignore_special_chars(
                    s, prefix, special_chars_to_test)
                result_bench = startswith_ignore_special_chars_benchmark(
                    s, prefix, special_chars_to_test)

                self.assertEqual(result_impl, expected_bool,
                                 f"startswith_ignore_special_chars failed for space.")
                self.assertEqual(result_bench, expected_bool,
                                 f"startswith_ignore_special_chars_benchmark failed for space.")
                self.assertEqual(result_impl, result_bench,
                                 f"Implementation mismatch for space.")

        # 添加一些使用不同特殊字符的测试
        special_chars_dots_hyphens = '.-'
        self.assertTrue(startswith_ignore_special_chars(
            "ab-cd.ef", "ab.cd-", special_chars_dots_hyphens))  # "abcdef" vs "abcd"
        self.assertTrue(startswith_ignore_special_chars(
            "ab-cdef", "abcd", special_chars_dots_hyphens))  # "abcdef" vs "abcd"
        self.assertFalse(startswith_ignore_special_chars(
            "ab-cd ef", "abcde", special_chars_dots_hyphens))  # "abcdef" vs "abcde" (' ' is not special)
        self.assertTrue(startswith_ignore_special_chars(
            "127.0.0.1", "127 0 0 1", " ."))  # "127001" vs "127001"

    def test_match_prefix_ignore_special_chars(self):
        """测试 match_prefix_ignore_special_chars 函数的行为。"""
        special_chars_space = ' '
        for s, prefix, _, expected_idx in TEST_AND_BENCHMARK_CASES_SPACE:
            # 跳过旧测试用例中期望值为 -1 的情况，因为现在空 prefix 返回 0
            # 并且我们只在这里测试 match 函数，其期望值可能不同于 startswith
            if expected_idx != -1 and not (is_prefix_all_special(prefix, special_chars_space) and expected_idx != 0):
                # This check is a bit complex due to reusing combined test data.
                # We run the test if expected_idx is not -1 AND (it's not an effectively empty prefix OR the expected index is 0)
                # This avoids running tests where the old logic might have expected non-zero for empty prefixes.
                # We need to adjust this part or create separate test data.
                pass

            # Re-run checks based on the function's defined behavior now.
            with self.subTest(s=s, prefix=prefix, special=special_chars_space, expected=expected_idx):
                result_idx = match_prefix_ignore_special_chars(
                    s, prefix, special_chars_space)
                self.assertEqual(result_idx, expected_idx,
                                 f"match_prefix_ignore_special_chars failed for space.，s={s}, prefix={prefix}，expected={expected_idx}，result={result_idx}")

        # 针对 match 的新测试用例，使用不同的 special_chars
        special_chars_dots_hyphens = '.- '
        test_cases_match_specific = [
            # s, prefix, special_chars, expected_index
            # s[:8]="ab- cd.e", "abcd" vs "abcd"
            ("ab- cd.ef", "ab cd", special_chars_dots_hyphens, 6),
            (" ab- cd.ef", "ab cd", special_chars_dots_hyphens, 7),
            # clean(s[:6]="ab--cd") == "abcd"
            ("ab--cd..ef", "abcd", special_chars_dots_hyphens, 6),
            ("127.0.0.1", "127", special_chars_dots_hyphens, 3),
            # s[:5]="127.0"
            ("127.0.0.1", "127.0", special_chars_dots_hyphens, 5),
            ("127.0.0.1", "127 0 0 1", special_chars_dots_hyphens, 9),
            ("data-v1.0", "datav10", special_chars_dots_hyphens, 9),
            ("data-v1.0", "data-v", special_chars_dots_hyphens, 6),
            (" - ok", "ok", special_chars_dots_hyphens, 5),  # s[:5]=" - ok"
            (" - ok", "", special_chars_dots_hyphens, 0),
            (" - ok", " .- ", special_chars_dots_hyphens, 0),
            ("no-match", "nomatchf", special_chars_dots_hyphens, -1),
            ("abc", "a.b-c d", special_chars_dots_hyphens, -1),
            ("", "a", special_chars_dots_hyphens, -1),
            ("", " .-", special_chars_dots_hyphens, 0),
        ]

        for s, prefix, special, expected in test_cases_match_specific:
            with self.subTest(s=s, prefix=prefix, special=special, expected=expected):
                result = match_prefix_ignore_special_chars(s, prefix, special)
                self.assertEqual(result, expected,
                                 f"match_prefix_ignore_special_chars failed for '{special}'，s={s}, prefix={prefix}，expected={expected}，result={result}")

# Helper function used in test logic (could be inside the test class too)


def is_prefix_all_special(prefix: str, special_chars: str) -> bool:
    special_set = set(special_chars)
    for char in prefix:
        if char not in special_set:
            return False
    return True

# --- 主执行块 (性能测试) ---


if __name__ == "__main__":
    num_runs = 10000
    special_chars_for_bench = ' '  # 使用空格进行基准测试

    print(f"性能测试 (忽略字符: '{special_chars_for_bench}')")

    # 基准测试 startswith_ignore_special_chars (指针实现)
    start_time = time.perf_counter()
    for _ in range(num_runs):
        for s_val, prefix_val, _, _ in TEST_AND_BENCHMARK_CASES_SPACE:
            startswith_ignore_special_chars(
                s_val, prefix_val, special_chars_for_bench)
    end_time = time.perf_counter()
    duration_optimized = end_time - start_time
    print(
        f"startswith_ignore_special_chars (指针实现) 执行 {num_runs} 轮，总耗时: {duration_optimized:.6f} 秒")

    # 基准测试 startswith_ignore_special_chars_benchmark (translate实现)
    start_time = time.perf_counter()
    for _ in range(num_runs):
        for s_val, prefix_val, _, _ in TEST_AND_BENCHMARK_CASES_SPACE:
            startswith_ignore_special_chars_benchmark(
                s_val, prefix_val, special_chars_for_bench)
    end_time = time.perf_counter()
    duration_benchmark_func = end_time - start_time
    print(
        f"startswith_ignore_special_chars_benchmark (translate实现) 执行 {num_runs} 轮，总耗时: {duration_benchmark_func:.6f} 秒")

    # 注意：match 函数的基准测试未在此处添加，其性能特性可能不同。

    print("\n运行单元测试...")
    unittest.main()
