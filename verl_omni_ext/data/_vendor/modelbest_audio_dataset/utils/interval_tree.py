from __future__ import annotations
from intervaltree import Interval, IntervalTree
from typing import List, Tuple
from pydantic import BaseModel
from dataclasses import dataclass
from typing_extensions import Self
import unittest


def merge_intervals(intervals: List[Interval]) -> List[Interval]:
    tree = IntervalTree(intervals)
    tree.merge_overlaps(strict=False)
    return list(tree.items())


def get_reverse_intervals(whole_interval: Interval, intervals: List[Interval]) -> List[Interval]:
    """
    获取whole_interval中不在intervals中的区间
    """

    tree = IntervalTree([whole_interval])
    for interval in intervals:
        tree.chop(interval.begin, interval.end)
    return list(tree.items())


class TestIntervalTree(unittest.TestCase):
    @dataclass
    class MergeTestCase:
        input_intervals: List[Interval]
        expected_merged_intervals: List[Interval]

        @classmethod
        def from_data(cls, input_intervals: List[Tuple[float, float]], expected_merged_intervals: List[Tuple[float, float]]) -> Self:
            """
            从元组数据创建测试用例

            Args:
                data: 包含输入区间和期望合并后区间的元组

            Returns:
                MergeTestCase: 创建的测试用例对象
            """
            input_intervals = [Interval(begin, end)
                               for begin, end in input_intervals]
            expected_merged_intervals = [
                Interval(begin, end) for begin, end in expected_merged_intervals]
            return cls(input_intervals=input_intervals, expected_merged_intervals=expected_merged_intervals)

    @dataclass
    class GetReverseIntervalsTestCase:
        whole_interval: Interval
        intervals: List[Interval]
        expected_reverse_intervals: List[Interval]

        @classmethod
        def from_data(cls, whole_interval: Tuple[float, float], intervals: List[Tuple[float, float]], expected_reverse_intervals: List[Tuple[float, float]]) -> Self:
            """
            从元组数据创建测试用例
            """
            return cls(whole_interval=Interval(whole_interval[0], whole_interval[1]), intervals=[Interval(begin, end) for begin, end in intervals], expected_reverse_intervals=[Interval(begin, end) for begin, end in expected_reverse_intervals])

    def test_merge_intervals(self):
        test_cases = [
            self.MergeTestCase.from_data(
                [(1, 2), (2, 3), (3, 4)],  # 输入区间
                [(1, 4)]                   # 期望合并结果
            ),
            self.MergeTestCase.from_data(
                [(1, 3), (2, 4), (5, 7)],  # 输入区间
                [(1, 4), (5, 7)]           # 期望合并结果
            ),
            self.MergeTestCase.from_data(
                [(1, 5), (2, 3), (4, 8)],  # 输入区间
                [(1, 8)]                   # 期望合并结果
            )
        ]

        for tc in test_cases:
            merged_intervals = merge_intervals(tc.input_intervals)
            self.assertEqual(sorted(merged_intervals),
                             sorted(tc.expected_merged_intervals))

    def test_get_reverse_intervals(self):
        test_cases = [
            self.GetReverseIntervalsTestCase.from_data(
                (1, 4),                         # 整体区间
                [(1, 2), (2, 3), (3, 4)],       # 输入区间
                []                              # 期望反向区间（区间完全覆盖，应返回空列表）
            ),
            self.GetReverseIntervalsTestCase.from_data(
                (1, 10),                        # 整体区间
                [(1, 3), (5, 7), (8, 10)],      # 输入区间
                [(3, 5), (7, 8)]                # 期望反向区间（有空隙的区间）
            ),
            self.GetReverseIntervalsTestCase.from_data(
                (1, 10),                        # 整体区间
                [(3, 5), (7, 9)],               # 输入区间
                [(1, 3), (5, 7), (9, 10)]       # 期望反向区间（首尾有空隙）
            ),
            self.GetReverseIntervalsTestCase.from_data(
                (1, 5),                         # 整体区间
                [],                             # 输入区间
                [(1, 5)]                        # 期望反向区间（无区间情况）
            )
        ]

        for tc in test_cases:
            reverse_intervals = get_reverse_intervals(
                tc.whole_interval, tc.intervals)
            self.assertEqual(sorted(reverse_intervals),
                             sorted(tc.expected_reverse_intervals))


if __name__ == "__main__":
    unittest.main()
