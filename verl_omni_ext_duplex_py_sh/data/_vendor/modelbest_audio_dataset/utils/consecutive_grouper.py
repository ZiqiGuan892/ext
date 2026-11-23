from __future__ import annotations

import unittest
from typing import List
from dataclasses import dataclass


@dataclass
class ConsecutiveGroup:
    """表示一个连续的索引块。

    Attributes:
        start (int): 块的起始索引。
        count (int): 块中连续索引的数量。
    """
    start: int
    count: int


def group_consecutive_indices(indices: List[int]) -> List[ConsecutiveGroup]:
    """将索引列表分组为连续的块。

    Args:
        indices (List[int]): 索引列表。

    Returns:
        List[ConsecutiveGroup]: ConsecutiveGroup 的列表。
    """
    if not indices:
        return []

    # 排序并去重
    unique_indices = sorted(list(set(indices)))

    groups = []
    start_index = unique_indices[0]

    for i in range(1, len(unique_indices)):
        if unique_indices[i] != unique_indices[i - 1] + 1:
            groups.append(ConsecutiveGroup(
                start=start_index, count=unique_indices[i - 1] - start_index + 1))
            start_index = unique_indices[i]

    groups.append(ConsecutiveGroup(
        start=start_index, count=unique_indices[-1] - start_index + 1))
    return groups


class TestGroupConsecutiveIndices(unittest.TestCase):
    def test_empty_list(self):
        self.assertEqual(group_consecutive_indices([]), [])

    def test_single_element(self):
        self.assertEqual(group_consecutive_indices(
            [5]), [ConsecutiveGroup(start=5, count=1)])

    def test_all_consecutive(self):
        self.assertEqual(group_consecutive_indices(
            [1, 2, 3, 4]), [ConsecutiveGroup(start=1, count=4)])

    def test_with_gaps(self):
        self.assertEqual(group_consecutive_indices([1, 2, 5, 6, 7, 10]), [
            ConsecutiveGroup(start=1, count=2),
            ConsecutiveGroup(start=5, count=3),
            ConsecutiveGroup(start=10, count=1)
        ])

    def test_with_duplicates_and_unordered(self):
        self.assertEqual(group_consecutive_indices([6, 1, 2, 7, 5, 1, 10, 2]), [
            ConsecutiveGroup(start=1, count=2),
            ConsecutiveGroup(start=5, count=3),
            ConsecutiveGroup(start=10, count=1)
        ])

    def test_single_group_from_unordered(self):
        self.assertEqual(group_consecutive_indices(
            [4, 2, 3, 1]), [ConsecutiveGroup(start=1, count=4)])


if __name__ == '__main__':
    unittest.main()
