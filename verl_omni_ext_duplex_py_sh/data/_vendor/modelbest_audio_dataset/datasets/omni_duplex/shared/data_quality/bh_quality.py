#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: bh_quanlity.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-07
创建时间: 03:18:30
描述: 根据csv中，输入id，获得质量评级

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations
import os
import pandas as pd
from enum import Enum


class UniqueDict(dict):
    """
    唯一字典
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unique_dict = {}

    def __setitem__(self, key, value):
        if key in self.unique_dict:
            raise ValueError(f"Key {key} already exists")
        self.unique_dict[key] = value
        super().__setitem__(key, value)


class BHQuality(Enum):
    """
    质量评级
    """
    GOOD = "好"
    MEDIUM = "一般"
    BAD = "差"
    UNKNOWN = "未知"


# put all data quality mapping in one dict
_MAPPING_BH_DATA_QUALITY = UniqueDict()

bh_mb_data_quality_csv_path = os.path.join(
    os.path.dirname(__file__), "BH-MB-data_quality.csv")
bh_ht_data_quality_csv_path = os.path.join(
    os.path.dirname(__file__), "BH-HT-data_quality.csv")

bh_mb_data_quality_df = pd.read_csv(bh_mb_data_quality_csv_path)
for index, row in bh_mb_data_quality_df.iterrows():
    _MAPPING_BH_DATA_QUALITY[row["数据ID"]] = BHQuality(row["质量评级"])

bh_ht_data_quality_df = pd.read_csv(bh_ht_data_quality_csv_path)
for index, row in bh_ht_data_quality_df.iterrows():
    _MAPPING_BH_DATA_QUALITY[row["数据ID"]] = BHQuality(row["质量评级"])


def get_bh_quality(uid: str) -> BHQuality:
    """
    根据uid，获得质量评级
    """
    return _MAPPING_BH_DATA_QUALITY.get(uid, BHQuality.UNKNOWN)


def test_bh_quality():
    test_cases = [
        ("BH", BHQuality.UNKNOWN),
        ("BH-A0-D0509-T7-S0", BHQuality.GOOD),
        ("HT_M454-213_U004话题_1", BHQuality.GOOD),
        ("HT_M454-213_U004话题_4", BHQuality.MEDIUM),
        ("BH-A0-D0509-T6-S0", BHQuality.MEDIUM),
        ("BH-A0-D0509-T7-S0", BHQuality.GOOD),
        ("BH-A0-D0509-T8-S0", BHQuality.BAD),
    ]
    for uid, expected_quality in test_cases:
        assert get_bh_quality(uid) == expected_quality
    print("All test cases passed")


if __name__ == "__main__":
    test_bh_quality()
