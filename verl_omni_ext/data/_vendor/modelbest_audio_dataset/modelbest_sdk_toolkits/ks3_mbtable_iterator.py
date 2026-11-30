#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: ks3_mbtable_iterator.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-12-19
创建时间: 16:08:03
描述: 对 MbTableIterator 进行封装，以支持在 Ks3 上进行迭代
自动根据文件路径判断是否使用 Ks3 作为存储
如果路径不是ks3路径，则和 MbTableIterator 的行为一致
如果路径是ks3路径(以ks3://开头)，则使用ks3_tool 进行上传下载
具体来说，在 enter 方法中，先将 MbTable 从ks3下载到本地，然后使用本地文件进行迭代
在 exit 方法中，删除本地文件
传入的path是ks3的路径: ks3://<bucket>/<path>
设置一个本地文件的存储位置，默认是 /tmp/<bucket>/<path>

Copyright (c) 2024 Weiyue Sun
"""
from __future__ import annotations

import os
from typing import Optional

from modelbest_sdk.file_format.mbtable import (
    MbTableIterator
)
from modelbest_audio_dataset.utils.ks3_tool import Ks3

# 全局参数
LOCAL_DIR: str = "/tmp"  # 本地文件存储目录


class Ks3MbTableIterator(MbTableIterator):
    def __init__(self, path: str, start_index: int = 0, max_iterations: Optional[int] = None):
        """初始化Ks3MbTableIterator

        Args:
            path (str): 文件路径，如果是ks3路径(ks3://<bucket>/<path>)则使用ks3存储
            start_index (int, optional): 起始索引. Defaults to 0.
            max_iterations (Optional[int], optional): 最大迭代次数. Defaults to None.
        """
        self.use_ks3 = path.startswith("ks3://")
        if self.use_ks3:
            self.ks3_client: Optional[Ks3] = Ks3()
            self.ks3_path: Optional[str] = path
            # 获取本地路径
            local_path = self._get_local_path(path)
            super().__init__(local_path, start_index, max_iterations)
        else:
            self.ks3_client = None
            self.ks3_path = None
            super().__init__(path, start_index, max_iterations)

    def _get_local_path(self, ks3_path: str) -> str:
        """获取本地文件路径

        Args:
            ks3_path (str): ks3文件路径

        Returns:
            str: 本地文件路径
        """
        if not self.use_ks3:
            raise RuntimeError(
                "Ks3MbTableIterator is not initialized with ks3 path")

        bucket = self.ks3_client.get_bucket_name(ks3_path)
        path = self.ks3_client.get_path(ks3_path)

        local_path = os.path.join(LOCAL_DIR, bucket, path)
        local_dir = os.path.dirname(local_path)
        os.makedirs(local_dir, exist_ok=True)
        return local_path

    def __enter__(self):
        if self.use_ks3:
            # 下载文件到本地
            self.ks3_client.download_file(self.ks3_path, self.path)

        return super().__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        super().__exit__(exc_type, exc_val, exc_tb)

        if self.use_ks3:
            # 删除本地文件
            os.remove(self.path)


def set_local_dir(local_dir: str):
    """设置本地文件存储目录

    Args:
        local_dir (str): 本地文件存储目录
    """
    global LOCAL_DIR
    LOCAL_DIR = local_dir
