"""Vision parquet row 的 token 估算入口（保留作为 fallback）。

Audio 已经统一走 packer→itembuilder 路径（见 `export_audio_to_sstable.py`），不在这里。
"""

from __future__ import annotations

import os
from typing import Any


def estimate_vision_row_tokens(row: dict) -> int:
    """vision parquet row → 估算 token 长度。
    优先用真 itembuilder.build_item 取 input_ids；失败 fallback 到保守固定值。
    """
    if os.environ.get("EXPORT_USE_ITEMBUILDER_TOKEN", "1") != "0":
        try:
            from .itembuilder_helper import count_vision_input_ids
            n = count_vision_input_ids(row)
            if n is not None and n > 0:
                return n
        except Exception:
            pass
    return int(os.environ.get("EXPORT_TOKEN_FALLBACK", "512"))
