# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""双工 response_mask 构造工具。

根据 token 类型构造 response_mask：
  - <|listen|> / <|speak|> / 文本 / <|turn_eos|> / <|chunk_eos|> → mask=1（参与梯度）
  - <|interrupt|> → mask=0（外部事件，不是模型决策，不参与梯度）
  - <|tts_pad|> → mask=0（空白填充，不是有意义的决策）

mask 通过 extra_fields["duplex_response_mask"] 传递，在 postprocess_agent_loop_output
里覆盖标准 ct_merge_assistant_token 构造的 mask。
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def build_duplex_response_mask(
    response_ids: list[int],
    decision_token_ids: Optional[dict[str, int]],
) -> list[int]:
    """根据 token 类型构造 response_mask。

    Args:
        response_ids: 模型生成的 token id 列表（stage-0 policy 流）。
        decision_token_ids: tokenizer 解析出的特殊 token id 映射，格式如
            {"listen_token_id": 123, "speak_token_id": 456, ...}。
            支持的 key 见 MiniCPMO45DuplexPolicy.SPECIAL_TOKEN_FIELDS 和
            OPTIONAL_TOKEN_FIELDS。

    Returns:
        与 response_ids 等长的 list[int]，1=参与梯度，0=不参与。
    """
    if not response_ids:
        return []

    # 需要排除的 token id 集合（mask=0）
    excluded_ids: set[int] = set()

    if decision_token_ids:
        # <|interrupt|> 是外部 barge-in 事件，不是模型决策
        interrupt_id = decision_token_ids.get("interrupt_token_id")
        if isinstance(interrupt_id, int) and interrupt_id >= 0:
            excluded_ids.add(interrupt_id)

        # <|tts_pad|> 是空白填充，不是有意义的决策
        tts_pad_id = decision_token_ids.get("tts_pad_token_id")
        if isinstance(tts_pad_id, int) and tts_pad_id >= 0:
            excluded_ids.add(tts_pad_id)

    if not excluded_ids:
        # 没有需要排除的 token，全部 mask=1
        # 这是正常情况——大多数数据没有 barge-in
        return [1] * len(response_ids)

    mask = []
    for token_id in response_ids:
        mask.append(0 if token_id in excluded_ids else 1)

    num_masked = len(mask) - sum(mask)
    if num_masked > 0:
        logger.info(
            "[duplex_response_mask] %d/%d tokens masked out (interrupt/tts_pad)",
            num_masked,
            len(mask),
        )

    return mask
