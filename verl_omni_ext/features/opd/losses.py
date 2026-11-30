# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""omni hidden-state（nitrobrew）路径的蒸馏 loss 分发。

对外暴露 ``omni_distillation_ppo_loss``（logits processor 与 final policy loss
共用）；聚合 loss 经 ``register_distillation_loss`` 注册进 verl loss 注册表
（L1 扩展点）。
"""

import logging
import os

import torch
from tensordict import NonTensorData, NonTensorStack
from verl.trainer.distillation import (
    distillation_ppo_loss,
    register_distillation_loss,
)
from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size
from verl.workers.utils.padding import no_padding_2_padding

from verl_omni_ext.features.opd.config import HIDDEN_STATE_LOSS_MODES, OmniDistillationLossSettings
from verl_omni_ext.features.opd.nitrobrew_loss import (
    _unpack_hidden_states,
    compute_nitrobrew_multi_kl,
    compute_nitrobrew_multi_reverse_kl,
    hidden_token_count,
)
from verl_omni_ext.features.opd.teacher_verify import (
    _merge_counted_metrics,
    _rank_str,
    compute_single_teacher_metrics,
    dump_verify_rows,
    log_verify_summary,
    verify_topk,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Final-policy-loss aggregation (registered into verl's loss registry)
# ---------------------------------------------------------------------------


@register_distillation_loss(
    OmniDistillationLossSettings(names=["nitrobrew", "nitrobrew_reverse_kl"], use_hidden_states=True)
)  # type: ignore[arg-type]
def compute_nitrobrew_loss_aggregate(
    config,
    distillation_config,
    model_output: dict,
    data,
):
    """Aggregate per-token nitrobrew KL computed in the logits processor."""
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    assert distillation_losses.shape == response_mask_bool.shape

    # log_prob_min_clamp makes the computed KL no longer a true divergence; it
    # can go negative where the student locally outperforms the teacher on
    # clamped tokens. Floor at zero to prevent negative losses acting as reward.
    distillation_losses = distillation_losses.clamp_min(0.0)

    return distillation_losses, {}


# ---------------------------------------------------------------------------
# Logits-processor dispatch (intercepts the student_logits call)
# ---------------------------------------------------------------------------


def _compute_nitrobrew_in_logits_processor(
    distillation_config,
    data,
    student_logits: torch.Tensor,
    data_format: str,
) -> dict[str, torch.Tensor]:
    """Run the chunked nitrobrew KL on the full student_logits tensor."""

    loss_mode = distillation_config.distillation_loss.loss_mode
    reverse = loss_mode == "nitrobrew_reverse_kl"

    teacher_hidden_states = data["teacher_hidden_states"]
    # data 里可能带 NonTensorData（须展开成原 dict）；没有就回退进程本地注册表（R2）。
    unembeds_map = data.get("teacher_unembeds", None)
    key_to_id = data.get("teacher_key_to_id", None)
    if isinstance(unembeds_map, NonTensorData):
        unembeds_map = unembeds_map.data
    if isinstance(key_to_id, NonTensorData):
        key_to_id = key_to_id.data
    if unembeds_map is None or key_to_id is None:
        from verl_omni_ext.features.opd.process_hidden_states import teacher_state

        unembeds_map, key_to_id = teacher_state()
        key_to_id = key_to_id or {}

    # key_to_id maps teacher key -> int id (MOPD-aware). Rearrange unembeds by id.
    unembeds = {int(key_to_id[k]): W for k, W in unembeds_map.items()}

    # Per-token route: single-teacher degenerate to all-zero id; multi-teacher
    # expands per-sequence ids over the jagged token offsets (see note below).
    key_ids = _per_token_teacher_key_ids(data, teacher_hidden_states, key_to_id)

    fn = compute_nitrobrew_multi_reverse_kl if reverse else compute_nitrobrew_multi_kl
    result = fn(
        student_logits=student_logits,
        teacher_hidden_states=teacher_hidden_states,
        teacher_key_ids=key_ids,
        teacher_unembeds=unembeds,
        config=distillation_config,
        data_format=data_format,
    )

    # 调试验证：重建自洽（A 组）+ teacher↔student（B 组）。纯副作用
    # （logger + 可选 JSONL dump），返回值不受影响 —— loss 处理器返回值受
    # transformer_impl 的 ``(total_nnz,)`` 形状断言约束，调试指标不能进去。
    _maybe_verify_teacher_logprobs(
        data=data,
        teacher_hidden_states=teacher_hidden_states,
        student_logits=student_logits,
        teacher_key_ids=key_ids,
        unembeds=unembeds,
    )
    return result


def _batch_step(data) -> int | None:
    """取 micro_batch 的 global_steps（可能带 NonTensorData 包装或缺失）。"""
    g = data.get("global_steps", None)
    if g is None:
        return None
    if isinstance(g, NonTensorData):
        g = g.data
    try:
        return int(g)
    except (TypeError, ValueError):
        return None


def _packed_verify_masks(data, teacher_hidden_states, T: int):
    """A 组 valid 掩码与 B 组 response 掩码（与 z 平铺排序对齐）。

    位置语义：每个 seq = prompt | response 拼接。服务端 logprob 覆盖除每 seq
    最后一位置以外的所有位置（末尾是 ``extract_prompt_logprobs`` 补的 dummy，
    对应 max_tokens=1 的 completion，不在 prompt_logprobs 内）。response 区间
    取每 seq 末尾 resp_len 个位置，resp_len 从 nested prompts/responses
    （与非 nested 的 attention_mask 回退）推导，语义与 ``no_padding_2_padding``
    一致。

    Returns:
        ``(valid, response, seq_ids, pos)`` 均为 ``[T]``；推导失败时 response
        退化为 valid（只影响 B 组粒度），不阻断训练。
    """
    device = teacher_hidden_states.device
    if teacher_hidden_states.is_nested:
        seq_lens = torch.tensor(
            [t.shape[0] for t in teacher_hidden_states.unbind()], device=device
        )
    else:
        seq_lens = torch.full(
            (teacher_hidden_states.shape[0],), teacher_hidden_states.shape[1], device=device
        )
    bsz = seq_lens.shape[0]
    arange = torch.arange(T, device=device)
    seq_ids = torch.repeat_interleave(torch.arange(bsz, device=device), seq_lens)
    start = torch.repeat_interleave(seq_lens.cumsum(0) - seq_lens, seq_lens)
    pos = arange - start
    valid = pos != seq_lens[seq_ids] - 1

    response: torch.Tensor | None = None
    prompts = data.get("prompts", None)
    responses = data.get("responses", None)
    if prompts is not None and responses is not None:
        if responses.is_nested:
            resp_lens = torch.tensor([t.shape[0] for t in responses.unbind()], device=device)
        elif data.get("attention_mask", None) is not None:
            resp_lens = data["attention_mask"][:, prompts.shape[1] :].sum(dim=-1)
        elif responses.ndim == 2:
            resp_lens = torch.full((responses.shape[0],), responses.shape[1], device=device)
        else:
            resp_lens = None
        if resp_lens is not None and resp_lens.shape[0] == bsz:
            response = pos >= seq_lens[seq_ids] - resp_lens[seq_ids]
        else:
            print(
                f"{_rank_str()} unable to derive per-sequence response lengths; B 组退化为 A 组作用域",
                flush=True,
            )
    else:
        print(
            f"{_rank_str()} micro_batch 缺少 prompts/responses；B 组退化为 A 组作用域",
            flush=True,
        )
    if response is None:
        response = valid
    return valid, response, seq_ids, pos


def _maybe_verify_teacher_logprobs(
    data,
    teacher_hidden_states,
    student_logits,
    teacher_key_ids,
    unembeds,
) -> None:
    """env 开启且 micro_batch 带服务端 top-K 时跑三方验证（纯副作用）。"""
    topk = verify_topk()
    if not topk:
        return
    if get_ulysses_sequence_parallel_world_size() > 1:
        # hidden/logits 走 SP 切片+pad（见 ``_unpack_hidden_states``），服务端
        # top-K 与掩码难以按同一 pad 规则逐位置对齐——调试功能宁可不算，不算错。
        print(
            f"{_rank_str()} VERL_OMNI_EXT_OPD_VERIFY={topk} skipped: ulysses sequence "
            "parallel (SP>1) is not yet supported by the verify path.",
            flush=True,
        )
        return
    if "teacher_prompt_ids" not in data:
        print(
            f"{_rank_str()} VERL_OMNI_EXT_OPD_VERIFY={topk} but micro_batch has no "
            "teacher_prompt_ids; teacher server did not attach prompt_logprobs. "
            "Skipping verify.",
            flush=True,
        )
        return

    device = teacher_hidden_states.device
    ids = data["teacher_prompt_ids"]
    logprobs = data["teacher_prompt_logprobs"]
    ids_flat = ids.values() if ids.is_nested else ids.flatten(0, 1)
    logprobs_flat = logprobs.values() if logprobs.is_nested else logprobs.flatten(0, 1)
    ids_flat = ids_flat.to(device=device, dtype=torch.long)
    logprobs_flat = logprobs_flat.to(device=device, dtype=torch.float32)

    z, t_sp = _unpack_hidden_states(teacher_hidden_states, student_logits)
    z_flat = z.view(-1, z.shape[-1])
    s_flat = student_logits.view(-1, student_logits.shape[-1])
    assert z_flat.shape[0] == t_sp, f"z rows ({z_flat.shape[0]}) != packed tokens ({t_sp})"
    assert ids_flat.shape[0] == t_sp, (
        f"teacher_prompt_ids rows ({ids_flat.shape[0]}) != packed tokens ({t_sp}); "
        "服务端 logprob 与 hidden 通道发生错位"
    )

    valid, response, seq_ids, pos = _packed_verify_masks(data, teacher_hidden_states, t_sp)

    key_ids = teacher_key_ids.to(device=device, dtype=torch.long)
    grouped_metrics: list[dict] = []
    rows: list[dict] = []
    n_a = n_b = 0
    for kid, W in unembeds.items():
        mask = key_ids == int(kid)
        if not mask.any():
            continue
        n_a += int((mask & valid).sum())
        n_b += int((mask & response).sum())
        metrics, group_rows = compute_single_teacher_metrics(
            z_f=z_flat[mask].float(),  # fp32 便于对照服务端（服务端本身更高精度）
            W_f=W.to(device=device, dtype=torch.float32),
            teacher_ids=ids_flat[mask],
            teacher_logp=logprobs_flat[mask],
            student_logits=s_flat[mask],
            valid=valid[mask],
            response=response[mask],
            seq_ids=seq_ids[mask],
            pos=pos[mask],
            teacher_key=kid,
        )
        grouped_metrics.append(metrics)
        rows.extend(group_rows)

    merged = _merge_counted_metrics(grouped_metrics)
    log_verify_summary(topk, n_a, n_b, merged)
    if merged:
        dump_verify_rows(rows, step=_batch_step(data))


def _per_seq_teacher_keys(data) -> list[str] | None:
    """Read the per-sequence teacher routing keys carried by the agent loop."""
    per_seq = data.get("teacher_key", None)
    if per_seq is None:
        return None
    if isinstance(per_seq, NonTensorStack):
        per_seq = list(per_seq)
    elif not isinstance(per_seq, list | tuple):
        per_seq = [per_seq]
    return [item.data if isinstance(item, NonTensorData) else item for item in per_seq]


def _per_token_teacher_key_ids(data, teacher_hidden_states, key_to_id):
    """Build [T] int teacher id per packed token.

    Multi teacher: resolve ``data["teacher_key"]`` through ``key_to_id`` and
    expand over the packed token layout; single teacher: all zeros.
    """
    device = teacher_hidden_states.device
    T = hidden_token_count(teacher_hidden_states)
    if len(key_to_id) <= 1:
        return torch.zeros(T, dtype=torch.long, device=device)

    keys = _per_seq_teacher_keys(data)
    if keys is None:
        logger.warning("multi-teacher hidden OPD without per-sequence teacher_key; routing all tokens to id 0")
        return torch.zeros(T, dtype=torch.long, device=device)

    unknown = sorted(set(keys) - set(key_to_id))
    if unknown:
        raise ValueError(f"teacher_key values {unknown} have no id mapping; known keys: {sorted(key_to_id)}.")
    per_seq_ids = torch.tensor([key_to_id[k] for k in keys], dtype=torch.long, device=device)

    if teacher_hidden_states.is_nested:
        # unbind rather than offsets(): CPU nested tensors use the slow-path
        # layout and do not expose offsets().
        seq_lens = torch.tensor([t.shape[0] for t in teacher_hidden_states.unbind()], device=device)
        return torch.repeat_interleave(per_seq_ids, seq_lens)
    # Flat [bsz, S, D] packing: one id per (sequence, position) pair.
    return per_seq_ids.repeat_interleave(teacher_hidden_states.shape[1])


def omni_distillation_ppo_loss(
    config,
    distillation_config,
    model_output: dict | None = None,
    data=None,
    dp_group=None,
    student_logits: torch.Tensor | None = None,
    data_format: str = "thd",
):
    """Loss function used both as the logits processor and the final policy loss.

    Mirrors verl's ``distillation_ppo_loss`` but dispatches the logits-processor
    call to the chunked nitrobrew kernel for hidden loss modes.
    """
    loss_mode = distillation_config.distillation_loss.loss_mode
    use_hidden = loss_mode in HIDDEN_STATE_LOSS_MODES

    if student_logits is not None and use_hidden:
        return _compute_nitrobrew_in_logits_processor(distillation_config, data, student_logits, data_format)

    return distillation_ppo_loss(
        config,
        distillation_config,
        model_output,
        data,
        dp_group,
        student_logits,
        data_format,
    )
