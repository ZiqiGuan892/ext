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
"""OPD 教师通道三方验证（env 开关的纯调试功能）。

全词表 OPD（nitrobrew）在 actor 侧用 ``z_t = h @ W.T`` 重建 teacher logits。
本模块验证两个无法直接观测的假设，K = top-K（env 值）：

- **重建自洽（A 组）**：actor 重建的 logprob 与教师引擎直接返回的
  ``prompt_logprobs`` 是否一致——W 选错 key / 未 tie / norm 层级错 / 打包对齐
  错，会在这里立即露馅（正确时 |Δ| 应在 fp 精度量级 ~1e-4）。
- **分布对齐（B 组）**：教师 top-K 分布与 student top-K 分布的距离（蒸馏
  有效性，作用域限定在 response token）。

开关（Ray worker 继承启动环境，由调用方 ``losses.py`` 读取）：
- ``VERL_OMNI_EXT_OPD_VERIFY=<K>``：正整数开启，值为 top-K（推荐 5，等于 vLLM
  engine 默认 ``max_logprobs`` 上限）；不设 / 0 / 空 = 关。
- ``VERL_OMNI_EXT_OPD_VERIFY_DUMP_DIR=<dir>``：可选；按 rank 追加写 JSONL 原始
  每位置数据，供离线分析（``analyze_*.py`` 风格）。

本模块只依赖 torch / os / json。nested→flat 的打包对齐由调用方
``losses.py`` 完成，这里只接收已按 z 平铺展开的 ``[T, *]`` 张量做纯张量计算，
CPU 无 verl 依赖可测。
"""

import json
import os

import torch

_VERIFY_ENV = "VERL_OMNI_EXT_OPD_VERIFY"
_DUMP_ENV = "VERL_OMNI_EXT_OPD_VERIFY_DUMP_DIR"


def _rank_str() -> str:
    """多卡下调试点位前缀（调试输出直接 print，必须能对上 worker）。"""
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    return f"[opd-verify][rank {rank}]"

# 与 nitrobrew 内核同款在线 logsumexp 分块宽度，避免物化 [T, V] fp32。
_CHUNK_V = 1024
_EPS = 1e-12


def verify_topk() -> int:
    """读取调试开关：关闭返回 0，开启返回 top-K（env 值）。

    非法值（非整数/负数）直接 raise——调试功能要的是崩得响，不是静默关闭。
    """
    raw = os.getenv(_VERIFY_ENV, "").strip()
    if not raw:
        return 0
    try:
        k = int(raw)
    except ValueError as e:
        raise ValueError(
            f"{_VERIFY_ENV} must be a positive integer (top-K), got {raw!r}"
        ) from e
    if k <= 0:
        return 0
    return k


def _chunked_recon_topk(
    z_f: torch.Tensor,
    W_f: torch.Tensor,
    K: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked 求 ``z_f @ W_f.T`` 的 top-K 值与在线 logsumexp。

    不物化 ``[T, V]`` fp32：每 chunk 维护 running top-K（concat + topk）与
    在线 max/sum（softmax-free 的 logsumexp）。返回
    ``(top_vals, top_ids, lse)``，logprobs = ``top_vals - lse``。
    """
    T, _ = z_f.shape
    V = W_f.shape[0]
    top_vals = torch.full((T, K), float("-inf"), dtype=torch.float32, device=z_f.device)
    top_ids = torch.full((T, K), -1, dtype=torch.long, device=z_f.device)
    m = torch.full((T,), float("-inf"), dtype=torch.float32, device=z_f.device)
    s = torch.zeros(T, dtype=torch.float32, device=z_f.device)

    for v in range(0, V, _CHUNK_V):
        zt = z_f @ W_f[v : v + _CHUNK_V].T  # [T, C]
        c, c_ids = zt.topk(min(K, zt.shape[1]), dim=-1)
        merged = torch.cat([top_vals, c], dim=-1)
        merged_ids = torch.cat([top_ids, c_ids + v], dim=-1)
        k_eff = min(K, merged.shape[1])
        _, keep = merged.topk(k_eff, dim=-1)
        top_vals = merged.gather(-1, keep)
        top_ids = merged_ids.gather(-1, keep)
        if k_eff < K:  # 词表过小（仅测试场景）时补齐 -inf/-1
            top_vals = torch.cat(
                [top_vals, top_vals.new_full((T, K - k_eff), float("-inf"))], dim=-1
            )
            top_ids = torch.cat([top_ids, top_ids.new_full((T, K - k_eff), -1)], dim=-1)

        cm = zt.max(dim=-1).values
        nm = torch.maximum(m, cm)
        s = s * torch.exp(m - nm) + (zt - nm.unsqueeze(-1)).exp().sum(dim=-1)
        m = nm
    return top_vals, top_ids, m + s.log()


def _chunked_logsumexp(x: torch.Tensor) -> torch.Tensor:
    """在线 logsumexp（student logits 全量已在内存，避免整张 fp32 拷贝）。"""
    T, V = x.shape
    m = x.max(dim=-1).values.float()
    s = torch.zeros(T, dtype=torch.float32, device=x.device)
    for v in range(0, V, _CHUNK_V):
        s = s + (x[:, v : v + _CHUNK_V].float() - m.unsqueeze(-1)).exp().sum(dim=-1)
    return m + s.log()


def _rowwise_pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """按行的 Pearson 相关：``[T, K]`` × ``[T, K]`` -> ``[T]``（NaN 行置 0）。

    零方差行（denominator≈0）在输出对应位置产生 0；调用方按 ``isfinite`` /
    ``denom>0`` 排除即可，避免 NaN 污染均值。
    """
    ac = a - a.mean(dim=-1, keepdim=True)
    bc = b - b.mean(dim=-1, keepdim=True)
    denom = ac.norm(2, dim=-1) * bc.norm(2, dim=-1)
    corr = (ac * bc).sum(dim=-1) / denom.clamp_min(_EPS)
    return torch.where(denom > _EPS, corr, torch.zeros_like(corr))


# ---------------------------------------------------------------------------
# 单教师指标计算（MOPD 时按 teacher_key 分组各算各的，再按样本数加权合并）
# ---------------------------------------------------------------------------


def compute_single_teacher_metrics(
    z_f: torch.Tensor,
    W_f: torch.Tensor,
    teacher_ids: torch.Tensor,
    teacher_logp: torch.Tensor,
    student_logits: torch.Tensor,
    valid: torch.Tensor,
    response: torch.Tensor,
    seq_ids: torch.Tensor | None = None,
    pos: torch.Tensor | None = None,
    teacher_key: object = None,
) -> tuple[dict[str, tuple[float, int]], list[dict]]:
    """对一个教师（一组 token）计算 A/B 两组验证指标。

    Args:
        z_f: ``[T, D]`` fp32 平铺教师 hidden states（某一教师名下）。
        W_f: ``[V, D]`` fp32 该教师 unembedding。
        teacher_ids: ``[T, K]`` 服务端 top-K token ids（每 seq 末尾为 dummy）。
        teacher_logp: ``[T, K]`` 服务端 top-K logprobs。
        student_logits: ``[T, V]`` student 全量 logits（任意 dtype）。
        valid: ``[T]`` bool，A 组作用域（全序列去掉每 seq 末尾 dummy 位置）。
        response: ``[T]`` bool，B 组作用域（response token ∩ valid）。
        seq_ids / pos: 可选，每 token 的 seq 下标与 seq 内位置，仅用于 dump。
        teacher_key: 可选，dump 行的教师标识（MOPD 区分）。

    Returns:
        ``(metrics, rows)``：metrics 为 ``{名: (float 值, int 参与样本数)}``
        （合并时按样本数加权；max 族按 max 归并，见 ``_merge_counted_metrics``）；
        rows 为每位置原始数据（供 ``dump_verify_rows`` 落盘）。
    """
    T, V = z_f.shape[0], W_f.shape[0]
    K = teacher_ids.shape[1]

    # --- 重建侧 top-K / lse / logp ---
    recon_vals, recon_ids, recon_lse = _chunked_recon_topk(z_f, W_f, K)
    recon_logp = recon_vals - recon_lse.unsqueeze(-1)

    # --- student 侧（全量 logits 已在内存）---
    s_lse = _chunked_logsumexp(student_logits)
    s_vals, s_ids = student_logits.topk(K, dim=-1)
    s_logp = s_vals.float() - s_lse.unsqueeze(-1)

    # --- 服务端 top-K ids 处取两家的 logp（对齐到同一批 ids）---
    gather_ids = teacher_ids.clamp(0, V - 1)
    s_gather_ids = gather_ids.clamp(0, student_logits.shape[1] - 1)
    recon_at_server = torch.einsum("td,tkd->tk", z_f, W_f[gather_ids]) - recon_lse.unsqueeze(-1)
    s_at_server_ids = (
        student_logits.gather(1, s_gather_ids).float() - s_lse.unsqueeze(-1)
    )

    metrics: dict[str, tuple[float, int]] = {}

    # ---- A 组：重建自洽（全序列非末尾）----
    n_a = int(valid.sum())
    if n_a:
        a_top1 = recon_ids[:, 0] == teacher_ids[:, 0]
        overlap = (teacher_ids.unsqueeze(-1) == recon_ids.unsqueeze(1)).any(dim=-1)
        delta = (recon_at_server - teacher_logp).abs()
        metrics["a_top1_match"] = (a_top1[valid].float().mean().item(), n_a)
        metrics["a_topk_overlap"] = (overlap.float().mean(dim=-1)[valid].mean().item(), n_a)
        metrics["a_logp_delta_mean"] = (delta[valid].mean().item(), n_a)
        metrics["a_logp_delta_max"] = (delta[valid].max().item(), n_a)

    # ---- B 组：teacher↔student（response ∩ valid）----
    b_scope = response if response is not None else valid
    n_b = int(b_scope.sum())
    if n_b:
        b_top1 = s_ids[:, 0] == teacher_ids[:, 0]
        inter = (teacher_ids.unsqueeze(-1) == s_ids.unsqueeze(1)).any(dim=-1).float().sum(dim=-1)
        union = 2 * K - inter  # 集合去重后 size = 2K - |交|
        gap = s_at_server_ids[:, 0] - teacher_logp[:, 0]  # 值维度 #1（带方向）
        corr = _rowwise_pearson(teacher_logp, s_at_server_ids)  # 值维度 #2
        corr_ok = b_scope & (corr != 0)
        same_t1 = b_scope & b_top1

        metrics["b_top1_match"] = (b_top1[b_scope].float().mean().item(), n_b)
        metrics["b_topk_iou"] = ((inter / union)[b_scope].mean().item(), n_b)
        if same_t1.any():
            metrics["b_top1_logp_delta"] = (
                ((s_logp[:, 0] - teacher_logp[:, 0]).abs()[same_t1].mean().item()),
                int(same_t1.sum()),
            )
        metrics["b_t1_student_gap_mean"] = (gap[b_scope].mean().item(), n_b)
        metrics["b_t1_student_gap_max"] = (gap[b_scope].max().item(), n_b)
        if int(corr_ok.sum()):
            metrics["b_topk_pearson"] = (corr[corr_ok].mean().item(), int(corr_ok.sum()))
        metrics["b_recon_t1_match"] = (
            (recon_ids[:, 0] == s_ids[:, 0])[b_scope].float().mean().item(),
            n_b,
        )

    # ---- 每位置原始行（dump 用，仅 valid 位置）----
    rows: list[dict] = []
    idx = valid.nonzero(as_tuple=False).squeeze(1).tolist() if len(valid) else []
    for i in idx:
        rows.append(
            {
                "teacher": str(teacher_key) if teacher_key is not None else "default",
                "seq": int(seq_ids[i]) if seq_ids is not None else -1,
                "pos": int(pos[i]) if pos is not None else -1,
                "in_response": bool(response[i]) if response is not None else False,
                "teacher_ids": teacher_ids[i].tolist(),
                "teacher_logp": [round(float(x), 6) for x in teacher_logp[i]],
                "recon_ids": recon_ids[i].tolist(),
                "recon_logp": [round(float(x), 6) for x in recon_logp[i]],
                "student_ids": s_ids[i].tolist(),
                "student_logp": [round(float(x), 6) for x in s_logp[i]],
            }
        )
    return metrics, rows


# max 族指标合并用 max 归并，其余按参与样本数加权平均。
_MAX_REDUCE_KEYS = {"a_logp_delta_max", "b_t1_student_gap_max"}


def _merge_counted_metrics(
    groups: list[dict[str, tuple[float, int]]],
) -> dict[str, float]:
    """把多教师分组的 counted 指标合并成最终标量 dict。"""
    acc: dict[str, list] = {}
    for g in groups:
        for key, (val, n) in g.items():
            if n <= 0:
                continue
            if key in _MAX_REDUCE_KEYS:
                prev, _ = acc.get(key, (float("-inf"), 0))
                acc[key] = [max(prev, val), 0]
            else:
                s, c = acc.get(key, [0.0, 0])
                acc[key] = [s + val * n, c + n]
    out: dict[str, float] = {}
    for key, (v, c) in acc.items():
        if key in _MAX_REDUCE_KEYS:
            out[key] = v  # max 族直接取最大，无均值语义
        else:
            out[key] = v / c if c else float("nan")
    return out


def log_verify_summary(
    k: int,
    n_a: int,
    n_b: int,
    metrics: dict[str, float],
) -> None:
    """一行紧凑摘要，直接 print + flush。

    调试输出不依赖 logging（默认 handler 只放行 WARNING+，logger.info 可能被
    静默丢弃），多卡时带 rank 前缀便于对上 worker。
    """
    def _get(key):
        return metrics.get(key, float("nan"))

    print(
        f"{_rank_str()} K={k} nA={n_a} nB={n_b} | A: "
        f"top1={_get('a_top1_match'):.4f} ov={_get('a_topk_overlap'):.4f} "
        f"|Δlp|=({_get('a_logp_delta_mean'):.2e},{_get('a_logp_delta_max'):.2e}) | B: "
        f"top1={_get('b_top1_match'):.4f} iou={_get('b_topk_iou'):.4f} "
        f"top1Δ={_get('b_top1_logp_delta'):.4f} "
        f"gap=({_get('b_t1_student_gap_mean'):+.4f},{_get('b_t1_student_gap_max'):+.4f}) "
        f"corr={_get('b_topk_pearson'):.4f} reconT1={_get('b_recon_t1_match'):.4f}",
        flush=True,
    )


def dump_verify_rows(rows: list[dict], step: int | None = None) -> None:
    """按 rank 追加写 JSONL 原始数据（``VERL_OMNI_EXT_OPD_VERIFY_DUMP_DIR``）。

    ``step`` 存在时并入每行（``global_steps``），供离线按 step 关联分析。
    """
    dump_dir = os.getenv(_DUMP_ENV, "")
    if not dump_dir or not rows:
        return
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    os.makedirs(dump_dir, exist_ok=True)
    path = os.path.join(dump_dir, f"teacher_verify_rank{rank:02d}.jsonl")
    with open(path, "a") as f:
        for row in rows:
            line = dict(row)
            if step is not None:
                line["step"] = step
            f.write(json.dumps(line) + "\n")
