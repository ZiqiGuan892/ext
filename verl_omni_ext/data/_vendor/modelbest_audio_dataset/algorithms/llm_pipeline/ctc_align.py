# -*- coding: utf-8 -*-
"""
作者: Bokai Xu
邮箱: bokesyo2000@gmail.com
创建日期: 2025-12-06

CTC token → ASR(with punctuation) alignment.

Rules:
- Tokens are indivisible (no internal edits).
- For each token, you may insert up to `max_insert` extra characters around/inside its span
  (e.g., spaces or punctuation) so long as the token string is a subsequence of that span.
- You may delete whole tokens.
- The concatenation of all matched spans MUST equal the ASR-with-punctuation text.

Input:
- asr_text: str  (ASR with punctuation)
- ctc_tokens: List[dict] where each dict at least has:
    {'char': 'xxx', 'start': float, 'end': float}
  'char' can be multi-character (not necessarily a single letter).

Output:
- dict with fields:
    {
      'success': bool,
      'stitched_equals_target': bool,
      'total_cost': int,
      'stats': {...},
      'aligned': [ per-token dicts ... ]
    }
  Each per-token dict keeps original 'char', 'start', 'end', plus:
    - 'action': 'match' or 'delete'
    - if match:
        'text_start', 'text_end'  (int positions in asr_text),
        'span_text'               (asr_text[text_start:text_end]),
        'inserted_chars'          (characters in span that are not consumed by the token)
        'insertions_used'         (len(inserted_chars))
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, List, Tuple, Dict, Any


@dataclass
class _Action:
    kind: str  # "match" | "delete"
    tok_idx: int
    token: str
    text_start: Optional[int] = None
    text_end: Optional[int] = None
    inserted_chars: Optional[str] = None
    matched_positions: Optional[List[int]] = None


def _is_subseq_positions(t: str, s: str) -> Optional[List[int]]:
    """
    Return list of positions in s where characters of t appear in order (strictly increasing),
    or None if t is not a subsequence of s.
    """
    pos = []
    it = 0
    for i, ch in enumerate(s):
        if it < len(t) and t[it] == ch:
            pos.append(i)
            it += 1
            if it == len(t):
                break
    return pos if len(pos) == len(t) else None


def _candidates_for_token(t: str, text: str, j: int, max_insert: int) -> List[Tuple[int, List[int]]]:
    """
    Return list of candidates (k, matched_positions_in_span) for matching token t to text[j:k],
    where 0 <= (k-j) - len(t) <= max_insert and t is a subsequence of text[j:k].

    改动1：倒序枚举 d，使更长的 span 优先，从而把插入尽量并到“当前” token 的尾部。
    """
    L = len(t)
    out = []
    # 原先：for d in range(max_insert + 1):
    for d in range(max_insert, -1, -1):  # 倒序，优先更大的 d
        k = j + L + d
        if k > len(text):
            continue
        span = text[j:k]
        pos = _is_subseq_positions(t, span)
        if pos is not None:
            out.append((k, pos))
    return out


def align_tokens_to_asr(
    asr_text: str,
    ctc_tokens: List[Dict[str, Any]],
    max_insert: int = 2,
    delete_cost: int = 1,
) -> Dict[str, Any]:
    """
    Align CTC tokens to ASR text with constraints. Returns a dict as specified in the module docstring.
    Raises no exceptions on infeasible cases; instead, returns success=False and diagnostic fields.

    改动2：DP 等价代价的 tie-break：
      - 匹配优先于删除；
      - 匹配对匹配时，优先更大的 d_used（插入更多 → 更偏向把空格/标点并到当前 token）。
    """
    tokens = [str(t.get("char", "")) for t in ctc_tokens]
    n, m = len(tokens), len(asr_text)
    INF = 10**9

    # dp[i][j] = min cost from token i and text position j to the end
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    back: List[List[Optional[Tuple]]] = [[None] * (m + 1) for _ in range(n + 1)]

    # base: at end of tokens, we must also be at end of text
    for j in range(m + 1):
        dp[n][j] = 0 if j == m else INF
        back[n][j] = ("end_ok" if j == m else None,)

    # fill DP
    for i in range(n - 1, -1, -1):
        t = tokens[i]
        L = len(t)
        for j in range(m, -1, -1):
            best = INF
            best_act = None
            best_d = -1  # 当前最优匹配的 d_used（用于并列代价时的择优）

            # delete op
            c_del = delete_cost + dp[i + 1][j]
            best = c_del
            best_act = ("delete",)

            # match op
            if j <= m:
                cands = _candidates_for_token(t, asr_text, j, max_insert)
                for k, matched_positions in cands:
                    d_used = (k - j) - L
                    c2 = d_used + dp[i + 1][k]
                    if c2 < best:
                        best = c2
                        best_act = ("match", k, matched_positions)
                        best_d = d_used
                    elif c2 == best:
                        # tie-break：匹配优先；匹配对匹配时，d_used 更大者优先（把插入并给当前 token）
                        if best_act is not None and best_act[0] == "delete":
                            best_act = ("match", k, matched_positions)
                            best_d = d_used
                        elif best_act is not None and best_act[0] == "match" and d_used > best_d:
                            best_act = ("match", k, matched_positions)
                            best_d = d_used

            dp[i][j] = best
            back[i][j] = best_act

    # reconstruct
    actions: List[_Action] = []
    i = 0
    j = 0
    feasible = True
    while i < n:
        act = back[i][j]
        if act is None:
            feasible = False
            break
        if act[0] == "delete":
            actions.append(_Action(kind="delete", tok_idx=i, token=tokens[i]))
            i += 1
        elif act[0] == "match":
            k, matched_positions = act[1], act[2]
            span = asr_text[j:k]
            used = set(matched_positions)
            inserted = "".join(ch for idx, ch in enumerate(span) if idx not in used)
            actions.append(
                _Action(
                    kind="match",
                    tok_idx=i,
                    token=tokens[i],
                    text_start=j,
                    text_end=k,
                    inserted_chars=inserted,
                    matched_positions=matched_positions,
                )
            )
            i += 1
            j = k
        else:
            feasible = False
            break

    stitched = "".join(asr_text[a.text_start : a.text_end] for a in actions if a.kind == "match")
    success = feasible and (i == n) and (j == len(asr_text)) and (dp[0][0] < INF) and (stitched == asr_text)

    # build aligned output per original token
    aligned_per_token: List[Dict[str, Any]] = []
    for a in actions:
        src = ctc_tokens[a.tok_idx]
        base = {"char": src.get("char"), "start": src.get("start"), "end": src.get("end")}
        if a.kind == "delete":
            rec = dict(base)
            rec.update(
                {
                    "action": "delete",
                    "text_start": None,
                    "text_end": None,
                    "span_text": "",
                    "inserted_chars": "",
                    "insertions_used": None,
                }
            )
        else:
            span_text = asr_text[a.text_start : a.text_end]
            rec = dict(base)
            rec.update(
                {
                    "action": "match",
                    "text_start": a.text_start,
                    "text_end": a.text_end,
                    "span_text": span_text,
                    "inserted_chars": a.inserted_chars,
                    "insertions_used": (a.text_end - a.text_start) - len(a.token),
                }
            )
        aligned_per_token.append(rec)

    out = {
        "success": bool(success),
        "stitched_equals_target": bool(stitched == asr_text),
        "total_cost": None if dp[0][0] >= INF else int(dp[0][0]),
        "stats": {
            "tokens_total": n,
            "tokens_matched": sum(1 for a in actions if a.kind == "match"),
            "tokens_deleted": sum(1 for a in actions if a.kind == "delete"),
            "text_len": m,
        },
        "aligned": aligned_per_token,
    }
    if not success:
        # include a short diff hint
        first_diff = None
        for idx, (c1, c2) in enumerate(zip(asr_text, stitched)):
            if c1 != c2:
                first_diff = idx
                break
        if first_diff is None and len(asr_text) != len(stitched):
            first_diff = min(len(asr_text), len(stitched))
        out["first_diff_idx"] = first_diff
    return out


def align_file(input_json_path: str, output_json_path: str, max_insert: int = 2, delete_cost: int = 1) -> None:
    """
    CLI helper: input JSON must have fields:
        {
           "asr_with_punc": "...",
           "ctc_tokens": [ {"char": "...", "start": float, "end": float}, ... ]
        }
    Writes an output JSON with the alignment result.
    """
    import json
    with open(input_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    asr_text = data.get("asr_with_punc") or data.get("asr_text") or data.get("text")
    ctc_tokens = data.get("ctc_tokens") or data.get("ctc") or data.get("tokens")
    if not isinstance(asr_text, str):
        raise ValueError("Missing 'asr_with_punc' string in input JSON")
    if not isinstance(ctc_tokens, list):
        raise ValueError("Missing 'ctc_tokens' list in input JSON")
    result = align_tokens_to_asr(asr_text, ctc_tokens, max_insert=max_insert, delete_cost=delete_cost)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # CLI usage:
    #   python ctc_align.py in.json out.json [max_insert] [delete_cost]
    import sys
    if len(sys.argv) < 3:
        print("Usage: python ctc_align.py <input_json> <output_json> [max_insert=2] [delete_cost=1]")
        sys.exit(2)
    inp, outp = sys.argv[1], sys.argv[2]
    max_ins = int(sys.argv[3]) if len(sys.argv) >= 4 else 2
    del_cost = int(sys.argv[4]) if len(sys.argv) >= 5 else 1
    align_file(inp, outp, max_insert=max_ins, delete_cost=del_cost)
