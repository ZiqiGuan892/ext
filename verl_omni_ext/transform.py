import math
import re


def char_weight(ch: str) -> float:
    """字符时长权重（与数据侧 est_speech_sec 同口径）：汉字 0.22s、英数 0.33s、标点/空白 0.1s。

    只用于字符在 segment 内的线性插值定位，量纲不影响归属比例。
    """
    if re.match(r"[一-鿿]", ch):
        return 0.22
    if re.match(r"[A-Za-z0-9]", ch):
        return 0.33
    return 0.1


def weighted_char_spans(text: str, start: float, end: float):
    """Yield (character, start, end) on the segment clock using char_weight."""
    weights = [char_weight(ch) for ch in text]
    total = sum(weights) or 1.0
    acc = 0.0
    left = start
    for i, (ch, weight) in enumerate(zip(text, weights, strict=True)):
        acc += weight
        right = end if i == len(text) - 1 else start + (acc / total) * (end - start)
        yield ch, left, right
        left = right


def _alloc_unit_texts(messages: list[dict], n_units: int, unit: float, stop_t: float | None) -> list[dict]:
    """messages → 逐 unit 文本归集（输出不再保留逐字时间戳）。

    user ASR 按字符所属 unit（floor）；asst 回复按决策语义（ceil，模型在该
    unit 才生成该字），段尾 clamp 到语音实际所在的最后一个 unit；跨越停止
    时刻的 asst 段按字符插值时刻截断（停止后的计划文本实际未输出）。
    """
    units = [
        {"i": i, "t0": round(i * unit, 4), "t1": round((i + 1) * unit, 4), "user": "", "asst": "", "user_speech": False}
        for i in range(n_units)
    ]
    for msg in messages or []:
        role = msg.get("from")
        if role not in ("user", "asst"):
            continue
        for seg in msg.get("segments") or []:
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            start, end = float(seg.get("start_time") or 0.0), float(seg.get("end_time") or 0.0)
            if role == "user":
                for i in range(n_units):
                    if i * unit < end and (i + 1) * unit > start:
                        units[i]["user_speech"] = True
                drop_after = None
                eff_end = end
            else:
                drop_after = stop_t if (stop_t is not None and start < stop_t) else None
                eff_end = min(end, stop_t) if drop_after is not None else end
            assigned: list[int] = []
            for ch, t, _ in weighted_char_spans(text, start, end):
                if drop_after is not None and t >= drop_after:
                    break
                if role == "user":
                    i = int(t / unit)
                else:
                    # asst 按生成 unit 分配：文本由决策生成、播报滞后约半 unit——
                    # 头 = char 所在 unit（ceil(t)−1，不早于原始时间），尾 =
                    # floor(eff_end/unit) − 1（ack 头 141 / 响应尾 82 两个锚点均吻合）
                    last = max(0, math.floor(eff_end / unit - 1e-9) - 1) if end > start else int(start / unit)
                    i = max(0, min(math.ceil(t / unit - 1e-9) - 1 if end > start else int(start / unit), last))
                if 0 <= i < n_units:
                    units[i][role] += ch
                    if role == "asst":
                        assigned.append(i)
            if role == "asst" and assigned:
                # turn 内无新字/无 token 的 unit 填 <tts_pad>（跨 unit 续播占位，
                # 与 stream 契约一致：token 化后为单 token，决策仍为 speak）
                for i in range(min(assigned), max(assigned) + 1):
                    if not units[i]["asst"]:
                        units[i]["asst"] = "<tts_pad>"
    return units
