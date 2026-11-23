"""
简洁优美的 ls_handler 实现
核心思路：统一先处理成显式 LS 模式，然后根据需要转换
"""
from __future__ import annotations
import torch
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple


@dataclass
class LSConfig:
    """配置类"""
    fps: int = 1
    predict_mode: str = 'listen_speak'  # 'listen_speak' or 'listen_text'
    mode: str = 'explicit'  # 'explicit' or 'implicit'
    stable: bool = False    # 已经废弃，或者在该版本没有用到
    enable_tts_markers: bool = True # 是否启用 TTS 边界标记功能
    add_ls_think_place: bool = False  # 是否在 listen/speak 前加入 <|spk|> 占位符


@dataclass
class LSIds:
    """Token ID 类"""
    audio_id: int
    image_id: int  # <image>
    listen_id: int
    speak_id: int
    unit_start_id: int
    unit_end_id: int
    audio_start_id: int
    audio_end_id: int
    im_start_id: int
    im_end_id: int
    eos_id: int
    dots_id: int = -1
    tts_bos_id: int = -1
    tts_eos_id: int = -1
    unk_id: int = 128244  # visual pad for Qwen Omni
    image_end_id: int = 151670  # </image> / <|vision_end|>
    audio_pad_id: int = -1  # <|audio_pad|>
    spk_id: int = -1  # <|spk|> 占位符 token ID
    interrupt_id: int = -1  # <|interrupt|> 打断标记 token ID
    vision_start_id: int = -1
    vision_end_id: int = -1
    image_pad_id: int = -1
    video_pad_id: int = -1


def _native_audio_span_ends(seq_list: list[int], ids: LSIds) -> list[int]:
    '/ 逐字移植 tiny :49-113。返回原生音频事件位置，且不切开 audio span。'

    if ids.audio_pad_id < 0:
        return []

    span_ends: list[int] = []
    open_start: int | None = None
    payload_positions: set[int] = set()
    for position, token_id in enumerate(seq_list):
        if token_id == ids.audio_start_id:
            if open_start is not None:
                raise ValueError(
                    "nested Qwen3.5 native audio_start in LS input: "
                    f"open_start={open_start}, nested_start={position}"
                )
            open_start = position
            continue
        if token_id == ids.audio_end_id:
            if open_start is None:
                raise ValueError(
                    "Qwen3.5 native audio_end has no matching audio_start in "
                    f"LS input: end={position}"
                )
            interior = seq_list[open_start + 1 : position]
            if not interior or any(
                value != ids.audio_pad_id for value in interior
            ):
                raise ValueError(
                    "Qwen3.5 native LS audio span must contain only one or more "
                    "audio_pad tokens: "
                    f"start={open_start}, end={position}, interior={interior}"
                )
            payload_positions.update(range(open_start + 1, position))
            span_ends.append(position)
            open_start = None

    if open_start is not None:
        raise ValueError(
            "Qwen3.5 native audio_start has no matching audio_end in LS input: "
            f"start={open_start}"
        )
    outside_payload = [
        position
        for position, token_id in enumerate(seq_list)
        if token_id == ids.audio_pad_id and position not in payload_positions
    ]
    if outside_payload:
        raise ValueError(
            "Qwen3.5 native audio_pad occurs outside a paired audio span in LS "
            f"input: positions={outside_payload}"
        )
    return span_ends


def _audio_event_positions(seq_list: list[int], ids: LSIds) -> list[int]:
    """G081 / tiny :116-125。legacy 与 native 两种布局统一后的 LS 触发位置。"""

    positions = [
        position
        for position, token_id in enumerate(seq_list)
        if token_id == ids.audio_id
    ]
    positions.extend(_native_audio_span_ends(seq_list, ids))
    return sorted(set(positions))


def _audio_payload_ids(ids: LSIds) -> set[int]:
    """G081 / tiny :128-135。承载音频输入、绝不可作为语言模型目标的 token。"""

    return {
        token_id
        for token_id in (ids.audio_id, ids.audio_pad_id)
        if token_id >= 0
    }


def _mask_as_numpy(array):
    '把 torch / numpy 统一成 2-D numpy，并给回"怎么还原"的信息。'
    is_torch = hasattr(array, "numpy") and hasattr(array, "dim")
    device = getattr(array, "device", None)
    np_array = array.numpy() if is_torch else np.asarray(array)
    was_1d = np_array.ndim == 1
    if was_1d:
        np_array = np_array[None, :]
    return np_array, is_torch, device, was_1d


def _mask_restore(np_array, is_torch, device, was_1d):
    out = np_array[0] if was_1d else np_array
    if is_torch:
        out = torch.from_numpy(np.ascontiguousarray(out))
        if device is not None:
            out = out.to(device)
    return out


def mask_native_visual_targets(
    input_ids,
    target,
    *,
    vision_start_id: int,
    vision_end_id: int,
    image_pad_id: int = -1,
    video_pad_id: int = -1,
    visual_component_token_ids: Tuple[Tuple[int, ...], ...] = (),
):
    '把 Qwen3.5 的视觉 span 从**已经 next-token 对齐**的 target 里遮掉（）。'
    if vision_start_id < 0 and vision_end_id < 0:
        return target
    if vision_start_id < 0 or vision_end_id < 0:
        raise ValueError(
            "native vision target masking requires both boundary IDs"
        )
    if vision_start_id == vision_end_id:
        raise ValueError("native vision boundary IDs must be distinct")

    seqs, _in_torch, _in_dev, _in_1d = _mask_as_numpy(input_ids)
    masked, tg_torch, tg_dev, tg_1d = _mask_as_numpy(target)
    if seqs.ndim != 2 or masked.ndim != 2:
        raise ValueError(
            "native vision target masking expects 1D or 2D tensors"
        )
    if tuple(seqs.shape) != tuple(masked.shape):
        raise ValueError(
            "native vision input/target shapes differ: "
            f"{tuple(seqs.shape)} != {tuple(masked.shape)}"
        )
    masked = masked.copy()

    pad_ids = {
        int(token_id)
        for token_id in (image_pad_id, video_pad_id)
        if int(token_id) >= 0
    }
    forbidden_ids = {
        int(vision_start_id),
        int(vision_end_id),
        *pad_ids,
    }
    components = tuple(
        tuple(int(token_id) for token_id in component)
        for component in visual_component_token_ids
    )
    if any(not component for component in components):
        raise ValueError("native visual plan contains an empty component")

    for row_index in range(seqs.shape[0]):
        seq = seqs[row_index]
        starts = np.flatnonzero(seq == vision_start_id)
        ends = np.flatnonzero(seq == vision_end_id)
        pad_mask = None
        if pad_ids:
            pad_mask = np.zeros_like(seq, dtype=bool)
            for token_id in pad_ids:
                pad_mask |= seq == token_id
        if starts.size != ends.size:
            raise ValueError(
                "Qwen3.5 native visual boundary counts differ: "
                f"start={starts.size}, end={ends.size}"
            )
        if components and len(components) != starts.size:
            raise ValueError(
                "Qwen3.5 native visual component/span counts differ: "
                f"components={len(components)}, spans={starts.size}"
            )
        if starts.size:
            if bool(np.any(ends <= starts)) or (
                starts.size > 1 and bool(np.any(starts[1:] <= ends[:-1]))
            ):
                raise ValueError(
                    "Qwen3.5 native visual boundaries are nested or "
                    "out of order"
                )
            visual_input_mask = np.zeros_like(seq, dtype=bool)
            for span_index, (start, end) in enumerate(
                zip(starts.tolist(), ends.tolist())
            ):
                visual_input_mask[start : end + 1] = True
                input_range_start = start
                input_range_end = end + 1
                if components:
                    component = components[span_index]
                    component_starts = [
                        index
                        for index, token_id in enumerate(component)
                        if token_id == vision_start_id
                    ]
                    component_ends = [
                        index
                        for index, token_id in enumerate(component)
                        if token_id == vision_end_id
                    ]
                    if (
                        len(component_starts) != 1
                        or len(component_ends) != 1
                        or component_ends[0] <= component_starts[0]
                    ):
                        raise ValueError(
                            "native visual component must contain exactly "
                            "one ordered boundary pair"
                        )
                    input_range_start = start - component_starts[0]
                    input_range_end = input_range_start + len(component)
                    if (
                        input_range_start < 0
                        or input_range_end > seq.size
                        or input_range_start + component_ends[0] != end
                    ):
                        raise ValueError(
                            "native visual component boundaries do not align "
                            "with final input IDs"
                        )
                    expected = np.asarray(component, dtype=seq.dtype)
                    if not np.array_equal(
                        seq[input_range_start:input_range_end], expected
                    ):
                        raise ValueError(
                            "native visual component token IDs do not match "
                            "the final audio input"
                        )

                target_start = max(0, input_range_start - 1)
                masked[row_index, target_start : input_range_end - 1] = -100
        else:
            if pad_mask is not None and bool(np.any(pad_mask)):
                raise ValueError(
                    "Qwen3.5 native visual pad occurs outside a "
                    "vision_start..vision_end span"
                )
            continue

        if pad_mask is not None:
            if bool(np.any(pad_mask & ~visual_input_mask)):
                raise ValueError(
                    "Qwen3.5 native visual pad occurs outside a "
                    "vision_start..vision_end span"
                )

    for token_id in forbidden_ids:
        masked[masked == token_id] = -100
    leaked = np.zeros_like(masked, dtype=bool)
    for token_id in forbidden_ids:
        leaked |= masked == token_id
    if bool(np.any(leaked)):
        raise AssertionError("native visual token leaked into target")

    return _mask_restore(masked, tg_torch, tg_dev, tg_1d)


def apply_tts_markers(ids_list: list, ids: LSIds, config: LSConfig) -> list:
    """
    应用 TTS 边界标记（简化版）
    规则：
    1) 遇到整个序列中的第一个 speak，在其后插入 <tts_bos>
    2) 在插入 <tts_bos> 之后，如后续出现连续 3 个 listen，则把自 <tts_bos> 以来最近一次 speak 单元里的最后一个 ... 改为 <tts_eos>
    3) 末尾兜底：若扫描结束仍未关闭段且存在 ...，则将最近一个 ... 改为 <tts_eos>
    """
    if not config.enable_tts_markers or ids.tts_bos_id == -1 or ids.tts_eos_id == -1:
        return ids_list

    if ids.dots_id == -1:  # 没有 ... 时不处理
        return ids_list

    # 解析 unit 边界并抽取关键信息
    units = []
    current_unit_start = -1

    for i, token_id in enumerate(ids_list):
        if token_id == ids.unit_start_id:
            current_unit_start = i
        elif token_id == ids.unit_end_id and current_unit_start != -1:
            speak_pos = -1
            is_listen = False
            last_dots_pos = -1

            for j in range(current_unit_start, i):
                t = ids_list[j]
                if t == ids.speak_id and speak_pos == -1:
                    speak_pos = j
                elif t == ids.listen_id:
                    is_listen = True
                elif t == ids.dots_id:
                    last_dots_pos = j

            unit_type = 'speak' if speak_pos != -1 else ('listen' if is_listen else 'other')
            units.append({
                'start': current_unit_start,
                'end': i,
                'type': unit_type,
                'speak_pos': speak_pos,
                'last_dots_pos': last_dots_pos,
            })
            current_unit_start = -1

    # 多段扫描：可能出现多次 BOS/EOS，对状态进行重置
    tts_bos_positions = []
    tts_eos_positions = []
    waiting_for_bos = True
    waiting_for_eos = False
    consecutive_listen = 0
    last_dot_since_bos = None

    for u in units:
        if waiting_for_bos:
            # 规则 1：首次遇到 speak，在其后插入 <tts_bos>
            if u['speak_pos'] != -1:
                tts_bos_positions.append(u['speak_pos'] + 1)
                waiting_for_bos = False
                waiting_for_eos = True
                consecutive_listen = 0
                last_dot_since_bos = u['last_dots_pos'] if u['last_dots_pos'] != -1 else None
            continue

        # waiting_for_eos
        if u['type'] == 'speak' and u['last_dots_pos'] != -1:
            last_dot_since_bos = u['last_dots_pos']

        if u['type'] == 'listen':
            consecutive_listen += 1
        else:
            consecutive_listen = 0

        if consecutive_listen >= 3 and last_dot_since_bos is not None:
            # 规则 2：连续三个 listen，关闭当前段，用最近一个 ... -> <tts_eos>
            tts_eos_positions.append(last_dot_since_bos)
            waiting_for_bos = True
            waiting_for_eos = False
            consecutive_listen = 0
            last_dot_since_bos = None

    # 末尾兜底：如果还在等待 eos，则把最近一个 ... 作为 <tts_eos>
    if waiting_for_eos and last_dot_since_bos is not None:
        tts_eos_positions.append(last_dot_since_bos)

    # 先替换 eos（不改变长度），再插入 bos（从后往前，避免位移）
    for pos in tts_eos_positions:
        ids_list[pos] = ids.tts_eos_id

    for pos in sorted(tts_bos_positions, reverse=True):
        ids_list.insert(pos, ids.tts_bos_id)

    # 断言 BOS/EOS 数量相等
    if config.enable_tts_markers:
        bos_count = sum(1 for x in ids_list if x == ids.tts_bos_id)
        eos_count = sum(1 for x in ids_list if x == ids.tts_eos_id)
        assert bos_count == eos_count, f"tts_bos_count ({bos_count}) != tts_eos_count ({eos_count})"

    return ids_list


def process(input_ids: torch.Tensor, ids: LSIds, config: LSConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    主处理函数
    
    步骤：
    1. 统一转换为显式 LS 模式
    2. 应用 TTS markers
    3. 根据配置调整为目标模式
    4. 构建 target
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    # 仅支持 batch_size=1，避免后续 padding 复杂度
    assert input_ids.size(0) == 1, "ls_handler_v2.process 仅支持 batch_size=1"
    
    # Step 1: 统一转换为显式 LS 模式
    processed_ids = convert_to_explicit_ls(input_ids.clone(), ids, config)
    
    # Step 2: 应用 TTS markers（在显式模式下）
    if config.enable_tts_markers:
        seq_list = processed_ids[0].tolist()
        seq_list = apply_tts_markers(seq_list, ids, config)
        processed_ids = torch.tensor(seq_list, device=processed_ids.device, dtype=torch.long).unsqueeze(0)
    
    # Step 3: 仅在 listen_text 模式下先删除 speak（LS -> LT）
    if config.predict_mode == 'listen_text':
        processed_ids = convert_to_listen_text(processed_ids, ids, config)
    
    # Step 4: 构建 target
    target = build_target(processed_ids, ids, config)

    # Step 5: 隐式模式下，删除 listen 与 dots（同时作用于 input 与 target）
    if config.mode == 'implicit':
        processed_ids, target = convert_to_implicit(processed_ids, target, ids)
    
    target = mask_native_visual_targets(
        processed_ids,
        target,
        vision_start_id=ids.vision_start_id,
        vision_end_id=ids.vision_end_id,
        image_pad_id=ids.image_pad_id,
        video_pad_id=ids.video_pad_id,
    )

    return processed_ids, target


def convert_to_explicit_ls(input_ids: torch.Tensor, ids: LSIds, config: LSConfig) -> torch.Tensor:
    """
    统一转换为显式 LS 模式（仅支持 batch_size=1）
    在合适的位置插入 listen/speak/... 等标记
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    assert input_ids.size(0) == 1, "convert_to_explicit_ls 仅支持 batch_size=1"

    device = input_ids.device
    seq = input_ids[0]
    seq_list = seq.tolist()

    audio_event_positions = _audio_event_positions(seq_list, ids)
    has_audio = bool(audio_event_positions)

    # 找到所有 unit
    unit_starts = []
    unit_ends = []
    for i, token_id in enumerate(seq_list):
        if token_id == ids.unit_start_id:
            unit_starts.append(i)
        elif token_id == ids.unit_end_id:
            unit_ends.append(i)

    # 处理每个 unit
    insertions = []  # [(position, tokens_to_insert), ...]

    for start_pos, end_pos in zip(unit_starts, unit_ends):
        insert_positions = []  # 初始化 insert_positions

        if ids.audio_pad_id < 0 and has_audio:
            # Audio: 在合适的 <audio> 位置插入
            audio_positions = []
            for i in range(start_pos, end_pos):
                if seq_list[i] == ids.audio_id:
                    audio_positions.append(i)
        else:
            audio_positions = [
                position
                for position in audio_event_positions
                if start_pos <= position < end_pos
            ]

        if audio_positions:
            if config.fps == 1:
                # 1fps: 只取最后一个
                insert_positions = [audio_positions[-1]]
            else:
                if (
                    ids.audio_pad_id >= 0
                    and config.fps > len(audio_positions)
                ):
                    raise ValueError(
                        "Qwen3.5 native LS fps requires at least one complete "
                        "audio span per sampled event; refusing to duplicate "
                        "an audio_end trigger or split an audio_pad span: "
                        f"fps={config.fps}, complete_events="
                        f"{len(audio_positions)}, unit=({start_pos}, "
                        f"{end_pos})"
                    )
                # 多 fps: 均匀采样，取每段的最后一个
                step = len(audio_positions) // config.fps
                insert_positions = []
                for i in range(config.fps):
                    # 每段的结束位置
                    segment_end = (i + 1) * step - 1
                    if segment_end < len(audio_positions):
                        insert_positions.append(audio_positions[segment_end])
                    elif audio_positions:  # 最后一段可能不足
                        insert_positions.append(audio_positions[-1])
        elif not (ids.audio_pad_id < 0 and has_audio):
            # Image: 在最后一个 </image> 后面插入（强制 1fps）
            last_image_end_pos = -1
            for i in range(start_pos, end_pos):
                if seq_list[i] == ids.image_end_id:
                    last_image_end_pos = i
            if last_image_end_pos != -1:
                insert_positions.append(last_image_end_pos)

        # 处理每个插入位置
        for idx, pos in enumerate(insert_positions):
            # 判断是最后一个位置还是中间位置
            if idx == len(insert_positions) - 1:
                # 最后一个位置，检查到 unit_end
                check_end = end_pos
            else:
                # 中间位置，检查到下一个插入位置
                check_end = insert_positions[idx + 1]

            # 检查这个位置后面是否有文本
            has_text = check_has_text_after(seq_list, pos, check_end, ids)

            if has_text:
                # 有文本：插入 speak（tts_bos 在 apply_tts_markers 中处理）
                if config.add_ls_think_place and ids.spk_id != -1:
                    # 先插入 <|spk|> 占位符，再插入 speak
                    insertions.append((pos + 1, [ids.spk_id, ids.speak_id]))
                else:
                    insertions.append((pos + 1, [ids.speak_id]))

                # 找到文本结束位置，插入 ...（tts_eos 在 apply_tts_markers 中处理）
                text_end = find_text_end(seq_list, pos + 1, check_end, ids)
                if text_end > pos + 1 and ids.dots_id != -1:
                    insertions.append((text_end, [ids.dots_id]))
            else:
                # 无文本：插入 listen
                if config.add_ls_think_place and ids.spk_id != -1:
                    # 先插入 <|spk|> 占位符，再插入 listen
                    insertions.append((pos + 1, [ids.spk_id, ids.listen_id]))
                else:
                    insertions.append((pos + 1, [ids.listen_id]))

    # 应用插入（从后往前，避免索引偏移）
    insertions.sort(key=lambda x: x[0], reverse=True)
    for pos, tokens in insertions:
        seq_list = seq_list[:pos] + tokens + seq_list[pos:]

    return torch.tensor(seq_list, device=device, dtype=torch.long).unsqueeze(0)


def convert_to_listen_text(input_ids: torch.Tensor, ids: LSIds, config: LSConfig) -> torch.Tensor:
    """
    从显式模式转换为隐式 listen_text（仅支持 batch_size=1）
    - 仅删除 speak，listen 和 ... 暂时保留，供 NTP 后整体删除
    - 保留 tts_bos, tts_eos
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    assert input_ids.size(0) == 1, "convert_to_listen_text 仅支持 batch_size=1"

    # 隐式：统一先删除 speak，listen 与 dots 保留，供后续在 NTP 后整体删除
    # [numpy 化] bool 掩码索引 seq[mask] 在 msadapter CPU 后端不可靠，走 numpy 再转回
    device = input_ids.device
    seq = input_ids[0]
    seq_np = seq.numpy() if hasattr(seq, "numpy") else np.asarray(seq)
    filtered = seq_np[seq_np != ids.speak_id]
    return torch.from_numpy(filtered).to(device)[None, :]


def convert_to_implicit(input_ids: torch.Tensor, target: torch.Tensor, ids: LSIds) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将显式/隐式中间态转换为最终隐式：
    - 同步从 input_ids 与 target 中删除 listen 与 dots 位置
    - 仅支持 batch_size=1
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if target.dim() == 1:
        target = target.unsqueeze(0)
    assert input_ids.size(0) == 1 and target.size(0) == 1, "convert_to_implicit 仅支持 batch_size=1"

    # [numpy 化] bool 掩码同时作用于 input 与 target，走 numpy 再转回
    in_device = input_ids.device
    tgt_device = target.device
    seq = input_ids[0]
    tgt = target[0]
    seq_np = seq.numpy() if hasattr(seq, "numpy") else np.asarray(seq)
    tgt_np = tgt.numpy() if hasattr(tgt, "numpy") else np.asarray(tgt)
    if ids.dots_id != -1:
        mask = (seq_np != ids.listen_id) & (seq_np != ids.dots_id)
    else:
        mask = (seq_np != ids.listen_id)

    new_input = torch.from_numpy(seq_np[mask]).to(in_device)[None, :]
    new_target = torch.from_numpy(tgt_np[mask]).to(tgt_device)[None, :]
    return new_input, new_target


def build_target(input_ids: torch.Tensor, ids: LSIds, config: LSConfig) -> torch.Tensor:
    """
    构建 target（仅支持 batch_size=1）
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    assert input_ids.size(0) == 1, "build_target 仅支持 batch_size=1"

    # [numpy 化] full_like / torch.where / 标量 .item() 迭代赋值在 msadapter CPU 后端
    # 均不可靠，中间计算全走 numpy，出口 torch.from_numpy 转回（下游契约 [1, L] 不变）。
    # ⚠ 未经运行验证：当前 stage1 数据 use_ls_handler+duplex 未触发，需 ls 数据到位后验证。
    device = input_ids.device
    seq_t = input_ids[0]
    seq = seq_t.numpy() if hasattr(seq_t, "numpy") else np.asarray(seq_t)

    # 默认 NTP
    target = np.full_like(seq, -100)
    if len(seq) > 1:
        target[:-1] = seq[1:]

    seq_list = seq.tolist()
    audio_event_positions = _audio_event_positions(seq_list, ids)
    audio_payload_ids = _audio_payload_ids(ids)
    has_audio = bool(audio_event_positions)

    # 设置需要忽略的 tokens（始终不预测的）
    ignore_ids = {
        ids.unit_start_id,
        ids.unit_end_id,
        ids.audio_start_id,
        ids.audio_end_id,
        ids.im_start_id,
        ids.im_end_id,
        ids.eos_id,
        ids.image_id,
        ids.unk_id,
        ids.interrupt_id,
    }
    if ids.audio_pad_id not in (-1, None):
        ignore_ids.add(ids.audio_pad_id)
    ignore_ids.update(
        token_id
        for token_id in (
            ids.vision_start_id,
            ids.vision_end_id,
            ids.image_pad_id,
            ids.video_pad_id,
        )
        if token_id >= 0
    )

    # 在显式模式下，listen 不预测，dots 也不预测
    if config.mode == 'explicit':
        ignore_ids.add(ids.listen_id)
        if ids.dots_id != -1:
            ignore_ids.add(ids.dots_id)
    # 在隐式模式下，listen 和 dots 已经从 input_ids 中删除了，所以不需要处理

    # tts_eos 总是不预测（它是特殊的结束标记）
    if ids.tts_eos_id != -1:
        ignore_ids.add(ids.tts_eos_id)

    # 根据数据类型添加更多忽略 IDs
    # 如果有 audio，则 </image> 不用于预测，应该忽略
    # 如果只有 image，则 </image> 用于预测，不应该忽略
    if has_audio:
        ignore_ids.add(ids.image_end_id)  # 有 audio 时，</image> 不用于预测
    else:
        ignore_ids.update(audio_payload_ids)

    # 应用忽略规则（numpy 向量化：ignore 集合 -> isin 掩码）
    target[np.isin(seq, np.array(list(ignore_ids)))] = -100

    # 特殊处理
    # 1. im_start 到 im_end 之间全部 -100
    im_starts = np.where(seq == ids.im_start_id)[0]
    im_ends = np.where(seq == ids.im_end_id)[0]
    for start, end in zip(im_starts, im_ends):
        if end > start:
            target[start:end+1] = -100

    if config.mode == 'explicit':
        # 2. listen 后面的 token 设为 -100
        listen_positions = np.where(seq == ids.listen_id)[0]
        for pos in listen_positions:
            if pos < len(target) - 1:
                target[pos + 1] = -100

        # 4. ... 后面的 token 设为 -100
        if ids.dots_id != -1:
            dots_positions = np.where(seq == ids.dots_id)[0]
            for pos in dots_positions:
                if pos < len(target) - 1:
                    target[pos + 1] = -100

        if ids.audio_pad_id >= 0:
            for event_position in audio_event_positions:
                if (
                    seq_list[event_position] == ids.audio_end_id
                    and event_position < len(target) - 1
                    and seq_list[event_position + 1]
                    in (ids.listen_id, ids.speak_id)
                ):
                    target[event_position] = seq[event_position + 1]

    # 5. 在隐式 listen_text 模式下的特殊处理
    # 注意：listen 和 ... 已经在 convert_to_implicit 中从 input_ids 删除了
    # 所以这里主要是恢复预测位置
    if config.mode == 'implicit' and config.predict_mode == 'listen_text':
        # 找到每个 unit 的预测位置
        unit_starts = np.where(seq == ids.unit_start_id)[0]
        unit_ends = np.where(seq == ids.unit_end_id)[0]

        for start, end in zip(unit_starts, unit_ends):
            if has_audio:
                unit_positions = [
                    position
                    for position in audio_event_positions
                    if int(start) <= position < int(end)
                ]

                if unit_positions:
                    # 根据 fps 选择预测位置
                    if config.fps == 1:
                        predict_positions = [unit_positions[-1]]
                    else:
                        # 多 fps：均匀采样
                        step = max(1, len(unit_positions) // config.fps)
                        predict_positions = unit_positions[::step][:config.fps]

                    for predict_pos in predict_positions:
                        if predict_pos < len(target) - 1:
                            # 恢复这个位置的预测
                            target[predict_pos] = seq[predict_pos + 1]
            else:
                # 找到这个 unit 内的 </image>
                # 找到这个 unit 内的 audio
                unit_positions = []
                for i in range(start, end):
                    if seq[i] == ids.image_end_id:
                        unit_positions.append(i)

                if unit_positions:
                    # image 强制 1fps
                    predict_pos = unit_positions[0]  # 只取第一个 </image>
                    if predict_pos < len(target) - 1:
                        # 恢复这个位置的预测
                        target[predict_pos] = seq[predict_pos + 1]

    # 6. 最终排查：确保 target 中不包含禁忌 tokens
    final_forbidden_ids = {
        ids.unit_start_id,
        ids.unit_end_id,
        ids.audio_id,
        ids.image_id,
        ids.image_end_id,
        ids.audio_start_id,
        ids.audio_end_id,
        ids.im_start_id,
        ids.im_end_id,
        ids.unk_id,
        ids.spk_id,
        ids.interrupt_id,
    }
    if ids.audio_pad_id not in (-1, None):
        final_forbidden_ids.add(ids.audio_pad_id)
    final_forbidden_ids.update(
        token_id
        for token_id in (
            ids.vision_start_id,
            ids.vision_end_id,
            ids.image_pad_id,
            ids.video_pad_id,
        )
        if token_id >= 0
    )

    # 检查 target 中的每个值，如果是禁忌 token 则设为 -100（numpy 向量化）
    target[np.isin(target, np.array(list(final_forbidden_ids)))] = -100

    # 出口转回 tensor：下游按 [1, L] tensor 消费（对应原 .unsqueeze(0)）
    return torch.from_numpy(target).to(device)[None, :]


def check_has_text_after(seq_list: list, pos: int, end_pos: int, ids: LSIds) -> bool:
    """
    检查位置后面是否有文本（非特殊 token）
    """
    if pos >= end_pos - 1:
        return False
    
    # 需要被设为 -100 的 tokens（表示没有文本）
    ignore_tokens = {
        ids.unit_start_id, ids.unit_end_id,
        ids.image_id, ids.unk_id,  # <image> 和 <unk> 总是忽略
        ids.audio_id, ids.image_end_id,  # <audio> 和 </image> 是预测位置标记
        ids.audio_start_id, ids.audio_end_id,
        ids.im_start_id, ids.im_end_id,
    }
    ignore_tokens.update(
        token_id
        for token_id in (
            ids.vision_start_id,
            ids.vision_end_id,
            ids.image_pad_id,
            ids.video_pad_id,
        )
        if token_id >= 0
    )
    
    for i in range(pos + 1, end_pos):
        if i < len(seq_list) and seq_list[i] not in ignore_tokens:
            return True
    
    return False


def find_text_end(seq_list: list, start: int, end: int, ids: LSIds) -> int:
    """
    找到文本的结束位置
    """
    # 遇到这些 token 时终止文本
    boundary_tokens = {
        ids.unit_end_id,
        ids.audio_id,  # 下一个预测位置
        ids.image_end_id,  # 下一个预测位置
    }
    if ids.audio_pad_id >= 0:
        boundary_tokens.update(
            token_id
            for token_id in (
                ids.audio_start_id,
                ids.audio_pad_id,
            )
            if token_id >= 0
        )
    
    text_end = start
    for i in range(start, end):
        if i < len(seq_list):
            if seq_list[i] in boundary_tokens:
                break
            text_end = i + 1
    
    return text_end
