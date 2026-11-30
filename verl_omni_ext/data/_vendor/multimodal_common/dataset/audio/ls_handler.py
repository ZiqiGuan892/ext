"""
Listen/Speak 处理模块
基于 ids 操作，参考 itembuilder 实现
"""
from __future__ import annotations
import torch
from dataclasses import dataclass


class LSConfig:
    """配置类"""
    def __init__(self):
        # 预测频率（1=只最后，>1 时要求整除 unit 内目标 token 数）
        self.fps = 1
        
        # 预测内容：默认 listen_speak（交替在各 unit 末尾插入 listen/speak）
        self.predict_mode = 'listen_speak'
        
        # 模式：默认 explicit（显式在 ids 中插入 token）
        self.mode = 'explicit'
        
        # 是否执行 stable 调整（调整 audio/image token 间隔）
        self.stable = False
        # stable 模式下，每个间隔的最大 token 数
        # listen_speak 时需要2（listen+speak），listen_text 时需要1
        self.stable_max_interval = 2
        # buffer 最大大小
        self.max_buffer_size = 5
        
        # TTS 边界标记功能
        self.enable_tts_markers = False  # 是否启用 TTS 边界标记

        # add ls think place
        self.add_ls_think_place = False
    
    def validate(self):
        """验证配置合法性"""
        if self.predict_mode == 'listen_speak' and self.mode == 'implicit':
            raise ValueError("listen_speak mode requires explicit mode")
        
        if self.stable and self.predict_mode == 'listen_speak':
            if self.stable_max_interval < 2:
                raise ValueError("stable_max_interval must be >= 2 for listen_speak mode")


@dataclass
class LSIds:
    """模型相关特殊 token 的 id 集合。所有函数基于 ids 工作，不再传 tokenizer。"""
    audio_id: int
    image_id: int  # <image> token
    listen_id: int
    speak_id: int
    unit_start_id: int
    unit_end_id: int
    audio_start_id: int
    audio_end_id: int
    im_start_id: int
    im_end_id: int
    eos_id: int
    dots_id: int = -1  # ... token ID (用于标记 speak 结束)
    tts_bos_id: int = -1  # TTS 开始标记
    tts_eos_id: int = -1  # TTS 结束标记
    image_end_id: int = -1  # </image> token
    unk_id: int = -1
    spk_id: int = -1  # <|spk|> 占位符 token ID


def apply_tts_markers(ids_list, ids: LSIds, config: LSConfig):
    """
    应用 TTS 边界标记（成对出现）
    
    规则：
    1. 当从 listen 转换到 speak 时，在 speak 后插入 <tts_bos>
    2. 当检测到连续 3 个 listen 时，将之前最后一个 ... 替换为 <tts_eos>
    3. 序列的最后一个 ... 也替换为 <tts_eos>（确保成对）
    
    这确保了 tts_bos 和 tts_eos 总是成对出现，包围着 TTS 生成的内容
    
    返回：
        (ids_list, tts_bos_positions, tts_eos_positions) - 处理后的列表和插入位置
    """
    if not config.enable_tts_markers or ids.tts_bos_id == -1 or ids.tts_eos_id == -1:
        return ids_list, [], []
    
    if ids.dots_id == -1:  # 如果没有 dots_id，不处理
        return ids_list, [], []
    
    # 分析 unit 结构
    units = []
    current_unit_start = -1
    
    for i, token_id in enumerate(ids_list):
        if token_id == ids.unit_start_id:
            current_unit_start = i
        elif token_id == ids.unit_end_id and current_unit_start != -1:
            # 检查这个 unit 是 listen 还是 speak
            has_speak = False
            has_listen = False
            has_text = False
            speak_pos = -1
            dots_pos = -1
            text_start_pos = -1
            
            for j in range(current_unit_start, i):
                if ids_list[j] == ids.speak_id:
                    has_speak = True
                    # 记录第一个 speak 的位置（用于 tts_bos）
                    if speak_pos == -1:
                        speak_pos = j
                elif ids_list[j] == ids.listen_id:
                    has_listen = True
                elif ids_list[j] == ids.dots_id:
                    dots_pos = j
                elif ids_list[j] != ids.audio_id and ids_list[j] != ids.unit_start_id and text_start_pos == -1:
                    # 检测到非 audio 的内容（文本）
                    has_text = True
                    text_start_pos = j
            
            # 判断 unit 类型
            if has_speak:
                unit_type = 'speak'
            elif has_text and not has_listen:
                # implicit + listen_text 模式下的有文本 unit
                unit_type = 'text'
            elif has_listen:
                unit_type = 'listen'
            else:
                unit_type = 'unknown'
                
            units.append({
                'start': current_unit_start,
                'end': i,
                'type': unit_type,
                'speak_pos': speak_pos,
                'dots_pos': dots_pos,
                'text_start_pos': text_start_pos
            })
            current_unit_start = -1
    
    # 两个状态：等待加 bos 和 等待加 eos
    # 初始状态：等待加 bos
    waiting_for_bos = True
    waiting_for_eos = False
    speak_dots_positions = []  # 记录当前 TTS 段中所有 speak unit 的 ... 位置
    
    tts_bos_positions = []  # 记录 tts_bos 插入位置
    tts_eos_positions = []  # 记录 tts_eos 替换位置
    
    for i in range(len(units)):
        current_type = units[i]['type']
        prev_type = units[i-1]['type'] if i > 0 else None
        
        # 状态1：等待加 bos - 第一个 speak 或从 listen 转到 speak
        if waiting_for_bos and current_type == 'speak':
            # 条件：要么是第一个 speak unit，要么是从 listen 转到 speak
            if prev_type is None or prev_type == 'listen':
                # 在第一个 speak 后面插入 tts_bos
                if units[i]['speak_pos'] != -1:
                    # speak_pos 记录了第一个 speak 的位置
                    tts_bos_positions.append(units[i]['speak_pos'] + 1)
                    # 切换到等待加 eos 状态
                    waiting_for_bos = False
                    waiting_for_eos = True
                    speak_dots_positions = []  # 清空之前的记录
        
        # 收集当前 TTS 段中所有的 speak ... 位置
        if waiting_for_eos and current_type == 'speak' and units[i]['dots_pos'] != -1:
            speak_dots_positions.append(units[i]['dots_pos'])
        
        # 状态2：等待加 eos - 检测连续 3 个 listen
        if waiting_for_eos and i >= 2:
            # 检查是否有连续 3 个 listen
            if (current_type == 'listen' and 
                units[i-1]['type'] == 'listen' and 
                units[i-2]['type'] == 'listen'):
                
                # 将这段 TTS 中所有的 ... 替换为 tts_eos（取最后一个）
                if speak_dots_positions:
                    # 只把最后一个 ... 替换为 tts_eos
                    tts_eos_positions.append(speak_dots_positions[-1])
                    # 切换回等待加 bos 状态
                    waiting_for_eos = False
                    waiting_for_bos = True
                    speak_dots_positions = []
    
    # 重要：如果还在等待 eos 状态，说明没有遇到连续3个listen
    # 那么序列的最后一个 ... 应该替换为 tts_eos（确保成对）
    if waiting_for_eos and speak_dots_positions:
        # 只把最后一个 ... 替换为 tts_eos
        tts_eos_positions.append(speak_dots_positions[-1])
    
    # 执行替换（... -> tts_eos）
    for pos in tts_eos_positions:
        ids_list[pos] = ids.tts_eos_id
    
    # 从后往前执行插入（避免索引偏移）
    for pos in sorted(tts_bos_positions, reverse=True):
        ids_list.insert(pos, ids.tts_bos_id)
    
    # 断言1：确保 tts_bos 和 tts_eos 成对
    assert len(tts_bos_positions) == len(tts_eos_positions), \
        f"TTS markers not paired! bos_count={len(tts_bos_positions)}, eos_count={len(tts_eos_positions)}"
    
    # 断言2：如果有 tts_eos，确保最后一个 token 不是 ... (应该是 tts_eos 收尾)
    if tts_eos_positions:  # 如果有 tts_eos
        # 找到序列中最后一个 dots 或 tts_eos 的位置
        last_dots_or_eos_pos = -1
        for i in range(len(ids_list) - 1, -1, -1):
            if ids_list[i] == ids.dots_id or ids_list[i] == ids.tts_eos_id:
                last_dots_or_eos_pos = i
                break
        
        if last_dots_or_eos_pos != -1:
            assert ids_list[last_dots_or_eos_pos] == ids.tts_eos_id, \
                f"Last end marker should be tts_eos, not '...'!"
    
    return ids_list, tts_bos_positions, tts_eos_positions


def adjust_token_intervals(input_ids, ids: LSIds, config: LSConfig):
    """
    处理 token 间隔：
    - stable=True: 调整间隔，buffer机制
    - stable=False + explicit: 只插入 listen/speak
    
    Returns:
        (adjusted_ids, success) - 处理后的 ids 和是否成功
    """
    if input_ids.dim() == 2:
        input_ids = input_ids[0]
    
    # 如果不是 stable 且是 explicit，执行简单插入
    if not config.stable and config.mode == 'explicit':
        ids_list = input_ids.tolist()
        
        # 按 unit 处理，从后往前避免索引偏移
        # 1. 找到所有的 unit 边界
        units = []
        unit_start = -1
        for i, token_id in enumerate(ids_list):
            if token_id == ids.unit_start_id:
                unit_start = i
            elif token_id == ids.unit_end_id and unit_start != -1:
                units.append((unit_start, i))
                unit_start = -1
        
        # 2. 从后往前处理每个 unit
        for unit_start, unit_end in reversed(units):
            # 判断是使用 audio 还是 image
            has_audio = False
            has_image = False
            audio_positions = []
            image_end_positions = []
            
            for i in range(unit_start + 1, unit_end):
                if ids_list[i] == ids.audio_id:
                    audio_positions.append(i)
                    has_audio = True
                elif ids_list[i] == ids.image_end_id:
                    image_end_positions.append(i)
                    has_image = True
            
            # 确定插入位置
            if has_audio:
                # 使用 audio positions
                positions_to_use = audio_positions
            elif has_image:
                # 使用 image end positions（强制 1fps）
                positions_to_use = image_end_positions[:1] if image_end_positions else []
                config.fps = 1  # image 强制 1fps

            else:
                continue
            
            if not positions_to_use:
                continue
            
            # 根据 fps 确定需要插入的位置
            unit_len = len(positions_to_use)
            if unit_len % config.fps != 0:
                # 如果不能整除，跳过或报错
                continue
            
            step = unit_len // config.fps
            insert_positions = []
            for j in range(1, config.fps + 1):
                idx_in_unit = j * step - 1
                insert_positions.append(positions_to_use[idx_in_unit])
            
            if config.predict_mode == 'listen_speak':
                # 准备要插入的内容列表：(位置, token_id)
                insertions = []
                
                # 处理每个插入位置
                for i, pos in enumerate(insert_positions):
                    # 确定这个位置后面的范围
                    if i == len(insert_positions) - 1:
                        # 最后一个插入位置，检查到 unit_end
                        check_start = pos + 1
                        check_end = unit_end
                    else:
                        # 检查到下一个插入位置
                        check_start = pos + 1
                        check_end = insert_positions[i + 1] + 1
                    
                    # 检查这个范围内是否有文本
                    # 需要被设为 -100 的 tokens（表示没有文本）
                    ignore_tokens = {
                        ids.audio_id, ids.image_id, ids.unit_end_id,
                        ids.unit_start_id, ids.audio_start_id, ids.audio_end_id,
                        ids.im_start_id, ids.im_end_id
                    }
                    
                    has_text = False
                    text_end_pos = check_start  # 文本结束的位置
                    for j in range(check_start, check_end):
                        if j < len(ids_list):
                            if ids_list[j] not in ignore_tokens:
                                has_text = True
                                text_end_pos = j + 1  # 更新文本结束位置
                    
                    # 插入 listen 或 speak
                    if has_text:
                        if config.add_ls_think_place and ids.ls_think_id != -1:
                            insertions.append((pos + 1, [ids.ls_think_id, ids.speak_id]))
                        else:
                            insertions.append((pos + 1, ids.speak_id))
                        # 在文本结束后插入 ...
                        if ids.dots_id != -1:
                            insertions.append((text_end_pos, ids.dots_id))
                    else:
                        if config.add_ls_think_place and ids.ls_think_id != -1:
                            insertions.append((pos + 1, [ids.ls_think_id, ids.listen_id]))
                        else:
                            insertions.append((pos + 1, ids.listen_id))
                
                # 从后往前插入，避免索引偏移
                for pos, token_id in reversed(insertions):
                    ids_list.insert(pos, token_id)
        
        # 应用 TTS 标记（如果启用）
        ids_list, _, _ = apply_tts_markers(ids_list, ids, config)
        
        return torch.tensor(ids_list, device=input_ids.device), True
    
    # 以下是 stable 模式的原有逻辑
    # 自动选择 audio 或 image
    has_audio = (input_ids == ids.audio_id).any()
    target_id = ids.audio_id if has_audio else ids.image_id
    
    # 找到所有目标 token 位置
    positions = torch.where(input_ids == target_id)[0].tolist()
    
    if len(positions) < 2:
        return input_ids, True  # 少于2个，无需调整
    
    # 收集需要后移的 token
    buffer_tokens = []
    new_input_ids = []
    last_processed_pos = 0
    
    for i in range(len(positions) - 1):
        start_pos = positions[i]
        end_pos = positions[i + 1]
        
        # 添加从上次处理位置到当前 token
        new_input_ids.extend(input_ids[last_processed_pos:start_pos + 1].tolist())
        
        # 获取两个 token 之间的内容
        between_tokens = input_ids[start_pos + 1:end_pos]
        
        # 检查是否有 special token
        special_ids = {ids.unit_start_id, ids.unit_end_id, ids.audio_start_id, 
                      ids.audio_end_id, ids.im_start_id, ids.im_end_id}
        has_special = any(t.item() in special_ids for t in between_tokens)
        
        if has_special:
            # 有 special token，分段处理（主要是 </unit>）
            unit_end_positions = [j for j, t in enumerate(between_tokens) 
                                 if t.item() == ids.unit_end_id]
            
            if unit_end_positions:
                current_pos = 0
                for unit_end_pos in unit_end_positions:
                    # 处理到 </unit> 之前的部分
                    segment = between_tokens[current_pos:unit_end_pos]
                    interval_len = len(segment)
                    
                    if interval_len == 0:
                        # 间隔为0，模型在听，填充 listen
                        if buffer_tokens:
                            # 优先使用 buffer
                            new_input_ids.append(buffer_tokens.pop(0))
                        else:
                            # 填充 listen（表示模型在听）
                            new_input_ids.append(ids.listen_id)
                    else:
                        # 有 token，这是模型要说的内容
                        if config.predict_mode == 'listen_speak':
                            # 先加 speak 标记，表示模型要说话
                            new_input_ids.append(ids.speak_id)
                            # 然后是实际内容（限制在 stable_max_interval-1 个）
                            max_content = config.stable_max_interval - 1
                            if interval_len <= max_content:
                                new_input_ids.extend(segment.tolist())
                            else:
                                new_input_ids.extend(segment[:max_content].tolist())
                                buffer_tokens.extend(segment[max_content:].tolist())
                        else:
                            # listen_text 模式，直接添加内容
                            if interval_len <= config.stable_max_interval:
                                new_input_ids.extend(segment.tolist())
                            else:
                                new_input_ids.extend(segment[:config.stable_max_interval].tolist())
                                buffer_tokens.extend(segment[config.stable_max_interval:].tolist())
                        
                        if len(buffer_tokens) > config.max_buffer_size:
                            return input_ids, False
                    
                    # 添加 </unit>
                    new_input_ids.append(between_tokens[unit_end_pos].item())
                    current_pos = unit_end_pos + 1
                
                # 处理最后一个 </unit> 之后的部分
                if current_pos < len(between_tokens):
                    new_input_ids.extend(between_tokens[current_pos:].tolist())
            else:
                new_input_ids.extend(between_tokens.tolist())
        else:
            # 没有 special token
            interval_len = len(between_tokens)
            
            if interval_len == 0:
                if buffer_tokens:
                    new_input_ids.append(buffer_tokens.pop(0))
                else:
                    # 间隔为0，填充 listen
                    new_input_ids.append(ids.listen_id)
            else:
                # 有内容
                if config.predict_mode == 'listen_speak':
                    # 先加 speak，再加内容
                    new_input_ids.append(ids.speak_id)
                    max_content = config.stable_max_interval - 1
                    if interval_len <= max_content:
                        new_input_ids.extend(between_tokens.tolist())
                    else:
                        new_input_ids.extend(between_tokens[:max_content].tolist())
                        buffer_tokens.extend(between_tokens[max_content:].tolist())
                else:
                    # listen_text 模式
                    if interval_len <= config.stable_max_interval:
                        new_input_ids.extend(between_tokens.tolist())
                    else:
                        new_input_ids.extend(between_tokens[:config.stable_max_interval].tolist())
                        buffer_tokens.extend(between_tokens[config.stable_max_interval:].tolist())
                
                if len(buffer_tokens) > config.max_buffer_size:
                    return input_ids, False
        
        last_processed_pos = end_pos
    
    # 添加最后的部分
    new_input_ids.extend(input_ids[last_processed_pos:].tolist())
    
    # 添加 buffer 中剩余的 token
    new_input_ids.extend(buffer_tokens)
    
    # 应用 TTS 标记（如果启用）
    new_input_ids, _, _ = apply_tts_markers(new_input_ids, ids, config)
    
    return torch.tensor(new_input_ids, device=input_ids.device), True


def get_prediction_positions(input_ids, ids: LSIds, config: LSConfig):
    if input_ids.dim() == 2:
        input_ids = input_ids[0]
    
    # 目标 token 类型选择：优先 audio，无则回退 image（无需配置）
    has_audio = (input_ids == ids.audio_id).any().item()
    chosen_type = 'audio' if has_audio else 'image'
    if chosen_type == 'audio':
        token_id = ids.audio_id
        unit_end_id = ids.unit_end_id
    elif chosen_type == 'image':
        token_id = ids.image_id
        unit_end_id = ids.unit_end_id
    else:
        raise ValueError("Unknown chosen_type")
    
    # 按 unit 切分：通过相应的 unit 结束符（</unit> 或 <|im_end|>）
    all_positions = torch.where(input_ids == token_id)[0].tolist()
    if not all_positions:
        return []

    # 收集各 unit 内 token 索引
    unit_end_idxs = torch.where(input_ids == unit_end_id)[0].tolist()
    predict_positions = []
    start_cursor = 0
    for end_idx in unit_end_idxs:
        # 当前 unit 范围：start_cursor..end_idx 之间的 token_id
        unit_positions = [p for p in all_positions if start_cursor <= p < end_idx]
        start_cursor = end_idx + 1
        if not unit_positions:
            continue
        unit_len = len(unit_positions)
        # fps 采样：要求 unit_len 能被 fps 整除，否则报错
        if unit_len % config.fps != 0:
            raise ValueError(f"unit has {unit_len} target tokens, not divisible by fps={config.fps}")
        step = unit_len // config.fps
        # 取每段的最后一个（均匀采样，且 fps=1 时即最后一个）
        for j in range(1, config.fps + 1):
            idx_in_unit = j * step - 1
            predict_positions.append(unit_positions[idx_in_unit])

    return predict_positions





def process(input_ids, ids: LSIds, config: LSConfig):
    """
    统一处理接口
    
    流程：
    1. 验证配置
    2. 调用 adjust_token_intervals（根据 stable 和 mode 决定行为）
    3. 构建 target
    """
    # 验证配置
    config.validate()
    
    # 处理输入格式
    if isinstance(input_ids, list):
        input_ids = input_ids[0] if len(input_ids) > 0 and isinstance(input_ids[0], torch.Tensor) else torch.tensor(input_ids[0] if len(input_ids) > 0 else [])
    
    # 确保是 2D
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    
    # Step 1: 处理 token（stable 调整或显式插入）
    if config.stable or config.mode == 'explicit':
        adjusted_ids, success = adjust_token_intervals(input_ids[0], ids, config)
        if not success:
            raise ValueError("Buffer overflow during token interval adjustment")
        input_ids = adjusted_ids.unsqueeze(0) if adjusted_ids.dim() == 1 else adjusted_ids
    elif config.mode == 'implicit' and config.predict_mode == 'listen_text':
        # 对于 implicit + listen_text，先按 explicit + listen_speak 模式处理，再移除 speak 和 listen
        temp_config = LSConfig()
        temp_config.mode = 'explicit'
        temp_config.predict_mode = 'listen_speak'
        temp_config.fps = config.fps
        temp_config.stable = config.stable
        temp_config.enable_tts_markers = config.enable_tts_markers
        # 验证临时配置
        temp_config.validate()
        
        # 先插入 speak、... 和 TTS markers
        adjusted_ids, success = adjust_token_intervals(input_ids[0], ids, temp_config)
        if not success:
            raise ValueError("Buffer overflow during token interval adjustment")
        
        # 然后移除所有 speak、listen 和 ... tokens（在 implicit 模式下这些都是隐式的）
        ids_list = adjusted_ids.tolist()
        ids_list = [token_id for token_id in ids_list if token_id != ids.speak_id and token_id != ids.listen_id and token_id != ids.dots_id]
        
        input_ids = torch.tensor(ids_list, device=input_ids.device).unsqueeze(0)
    
    # Step 2: 构建 target（统一的方式）
    target = build_target(input_ids, ids, config)
    
    return input_ids, target


def build_target(input_ids, ids: LSIds, config: LSConfig):
    """
    构建 target（统一的 target 构建）
    
    规则：
    1. <|im_start|> 到 <|im_end|> 及它们本身：不预测
    2. <unit> 和 </unit>：不预测
    3. <|listen|> 及其下一个位置：不预测
    4. <|speak|> 本身不预测，但下一个位置正常预测
    5. ... (EOS token) 本身及其下一个位置：不预测
    6. <|audio|> 或 <|image|>：
       - 显式模式：下一个是 listen/speak 则预测，下一个是 audio/image 则不预测
       - 隐式模式：根据插入逻辑决定
    """
    if input_ids.dim() == 2:
        input_ids = input_ids[0]
    
    device = input_ids.device
    tgt = torch.full_like(input_ids, -100)
    tgt[:-1] = input_ids[1:]  # 默认 NTP
    
    # 1. 基础 special tokens 设为 -100（不包括 speak，因为 speak 要预测下一个 token）
    # 注意：tts_bos 不包括，因为它们需要被预测
    special_ids_basic = {ids.unit_start_id, ids.unit_end_id, ids.audio_start_id,
                         ids.audio_end_id, ids.im_start_id, ids.im_end_id, 
                         ids.listen_id, ids.image_id, ids.unk_id}  # 注意：不包括 speak_id
    
    # 添加 TTS 标记（如果存在）
    if ids.tts_eos_id != -1:
        special_ids_basic.add(ids.tts_eos_id)
    
    special_mask = torch.isin(input_ids, torch.tensor(list(special_ids_basic), device=device))
    tgt.masked_fill_(special_mask, -100)
    
    # 2. <|im_start|> 到 <|im_end|> 之间的内容设为 -100
    im_start_positions = torch.where(input_ids == ids.im_start_id)[0]
    im_end_positions = torch.where(input_ids == ids.im_end_id)[0]
    for start_pos, end_pos in zip(im_start_positions, im_end_positions):
        if start_pos < end_pos:
            tgt[start_pos:end_pos+1] = -100  # 包括 im_start 和 im_end 本身及之间内容
    
    # 3. <|listen|> 的下一个位置设为 -100
    listen_positions = torch.where(input_ids == ids.listen_id)[0]
    for pos in listen_positions:
        if pos < len(tgt) - 1:
            tgt[pos + 1] = -100
    
    # 4. <|speak|> 位置应该预测下一个 token（保持默认 NTP，不需要额外处理）
    
    # 5. ... token 本身和下一个位置都设为 -100
    # ... 作为 EOS marker，不应该再预测任何内容
    if ids.dots_id != -1:
        dots_positions = torch.where(input_ids == ids.dots_id)[0]
        for pos in dots_positions:
            tgt[pos] = -100  # ... 本身不预测
            if pos < len(tgt) - 1:
                tgt[pos + 1] = -100  # ... 的下一个位置也不预测
    
    # 6. 处理 <|audio|> 和 <|image|>
    if config.mode == 'explicit':
        # 显式模式：根据下一个 token 决定
        audio_positions = torch.where(input_ids == ids.audio_id)[0]
        for pos in audio_positions:
            if pos < len(input_ids) - 1:
                next_token = input_ids[pos + 1]
                # 如果下一个是 audio 或 image，则 audio 不预测
                if next_token == ids.audio_id or (ids.image_id != -1 and next_token == ids.image_id):
                    tgt[pos] = -100
                # 如果下一个是 listen 或 speak，则预测它们
                elif next_token == ids.listen_id or next_token == ids.speak_id:
                    # 保持默认的 NTP（已经设置好了）
                    pass
                else:
                    # 其他情况，audio 本身不预测
                    tgt[pos] = -100
            else:
                tgt[pos] = -100  # 最后一个 audio 不预测
        
        # 同样处理 image
        if ids.image_id != -1:
            image_positions = torch.where(input_ids == ids.image_id)[0]
            for pos in image_positions:
                if pos < len(input_ids) - 1:
                    next_token = input_ids[pos + 1]
                    if next_token == ids.image_id or next_token == ids.audio_id:
                        tgt[pos] = -100
                    elif next_token == ids.listen_id or next_token == ids.speak_id:
                        pass  # 保持 NTP
                    else:
                        tgt[pos] = -100
                else:
                    tgt[pos] = -100
    else:
        # 隐式模式：先把所有 audio/image 都设为 -100
        audio_mask = input_ids == ids.audio_id
        tgt.masked_fill_(audio_mask, -100)
        if ids.image_id != -1:
            image_mask = input_ids == ids.image_id
            tgt.masked_fill_(image_mask, -100)
        
        # 隐式模式：获取需要预测的位置（每个 unit 的多个 audio/image 位置）
        positions = get_prediction_positions(input_ids, ids, config)
        
        # 需要知道每个 unit 的边界
        unit_end_idxs = torch.where(input_ids == ids.unit_end_id)[0].tolist()
        
        for i, pos in enumerate(positions):
            if pos < len(tgt) - 1:
                if config.predict_mode == 'listen_speak':
                    tgt[pos] = ids.listen_id if i % 2 == 0 else ids.speak_id
                elif config.predict_mode == 'listen_text':
                    # listen_text 模式：判断这个位置后面是否有文本
                    next_token = input_ids[pos + 1]
                    
                    if next_token == ids.unit_end_id:
                        # 没有文本，预测 listen
                        tgt[pos] = ids.listen_id
                    elif next_token == ids.audio_id or next_token == ids.image_id:
                        # 后面还是 audio/image，预测 listen
                        tgt[pos] = ids.listen_id
                    else:
                        # 后面有文本，预测该文本
                        tgt[pos] = input_ids[pos + 1]
                        
                        # 找到文本的结束位置
                        text_end = pos + 1
                        for j in range(pos + 2, len(input_ids)):
                            if input_ids[j] == ids.audio_id or input_ids[j] == ids.image_id or input_ids[j] == ids.unit_end_id:
                                # 找到了下一个边界
                                text_end = j - 1
                                break
                        
                        # 让文本段的最后一个 token 预测 ...
                        # 但要避免重复设置（如果多个预测位置指向同一段文本）
                        if text_end > pos and text_end < len(tgt) and tgt[text_end] != ids.dots_id:
                            # 检查是否是 tts_eos（如果启用了 TTS markers）
                            if input_ids[text_end] == ids.tts_eos_id:
                                # tts_eos 本身不预测，前一个文本预测它
                                if text_end > pos + 1 and tgt[text_end - 1] != ids.tts_eos_id:
                                    tgt[text_end - 1] = ids.tts_eos_id
                            else:
                                # 最后一个文本 token 预测 ...
                                tgt[text_end] = ids.dots_id
    
    return tgt.unsqueeze(0)



