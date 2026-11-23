from __future__ import annotations

import random
import json
import hashlib

from typing import Type, Iterator, List, Union, Optional, Literal, Callable

from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
    MMConvTurnTrainUnit,
    MMConvChatItem,
    TextContent,
    AudioContent,
    FrameContent,
    TextWithTimeContent,
)



REWITE_V2_ZH_POOL = None
REWITE_V2_EN_POOL = None

REWRITE_V2_ZH_JSONL_PATH = "/user/xubokai/refine_data/rewrite_zh_v2_cleaned_parts_tts_Q.jsonl"
REWRITE_V2_EN_JSONL_PATH = "/user/xubokai/refine_data/rewrite_en_v2_cleaned_parts_tts_Q.jsonl"

MAX_RECORDS = 20000

DETAIL_PROMPTS_ZH = [
    '你可以详细一些回答吗？',
    '你能好好回答一下吗？',
    '请你认真回答这个问题。'
]

DETAIL_PROMPTS_EN = [
    'Can you answer this question in more detail?',
    'Can you answer this question in a better way?',
    'Please answer this question seriously.'
]

def get_random_rewite_v2_zh():
    global REWITE_V2_ZH_POOL
    if REWITE_V2_ZH_POOL is None:
        rewrite_v2_zh_pool = []
        
        # 初始化池子
        counter = 0
        with open(REWRITE_V2_ZH_JSONL_PATH, 'r') as f:
            for line in f:
                counter += 1
                if counter > MAX_RECORDS:
                    break
                rewrite_v2_zh_pool.append(json.loads(line))
        REWITE_V2_ZH_POOL = rewrite_v2_zh_pool
    
    # 正常读取
    random_qa = random.choice(REWITE_V2_ZH_POOL)
    audio_question_wav_path = random_qa['wav_path']
    text_answer = random_qa['prediction']
    audio_question_bytes = open(audio_question_wav_path, 'rb').read()

    conversations = []
    
    # 先添加 user 的问题（音频问题）
    user_content: List[Union[FrameContent, AudioContent, TextContent, TextWithTimeContent]] = [
        AudioContent(
            type='audio',
            audio_buffer=audio_question_bytes
        )
    ]

    detail_content = TextContent(
        type='text',
        text=random.choice(DETAIL_PROMPTS_ZH)
    )

    if random.random() < 0.05:
        user_content = [detail_content] + user_content
    elif random.random() < 0.1:
        user_content = user_content + [detail_content]

    conversations.append(MMConvChatItem(
        role='user',
        start=0.0,
        end=0.0,
        content=user_content
    ))

    # 再添加 assistant 的回答
    assistant_content: List[Union[FrameContent, AudioContent, TextContent, TextWithTimeContent]] = [
        TextContent(
            type='text',
            text=text_answer
        )
    ]

    conversations.append(MMConvChatItem(
        role='assistant',
        start=0.0,
        end=0.0,
        content=assistant_content
    ))

    return conversations


def get_random_rewite_v2_en():
    global REWITE_V2_EN_POOL
    if REWITE_V2_EN_POOL is None:
        rewrite_v2_en_pool = []
        
        # 初始化池子
        counter = 0
        with open(REWRITE_V2_EN_JSONL_PATH, 'r') as f:
            for line in f:
                counter += 1
                if counter > MAX_RECORDS:
                    break
                rewrite_v2_en_pool.append(json.loads(line))
        REWITE_V2_EN_POOL = rewrite_v2_en_pool
    
    # 正常读取
    random_qa = random.choice(REWITE_V2_EN_POOL)
    audio_question_wav_path = random_qa['wav_path']
    text_answer = random_qa['prediction']
    audio_question_bytes = open(audio_question_wav_path, 'rb').read()

    conversations = []
    
    # 先添加 user 的问题（音频问题）
    user_content: List[Union[FrameContent, AudioContent, TextContent, TextWithTimeContent]] = [
        AudioContent(
            type='audio',
            audio_buffer=audio_question_bytes
        )
    ]

    detail_content = TextContent(
        type='text',
        text=random.choice(DETAIL_PROMPTS_EN)
    )

    if random.random() < 0.05:
        user_content = [detail_content] + user_content
    elif random.random() < 0.1:
        user_content = user_content + [detail_content]

    conversations.append(MMConvChatItem(
        role='user',
        start=0.0,
        end=0.0,
        content=user_content
    ))

    # 再添加 assistant 的回答
    assistant_content: List[Union[FrameContent, AudioContent, TextContent, TextWithTimeContent]] = [
        TextContent(
            type='text',
            text=text_answer
        )
    ]

    conversations.append(MMConvChatItem(
        role='assistant',
        start=0.0,
        end=0.0,
        content=assistant_content
    ))

    return conversations


def _compute_conversation_hash(conversations: List[MMConvChatItem]) -> int:
    """
    根据对话中所有 assistant 的文本内容计算 hash 值作为随机种子。
    
    这样相同的对话内容会产生相同的增强结果，保证可复现性。
    
    Args:
        conversations: 对话列表
    
    Returns:
        hash 值（整数）
    """
    all_text = []
    for conv in conversations:
        if conv.role == 'assistant':
            for content in conv.content:
                if hasattr(content, 'text') and content.text:
                    all_text.append(content.text)
    
    combined_text = "".join(all_text)
    hash_bytes = hashlib.md5(combined_text.encode('utf-8')).digest()
    # 取前8字节转为整数作为种子
    seed = int.from_bytes(hash_bytes[:8], byteorder='big')
    return seed


def augment_conversation(
    conversations: List[MMConvChatItem], 
    enhance_function: Callable,
    use_deterministic_seed: bool = True
) -> List[MMConvChatItem]:
    """
    在对话中插入额外的 QA 轮次。
    
    插入位置：在 assistant 回复之后、下一个 user 提问之前（即 user-assistant 交界点后）
    插入内容：enhance_function() 返回的 [user_question, assistant_answer] 列表
    
    Args:
        conversations: 原始对话列表
        enhance_function: 返回 [MMConvChatItem(user), MMConvChatItem(assistant)] 的函数
        use_deterministic_seed: 是否使用确定性种子（基于对话内容的 hash），默认 True
    
    Returns:
        增强后的对话列表
    """
    # 根据全文 AI 文本计算 hash 作为随机种子，保证可复现性
    if use_deterministic_seed:
        seed = _compute_conversation_hash(conversations)
        random.seed(seed)
        print(f"语义增强: 使用计算好的确定性种子 seed={seed}")
    
    if len(conversations) < 10:
        enhance_round = random.randint(1, 3)
    else:
        enhance_round = random.randint(3, 6)
    
    print(f"语义增强, 增强函数={enhance_function.__name__}, 增强轮数={enhance_round}")
    
    for round_idx in range(enhance_round):
        # 找到所有 user-assistant 交界点：assistant 后面紧跟 user 的位置
        # 这样可以确保在一个完整的 QA 对话之后插入新的 QA
        boundary_indices = []
        for idx in range(len(conversations) - 1):
            if conversations[idx].role == 'assistant' and conversations[idx + 1].role == 'user':
                # 交界点：在 assistant[idx] 之后、user[idx+1] 之前
                boundary_indices.append(idx + 1)
        
        if not boundary_indices:
            print("语义增强: 没有找到 user-assistant 交界点，跳过")
            continue
        
        # 随机选择一个交界点插入
        insert_position = random.choice(boundary_indices)
        
        # 获取要插入的 QA 对话（应该是 [user, assistant] 顺序）
        qa_to_insert = enhance_function()
        
        # 在交界点插入新的 QA 轮次
        conversations = conversations[:insert_position] + qa_to_insert + conversations[insert_position:]
        print(f"增强轮数={round_idx + 1}, 插入位置={insert_position} (在 assistant-user 交界处)")
    
    return conversations

