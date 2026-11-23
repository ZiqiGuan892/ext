"""
音频提示词工具模块 - 从目录随机选择音频提示词
从 multimodal_common/dataset/audio/data_processors.py 迁移
"""
from __future__ import annotations

import os
import random
from modelbest_audio_dataset.utils.audio_tensor import AudioTensor


# 提示词目录路径映射
PROMPT_PATHS = {
    '3o_prompts': '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/3o_prompts/',
    '4o_prompts': '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/4o_prompts/',
    'tone_color': '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/tone/',
    'tone_4o': '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/tone_4o/',
    'ENUseZH': '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/4o_prompt_for_eval_zh',
}


def get_random_gpt4o_prompts(prompt_dir: str = '3o_prompts') -> bytes:
    """
    从指定目录随机选择一个音频提示词文件。
    
    Args:
        prompt_dir: 提示词目录名称，支持 '3o_prompts', '4o_prompts', 'tone_color', 'tone_4o', 'ENUseZH'
    
    Returns:
        bytes: 音频数据（如果超过10秒，会随机截取7秒）
    """
    prompt_path = PROMPT_PATHS.get(prompt_dir)
    if not prompt_path:
        raise ValueError(f"未知的提示词目录: {prompt_dir}")
    
    if not os.path.exists(prompt_path):
        raise ValueError(f"提示词目录 {prompt_path} 不存在")
    
    prompt_files = [f for f in os.listdir(prompt_path) if f.endswith('.wav')]
    
    if not prompt_files:
        raise ValueError(f"提示词目录 {prompt_path} 为空")
    
    chosen_file = random.choice(prompt_files)
    file_path = os.path.join(prompt_path, chosen_file)
    
    with open(file_path, 'rb') as f:
        prompt_bytes = f.read()
    
    # 使用 AudioTensor 处理音频时长
    try:
        audio = AudioTensor.from_bytes(prompt_bytes, target_sr=16000, mono=True)
        duration = audio.duration
        
        # 如果超过10秒，随机截取7秒
        if duration > 10:
            random_start = random.uniform(0, duration - 7)
            audio = audio.slice(random_start, random_start + 7, unit='sec', copy=True)
            prompt_bytes = audio.to_bytes(format='WAV')
    except Exception as e:
        print(f"处理音频提示词时出错: {e}")
    
    return prompt_bytes

