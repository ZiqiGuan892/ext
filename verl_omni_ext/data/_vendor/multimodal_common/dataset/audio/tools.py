from __future__ import annotations
import json

# 原始 JSON 数据（省略部分用于示例）
data =[
    {
        "name": "sstable-zhq-maoer",
        "path": "/mnt/data/user/tc_agi/zhq4206/maoer/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-apple",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_apple_podcast_1_100/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_2_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_3_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },    
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_4_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_6_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_7_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_8_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },    
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_9_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_10_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_11_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_12_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_13_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_14_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    },
    {
        "name": "sstable-zhq-v2",
        "path": "/mnt/data/user/tc_agi/zhq4206/whisper_xyz_audio_15_16/",
        "processor_cls": "sstable_pretrain_turn_processor",
        "weight": 1
    }
]


# 提取所有路径组成一个列表
paths = [item["path"] for item in data]

# 输出结果
print(paths)
