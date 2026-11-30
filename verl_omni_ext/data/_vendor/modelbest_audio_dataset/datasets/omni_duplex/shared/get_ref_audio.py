#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: get_ref_audio.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-07
创建时间: 05:08:13
描述: 从本地固定位置获取refaudio

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations
import os
from modelbest_audio_dataset.datasets.omni_duplex.omni_duplex_group import OmniDuplexGroup

ref_audio_dict = {
    "A18": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A18/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_267_0.BH-A18-D0611-T1-S0.turn_46.assistant.wav",
    "A17": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A17/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_145_0.BH-A17-D0614-T3-S1.turn_46.assistant.wav",
    "A16": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A16/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_408_0.BH-A16-D0525-T1-S1.turn_26.assistant.wav",
    "A15": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A15/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_245_0.BH-A15-D0628-T1-S3.turn_46.assistant.wav",
    "A14": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A14/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_131_0.BH-A14-D0701-T3-S3.turn_42.assistant.wav",
    "A13": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A13/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_36_0.BH-A13-D0612-T4-S3.turn_52.assistant.wav",
    "A12": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A12/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_41_0.BH-A12-D0518-T1-S0.turn_82.assistant.wav",
    "A11": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A11/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_246_0.BH-A11-D0518-T3-S0.turn_222.assistant.wav",
    "A10": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A10/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_239_0.BH-A10-D0518-T1-S1.turn_32.assistant.wav",
    "A8": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A8/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_398_0.BH-A8-D0622-T4-S0.turn_42.assistant.wav",
    "A4": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A4/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_268_0.BH-A4-D0621-T1-S1.turn_76.assistant.wav",
    "A2": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A2/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_77_0.BH-A2-D0518-T2-S0.turn_128.assistant.wav",
    "A1": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A1/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_82_0.BH-A1-D0518-T4-S0.turn_108.assistant.wav",
    "A0": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/A0/omni_duplex_omni_duplex_chat_messages_iterator_audio_audio_chat.BH-MB-part1-to-part4-0509-to-0704_181_0.BH-A0-D0509-T6-S0.turn_52.assistant.wav",
    "F224": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/HT/F224.ref_audio.wav",
    "M454": "/user/sunweiyue/lib/modelbest-audio-dataset/.refaudio/omni_duplex/HT/M454.ref_audio.wav"
}


@OmniDuplexGroup.register_load_callback_func
def check_ref_audio_exist() -> None:
    for k, v in ref_audio_dict.items():
        if not os.path.exists(v):
            print(f"Refaudio file not found: {v}")


class NoRefAudioException(Exception):
    """
    没有找到refaudio
    """
    pass


def get_ref_audio(original_uid: str) -> bytes:
    """
    从本地固定位置获取refaudio
    """
    if "BH" in original_uid:
        ai_uid = original_uid.split("-")[1]
        if ai_uid not in ref_audio_dict:
            raise NoRefAudioException(f"No refaudio found for {original_uid}")
        ref_audio_path = ref_audio_dict[ai_uid]
        with open(ref_audio_path, 'rb') as f:
            return f.read()
    elif original_uid.startswith("HT_"):
        # sth like `HT_F224-82_U001_话题_2` `HT_M454-213_U004话题_5`
        ai_uid = original_uid.split("-")[0].split("_")[1]
        ref_audio_path = ref_audio_dict[ai_uid]
        with open(ref_audio_path, 'rb') as f:
            return f.read()
    else:
        raise NoRefAudioException(f"No refaudio found for {original_uid}")
