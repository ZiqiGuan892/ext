"""static columns 静态列
静态指的是固化存储在磁盘上的单一数据格式
一列数据存储在一个文件夹中

与之相对，动态列则可能利用多个静态列，再动态加工得到新的数据结构
"""
from __future__ import annotations

from .audio_raw import *
from .asr_whisper import *
from .audio_processed import *
from .sd_pyannote_from_vocal import *
from .sd_diarizen_from_vocal import *
from .text_align_sense_voice_from_asr_whisper_vocal import *
from .asr_paraformer_from_vocal_align_whisper_from_raw import *
from .ctc_turns_basic import *
from .topic_discovery import *
from .user_ai_multiturn import *
from .logic_score import *
from .logic_score_single_turn import *
from .speaker_profile import *
from .talking_head_ctc_turn import *
from .video_subtitle_boxes import *
from .voice_clone import *
from modelbest_audio_dataset.core.shared import *
