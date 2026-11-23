from __future__ import annotations
import math
import io
import os
import base64
from pathlib import Path
import json
import random
import numpy as np


from typing import List, Literal, Iterator, Type, Dict, Any, Union, Generator, Optional, Tuple
from pydantic import Field, BaseModel, field_serializer


from itertools import groupby
from operator import itemgetter
import tempfile
import subprocess
import datetime
from PIL import Image
import shutil
import base64

from modelbest_audio_dataset.core.shared import BaseTrainUnit
from modelbest_audio_dataset.utils.conversation_utils import get_prompt, get_QA_Prompt, get_language
from modelbest_audio_dataset.utils.audio import get_audio_duration, get_audio_segment_duration


from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import TextWithTime, TextWithTimeContent

from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import AudioContent, FrameContent

import math
import yaml
import logging
from modelbest_audio_dataset.utils.audio import construct_audio_segment, slice_audio_segment
from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode

logger = logging.getLogger(__name__)

# ==================== Frame Stack 配置 ====================
# 可通过环境变量 FRAME_STACK_CONFIG_YAML 指定 YAML 配置文件路径
#
# 配置格式：{target_fps: {raw_fps: [[pattern], ...] 或 带权重的配置}}
#   - target_fps: 目标帧率（输出每秒多少张图）
#   - raw_fps: 原始帧率
#   - pattern: 每秒各采样点的帧数列表，如 [1,4,4,4,4]
#
# 不带权重（等概率选择）:
#   10: [[1], [4], [9]]
#
# 带权重（按概率选择）:
#   10:
#     patterns: [[1], [4], [9]]
#     weights: [0.2, 0.3, 0.5]  # 分别 20%, 30%, 50%
#
# 示例 YAML:
# frame_stack_configs:
#   1:
#     10: [[1], [4], [9]]           # 等概率
#     20:
#       patterns: [[1], [4], [9]]
#       weights: [0.5, 0.3, 0.2]    # 50%, 30%, 20%
#   2:
#     10: [[1, 1], [4, 4]]
#   5:
#     10: [[1, 1, 1, 1, 1]]
#     20: [[1, 1, 1, 1, 1], [1, 4, 4, 4, 4]]

# _DEFAULT_FRAME_STACK_CONFIGS = {
#     1: {
#         10: {'patterns': [[1], [4], [9]], 'weights': [1, 1, 1]},      # 10fps: 等概率
#         20: {'patterns': [[1], [4], [9]], 'weights': [1, 1, 1]},      # 20fps: 等概率
#     },
#     2: {
#         10: {'patterns': [[1, 1], [1, 4], [4, 4]], 'weights': [1, 1, 1]},     # 10fps: 等概率
#         20: {'patterns': [[1, 1], [1, 4], [4, 4]], 'weights': [1, 1, 1]},     # 20fps: 等概率
#     },
#     5: {
#         10: {'patterns': [[1, 1, 1, 1, 1]], 'weights': [1]},                                  # 10fps: 只有一个
#         20: {'patterns': [[1, 1, 1, 1, 1], [1, 4, 4, 4, 4]], 'weights': [1, 1]},              # 20fps: 等概率
#     },
# }
_DEFAULT_FRAME_STACK_CONFIGS = {
    1: {
        10: {'patterns': [[1]], 'weights': [1]},      # 10fps: 等概率
        20: {'patterns': [[1]], 'weights': [1]},      # 20fps: 等概率
    },
    2: {
        10: {'patterns': [[1, 1], [1, 2], [1, 4]], 'weights': [1, 1, 1]},     # 10fps: 等概率
        20: {'patterns': [[1, 1], [1, 2], [1, 4]], 'weights': [1, 1, 1]},     # 20fps: 等概率
    },
    5: {
        10: {'patterns': [[1, 1, 1, 1, 1]], 'weights': [1]},                                  # 10fps: 只有一个
        20: {'patterns': [[1, 1, 1, 1, 1], [1, 4, 4, 4, 4]], 'weights': [1, 1]},              # 20fps: 等概率
    },
}
# 实际使用的配置（初始化为默认值，可被 YAML 覆盖）
FRAME_STACK_CONFIGS = dict(_DEFAULT_FRAME_STACK_CONFIGS)

# ==================== 采样模式配置 ====================
# 可通过环境变量 FRAME_STACK_UNIFORM_SAMPLING 控制采样模式
#   - False（默认）: 连续采样，取帧 0,1,2,3（捕捉细微动作变化）
#   - True: 均匀采样，取帧 0,3,6,9（覆盖整个时间跨度）
#
# 也可在 YAML 中配置：
#   uniform_sampling: true
FRAME_STACK_UNIFORM_SAMPLING = os.environ.get('FRAME_STACK_UNIFORM_SAMPLING', 'false').lower() == 'true'


def _load_frame_stack_configs_from_yaml():
    """从环境变量指定的 YAML 文件加载配置，覆盖实际使用的配置"""
    yaml_path = os.environ.get('FRAME_STACK_CONFIG_YAML')
    
    if not yaml_path or not os.path.exists(yaml_path):
        return  # 不覆盖，使用默认配置
    
    try:
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # 解析配置（支持带权重或不带权重）
        def parse_frame_stack_config(raw_config):
            result = {}
            for target_fps, fps_configs in raw_config.items():
                target_fps = int(target_fps)
                result[target_fps] = {}
                for raw_fps, value in fps_configs.items():
                    raw_fps = int(raw_fps)
                    # 判断是带权重格式还是简单列表格式
                    if isinstance(value, dict) and 'patterns' in value:
                        # 带权重格式: {patterns: [...], weights: [...]}
                        patterns = [list(p) for p in value['patterns']]
                        weights = value.get('weights')
                        if weights:
                            result[target_fps][raw_fps] = {'patterns': patterns, 'weights': weights}
                        else:
                            result[target_fps][raw_fps] = patterns
                    else:
                        # 简单列表格式: [[...], [...]]
                        result[target_fps][raw_fps] = [list(p) for p in value]
            return result
        
        # 覆盖全局配置
        global FRAME_STACK_CONFIGS, FRAME_STACK_UNIFORM_SAMPLING
        
        if 'frame_stack_configs' in config:
            FRAME_STACK_CONFIGS = parse_frame_stack_config(config['frame_stack_configs'])
            logger.info(f"已从 {yaml_path} 加载 Frame Stack 配置")
        
        if 'uniform_sampling' in config:
            FRAME_STACK_UNIFORM_SAMPLING = bool(config['uniform_sampling'])
            logger.info(f"Frame Stack 采样模式: {'uniform' if FRAME_STACK_UNIFORM_SAMPLING else 'consecutive'}")
        
    except Exception as e:
        logger.warning(f"加载 YAML 配置失败: {e}，使用默认配置")


# 尝试从 YAML 加载配置（如果环境变量设置了）
_load_frame_stack_configs_from_yaml()
from collections import defaultdict
from pydub import AudioSegment

from pydantic import BaseModel, ConfigDict

import html as html_module





class TurnContent(BaseModel):
    """一个Turn，会把AI的回复/用户的输入按照Turn的方式来处理。
        start: float, in seconds, absolute time
        end: float, in seconds, absolute time
        text_with_time: TextWithTimeContent, 每个字符和其开始结束时间（CTC)
        audio: np.ndarray, np.ndarray 的音频波形
        text: str, Turn 的文本
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    start: float
    end: float
    text_with_time: TextWithTimeContent
    audio: Optional[AudioContent]
    text: str

    def shift_to_start_floor(self):
        """将Turn的时间向前shift，使得start变成向下取整的值（舍）
        
        通过计算start的小数部分作为偏移量，然后将所有时间字段都减去该偏移量：
        - start会变成向下取整后的值（例如5.3 -> 5.0, 5.7 -> 5.0）
        - end也会减去相同的偏移量
        - text_with_time中所有TextWithTime对象的start和end也会减去偏移量
        """
        # 计算偏移量：start的小数部分
        offset = self.start - math.floor(self.start)
        self._apply_time_offset(-offset)
    
    def shift_to_start_ceil(self):
        """将Turn的时间向后shift，使得start变成向上取整的值（入）
        
        - start会变成向上取整后的值（例如5.3 -> 6.0, 5.7 -> 6.0, 5.0 -> 5.0）
        - end也会加上相同的偏移量
        - text_with_time中所有TextWithTime对象的start和end也会加上偏移量
        """
        # 计算偏移量：到下一个整数秒的距离
        offset = math.ceil(self.start) - self.start
        self._apply_time_offset(offset)
    
    def shift_to_start_round(self):
        """将Turn的时间shift，使得start变成四舍五入的值
        
        - start会变成四舍五入后的值（例如5.3 -> 5.0, 5.7 -> 6.0）
        - end也会加/减相同的偏移量
        - text_with_time中所有TextWithTime对象的start和end也会加/减偏移量
        """
        # 计算偏移量：到最近整数秒的距离
        offset = round(self.start) - self.start
        self._apply_time_offset(offset)
    
    def _apply_time_offset(self, offset: float):
        """应用时间偏移量到所有时间字段"""
        # 应用偏移量到start和end
        self.start = self.start + offset
        self.end = self.end + offset
        
        # 应用偏移量到text_with_time中的每个元素
        for text_item in self.text_with_time.text_with_time:
            text_item.start = text_item.start + offset
            text_item.end = text_item.end + offset

    def text_shift_in_turn(self):
        """
        (Depreciated)
        将Turn的时间向前shift,使得生成对应音频的时候能看到更多的llm context
        - ctc全部向前shift 0.35 s，第一秒内以及时间小于0的ctc在第一秒内重新安排时间
        """
        OFFSET=0.35
        turn_start_time = self.text_with_time.text_with_time[0].start
        # print('turn_start_time:',turn_start_time)
        unit1_text = [text_item for text_item in self.text_with_time.text_with_time if text_item.start < turn_start_time + 1]
        # print('before shift:',unit1_text)
        for text_item in self.text_with_time.text_with_time:
            text_item.start = text_item.start - OFFSET
            text_item.end = text_item.end - OFFSET
        
        # 第一秒内以及时间小于0的ctc在第一秒内重新安排时间 , timestamp+ 0.25 / 1.25 就是新的timestamp
        for text_item in self.text_with_time.text_with_time:
            if text_item.start < turn_start_time + 1:
                text_item.start = (text_item.start - turn_start_time + OFFSET) / 1.25 + turn_start_time
                text_item.end = (text_item.end - turn_start_time + OFFSET) / 1.25 + turn_start_time
            
        unit1_text_after_shift = [text_item for text_item in self.text_with_time.text_with_time if text_item.start < turn_start_time + 1]
        # print('after shift:',unit1_text_after_shift)
    
    def remove_special_notes(self):
        """
        移除Turn中的特殊标记（换行、回车、制表符等）
        """
        for text_item in self.text_with_time.text_with_time:
            text_item.text = (text_item.text
                .replace("\n", "")   # 换行符
                .replace("\r", "")   # 回车符
                .replace("\t", "")   # 制表符
                .replace("\f", "")   # 换页符
                .replace("\v", "")   # 垂直制表符
            )
    
    def fix_en_blank_missing(self):
        """
        修复英文单词之间缺失的空格。
        
        规则：
        1. 英文单词之间需要空格（除了第一个单词）
        2. 如果当前 token 是英文单词，且前一个 token 也是英文单词，则需要在 prefix_punc 中加入空格
        3. prefix_punc 已有内容时，空格加在末尾
        4. 确保没有多余空格（避免连续空格）
        5. 中文、数字等非英文字母的 token 不加空格
        """
        import re
        
        def is_english_word(text: str) -> bool:
            """判断是否是纯英文单词（只包含英文字母）"""
            if not text:
                return False
            return bool(re.match(r'^[a-zA-Z]+$', text))
        
        twt_list = self.text_with_time.text_with_time
        if not twt_list:
            return
        
        for i in range(1, len(twt_list)):  # 从第二个 token 开始
            curr_item = twt_list[i]
            prev_item = twt_list[i - 1]
            
            # 当前和前一个都是英文单词时，需要确保有空格
            if is_english_word(curr_item.text) and is_english_word(prev_item.text):
                # 检查 prev_item.suffix_punc 和 curr_item.prefix_punc 是否已有空格
                has_space_in_prev_suffix = prev_item.suffix_punc and ' ' in prev_item.suffix_punc
                has_space_in_curr_prefix = curr_item.prefix_punc and ' ' in curr_item.prefix_punc
                
                if not has_space_in_prev_suffix and not has_space_in_curr_prefix:
                    # 没有空格，在 curr_item.prefix_punc 前面加空格
                    curr_item.prefix_punc = ' ' + curr_item.prefix_punc
            
            # 清理多余空格：确保 prefix_punc 和 suffix_punc 中没有连续空格
            if curr_item.prefix_punc:
                # 将连续空格替换为单个空格
                curr_item.prefix_punc = re.sub(r' +', ' ', curr_item.prefix_punc)
            if curr_item.suffix_punc:
                curr_item.suffix_punc = re.sub(r' +', ' ', curr_item.suffix_punc)
        
        # 重新生成 turn 的 text（基于修正后的 twt）
        self.text = ''.join([item.get_text() for item in twt_list])
        # 同时更新 text_with_time.text
        self.text_with_time.text = self.text
    

class UnitToTurnMapping(BaseModel):
    """记录一个Unit映射到哪个Turn的哪段时间
    """
    turn_idx: int
    start_time_in_turn: float
    end_time_in_turn: float


class UnitTimeline:
    """
    管理单个unit的时间线事件
    """

    def __init__(self, unit_idx: int, start_time: float, end_time: float):
        self.unit_idx = unit_idx
        self.start_time = start_time
        self.end_time = end_time
        self.events: List[Dict[str, Any]] = []
        self.unit_to_turn_mapping: UnitToTurnMapping = None

    def add_image(self, time: float = 0.0, duration: float = 0.1, vision_token_rate: float = 1.0):
        """添加image事件。

        帧数用 round 而不是 int：trunk 从 1s 改成 960ms 后，
        int(1×0.96)=0 会丢帧；round(1×0.96)=1、round(2.08333×0.96)=2 才对。
        """
        self.events.append({
            'type': 'image',
            'time': time,
            'content': '<image>' * round(vision_token_rate*duration),
            'is_masked': False
        })

    def add_audio(
        self,
        time: float,
        duration: float = 0.1,
        speaker: Optional[str] = None,
        audio_token_rate: float = 10.0,
        token_count: Optional[int] = None,
    ):
        """添加audio事件"""
        if speaker:
            tag = f'<{speaker}_audio>'
        else:
            if token_count is None:
                token_count = int(audio_token_rate * duration)
            tag = '<audio>' * max(int(token_count), 0)

        self.events.append({
            'type': 'audio',
            'time': time,
            'duration': duration,
            'speaker': speaker,
            'content': tag
        })

    def add_text(self, time: float, text: str, speaker: str, duration: float, start: float, end: float, raw_start: float, raw_end: float):
        """添加text事件"""
        content = f"<text speaker='{speaker}' duration='{duration:.2f}' start='{start:.2f}' end='{end:.2f}'>{text}</text>"
        self.events.append({
            'type': 'text',
            'time': time,
            'text': text,
            'speaker': speaker,
            'duration': duration,
            'start': start,
            'end': end,
            'content': content,
            'raw_start': raw_start,
            'raw_end': raw_end
        })

    def add_marker(self, time: float, marker_type: str):
        """添加标记事件 (bos/eos)"""
        self.events.append({
            'type': 'marker',
            'time': time,
            'marker_type': marker_type,
            'content': f'<{marker_type}>'
        })

    def sort_events(self):
        """按时间和优先级排序事件"""
        def sort_key(event):
            time = event['time']
            event_type = event['type']

            # 定义优先级：数字越小优先级越高
            type_priority = {
                'image': 0,     # 最高优先级
                'marker': 1,    # bos/eos
                'text': 2,      # 中等优先级
                'audio': 3      # 最低优先级
            }

            priority = type_priority.get(event_type, 4)
            return (time, priority)

        self.events.sort(key=sort_key)

    def to_string(self) -> str:
        """生成unit字符串"""
        # 处理 audio string
        audio_string = ''
        for audio_event in self.get_audio_events():  # 只遍历 audio 事件
            audio_string += audio_event['content']
        
        # 处理 image string
        image_string = ''
        for image_event in self.get_image_events():
            image_string += image_event['content']
            
        # 处理 marker string
        turn_start_string = ''
        turn_end_string = ''
        tts_bos_string = ''
        tts_eos_string = ''
        listen_string = ''
        chunk_eos_string = ''
        chunk_tts_eos_string = ''
        interrupt_string = ''

        for marker_event in self.get_marker_events():  # 只遍历 marker 事件
            if marker_event['marker_type'] == '|turn_bos|':
                turn_start_string = marker_event['content']
            if marker_event['marker_type'] == '|turn_eos|':
                turn_end_string = marker_event['content']
            if marker_event['marker_type'] == '|tts_bos|':
                tts_bos_string = marker_event['content']
            if marker_event['marker_type'] == '|tts_eos|':
                tts_eos_string = marker_event['content']
            if marker_event['marker_type'] == '|chunk_eos|':
                chunk_eos_string = marker_event['content']
            if marker_event['marker_type'] == '|chunk_tts_eos|':
                chunk_tts_eos_string = marker_event['content']
            if marker_event['marker_type'] == '|listen|':
                listen_string = marker_event['content']
            if marker_event['marker_type'] == '|interrupt|':
                interrupt_string = marker_event['content']
        
        # listen 和 spk_bos 不能同时出现
        assert not (listen_string and turn_start_string), "按设计，listen 和 spk_bos 不能同时出现在同一个unit中。"
        
        # 处理 text_string
        text_string = ''
        for text_event in self.get_text_events():
            text_string += text_event['content']
        
        # if listen_string == '' and text_string == '' and turn_end_string == '':
            # text_string = '<|spk|>' # 如果这个unit 不是 listen，也没有文本生成，也没有turn eos，那就加一个空白token，表示这是一个 要说话但空白 的unit
        
        if text_string == '' and (chunk_tts_eos_string != '' or chunk_eos_string != '') and turn_end_string == '':
            text_string = '<|tts_pad|>'

        result = f'<unit>{image_string}{audio_string}{listen_string}{turn_start_string}{tts_bos_string}{text_string}{interrupt_string}{turn_end_string}{tts_eos_string}{chunk_eos_string}{chunk_tts_eos_string}</unit>'
        return result

    def get_audio_events(self):
        """获取所有audio事件"""
        return [e for e in self.events if e['type'] == 'audio']

    def get_image_events(self):
        """获取所有image事件"""
        return [e for e in self.events if e['type'] == 'image']

    def get_text_events(self):
        """获取所有text事件"""
        return [e for e in self.events if e['type'] == 'text']

    def get_marker_events(self):
        """获取所有marker事件"""
        return [e for e in self.events if e['type'] == 'marker']
    
    def set_unit_to_turn_mapping(self, unit_to_turn_mapping: UnitToTurnMapping):
        self.unit_to_turn_mapping = unit_to_turn_mapping


class TurnAwareDuplexTrainUnit(BaseTrainUnit):
    """Turn 感知的双工训练单元
    AI的输出按照 Turn 来组织，而不是一个一个孤立的 TextWithTime。
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    ai_turns: List[TurnContent] = None # AI回答 Turn 的列表
    has_ai_audio: bool = True # 是否有 AI 音频

    raw_audio: Optional[AudioContent] = None  # 原始音频，可不填
    bgm_audio: Optional[AudioContent] = None  # 背景音乐，可不填
    raw_frame: Optional[Union[FrameContent, List[Any]]] = None  # 原始帧, 兼容列表和FrameContent # 原始帧，可不填
    has_video: bool = False  # 是否有视频
    has_audio: bool = True  # 是否有音频
    video_path: str = ''  # 视频文件路径
    start_time: float = 0.0  # 音频在原始视频的开始时间戳
    end_time: float = 0.0  # 在原始视频的时间戳
    duration: float = 0.0  # 对话总时间
    raw_video_fps: float = 10  # 原始视频的帧率
    
    sys_prompt_text: str = ''  # 系统提示词
    ref_audio: Optional[AudioContent] = None  # 参考音频
    ref_frame: Optional[Union[FrameContent, List[Any]]] = None  # 参考帧, 兼容列表和FrameContent # 参考帧，可不填

    prefix_query: str = ''  # 前缀查询，可不填

    is_truncated: bool = False  # 是否截断了最后一个 AI turn（用于 streaming 场景）
    debug: bool = False
    
    # 打断信息（用于可视化）
    # 格式: [{'turn_idx': int, 'interrupt_time': float, 'ai_stop_time': float, 'user_duration': float}, ...]
    interrupt_info: Optional[List[Dict[str, Any]]] = None
    
    # 是否跳过 HD slice（由 inject_frames_to_duplex_unit 设置）
    skip_hd_slice: bool = False

    @property
    def raw_audio_segment(self) -> AudioSegment:
        if self.raw_audio is None:
            raise ValueError("raw_audio 为空，无法生成结果")
        if isinstance(self.raw_audio.audio_buffer, bytes):
            return construct_audio_segment(self.raw_audio.audio_buffer)
        elif isinstance(self.raw_audio.audio_buffer, AudioSegment):
            return self.raw_audio.audio_buffer
        else:
            raise ValueError(
                f"raw_audio.audio_buffer 类型错误: {type(self.raw_audio.audio_buffer)}")

    def bgm_audio_segment(self, duration_ms: int, sr: int = 16000) -> AudioSegment:
        if self.bgm_audio is None:
            print(f"bgm_audio is None, use silent audio")
            return AudioSegment.silent(duration=duration_ms, frame_rate=sr)
        if isinstance(self.bgm_audio.audio_buffer, bytes):
            return construct_audio_segment(self.bgm_audio.audio_buffer)
        elif isinstance(self.bgm_audio.audio_buffer, AudioSegment):
            return self.bgm_audio.audio_buffer
        else:
            raise ValueError(
                f"bgm_audio.audio_buffer 类型错误: {type(self.bgm_audio.audio_buffer)}")

    def __repr__(self) -> str:
        def _serialize_frame(value: Optional[Union[FrameContent, List[Any]]]) -> Any:
            if value is None:
                return None
            if isinstance(value, FrameContent):
                return json.loads(repr(value))  # 解析嵌套的JSON字符串
            if isinstance(value, list):
                return f"<frame_list of size {len(value)}>"
            return value

        data = {
            # "text_tracks_with_spk": _serialize_text_tracks(self.text_tracks_with_spk),
            # "vocal_tracks_with_spk": _serialize_audio_list(self.vocal_tracks_with_spk),
            # "raw_audio": json.loads(repr(self.raw_audio)) if self.raw_audio else None,
            # "bgm_audio": json.loads(repr(self.bgm_audio)) if self.bgm_audio else None,
            # "raw_frame": _serialize_frame(self.raw_frame),
            # "ref_frame": _serialize_frame(self.ref_frame),
            # "ref_audio_list": _serialize_audio_list(self.ref_audio_list),
            "duration": self.duration,
            "has_video": self.has_video,
            "has_audio": self.has_audio,
            "video_path": self.video_path,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "raw_video_fps": self.raw_video_fps,
            "prefix_query": self.prefix_query,
            "debug": self.debug
        }
        return json.dumps(data, ensure_ascii=False, indent=2)

    def truncate_and_pad_for_streaming(
        self,
        max_duration: Optional[float] = None,
        tail_padding_seconds: float = 2.0,
        sample_rate: int = 16000,
    ) -> "TurnAwareDuplexTrainUnit":
        """
        截断到 max_duration，尾部加 tail_padding_seconds 静音。
        
        例：原始 100s，max_duration=80s，tail_padding=2s → 截取 78s 内容 + 2s 静音 = 80s
        例：原始 26s，max_duration=320s，tail_padding=2s → 不截断，只在末尾加 2s 静音 = 28s
        
        如果截断切到了最后一个 AI turn 内部，则 is_truncated=True。
        """
        # 判断是否需要截断
        # 如果 duration 足够长（>= tail_padding），可以用本身后面的作为自然 padding
        # 如果 duration + tail_padding > max_duration，需要截断
        need_truncate = max_duration and (self.duration > max_duration - tail_padding_seconds)
        
        if not need_truncate:
            # 不需要截断：只做 tail padding，不设置 is_truncated（不添加 interrupt）
            unit = self.model_copy(deep=True)
            
            # 1. 处理原始音频：在末尾添加静音 padding
            if unit.raw_audio and unit.raw_audio.audio_buffer:
                from modelbest_audio_dataset.utils.audio_tensor import AudioTensor, silence
                at = AudioTensor.from_bytes(unit.raw_audio.audio_buffer, target_sr=sample_rate, mono=True)
                at = at.concat(silence(tail_padding_seconds, sample_rate))
                unit.raw_audio = AudioContent(type='audio', audio_buffer=at.to_bytes())
            
            # 2. 处理视频帧：复制最后帧作为 padding
            if unit.raw_frame and unit.has_video:
                frames = unit.raw_frame.frame_list if isinstance(unit.raw_frame, FrameContent) else unit.raw_frame
                if frames:
                    n_pad = int(tail_padding_seconds * unit.raw_video_fps)
                    padded_frames = frames + [frames[-1]] * n_pad
                    if isinstance(unit.raw_frame, FrameContent):
                        unit.raw_frame = FrameContent(type='frame_list', frame_list=padded_frames)
                    else:
                        unit.raw_frame = padded_frames
            
            # 3. 更新 duration 和 end_time
            unit.duration = self.duration + tail_padding_seconds
            unit.end_time = unit.start_time + unit.duration
            
            return unit
        
        # 需要截断：cut_time = max_duration - padding
        cut_time = max_duration - tail_padding_seconds
        
        if cut_time <= 0:
            return self.model_copy(deep=True)
        
        unit = self.model_copy(deep=True)
        
        # 1. 处理 AI turns：保留 cut_time 之前的，最后一个可能被截断
        if unit.ai_turns:
            new_turns = []
            for turn in unit.ai_turns:
                if turn.start >= cut_time:
                    break  # 后续 turn 全部丢弃
                elif turn.end > cut_time:
                    unit.is_truncated = True
                    new_turns.append(self._truncate_turn(turn, cut_time))
                else:
                    new_turns.append(turn)
            unit.ai_turns = new_turns
        
        # 2. 处理原始音频：截断 + 静音 padding（只有截断时才需要真正 pad）
        if unit.raw_audio and unit.raw_audio.audio_buffer:
            from modelbest_audio_dataset.utils.audio_tensor import AudioTensor, silence
            at = AudioTensor.from_bytes(unit.raw_audio.audio_buffer, target_sr=sample_rate, mono=True)
            at = at.slice(0, cut_time, unit="sec").concat(silence(tail_padding_seconds, sample_rate))
            unit.raw_audio = AudioContent(type='audio', audio_buffer=at.to_bytes())
        
        # 3. 处理视频帧：截断 + 复制最后帧（只有截断时才需要真正 pad）
        if unit.raw_frame and unit.has_video:
            frames = unit.raw_frame.frame_list if isinstance(unit.raw_frame, FrameContent) else unit.raw_frame
            if frames:
                n_cut = int(cut_time * unit.raw_video_fps)
                n_pad = int(tail_padding_seconds * unit.raw_video_fps)
                cut_frames = frames[:n_cut]
                if cut_frames:
                    cut_frames = cut_frames + [cut_frames[-1]] * n_pad
                if isinstance(unit.raw_frame, FrameContent):
                    unit.raw_frame = FrameContent(type='frame_list', frame_list=cut_frames)
                else:
                    unit.raw_frame = cut_frames
        
        unit.duration = cut_time + tail_padding_seconds
        unit.end_time = unit.start_time + unit.duration
        return unit
    
    def _truncate_turn(self, turn: TurnContent, cut_time: float) -> TurnContent:
        """截断单个 AI turn 到 cut_time"""
        # 截断 text_with_time
        twt_list = []
        if turn.text_with_time and turn.text_with_time.text_with_time:
            for twt in turn.text_with_time.text_with_time:
                if twt.start < cut_time:
                    if twt.end > cut_time:
                        twt = twt.model_copy(deep=True)
                        twt.end = cut_time
                    twt_list.append(twt)
        
        text = ''.join(t.get_text() for t in twt_list) if twt_list else (turn.text or "") + '<|interrupt|>'
        # print(f"truncate turn text before: {turn.text}, after: {text}")
        new_turn = TurnContent(
            start=turn.start, end=cut_time, text=text,
            text_with_time=TextWithTimeContent(type='text_with_time', text=text, text_with_time=twt_list) if twt_list else None,
            audio=None
        )
        
        # 截断音频
        if turn.audio and turn.audio.audio_buffer:
            rel_time = cut_time - turn.start
            if rel_time > 0:
                from modelbest_audio_dataset.utils.audio_tensor import AudioTensor
                at = AudioTensor.from_bytes(turn.audio.audio_buffer, mono=True)
                new_turn.audio = AudioContent(type='audio', audio_buffer=at.slice(0, rel_time, unit="sec").to_bytes())
        
        return new_turn

    def to_duplex_data_with_truncation(
        self, 
        usage: str, 
        sample_idx: Dict[str, Any] = None, 
        audio_fps: int = 1,
        audio_token_rate: float = 10.0,
        unit_duration: float = 1.0,
        vision_token_rate: float = 1.0,
        max_len: int = 8000,
        reserved_tokens: int = 200,
        tail_padding_seconds: float = 2.0,
        sample_rate: int = 16000,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        带截断和 padding 的 to_duplex_data 方法。
        
        先进行截断和 padding 处理，然后调用 to_duplex_data。
        如果最后一个 AI turn 被截断，会在 unit timelines 中标记 interrupt 而不是 turn_eos。
        
        Args:
            usage: 使用场景标识
            sample_idx: 样本索引
            audio_fps: 音频帧率
            audio_token_rate: 音频 token 速率
            unit_duration: 单元时间长度
            max_len: packer 的最大 token 长度
            reserved_tokens: 预留 token 数量
            tail_padding_seconds: 尾部 padding 秒数
            sample_rate: 音频采样率
            
        Returns:
            与 to_duplex_data 相同的返回格式，但 item 中增加了：
            - is_truncated: 是否发生了截断
        """
        # 计算 max_duration：(max_len - reserved) / token_rate。
        # 必须使用调用方传入的 Huanyu 速率；旧实现固定 10 audio + 64
        # video，会让 12.5 tok/s、model.json 视觉速率的双工样本被错误截断。
        available_len = max_len - reserved_tokens
        token_rate = 10
        if self.has_audio:
            token_rate += float(audio_token_rate)
        if self.has_video:
            token_rate += float(vision_token_rate) * 64
        max_duration = available_len / token_rate if token_rate > 0 else None
        
        # 先进行截断和 padding 处理
        truncated_unit = self.truncate_and_pad_for_streaming(
            max_duration=max_duration,
            tail_padding_seconds=tail_padding_seconds,
            sample_rate=sample_rate
        )
        
        # 调用 to_duplex_data
        data, item = truncated_unit.to_duplex_data(
            usage=usage,
            sample_idx=sample_idx,
            audio_fps=audio_fps,
            audio_token_rate=audio_token_rate,
            unit_duration=unit_duration,
            vision_token_rate=vision_token_rate
        )
        
        # # 在 item 中添加截断信息
        # item["is_truncated"] = truncated_unit.is_truncated
        
        # # 如果被截断，在最后一个 |turn_eos| 前面插入 |interrupt|
        # if truncated_unit.is_truncated:
        #     msg = data.get('msg', '')
        #     last_turn_eos_idx = msg.rfind('<|turn_eos|>')
        #     if last_turn_eos_idx != -1:
        #         data['msg'] = msg[:last_turn_eos_idx] + '<|interrupt|>' + msg[last_turn_eos_idx:]
        
        return data, item

    def _save_processed_folder(self, sample_idx=None, data=None):
        """
        保存处理后的 unit 到文件夹（用于可视化调试）
        
        启用方式：
            export DEBUG_SAVE_PROCESSED_FOLDER=1
            export DEBUG_SAVE_PROCESSED_FOLDER_PATH=/path/to/save
        
        Args:
            sample_idx: 样本索引信息
            data: 可选，包含 input_frame_list、msg 等处理后的数据
                  如果提供，会额外保存：
                  - input_frame（实际采样的帧）
                  - msg（包含截断后的 <|interrupt|>）
                  - is_truncated 状态
        """
        import re
        
        save_path = os.environ.get('DEBUG_SAVE_PROCESSED_FOLDER_PATH', '/tmp/processed_folders')
        os.makedirs(save_path, exist_ok=True)
        
        # 生成计数器
        if not hasattr(TurnAwareDuplexTrainUnit, '_processed_folder_counter'):
            TurnAwareDuplexTrainUnit._processed_folder_counter = 0
        TurnAwareDuplexTrainUnit._processed_folder_counter += 1
        counter = TurnAwareDuplexTrainUnit._processed_folder_counter
        
        # 从 sample_idx 提取数据集名称
        dataset_name = "unknown"
        if sample_idx:
            try:
                sample_idx_str = str(sample_idx)
                match = re.search(r"dataset_info_name':\s*'([^']+)'", sample_idx_str)
                if match:
                    full_name = match.group(1)
                    inner_match = re.search(r'<([^<>]+)><([^<>]+)>', full_name)
                    if inner_match:
                        dataset_name = inner_match.group(2)[:20]
                    else:
                        dataset_name = full_name[:30]
            except:
                pass
        
        # 如果有截断，在文件夹名中标记
        truncated_suffix = "_TRUNCATED" if self.is_truncated else ""
        folder_name = f"processed_{counter:04d}__{dataset_name}{truncated_suffix}"
        output_dir = os.path.join(save_path, folder_name)
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            from multimodal_common.dataset.audio.visualization_utils import save_turn_aware_duplex_to_folder
            
            # 获取 input_frame（实际采样的帧）
            input_frame = data.get('input_frame_list') if data else None
            
            save_turn_aware_duplex_to_folder(
                unit=self,
                output_dir=output_dir,
                sample_idx=sample_idx,
                dataset_name=dataset_name,
                input_frame=input_frame  # 使用实际采样的帧生成视频
            )
            
            # 如果提供了 data，额外保存 final_msg（包含 <|interrupt|>）
            if data:
                msg_file = os.path.join(output_dir, "final_msg.txt")
                with open(msg_file, 'w', encoding='utf-8') as f:
                    f.write(f"is_truncated: {self.is_truncated}\n")
                    f.write(f"---\n")
                    f.write(data.get('msg', ''))
            
            print(f"[DEBUG_SAVE_PROCESSED_FOLDER] 保存到: {output_dir}")
        except Exception as e:
            print(f"[DEBUG_SAVE_PROCESSED_FOLDER] 保存失败: {e}")

    def _save_compare_configs_folder(self, sample_idx=None, vision_token_rate=1, data=None):
        """
        保存多种帧采样 + AI turn 对齐配置的对比可视化。
        
        配置列表：
        1. original: 原始（不做任何处理）
        2. offset0_floor: OFFSET=0 + FLOOR（起始帧 + 向下取整）
        3. offset05_round: OFFSET=0.5 + ROUND（中间帧 + 四舍五入）
        4. offset1_floor: OFFSET=1 + FLOOR（下一帧 + 向下取整）
        
        使用方式：
            export DEBUG_SAVE_COMPARE_CONFIGS=1
            export DEBUG_SAVE_COMPARE_CONFIGS_PATH=/path/to/save
        
        Args:
            sample_idx: 样本索引信息
            vision_token_rate: 视觉 token 采样率
            data: 可选，包含处理后的 input_frame_list、msg 等数据
                  如果提供，会在 original 配置中使用实际的 input_frame
        """
        import re
        import copy
        import math
        
        save_path = os.environ.get('DEBUG_SAVE_COMPARE_CONFIGS_PATH', '/tmp/compare_configs')
        os.makedirs(save_path, exist_ok=True)
        
        # 生成计数器
        if not hasattr(TurnAwareDuplexTrainUnit, '_compare_configs_counter'):
            TurnAwareDuplexTrainUnit._compare_configs_counter = 0
        TurnAwareDuplexTrainUnit._compare_configs_counter += 1
        counter = TurnAwareDuplexTrainUnit._compare_configs_counter
        
        # 从 sample_idx 提取数据集名称
        dataset_name = "unknown"
        if sample_idx:
            try:
                sample_idx_str = str(sample_idx)
                match = re.search(r"dataset_info_name':\s*'([^']+)'", sample_idx_str)
                if match:
                    full_name = match.group(1)
                    inner_match = re.search(r'<([^<>]+)><([^<>]+)>', full_name)
                    if inner_match:
                        dataset_name = inner_match.group(2)[:20]
                    else:
                        dataset_name = full_name[:30]
            except:
                pass
        
        # 定义配置列表
        # (文件夹名, offset, align_mode, delay, pre_shift, 说明)
        configs = [
            # 原始 5 种配置
            ("1_original", None, None, 0, 0),                      # 原始（什么都不做）
            ("2_offset0_floor", 0, "floor", 0, 0),                 # OFFSET=0 + FLOOR（有幻觉）
            ("3_offset0_ceil", 0, "ceil", 0, 0),                   # OFFSET=0 + CEIL（延迟0~1s）
            ("4_offset05_round", 0.5, "round", 0, 0),              # OFFSET=0.5 + ROUND（延迟0~0.5s）
            ("5_offset1_floor", 1, "floor", 0, 0),                 # OFFSET=1 + FLOOR（零延迟）
            # 完全无幻觉配置
            ("6_offset0_ceil_d1", 0, "ceil", 1, 0),                # OFFSET=0 + CEIL + D1（完全无幻觉，1~2s）
            ("7_offset1_ceil", 1, "ceil", 0, 0),                   # OFFSET=1 + CEIL（完全无幻觉，0~1s）
            # 配置8：shift_ceil 系列（先往前 shift 再 ceil）
            ("8a_offset1_sc05", 1, "shift_ceil", 0, 0.5),          # O=1 + shift_ceil(0.5)（等价于round，0~0.5s）
            ("8b_offset1_sc02", 1, "shift_ceil", 0, 0.2),          # O=1 + shift_ceil(0.2)（更偏向入，0~0.2s）
            ("8c_offset1_sc08", 1, "shift_ceil", 0, 0.8),          # O=1 + shift_ceil(0.8)（更偏向舍，0~0.8s）
        ]
        
        base_folder = f"compare_{counter:04d}__{dataset_name}"
        base_dir = os.path.join(save_path, base_folder)
        os.makedirs(base_dir, exist_ok=True)
        
        try:
            from multimodal_common.dataset.audio.visualization_utils import save_turn_aware_duplex_to_folder
            
            for config_name, offset, align_mode, delay, pre_shift in configs:
                # 深拷贝 unit
                unit_copy = copy.deepcopy(self)
                
                # 记录修改前的时间（调试用）
                if unit_copy.ai_turns and len(unit_copy.ai_turns) > 0:
                    first_turn = unit_copy.ai_turns[0]
                    before_start = first_turn.start
                    before_twt_start = first_turn.text_with_time.text_with_time[0].start if first_turn.text_with_time and first_turn.text_with_time.text_with_time else None
                
                # 应用 AI turn 对齐
                if align_mode == "floor":
                    for ai_turn in unit_copy.ai_turns:
                        ai_turn.shift_to_start_floor()
                elif align_mode == "ceil":
                    for ai_turn in unit_copy.ai_turns:
                        ai_turn.shift_to_start_ceil()
                elif align_mode == "round":
                    for ai_turn in unit_copy.ai_turns:
                        ai_turn.shift_to_start_round()
                elif align_mode == "shift_ceil":
                    # 先往前 shift，再 ceil
                    for ai_turn in unit_copy.ai_turns:
                        ai_turn._apply_time_offset(-pre_shift)  # 往前 shift
                        ai_turn.shift_to_start_ceil()            # 向上取整
                # None = 不对齐（original）
                
                # 应用额外延迟
                if delay > 0:
                    for ai_turn in unit_copy.ai_turns:
                        ai_turn._apply_time_offset(delay)
                
                # 记录修改后的时间（只打印有变化的，即原 start 不是整数的情况）
                if unit_copy.ai_turns and len(unit_copy.ai_turns) > 0:
                    first_turn = unit_copy.ai_turns[0]
                    after_start = first_turn.start
                    after_twt_start = first_turn.text_with_time.text_with_time[0].start if first_turn.text_with_time and first_turn.text_with_time.text_with_time else None
                    # 只有当原始 start 不是整数时才打印（有实际变化）
                    if before_start != int(before_start):
                        print(f"  [{config_name}] 有变化! turn.start {before_start:.3f} -> {after_start:.3f}, twt[0].start {before_twt_start:.3f} -> {after_twt_start:.3f}")
                
                # 确定用于视频的帧
                video_frame = None
                if offset is not None and unit_copy.raw_frame is not None:
                    # 非 original 配置：根据 offset 采样帧
                    sampled_frame = unit_copy._sample_frames_with_offset(
                        target_fps=vision_token_rate,
                        offset_sec=offset
                    )
                    video_frame = sampled_frame
                elif offset is None and data is not None:
                    # original 配置：使用实际的 input_frame
                    video_frame = data.get('input_frame_list')
                
                # 保存到子文件夹
                config_dir = os.path.join(base_dir, config_name)
                os.makedirs(config_dir, exist_ok=True)
                
                save_turn_aware_duplex_to_folder(
                    unit=unit_copy,
                    output_dir=config_dir,
                    sample_idx=sample_idx,
                    dataset_name=f"{dataset_name}_{config_name}",
                    input_frame=video_frame  # 使用对应的帧生成视频
                )
                
                # 对于 original 配置，额外保存 data 中的信息（包含 interrupt 等）
                if offset is None and data is not None:
                    msg_file = os.path.join(config_dir, "final_msg.txt")
                    with open(msg_file, 'w', encoding='utf-8') as f:
                        f.write(f"is_truncated: {self.is_truncated}\n")
                        f.write(f"---\n")
                        f.write(data.get('msg', ''))
            
            print(f"[DEBUG_SAVE_COMPARE_CONFIGS] 保存对比到: {base_dir}")
            print(f"  - 1_original: 原始")
            print(f"  - 2_offset0_floor: O=0+FLOOR（有幻觉）")
            print(f"  - 3_offset0_ceil: O=0+CEIL（0~1s）")
            print(f"  - 4_offset05_round: O=0.5+ROUND（0~0.5s）")
            print(f"  - 5_offset1_floor: O=1+FLOOR（0s）")
            print(f"  - 6_offset0_ceil_d1: O=0+CEIL+D1（无幻觉，1~2s）")
            print(f"  - 7_offset1_ceil: O=1+CEIL（无幻觉，0~1s）")
            print(f"  - 8a_offset1_sc05: O=1+SC(0.5)（无幻觉，0~0.5s）")
            print(f"  - 8b_offset1_sc02: O=1+SC(0.2)（无幻觉，0~0.2s）")
            print(f"  - 8c_offset1_sc08: O=1+SC(0.8)（无幻觉，0~0.8s）")
        except Exception as e:
            import traceback
            print(f"[DEBUG_SAVE_COMPARE_CONFIGS] 保存失败: {e}")
            traceback.print_exc()

    def _sample_frames_with_offset(self, target_fps: int, offset_sec: float):
        """
        根据指定的 offset 采样帧，用于对比可视化。
        返回新的 FrameContent。
        """
        target_fps = int(target_fps)
        if self.raw_frame is None:
            return None
        
        raw_frames = self.raw_frame.frame_list
        raw_fps = self.raw_frame.fps
        duration_secs = int(self.duration)
        
        if len(raw_frames) == 0:
            return None
        
        # 计算第一帧的偏移
        # 公式：第一帧时间 = OFFSET - (fps-1)/fps
        first_frame_time = offset_sec - (target_fps - 1) / target_fps
        frame_offset = max(0, int(first_frame_time * raw_fps))
        
        step = raw_fps / target_fps
        result = []
        
        for sec in range(duration_secs + 1):
            sec_start_idx = int(sec * raw_fps)
            for i in range(target_fps):
                idx = sec_start_idx + int(i * step) + frame_offset
                # 边界处理
                if idx >= len(raw_frames):
                    idx = len(raw_frames) - 1
                if idx < 0:
                    idx = 0
                result.append(raw_frames[idx])
        
        return FrameContent(
            type=self.raw_frame.type,
            frame_list=result,
            fps=float(target_fps)
        )

    def to_duplex_data(
        self, 
        usage: str, 
        sample_idx: Dict[str, Any] = None, 
        audio_fps: int = 1,          # 超参数，每秒音频帧率
        audio_token_rate: float = 10.0,  # 超参数，每秒音频token数量
        unit_duration: float = 1.0,   # 单元时间长度
        vision_token_rate: float = 1.0,   # 超参数，每秒视频token数量
        ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        根据 usage 准备双工训练数据和元数据。

        Args:
            usage: 使用场景标识。
            sample_idx: 样本索引，用于元数据。

        Returns:
            一个元组，包含 (data, item) 两个字典。
            data: 用于模型训练的主要数据。
            item: 包含样本的元信息。

        unit
        1 -> v token rate 1 / 2 / 5
        0.5 -> v token rate 2
        0.2 -> v token rate 5
        """
        print(f"to_duplex_data unit_duration: {unit_duration}, vision_token_rate: {vision_token_rate}")

        # 修复英文单词之间缺失的空格
        if has_usage_mode(usage, "FIX_EN_BLANK_MISSING"):
            for ai_turn in self.ai_turns:
                ai_turn.fix_en_blank_missing()

        # # 进行文本时间偏移
        # for ai_turn in self.ai_turns:
        #     ai_turn.text_shift_in_turn()

        # 去掉换行符等会使得正则表达式失效的符号
        if has_usage_mode(usage, "REMOVE_SPECIAL_NOTES"):
            for ai_turn in self.ai_turns:
                ai_turn.remove_special_notes()
        
        # 去掉换行符等会使得正则表达式失效的符号
        if os.environ.get('MB_REMOVE_SPECIAL_NOTES', '0') == '1':
            for ai_turn in self.ai_turns:
                ai_turn.remove_special_notes()
        
        # 让ai turns 对齐到整数秒
        # 
        # 环境变量 ALIGN_TO_UNIT_MODE（优先级更高）：
        #   floor: 向下取整（舍）5.3->5.0, 5.7->5.0
        #   ceil:  向上取整（入）5.3->6.0, 5.7->6.0
        #   round: 四舍五入 5.3->5.0, 5.7->6.0
        #   shift_ceil: 先往前 shift 再 ceil（可配置阈值）
        # 
        # 环境变量 ALIGN_PRE_SHIFT：在对齐前先往前移动的秒数（默认 0）
        #   配合 shift_ceil 使用，实现可配置阈值的向上取整
        #   - shift_ceil + PRE_SHIFT=0.5: 等价于 round（四舍五入）
        #   - shift_ceil + PRE_SHIFT=0.2: 更偏向入（>=0.2 就入）
        #   - shift_ceil + PRE_SHIFT=0.8: 更偏向舍（>=0.8 才入）
        #   例：start=5.3, PRE_SHIFT=0.5: 5.3-0.5=4.8 → ceil=5.0
        #   例：start=5.3, PRE_SHIFT=0.2: 5.3-0.2=5.1 → ceil=6.0
        # 
        # 环境变量 ALIGN_DELAY：在对齐后额外延迟的秒数（默认 0）
        #   用于无幻觉配置：
        #   - OFFSET=0 无幻觉：ALIGN_TO_UNIT_MODE=ceil, ALIGN_DELAY=1
        #   - OFFSET=1 无幻觉：ALIGN_TO_UNIT_MODE=ceil, ALIGN_DELAY=0
        # 
        # 或 usage 模式（兼容旧配置）：
        #   ALIGN_TO_UNIT_START / ALIGN_TO_UNIT_FLOOR: 向下取整
        #   ALIGN_TO_UNIT_CEIL: 向上取整
        #   ALIGN_TO_UNIT_ROUND: 四舍五入
        # 跳过对齐模式：当设置 SKIP_ALIGN_TO_UNIT=1 时，不做任何时间对齐（用于 omni 等不需要对齐的场景）
        omni_skip_align = os.environ.get('OMNI_SKIP_ALIGN_TO_UNIT', '0') == '1'
        if omni_skip_align and self.has_video:
            pass  # 不做任何对齐操作
        # 高帧率模式（vision_token_rate > 1）：强制执行 shift + ceil，不受任何 usage 或环境变量控制
        # 这是为了确保高帧率模式下的时间对齐一致性
        # - 2fps: shift -0.5s + ceil
        # - 5fps: shift -0.8s + ceil
        elif vision_token_rate > 1 and self.has_video:
            # 计算 shift 量：1 - 1/fps，确保对齐到帧边界
            # 2fps: 1 - 0.5 = 0.5s
            # 5fps: 1 - 0.2 = 0.8s
            shift_amount = 1.0 - (1.0 / vision_token_rate)
            for ai_turn in self.ai_turns:
                ai_turn._apply_time_offset(-shift_amount)  # 往前 shift
                ai_turn.shift_to_start_ceil()               # 向上取整
        else:
            # 环境变量控制的对齐模式只在有视频的情况下生效
            if self.has_video:
                align_mode = os.environ.get('ALIGN_TO_UNIT_MODE', '').lower()
                align_pre_shift = float(os.environ.get('ALIGN_PRE_SHIFT', '0'))
                align_delay = float(os.environ.get('ALIGN_DELAY', '0'))
                
                if align_mode == 'floor':
                    for ai_turn in self.ai_turns:
                        ai_turn.shift_to_start_floor()
                elif align_mode == 'ceil':
                    for ai_turn in self.ai_turns:
                        ai_turn.shift_to_start_ceil()
                elif align_mode == 'round':
                    for ai_turn in self.ai_turns:
                        ai_turn.shift_to_start_round()
                elif align_mode == 'shift_ceil':
                    # 先往前 shift，再 ceil
                    # 效果：start - pre_shift 后再向上取整
                    for ai_turn in self.ai_turns:
                        ai_turn._apply_time_offset(-align_pre_shift)  # 往前 shift
                        ai_turn.shift_to_start_ceil()                  # 向上取整
                
                # 应用额外延迟（用于无幻觉配置）
                if align_delay > 0:
                    for ai_turn in self.ai_turns:
                        ai_turn._apply_time_offset(align_delay)
            
            # usage 控制的对齐模式在所有情况下都可以使用（包括纯音频）
            if has_usage_mode(usage, "ALIGN_TO_UNIT_START") or has_usage_mode(usage, "ALIGN_TO_UNIT_FLOOR"):
                for ai_turn in self.ai_turns:
                    ai_turn.shift_to_start_floor()
            elif has_usage_mode(usage, "ALIGN_TO_UNIT_CEIL"):
                for ai_turn in self.ai_turns:
                    ai_turn.shift_to_start_ceil()
            elif has_usage_mode(usage, "ALIGN_TO_UNIT_ROUND"):
                for ai_turn in self.ai_turns:
                    ai_turn.shift_to_start_round()
        
        # 如果设置了环境变量，对所有 AI turn 的音频进行 shift（duplex tts 的 prelook机制）
        if has_usage_mode(usage, "DUPLEX_AUDIO_PRELOOK"):
            ai_audio_shift_seconds = 0.3
        else:
            ai_audio_shift_seconds = None
        
        if ai_audio_shift_seconds is not None:
            shift_seconds = float(ai_audio_shift_seconds)
            for ai_turn in self.ai_turns:
                # 1. 把 AI turn 的结束时间往后移动
                ai_turn.end = ai_turn.end + shift_seconds
                
                # 2. 把音频往后 shift，前面拼上空白，但twt不需要移动哈，因为就是模拟的prelook
                if ai_turn.audio and ai_turn.audio.audio_buffer:
                    try:
                        audio_buffer = ai_turn.audio.audio_buffer
                        
                        # 转换为 AudioSegment
                        if isinstance(audio_buffer, bytes):
                            audio_seg = AudioSegment.from_file(io.BytesIO(audio_buffer))
                        elif isinstance(audio_buffer, AudioSegment):
                            audio_seg = audio_buffer
                        else:
                            logger.warning(f"不支持的音频类型: {type(audio_buffer)}, 跳过 shift")
                            continue
                        
                        # 创建指定时长的静音段（毫秒）
                        silence_ms = int(shift_seconds * 1000)
                        silence = AudioSegment.silent(duration=silence_ms, frame_rate=audio_seg.frame_rate)
                        
                        # 拼接：静音 + 原始音频
                        shifted_audio = silence + audio_seg
                        
                        # 导出为 bytes
                        buffer = io.BytesIO()
                        shifted_audio.export(buffer, format="wav")
                        shifted_bytes = buffer.getvalue()
                        
                        # 更新音频
                        ai_turn.audio = AudioContent(
                            type='audio',
                            audio_buffer=shifted_bytes
                        )
                    except Exception as e:
                        logger.warning(f"AI turn 音频 shift 失败: {e}")



        # 如果设置了环境变量 MB_PAD_DUPLEX_TURN，对每个 AI turn 进行 pad，使开始时间对齐到整数秒
        # turn 的 end 时间保持不变，duration 会变长（= 原 duration + pad_seconds）
        if os.environ.get('MB_PAD_DUPLEX_TURN', '0') == '1' or has_usage_mode(usage, "PAD_DUPLEX_TURN"):
            for ai_turn in self.ai_turns:
                # 计算需要 pad 的时间：start 到向下取整的差值
                pad_seconds = ai_turn.start - math.floor(ai_turn.start)
                
                if pad_seconds <= 0:
                    # 已经是整数秒，不需要 pad
                    continue
                
                # 1. 修改时间戳：start 往前移动到整数秒，end 保持不变（duration 会变长 pad_seconds）
                ai_turn.start = math.floor(ai_turn.start)
                # ai_turn.end 保持不变，不需要修改
                
                # Fuck了，傻逼cursor
                # 2. 修改 text_with_time 中的时间戳（也往前移动 pad_seconds）
                # if ai_turn.text_with_time and ai_turn.text_with_time.text_with_time:
                #     for text_item in ai_turn.text_with_time.text_with_time:
                #         text_item.start = text_item.start - pad_seconds
                #         text_item.end = text_item.end - pad_seconds
                
                # 3. 在音频前面 pad 静音（音频长度会增加 pad_seconds，与新的 duration 匹配）
                if ai_turn.audio and ai_turn.audio.audio_buffer:
                    try:
                        audio_buffer = ai_turn.audio.audio_buffer
                        
                        # 转换为 AudioSegment
                        if isinstance(audio_buffer, bytes):
                            audio_seg = AudioSegment.from_file(io.BytesIO(audio_buffer))
                        elif isinstance(audio_buffer, AudioSegment):
                            audio_seg = audio_buffer
                        else:
                            logger.warning(f"不支持的音频类型: {type(audio_buffer)}, 跳过 pad")
                            continue
                        
                        # 创建指定时长的静音段（毫秒）
                        silence_ms = int(pad_seconds * 1000)
                        silence = AudioSegment.silent(duration=silence_ms, frame_rate=audio_seg.frame_rate)
                        
                        # 拼接：静音 + 原始音频
                        padded_audio = silence + audio_seg
                        
                        # 导出为 bytes
                        buffer = io.BytesIO()
                        padded_audio.export(buffer, format="wav")
                        padded_bytes = buffer.getvalue()
                        
                        # 更新音频
                        ai_turn.audio = AudioContent(
                            type='audio',
                            audio_buffer=padded_bytes
                        )
                    except Exception as e:
                        logger.warning(f"AI turn 音频 pad 失败: {e}")

        # 如果设置了环境变量 ADD_SILENCE，检测每个 turn 的第一个 twt 的开始时间与整数秒的偏移
        # 如果偏移 > 0.2s，在 text_with_time 的第一个元素前加上 <|vad_start|> 前缀
        if os.environ.get('ADD_SILENCE', '0') == '1':
            VAD_START_THRESHOLD = 0.2  # 偏移阈值（秒）
            VAD_START_PREFIX = "<|vad_start|>"
            
            for ai_turn in self.ai_turns:
                if ai_turn.text_with_time and ai_turn.text_with_time.text_with_time:
                    first_twt = ai_turn.text_with_time.text_with_time[0]
                    # 计算第一个 twt 的开始时间与整数秒的偏移
                    start_offset = first_twt.start - math.floor(first_twt.start)
                    
                    if start_offset > VAD_START_THRESHOLD:
                        # 检查是否已经有前缀，避免重复添加
                        if not first_twt.text.startswith(VAD_START_PREFIX):
                            first_twt.text = VAD_START_PREFIX + first_twt.text
        
        # ai turns 中的单个 twt 不能长于 2 秒（end-start）， 同时 turn 的 每个 twt 的间隔不能长于 2s（currentstart-lastend），否则直接raise
        if has_usage_mode(usage, "CHECK_LONG_TWT"):
            if has_usage_mode(usage, "CHECK_LONG_TWT_STRONG"):
                MAX_TWT_DURATION = 1.0  # 单个 twt 最大时长（秒）
                MAX_TWT_GAP = 2.0  # 相邻 twt 最大间隔（秒）
            else:
                MAX_TWT_DURATION = 2  # 单个 twt 最大时长（秒）
                MAX_TWT_GAP = 3.0  # 相邻 twt 最大间隔（秒）
            
            for turn_idx, ai_turn in enumerate(self.ai_turns):
                if ai_turn.text_with_time and ai_turn.text_with_time.text_with_time:
                    twt_list = ai_turn.text_with_time.text_with_time
                    last_end = None
                    
                    for twt_idx, twt in enumerate(twt_list):
                        # 检查单个 twt 时长
                        twt_duration = twt.end - twt.start
                        if twt_duration > MAX_TWT_DURATION:
                            raise ValueError(
                                f"AI turn {turn_idx} 的 twt {twt_idx} 时长过长: {twt_duration:.2f}s > {MAX_TWT_DURATION}s, "
                                f"text='{twt.text}', start={twt.start:.2f}, end={twt.end:.2f}"
                                f"in video_path: {self.video_path}"
                            )
                        
                        # 检查相邻 twt 间隔
                        if last_end is not None:
                            gap = twt.start - last_end
                            if gap > MAX_TWT_GAP:
                                raise ValueError(
                                    f"AI turn {turn_idx} 的 twt {twt_idx - 1} 和 twt {twt_idx} 间隔过长: {gap:.2f}s > {MAX_TWT_GAP}s, "
                                    f"last_end={last_end:.2f}, current_start={twt.start:.2f}"
                                    f"in video_path: {self.video_path}"
                                )
                        
                        last_end = twt.end

        # 检查 AI 是否在前 N 秒内就开始说话，如果是则过滤掉
        if has_usage_mode(usage, "CHECK_EARLY_AI_RESPONSE"):
            MIN_AI_START_TIME = 2.0  # AI 最早开始说话的时间（秒）
            
            if self.ai_turns and len(self.ai_turns) > 0:
                first_ai_turn = self.ai_turns[0]
                if first_ai_turn.start is not None and first_ai_turn.start < MIN_AI_START_TIME:
                    raise ValueError(
                        f"AI 在前 {MIN_AI_START_TIME}s 内就开始说话: start={first_ai_turn.start:.2f}s, "
                        f"video_path: {self.video_path}"
                    )

        unit_timelines, unit_to_turn_mapping, turn_to_unit_mapping = self.build_unit_timelines_with_turn_time_mapping(
            ai_turns=self.ai_turns,
            duration=self.duration,
            unit_duration=unit_duration,
            audio_fps=audio_fps,
            audio_token_rate=audio_token_rate,
            vision_token_rate=vision_token_rate,
        )
        
        unit_timelines_string = "".join(tl.to_string() for tl in unit_timelines)

        # 2. 准备输入音频
        input_audio = None
        if self.has_audio:
            input_audio = self.raw_audio

        # 3. 准备输入视频帧
        input_frame = None
        if self.raw_frame is not None and self.has_video:
            input_frame = self.get_input_frame(target_fps=vision_token_rate)
            if input_frame is None:
                raise ValueError("input_frame is None")
            
            # 可选：保存 input_frame 为 mp4（通过环境变量控制）
            save_dir = os.environ.get('MB_SAVE_INPUT_FRAME_MP4_DIR')
            if save_dir:
                self._save_input_frame_as_mp4(input_frame, vision_token_rate, save_dir)
        
        # 4. 准备参考音频
        sys_prompt_audio = None
        if self.ref_audio is not None:
            sys_prompt_audio = self.ref_audio.audio_buffer
            
        # 5. 准备输出音频列表，从 ai_turns 中提取
        ai_output_audio = []
        ai_turn_duration = []
        if self.has_ai_audio:
            for ai_turn in self.ai_turns:
                # sliding window 截断的 turn 可能没有 audio
                if ai_turn.audio is not None and ai_turn.audio.audio_buffer is not None:
                    ai_output_audio.append(ai_turn.audio.audio_buffer)
                    ai_turn_duration.append(ai_turn.end - ai_turn.start)
        
        # 5. 构建 data 和 item 字典
        # print("msg:", self.timelines_to_string_duplex(unit_timelines))
        data = {
            'msg': unit_timelines_string,
            'input_audio_list': input_audio,
            'input_frame_list': input_frame,
            'sys_prompt_audio': sys_prompt_audio,
            'sys_prompt_text': self.sys_prompt_text,
            'prefix_query': self.prefix_query,
            
            'unit_to_turn_mapping': unit_to_turn_mapping, # unit到turns的映射
            'turn_to_unit_mapping': turn_to_unit_mapping, # turn到units的映射
            "ai_output_audio": ai_output_audio, # ai turns audio 输出
            "ai_turn_duration": ai_turn_duration, # ai turns duration
        }
        
        # 6. 如果被截断，在最后一个 |turn_eos| 前面插入 |interrupt|
        if self.is_truncated:
            msg = data.get('msg', '')
            last_turn_eos_idx = msg.rfind('<|turn_eos|>')
            if last_turn_eos_idx != -1:
                data['msg'] = msg[:last_turn_eos_idx] + '<|interrupt|>' + msg[last_turn_eos_idx:]

        if sample_idx is not None:
            sample_idx = sample_idx
        else:
            sample_idx = {
                "indexes": -1,
                "last_sample": -1,
                "dataset_info_name": 'duplex conv iter'
            }

        # 可视化保存处理后的 unit（在 input_frame 获取和截断处理完成后）
        # 此时 data 包含：实际的 input_frame_list、包含 <|interrupt|> 的 msg
        if os.environ.get('DEBUG_SAVE_PROCESSED_FOLDER', '0') == '1':
            self._save_processed_folder(sample_idx, data=data)
        
        # 保存多种帧采样 + AI turn 对齐配置的对比可视化
        if os.environ.get('DEBUG_SAVE_COMPARE_CONFIGS', '0') == '1':
            self._save_compare_configs_folder(sample_idx, vision_token_rate, data=data)

        # 获取 stack_pattern
        stack_pattern = None
        input_frame = data.get('input_frame_list')
        if input_frame is not None and hasattr(input_frame, 'stack_pattern'):
            stack_pattern = input_frame.stack_pattern
        if has_usage_mode(usage, "SKIP_HD_SLICE"):
            self.skip_hd_slice = True
        item = {
            "sample_idx": sample_idx,

            "has_msg": True,
            "duplex": True,
            "has_audio_output": self.has_ai_audio, # 加入这个 meta 意味着有音频输出需要学习
            "has_vision_input": self.has_video,
            "has_audio_input": self.has_audio,
            "unit_duration": unit_duration,
            "vision_token_rate": vision_token_rate,
            "stack_pattern": stack_pattern,  # 帧采样 stack 模式
            "skip_hd_slice": self.skip_hd_slice,  # 是否跳过 HD slice
            "train_unit": self, # 返回原始的train unit供检查
        }


        return data, item

    # Stack 配置：使用模块级 FRAME_STACK_CONFIGS
    # 可通过环境变量 FRAME_STACK_CONFIG_YAML 指定 YAML 文件覆盖默认配置

    def get_input_frame(self, target_fps: int) -> Optional[FrameContent]:
        """
        帧采样，支持 stack 模式。
        
        流程：
            1. 选择 stack 配置（随机）
            2. 预检查：帧数是否足够（差距 < 20 可补齐，否则返回 None）
            3. 按配置从 raw_frames 采样，不足时补最后一帧
            4. 如果需要 stack，拼接多帧成一张图
        
        采样逻辑说明：
            每秒 raw_fps 帧被均匀分成 target_fps 个时间点，每个点间隔 interval = raw_fps / target_fps 帧。
            pattern 中的每个元素表示该时间点取几帧：1=单帧，>1=连续取多帧 stack。
            
            示例1: raw_fps=20, target_fps=5, pattern=[1,4,4,4,4]
                - interval = 20/5 = 4 帧
                - 每秒20帧分成5个时间点：[0-3], [4-7], [8-11], [12-15], [16-19]
                - 时间点0: 从帧0开始取1帧 → 帧0
                - 时间点1: 从帧4开始取4帧 → 帧4,5,6,7 → stack成1张
                - 时间点2: 从帧8开始取4帧 → 帧8,9,10,11 → stack成1张
                - 时间点3: 从帧12开始取4帧 → 帧12,13,14,15 → stack成1张
                - 时间点4: 从帧16开始取4帧 → 帧16,17,18,19 → stack成1张
                - 每秒输出5张图
            
            示例2: raw_fps=10, target_fps=2, pattern=[4,4]
                - interval = 10/2 = 5 帧
                - 每秒10帧分成2个时间点：[0-4], [5-9]
                - 时间点0: 从帧0开始取4帧 → 帧0,1,2,3 → stack成1张
                - 时间点1: 从帧5开始取4帧 → 帧5,6,7,8 → stack成1张
                - 每秒输出2张图
        
        Args:
            target_fps: 目标帧率（输出每秒多少张图），支持 1/2/5/10
        
        Returns:
            FrameContent 或 None（如果采样失败）
        """
        # vision_token_rate 现在可能是 float（如 1.0），这里帧堆叠只支持整数 fps，先归一化。
        target_fps = int(target_fps)
        if self.raw_frame is None:
            raise ValueError("raw_frame 为空")
        if target_fps not in (1, 2, 5, 10):
            raise ValueError("target_fps 只能是 1/2/5/10")
        if self.raw_video_fps not in (2, 10, 20):
            raise ValueError("目前假设 raw_video_fps 为 2/10/20")
        if self.raw_video_fps == 2 and target_fps > 2:
            raise ValueError("raw_video_fps=2 时 target_fps 只能为 1/2")

        if isinstance(self.raw_frame, FrameContent):
            raw_frames: list = self.raw_frame.frame_list
        else:
            raw_frames: list = self.raw_frame
        
        if not raw_frames:
            return None
        
        raw_fps = int(self.raw_video_fps)
        duration_secs = int(self.duration)
        
        # 选择 stack 配置（支持带权重）
        configs = FRAME_STACK_CONFIGS.get(target_fps, {}).get(raw_fps, [[1] * target_fps])
        if isinstance(configs, dict) and 'patterns' in configs:
            # 带权重格式: {patterns: [...], weights: [...]}
            patterns = configs['patterns']
            weights = configs.get('weights')
            pattern = random.choices(patterns, weights=weights, k=1)[0]
        else:
            # 简单列表格式（等概率）
            pattern = random.choice(configs)
        
        # 计算每个采样点在原始帧中的时间间隔
        interval = raw_fps / target_fps
        
        # ==================== 预检查：帧数是否足够 ====================
        # 计算需要的最大帧索引
        last_sec_start = duration_secs * raw_fps
        last_point_idx = len(pattern) - 1
        last_stack_count = pattern[-1]
        max_needed_idx = last_sec_start + int(last_point_idx * interval) + last_stack_count - 1
        
        gap = max_needed_idx - (len(raw_frames) - 1) if len(raw_frames) > 0 else max_needed_idx + 1
        
        if gap >= 20:
            # 差距太大，无法补齐
            if random.random() < 0.01:
                print(f"帧数不足：需要索引 {max_needed_idx}，实际只有 {len(raw_frames)} 帧，差距 {gap} >= 20")
            return None
        elif gap > 0 and random.random() < 0.01:
            print(f"帧数略有不足：需要索引 {max_needed_idx}，实际 {len(raw_frames)} 帧，差距 {gap} < 20，用最后一帧补齐")
        
        # ==================== 采样 ====================
        result = []
        
        # 计算 pattern 总帧数（用于 uniform 模式）
        total_frames_per_sec = sum(pattern)
        
        for sec in range(duration_secs + 1):
            sec_start_idx = sec * raw_fps  # 这一秒在 raw_frames 中的起始索引
            
            if FRAME_STACK_UNIFORM_SAMPLING:
                # ========== Uniform 模式 ==========
                # 在整秒内均匀采样 total_frames_per_sec 帧，然后按 pattern 分配
                # 例如 pattern=[1,4], raw_fps=10:
                #   total_frames = 5, step = 10/5 = 2
                #   采样帧：0, 2, 4, 6, 8
                #   分配：第 1 个输出用帧 0，第 2 个输出用帧 2,4,6,8 stack
                
                step = raw_fps / total_frames_per_sec
                sampled_frames = []
                # 帧采样偏移量控制（仅对无 stack 的 1fps 和 2fps 生效）
                # 
                # FRAME_SAMPLE_OFFSET 环境变量：指定采样帧的"最远时间点"
                #   1fps 示例（pattern=[1]）：
                #     0   → 帧 0 (0.0s)        最远取到 0.0s (默认)
                #     0.5 → 帧 5 (0.5s)        最远取到 0.5s
                #     1   → 帧 10 (1.0s)       最远取到 1.0s
                #   2fps 示例（pattern=[1,1]）：
                #     0.5 → 帧 0,5 (0.0s, 0.5s)   最远取到 0.5s (默认)
                #     1   → 帧 5,10 (0.5s, 1.0s)  最远取到 1.0s
                # 
                # 注意：有 stack 时不应用 offset，因为 stack 本身已包含多帧信息
                # 
                # 背景：模型说话时机与看到的帧信息完备性相关
                # - 模型在 0.3s 说话，看到 0s 的帧 → 信息不完备 → 容易幻觉
                # - 模型在 0.3s 说话，看到 0.5s 的帧 → 信息更完备 → 减少幻觉
                # - 模型在 0.7s 说话，看到 1s 的帧 → 信息完全完备 → 无幻觉
                has_stack = any(x > 1 for x in pattern)
                if target_fps in (1, 2) and not has_stack:
                    # OFFSET 表示最远帧时间，需要计算第一帧的偏移
                    # 公式：第一帧时间 = OFFSET - (fps-1)/fps
                    # 例：2fps, OFFSET=0.5 → 第一帧时间 = 0.5 - 0.5 = 0.0s
                    # 例：2fps, OFFSET=1.0 → 第一帧时间 = 1.0 - 0.5 = 0.5s
                    # 注：没有音频时不加 offset（用于纯视频场景）
                    if self.has_audio:
                        offset_sec = float(os.environ.get('FRAME_SAMPLE_OFFSET', '0' if target_fps == 1 else '0.5'))
                    else:
                        offset_sec = 0
                    first_frame_time = offset_sec - (target_fps - 1) / target_fps
                    # 确保 frame_offset 不为负（如 2fps 设置 OFFSET=0 会导致 -0.5s）
                    # 负值时自动归零，相当于取 0,5 模式
                    frame_offset = max(0, int(first_frame_time * raw_fps))
                else:
                    frame_offset = 0
                
                for i in range(total_frames_per_sec):
                    idx = sec_start_idx + int(i * step) + frame_offset
                    frame = self._get_frame_with_padding(raw_frames, idx)
                    sampled_frames.append(frame)
                
                # 按 pattern 分配给各个输出
                frame_cursor = 0
                for stack_count in pattern:
                    if stack_count == 1:
                        result.append(sampled_frames[frame_cursor])
                    else:
                        stack_frames = sampled_frames[frame_cursor:frame_cursor + stack_count]
                        result.append(self._stack_frames(stack_frames))
                    frame_cursor += stack_count
            else:
                # ========== Consecutive 模式（默认）==========
                # 每个时间点从窗口起点连续取帧
                for point_idx, stack_count in enumerate(pattern):
                    # 这个采样点的起始帧索引
                    point_start_idx = sec_start_idx + int(point_idx * interval)
                    
                    if stack_count == 1:
                        # 单帧
                        frame = self._get_frame_with_padding(raw_frames, point_start_idx)
                        result.append(frame)
                    else:
                        # 多帧 stack：从起点连续取
                        stack_frames = []
                        for i in range(stack_count):
                            idx = point_start_idx + i
                            frame = self._get_frame_with_padding(raw_frames, idx)
                            stack_frames.append(frame)
                        result.append(self._stack_frames(stack_frames))
        
        # 调试：保存 input_frame 的每一帧图片
        if os.environ.get('DEBUG_SAVE_INPUT_FRAMES', '0') == '1' and result:
            debug_dir = os.environ.get('DEBUG_SAVE_INPUT_FRAMES_PATH', '/tmp/debug_input_frames')
            if not hasattr(TurnAwareDuplexTrainUnit, '_input_frame_debug_counter'):
                TurnAwareDuplexTrainUnit._input_frame_debug_counter = 0
            TurnAwareDuplexTrainUnit._input_frame_debug_counter += 1
            counter = TurnAwareDuplexTrainUnit._input_frame_debug_counter
            
            if counter <= 5:  # 只保存前 5 个样本
                sample_dir = os.path.join(debug_dir, f"sample_{counter:04d}_pattern_{pattern}")
                os.makedirs(sample_dir, exist_ok=True)
                
                from PIL import Image
                for i, frame_data in enumerate(result):
                    try:
                        # 解码帧
                        if isinstance(frame_data, str):
                            img_bytes = base64.b64decode(frame_data)
                            img = Image.open(io.BytesIO(img_bytes))
                        elif isinstance(frame_data, dict) and 'frame' in frame_data:
                            frame_b64 = frame_data['frame']
                            img_bytes = base64.b64decode(frame_b64)
                            img = Image.open(io.BytesIO(img_bytes))
                        else:
                            continue
                        
                        # 保存帧，文件名包含尺寸信息
                        frame_path = os.path.join(sample_dir, f"frame_{i:04d}_size_{img.size[0]}x{img.size[1]}.jpg")
                        img.save(frame_path, quality=85)
                    except Exception as e:
                        print(f"[DEBUG] 保存帧失败: {e}")
                
                print(f"[DEBUG] 保存 input_frame 到: {sample_dir}, pattern={pattern}, 共 {len(result)} 帧")
        
        return FrameContent(type="frame_list", frame_list=result, fps=float(target_fps), stack_pattern=pattern) if result else None
    
    def _save_input_frame_as_mp4(self, input_frame: 'FrameContent', fps: int, save_dir: str):
        """
        将 input_frame 保存为 mp4 文件（使用 ffmpeg）
        
        Args:
            input_frame: FrameContent 对象
            fps: 帧率
            save_dir: 保存目录
        """
        from multimodal_common.dataset.audio.visualization_utils import _decode_frame, _save_frames_as_video
        
        try:
            os.makedirs(save_dir, exist_ok=True)
            
            # 构建文件名：使用 video_path + start_time + end_time
            video_basename = os.path.basename(self.video_path).rsplit('.', 1)[0] if self.video_path else 'unknown'
            filename = f"{video_basename}_s{self.start_time:.1f}_e{self.end_time:.1f}_d{self.duration:.1f}_fps{fps}.mp4"
            save_path = os.path.join(save_dir, filename)
            
            frames_data = input_frame.frame_list if hasattr(input_frame, 'frame_list') else input_frame
            if not frames_data:
                return
            
            # 解码所有帧为 PIL Image
            frames = []
            for frame_data in frames_data:
                decoded = _decode_frame(frame_data)
                if decoded:
                    frames.append(decoded)
            
            if not frames:
                return
            
            # 等比缩放到长边 448（总面积约 448x448）
            max_size = 448
            first_frame = frames[0]
            orig_width, orig_height = first_frame.size
            if max(orig_width, orig_height) > max_size:
                scale = max_size / max(orig_width, orig_height)
                new_width = int(orig_width * scale)
                new_height = int(orig_height * scale)
                # 确保宽高是偶数（ffmpeg 要求）
                new_width = new_width - (new_width % 2)
                new_height = new_height - (new_height % 2)
                # 缩放所有帧
                frames = [f.resize((new_width, new_height)) for f in frames]
            
            # 使用 ffmpeg 保存视频
            if _save_frames_as_video(frames, save_path, fps):
                print(f"[保存 input_frame] {save_path}")
            else:
                print(f"[保存 input_frame 失败] ffmpeg 错误")
        except Exception as e:
            print(f"[保存 input_frame 失败] {e}")
    
    def _get_frame_with_padding(self, raw_frames: list, idx: int):
        """获取帧，超出范围时用最后一帧补齐"""
        if idx < len(raw_frames):
            return raw_frames[idx]
        elif raw_frames:
            return raw_frames[-1]
        else:
            return None
    
    def _stack_frames(self, frames: list) -> str:
        """
        将多帧拼接成一张图片，使用 concat_images_v3。
        
        Args:
            frames: base64 编码的帧列表（支持 str/bytes/PIL.Image）
        
        Returns:
            拼接后的 base64 编码图片
        """
        if len(frames) == 1:
            return frames[0]
        
        # 处理 dict 格式的帧（提取 'frame' 字段）
        images = [f['frame'] if isinstance(f, dict) and 'frame' in f else f for f in frames]
        
        # 使用 concat_images_v3 拼接（内部支持 str/bytes/PIL.Image）
        from multimodal_common.dataset.utils import concat_images_v3
        stacked = concat_images_v3(images)
        
        # 调试：记录 stack 操作
        if not hasattr(TurnAwareDuplexTrainUnit, '_stack_debug_count'):
            TurnAwareDuplexTrainUnit._stack_debug_count = 0
        TurnAwareDuplexTrainUnit._stack_debug_count += 1
        if TurnAwareDuplexTrainUnit._stack_debug_count <= 5:  # 只打印前 5 次
            print(f"[DEBUG] _stack_frames: {len(frames)} 帧 -> 拼接尺寸 {stacked.size}")
        
        # 编码为 base64
        buffer = io.BytesIO()
        stacked.save(buffer, format='JPEG', quality=85)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def build_unit_timelines_with_turn_time_mapping(
            self, 
            ai_turns, 
            duration, 
            unit_duration: float = 1.0, 
            audio_token_rate: float = 10.0, 
            audio_fps: int = 1,
            vision_token_rate: float = 1.0,
        ) -> Tuple[List[UnitTimeline], List[UnitToTurnMapping]]:
        """
        生成一个双工 LLM context string (由 UnitTimeline 组合而成)，并同时生成 unit → turn 的音频映射。
        -----------------
        遵循以下规则：
        
        1. 分段
        - 以 unit_length=1.0s（可调）划分时间轴为单位 unit。
        - 对于每个turn，里面含有的字符（CTC char）按 start_time 归属：u = floor(start_time / unit_length)；跨界字符归前一个 unit。
        
        2. 音频占位符 <audio>
        - 完整 unit 放置 unit_duration * audio_token_rate 个 <audio> token；
          Huanyu 的尾 unit 输入补齐到 unit_duration，也使用完整 unit 的 token 数。
        - <audio> 必须在本 unit 的所有其它内容（spk_bos/tts_bos/text/tts_eos/spk_eos）之前出现。
        
        3. turn_bos / turn_eos / tts_bos / tts_eos
        - 一个 AI turn 仅出现 1 次 <|turn_bos|>，放在该 turn 的首个含文本的 unit中。
        - <|turn_eos|> 仅在该 turn 的最后一个 unit出现，放在那个 unit 里，具体位置见下。
        - 对于 ai turn 里包裹的每个 unit，都加上 <|tts_bos|> 和 <|tts_eos|>。
        - <|tts_bos|> 出现在每个unit里 <audio>*N<|turn_bos|>之后，第一个text之前
        - <|tts_eos|> 出现在每个unit里 最后一个text之后，也得在 <|turn_eos|> 之后。
        <unit><audio>xN (若是turn的第一个unit加<|turn_bos|>)<|tts_bos|> <text>… (若是turn的最后一个unit加 <|turn_eos|>)<|tts_eos|></unit>
        
        5. 文本 <text>
        - 每个字生成 <text speaker='assistant' duration='{end-start:.2f}' start='{start:.2f}' end='{end:.2f}'>字</text>。
        - 时间戳相对该 unit 起点；顺序按真实 start_time 排序。
        - 一个 ctc char 只能分配给一个 unit。（by design）
        
        6. 创建 unit → 某个turn的某一个时间段 映射（若一个 unit 命中多个 turn 会报错）
        - 单独操作一次，对每个turn，找到它覆盖的这些unit，遍历这些unit，创建映射。
        - 若某 turn 仅落在 1 个 unit：映射区间为 [0, total]（相对该 turn 起点）。
        - 若某 turn 落在 多个连续的 unit：
            - 第一个 unit 的区间：[0, unit_end_abs - turn.start]（即首 unit 的绝对结束时刻转为相对）；
            - 中间 unit：从"首 unit 结束相对时刻"起，每个顺延 unit_length；
            - 最后一个 unit：终点为该 turn 的 total = turn.end - turn.start。
            - 注意，会存在一个 unit 里没有文本，但落在 turn 时间范围内的情况。它也需要map到 某个turn的某一个时间段。
        
        7. 对于那些没有被任何 turn 覆盖的的unit，会在其中加入 <|listen|> marker。
        - 插入<|listen|>的位置：<audio>*N之后。
        """
        
        assert audio_fps == 1, "目前实现假设 audio_fps 一定为 1"
        
        # 规则1: 计算总共需要多少个 unit，向上取整确保覆盖整个duration
        unit_count = duration / unit_duration
        # E.g. 29.76 / 0.96 can be 31.000000000000004. Do not create a
        # phantom audio unit at an exactly aligned waveform boundary.
        nearest_unit_count = round(unit_count)
        total_unit_count = (
            nearest_unit_count
            if nearest_unit_count > 0 and math.isclose(
                unit_count, nearest_unit_count, rel_tol=0.0, abs_tol=1e-9
            )
            else math.ceil(unit_count)
        )
        
        # 初始化所有 unit timelines，每个 unit 对应一个时间段 [start, end)
        unit_timelines = []
        for unit_idx in range(total_unit_count):
            # 规则1: 计算每个 unit 的绝对起止时间
            unit_start_time = unit_idx * unit_duration
            unit_end_time = min((unit_idx + 1) * unit_duration, duration)
            unit_timelines.append(UnitTimeline(unit_idx, unit_start_time, unit_end_time))
        
        # 规则2: 为每个 unit 添加 <audio> 事件，时间戳设为0确保排在最前。
        # Huanyu waveform 的尾部补齐到完整 unit，尾 unit 同样保留完整
        # audio token 数；文本和 turn 的原始时间边界不变。
        huanyu_timeline = (
            abs(float(unit_duration) - 1.0) >= 1e-6
            or abs(float(audio_token_rate) - 10.0) >= 1e-6
        )
        for timeline in unit_timelines:
            if self.has_audio:
                audio_duration = unit_duration
                audio_token_count = None
                if huanyu_timeline:
                    audio_token_count = int(
                        round(audio_duration * float(audio_token_rate))
                    )
                timeline.add_audio(
                    time=0.0,
                    duration=audio_duration,
                    speaker=None,
                    audio_token_rate=audio_token_rate,
                    token_count=audio_token_count,
                )
            if self.has_video:
                timeline.add_image(time=0.0, duration=unit_duration, vision_token_rate=vision_token_rate)
        
        # 遍历所有 AI turns，为每个 turn 处理其文本和标记
        for turn_idx, ai_turn in enumerate(ai_turns):
            turn_start = ai_turn.start
            turn_end = ai_turn.end
            
            # 规则6: 先计算该 turn 覆盖的所有 unit 索引（包括没有文本的 unit）
            first_covered_unit_idx = int(turn_start / unit_duration)
            last_covered_unit_idx = int(turn_end / unit_duration)
            # 边界检查
            first_covered_unit_idx = max(0, min(first_covered_unit_idx, total_unit_count - 1))
            last_covered_unit_idx = max(0, min(last_covered_unit_idx, total_unit_count - 1))
            covered_unit_indices = list(range(first_covered_unit_idx, last_covered_unit_idx + 1))
            
            # 规则1: 获取 turn 中所有带时间戳的文本字符
            text_with_time_list = ai_turn.text_with_time.text_with_time
            
            # 规则1: 为每个字符分配到对应的 unit（按 start 时间）
            char_to_unit_mapping = {}
            for char_idx, text_with_time in enumerate(text_with_time_list):
                # 规则1: u = floor(start / unit_length)，字符归属到其开始时间所在的 unit
                assigned_unit_idx = int(text_with_time.start / unit_duration)
                # 边界检查，确保不超出 unit 范围
                assigned_unit_idx = min(assigned_unit_idx, total_unit_count - 1)
                char_to_unit_mapping[char_idx] = assigned_unit_idx
            
            # Prelook 机制：每个 unit 的第一个 twt 元素移动到前一个 unit（第一个 unit 除外）
            # 通过环境变量 TWT_PRELOOK 控制
            if os.environ.get('DUPLEX_TWT_PRELOOK', '0') == '1':
                # 找出每个 unit 中的第一个 twt 的 char_idx
                unit_first_char = {}  # unit_idx -> first char_idx in that unit
                for char_idx, unit_idx in char_to_unit_mapping.items():
                    if unit_idx not in unit_first_char or char_idx < unit_first_char[unit_idx]:
                        unit_first_char[unit_idx] = char_idx
                
                # 获取该 turn 的第一个 unit（不移动第一个 unit 的第一个 twt）
                turn_first_unit_idx = first_covered_unit_idx
                
                # 对于每个 unit（除了 turn 的第一个 unit），将其第一个 twt 移动到前一个 unit
                for unit_idx, first_char_idx in unit_first_char.items():
                    if unit_idx > turn_first_unit_idx:
                        # 将该 unit 的第一个 twt 移动到前一个 unit
                        char_to_unit_mapping[first_char_idx] = unit_idx - 1
            
            # 找出该 turn 涉及的所有 unit 索引（含文本的）
            units_with_text = sorted(set(char_to_unit_mapping.values()))
            
            # 规则3: 为 turn 的第一个含文本的 unit 添加 <|spk_bos|> 标记【停用】
            # if len(units_with_text) > 0:
            #     first_unit_with_text_idx = units_with_text[0]
            #     unit_timelines[first_unit_with_text_idx].add_marker(time=0, marker_type='|turn_bos|')
            
            # 规则3: 为该 turn 覆盖的所有 unit（包括没有文本的）添加 <|tts_bos|> 和 <|tts_eos|>
            for unit_idx in covered_unit_indices:
                # unit_timelines[unit_idx].add_marker(time=0, marker_type='|tts_bos|')
                # unit_timelines[unit_idx].add_marker(time=0, marker_type='|tts_eos|')
                if ai_turn.audio is None:
                    unit_timelines[unit_idx].add_marker(time=0, marker_type='|chunk_eos|')
                else:
                    unit_timelines[unit_idx].add_marker(time=0, marker_type='|chunk_tts_eos|')
            
            # 规则5: 为每个字符添加 <text> 事件
            for char_idx, text_with_time in enumerate(text_with_time_list):
                assigned_unit_idx = char_to_unit_mapping[char_idx]
                unit_start_time = unit_timelines[assigned_unit_idx].start_time
                
                # 规则5: 计算相对于该 unit 起点的时间戳
                relative_start = text_with_time.start - unit_start_time
                relative_end = text_with_time.end - unit_start_time
                char_duration = text_with_time.end - text_with_time.start
                
                # 规则5: 添加 text 事件，时间戳为相对时间（用于排序）
                unit_timelines[assigned_unit_idx].add_text(
                    time=text_with_time.start,  # 绝对时间用于排序
                    text=text_with_time.get_text(),
                    speaker='assistant',
                    duration=char_duration,
                    start=relative_start,
                    end=relative_end,
                    raw_start=text_with_time.start,
                    raw_end=text_with_time.end
                )
            
            # 规则3: 为 turn 覆盖的最后一个 unit 添加 <|spk_eos|> 标记
            if len(covered_unit_indices) > 0:
                last_covered_unit_idx = covered_unit_indices[-1]
                # 检测 turn 是否包含 <|interrupt|>，如果是，则添加 interrupt marker 【现在还不知道要不要用】
                # if ai_turn.text.endswith('<|interrupt|>'):
                #     unit_timelines[last_covered_unit_idx].add_marker(time=0, marker_type='|interrupt|')
                unit_timelines[last_covered_unit_idx].add_marker(time=0, marker_type='|turn_eos|')
        
        # 规则6: 构建 unit → turn 的音频映射
        # 注意: 只有当 ai_turn.audio 不为 None 时才创建映射
        # 因为 sliding window 可能截断 turn，导致 audio 被置为 None
        # 这些没有音频的 unit 不应该被计入 unit_to_turn_mapping
        # turn_to_unit_mapping 只包含有音频的 turns 对应的 units
        unit_to_turn_mappings = [None] * total_unit_count  # 初始化 unit 到 turn 的映射列表
        turn_to_unit_mapping = []  # 只存储有音频的 turns 对应的 unit 索引列表
        
        for turn_idx, ai_turn in enumerate(ai_turns):
            # 规则6a: 如果 ai_turn.audio 为 None（被 sliding window 截断），跳过
            # 这样 turn_to_unit_mapping 只包含有音频的 turns，与 ai_turn_duration 索引一致
            if ai_turn.audio is None:
                continue
            
            turn_start = ai_turn.start
            turn_end = ai_turn.end
            turn_duration = turn_end - turn_start
            
            # 规则6: 找出该 turn 覆盖的所有 unit 索引
            first_unit_idx = int(turn_start / unit_duration)
            last_unit_idx = int(turn_end / unit_duration)
            # 边界检查
            first_unit_idx = max(0, min(first_unit_idx, total_unit_count - 1))
            last_unit_idx = max(0, min(last_unit_idx, total_unit_count - 1))
            
            covered_unit_indices = list(range(first_unit_idx, last_unit_idx + 1))
            
            turn_to_unit_mapping.append(covered_unit_indices)
            
            # 规则6: 为每个覆盖的 unit 创建映射
            turn_length_wrt_units = 0
            for idx, unit_idx in enumerate(covered_unit_indices):
                # 检查该 unit 是否已被其他 turn 映射（冲突检测）
                if unit_to_turn_mappings[unit_idx] is not None:
                    raise ValueError(f"Unit {unit_idx} 被多个 turn 映射，存在冲突")
                
                # 规则6: 计算该 unit 在 turn 中的相对时间区间
                if len(covered_unit_indices) == 1:
                    # 规则6: turn 仅落在 1 个 unit，映射区间为 [0, turn_duration]
                    start_time_in_turn = 0.0
                    end_time_in_turn = turn_duration
                else:
                    # 规则6: turn 落在多个 unit
                    if idx == 0:
                        # 规则6: 第一个 unit，区间 [0, unit_end_abs - turn_start]
                        start_time_in_turn = 0.0
                        unit_end_abs = min((unit_idx + 1) * unit_duration, duration)
                        end_time_in_turn = unit_end_abs - turn_start
                        
                    elif idx == len(covered_unit_indices) - 1:
                        # 规则6: 最后一个 unit，终点为 turn_duration
                        first_unit_end_abs = min((first_unit_idx + 1) * unit_duration, duration)
                        start_time_in_turn = first_unit_end_abs - turn_start + (idx - 1) * unit_duration
                        end_time_in_turn = turn_duration
                        
                    else:
                        # 规则6: 中间 unit，从首 unit 结束相对时刻起顺延 unit_length
                        first_unit_end_abs = min((first_unit_idx + 1) * unit_duration, duration)
                        start_time_in_turn = first_unit_end_abs - turn_start + (idx - 1) * unit_duration
                        end_time_in_turn = start_time_in_turn + unit_duration
                
                turn_length_wrt_units += end_time_in_turn - start_time_in_turn
                
                # 创建映射对象并赋值
                unit_to_turn_mappings[unit_idx] = UnitToTurnMapping(
                    turn_idx=turn_idx,
                    start_time_in_turn=start_time_in_turn,
                    end_time_in_turn=end_time_in_turn
                )
                
                # 将映射设置到对应的 timeline 中
                unit_timelines[unit_idx].set_unit_to_turn_mapping(unit_to_turn_mappings[unit_idx])
            
            # 正确性检查
            if abs(turn_length_wrt_units - turn_duration) > 1e-6:
                error_message = f"mismatch in build_unit_timelines_with_turn_time_mapping, turn_length_wrt_units: {turn_length_wrt_units}, turn_duration: {turn_duration}"
                print(error_message)
                raise ValueError(error_message)
            
        
        # # 规则 7: 为没有被任何 turn 覆盖的的unit，加入 <|listen|> marker
        # for unit_idx in range(total_unit_count):
        #     if unit_to_turn_mappings[unit_idx] is None:
        #         unit_timelines[unit_idx].add_marker(time=0, marker_type='|listen|')
        
        return unit_timelines, unit_to_turn_mappings, turn_to_unit_mapping
        
    def generate_html(self, output_path: str = None, audio_fps: int = 1, audio_token_rate: float = 10.0, unit_duration: float = 1.0) -> str:
        """
        把本train unit进行可视化
        -----------------
        可视化目标:
        1. 展示 msg
        2. 可视化 unit_to_turn_mapping，也就是每个unit的文本 和 对应的turn的片段音频 同时进行可视化，生成html代码，音频作为base64嵌入
        
        Args:
            output_path: 可选的输出路径，如果提供则保存到文件
            audio_fps: 音频帧率
            audio_token_rate: 音频token速率
            
        Returns:
            生成的HTML字符串 / 保存到文件
        """
        
        # 检查必要的数据
        if self.ai_turns is None or len(self.ai_turns) == 0:
            raise ValueError("ai_turns 为空，无法生成可视化")
        
        # 1. 生成 unit timelines 和映射关系
        unit_timelines, unit_to_turn_mappings, _ = self.build_unit_timelines_with_turn_time_mapping(
            ai_turns=self.ai_turns,
            duration=self.duration,
            unit_duration=unit_duration,
            audio_fps=audio_fps,
            audio_token_rate=audio_token_rate,
        )
        
        # 2. 生成 msg 字符串
        msg_string = "".join(tl.to_string() for tl in unit_timelines)
        escaped_msg_string = html_module.escape(msg_string)
        
        # 3. 辅助函数：将 wav bytes 转换为 base64
        def audio_segment_to_base64(audio_segment: AudioSegment) -> str:
            """将 AudioSegment 转换为 base64 编码的 wav"""
            try:
                # 导出为 wav bytes
                wav_buffer = io.BytesIO()
                audio_segment.export(wav_buffer, format="wav")
                wav_bytes = wav_buffer.getvalue()
                
                # 转换为 base64
                b64_audio = base64.b64encode(wav_bytes).decode('utf-8')
                return b64_audio
            except Exception as e:
                print(f"音频转换失败: {e}")
                return ""
        
        # 4. 构建 HTML 头部（包含元信息和样式）
        html_content = f"""<!DOCTYPE html>
            <html lang="zh-CN">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Duplex Train Unit 可视化</title>
                <style>
                    body {{
                        font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", Arial, sans-serif;
                        margin: 20px;
                        background-color: #f5f5f5;
                    }}
                    .container {{
                        max-width: 1200px;
                        margin: 0 auto;
                        background-color: white;
                        padding: 20px;
                        border-radius: 10px;
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                    }}
                    h1 {{
                        color: #333;
                        border-bottom: 2px solid #4CAF50;
                        padding-bottom: 10px;
                    }}
                    h2 {{
                        color: #555;
                        margin-top: 30px;
                    }}
                    .msg-section {{
                        background-color: #e8f4fd;
                        padding: 15px;
                        border-radius: 5px;
                        margin-bottom: 30px;
                        overflow-x: auto;
                    }}
                    .msg-section pre {{
                        white-space: pre-wrap;
                        word-wrap: break-word;
                        margin: 0;
                        font-family: 'Courier New', monospace;
                        font-size: 12px;
                    }}
                    .units-section {{
                        margin-top: 20px;
                    }}
                    .unit-card {{
                        background-color: #f9f9f9;
                        border: 1px solid #ddd;
                        border-radius: 8px;
                        padding: 15px;
                        margin-bottom: 15px;
                        transition: box-shadow 0.3s;
                    }}
                    .unit-card:hover {{
                        box-shadow: 0 4px 8px rgba(0,0,0,0.15);
                    }}
                    .unit-header {{
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        margin-bottom: 10px;
                    }}
                    .unit-title {{
                        font-weight: bold;
                        color: #2196F3;
                        font-size: 16px;
                    }}
                    .unit-time {{
                        color: #666;
                        font-size: 14px;
                    }}
                    .unit-string {{
                        background-color: #fff3cd;
                        padding: 10px;
                        border-radius: 4px;
                        margin: 10px 0;
                        font-family: 'Courier New', monospace;
                        font-size: 12px;
                        overflow-x: auto;
                        white-space: pre-wrap;
                        word-wrap: break-word;
                    }}
                    .unit-text {{
                        background-color: #d4edda;
                        padding: 10px;
                        border-radius: 4px;
                        margin: 10px 0;
                    }}
                    .unit-mapping {{
                        background-color: #d1ecf1;
                        padding: 10px;
                        border-radius: 4px;
                        margin: 10px 0;
                        font-size: 14px;
                    }}
                    .audio-player {{
                        margin: 10px 0;
                        width: 100%;
                    }}
                    .no-mapping {{
                        color: #999;
                        font-style: italic;
                    }}
                    .listen-unit {{
                        border-left: 4px solid #ff9800;
                    }}
                    .turn-unit {{
                        border-left: 4px solid #4CAF50;
                    }}
                    .meta-info {{
                        background-color: #e9ecef;
                        padding: 15px;
                        border-radius: 5px;
                        margin-bottom: 20px;
                    }}
                    .meta-info div {{
                        margin: 5px 0;
                    }}
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>Duplex Train Unit 可视化</h1>
                    
                    <div class="meta-info">
                        <div><strong>总时长:</strong> {self.duration:.2f} 秒</div>
                        <div><strong>AI Turns 数量:</strong> {len(self.ai_turns)}</div>
                        <div><strong>Units 数量:</strong> {len(unit_timelines)}</div>
                        <div><strong>视频路径:</strong> {html_module.escape(self.video_path) if self.video_path else "无"}</div>
                    </div>
                    
                    <h2>完整 Message (msg)</h2>
                    <div class="msg-section">
                        <pre>{escaped_msg_string}</pre>
                    </div>
                    
                    <h2>Units 详细信息</h2>
                    <div class="units-section">
        """
        
        # 5. 为每个 unit 生成 HTML card
        for unit_idx, timeline in enumerate(unit_timelines):
            mapping = unit_to_turn_mappings[unit_idx]
            unit_string = timeline.to_string()
            escaped_unit_string = html_module.escape(unit_string)
            
            # 判断是 listen unit 还是 turn unit
            is_listen = mapping is None
            card_class = "listen-unit" if is_listen else "turn-unit"
            
            html_content += f'        <div class="unit-card {card_class}">\n'
            html_content += f'            <div class="unit-header">\n'
            html_content += f'                <div class="unit-title">Unit {unit_idx}</div>\n'
            html_content += f'                <div class="unit-time">{timeline.start_time:.2f}s - {timeline.end_time:.2f}s</div>\n'
            html_content += f'            </div>\n'
            
            # 显示 unit 字符串
            html_content += f'            <div class="unit-string">{escaped_unit_string}</div>\n'
            
            # 添加输入音频（从 raw_audio 中切片）
            if self.has_audio and self.raw_audio is not None:
                try:
                    # 获取原始音频段
                    raw_audio_seg = self.raw_audio_segment
                    
                    # 计算该 unit 在原始音频中的时间范围（毫秒）
                    start_ms = int(timeline.start_time * 1000)
                    end_ms = int(timeline.end_time * 1000)
                    
                    # 切片出对应时间段的输入音频
                    input_audio_slice = raw_audio_seg[start_ms:end_ms]
                    
                    # 转换为 base64
                    b64_input_audio = audio_segment_to_base64(input_audio_slice)
                    
                    if b64_input_audio:
                        html_content += f'            <div class="unit-mapping">\n'
                        html_content += f'                <strong>输入音频:</strong> [{timeline.start_time:.2f}s - {timeline.end_time:.2f}s] (时长: {timeline.end_time - timeline.start_time:.2f}s)\n'
                        html_content += f'            </div>\n'
                        html_content += f'            <audio class="audio-player" controls>\n'
                        html_content += f'                <source src="data:audio/wav;base64,{b64_input_audio}" type="audio/wav">\n'
                        html_content += f'                您的浏览器不支持音频播放\n'
                        html_content += f'            </audio>\n'
                except Exception as e:
                    html_content += f'            <div class="no-mapping">输入音频提取失败: {html_module.escape(str(e))}</div>\n'
            
            # 提取并显示文本内容（空格已在 TextWithTime.prefix_punc 中处理）
            text_events = timeline.get_text_events()
            if text_events:
                text_content = "".join([event['text'] for event in text_events])
                escaped_text = html_module.escape(text_content)
                html_content += f'            <div class="unit-text"><strong>文本:</strong> {escaped_text}</div>\n'
            
            # 显示映射信息和音频
            if mapping is not None:
                turn_idx = mapping.turn_idx
                start_time = mapping.start_time_in_turn
                end_time = mapping.end_time_in_turn
                
                html_content += f'            <div class="unit-mapping">\n'
                html_content += f'                <strong>映射到:</strong> Turn {turn_idx} [{start_time:.2f}s - {end_time:.2f}s]\n'
                html_content += f'            </div>\n'
                
                # 提取对应的音频片段
                try:
                    # ai_turns 已经在前面检查过非空
                    assert self.ai_turns is not None
                    ai_turn = self.ai_turns[turn_idx]
                    if ai_turn.audio is not None and ai_turn.audio.audio_buffer is not None:
                        # 构造完整的 turn 音频
                        turn_audio_buffer = ai_turn.audio.audio_buffer
                        if isinstance(turn_audio_buffer, bytes):
                            turn_audio_segment = construct_audio_segment(turn_audio_buffer)
                        elif isinstance(turn_audio_buffer, AudioSegment):
                            turn_audio_segment = turn_audio_buffer
                        else:
                            turn_audio_segment = None
                        
                        if turn_audio_segment is not None:
                            # 切片出对应时间段的音频（时间单位转换为毫秒）
                            start_ms = int(start_time * 1000)
                            end_ms = int(end_time * 1000)
                            audio_slice = turn_audio_segment[start_ms:end_ms]
                            
                            # 转换为 base64
                            b64_audio = audio_segment_to_base64(audio_slice)
                            
                            if b64_audio:
                                html_content += f'            <audio class="audio-player" controls>\n'
                                html_content += f'                <source src="data:audio/wav;base64,{b64_audio}" type="audio/wav">\n'
                                html_content += f'                您的浏览器不支持音频播放\n'
                                html_content += f'            </audio>\n'
                except Exception as e:
                    html_content += f'            <div class="no-mapping">音频提取失败: {html_module.escape(str(e))}</div>\n'
            else:
                html_content += f'            <div class="no-mapping">此 unit 为 listen 状态，无对应 turn 音频</div>\n'
            
            html_content += '        </div>\n'
        
        # 6. 结束 HTML
        html_content += """
                </div>
            </div>
        </body>
        </html>
        """
        
        # 7. 如果提供了输出路径，保存到文件
        if output_path is not None:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"HTML 可视化已保存到: {output_path}")
        
        return html_content

    def generate_html_autoplay(self, output_path: str = None, audio_fps: int = 1, audio_token_rate: float = 10.0, unit_duration: float = 1.0) -> str:
        """
        生成带自动播放功能的 HTML 可视化
        -----------------
        功能：
        1. 展示 ref audio 和 system prompt
        2. 按秒自动播放完整音频，同时高亮当前 unit
        3. 时间轴进度条和播放控制
        
        Args:
            output_path: 可选的输出路径，如果提供则保存到文件
            audio_fps: 音频帧率
            audio_token_rate: 音频token速率
            unit_duration: unit 时长（秒）
            
        Returns:
            生成的HTML字符串
        """
        
        # 检查必要的数据
        if self.ai_turns is None or len(self.ai_turns) == 0:
            raise ValueError("ai_turns 为空，无法生成可视化")
        
        # 1. 生成 unit timelines 和映射关系
        unit_timelines, unit_to_turn_mappings, _ = self.build_unit_timelines_with_turn_time_mapping(
            ai_turns=self.ai_turns,
            duration=self.duration,
            unit_duration=unit_duration,
            audio_fps=audio_fps,
            audio_token_rate=audio_token_rate,
        )
        
        # 2. 生成 msg 字符串
        msg_string = "".join(tl.to_string() for tl in unit_timelines)
        escaped_msg_string = html_module.escape(msg_string)
        
        # 3. 辅助函数：将音频转换为 base64
        def audio_to_base64(audio_data) -> str:
            """将音频数据转换为 base64 编码"""
            try:
                if audio_data is None:
                    return ""
                if isinstance(audio_data, bytes):
                    return base64.b64encode(audio_data).decode('utf-8')
                elif isinstance(audio_data, AudioSegment):
                    wav_buffer = io.BytesIO()
                    audio_data.export(wav_buffer, format="wav")
                    return base64.b64encode(wav_buffer.getvalue()).decode('utf-8')
                else:
                    return ""
            except Exception as e:
                print(f"音频转换失败: {e}")
                return ""

        def frame_to_data_url(frame_data: Any) -> str:
            """把各种 frame 表达统一转成可直接放进 img.src 的 data URL。"""
            try:
                if frame_data is None:
                    return ""
                if isinstance(frame_data, dict):
                    frame_data = frame_data.get("frame", "")
                if isinstance(frame_data, str):
                    if frame_data.startswith("data:image"):
                        return frame_data
                    return f"data:image/jpeg;base64,{frame_data}"
                if isinstance(frame_data, np.ndarray):
                    img = Image.fromarray(frame_data.astype(np.uint8))
                    buffer = io.BytesIO()
                    img.save(buffer, format="JPEG")
                    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")
                return ""
            except Exception as e:
                print(f"视频帧转换失败: {e}")
                return ""
        
        # 4. 准备音频数据
        # 完整的 raw_audio（用户音频 + 静音）
        full_audio_b64 = ""
        if self.has_audio and self.raw_audio is not None:
            full_audio_b64 = audio_to_base64(self.raw_audio.audio_buffer)
        
        # ref_audio
        ref_audio_b64 = ""
        if self.ref_audio is not None:
            ref_audio_b64 = audio_to_base64(self.ref_audio.audio_buffer)

        video_frames_data: List[str] = []
        video_fps = float(self.raw_video_fps or 10.0)
        if isinstance(self.raw_frame, FrameContent) and self.raw_frame.fps:
            video_fps = float(self.raw_frame.fps)
        raw_frames = self.raw_frame.frame_list if isinstance(self.raw_frame, FrameContent) else self.raw_frame
        if self.has_video and raw_frames:
            for frame in raw_frames:
                frame_url = frame_to_data_url(frame)
                if frame_url:
                    video_frames_data.append(frame_url)

        ref_frame_preview = ""
        ref_frames = self.ref_frame.frame_list if isinstance(self.ref_frame, FrameContent) else self.ref_frame
        if ref_frames:
            ref_frame_preview = frame_to_data_url(ref_frames[0])
        
        # 5. 准备 unit 数据（用于 JavaScript）
        units_data = []
        for unit_idx, timeline in enumerate(unit_timelines):
            mapping = unit_to_turn_mappings[unit_idx]
            text_events = timeline.get_text_events()
            text_content = "".join([event['text'] for event in text_events]) if text_events else ""
            
            unit_info = {
                'idx': unit_idx,
                'start': timeline.start_time,
                'end': timeline.end_time,
                'text': text_content,
                'is_listen': mapping is None,
                'unit_string': timeline.to_string(),
            }
            
            if mapping is not None:
                unit_info['turn_idx'] = mapping.turn_idx
                unit_info['turn_start'] = mapping.start_time_in_turn
                unit_info['turn_end'] = mapping.end_time_in_turn
            
            units_data.append(unit_info)
        
        # 准备每个 unit 的 AI 输出音频 base64
        unit_ai_audio_b64 = {}
        for unit_idx, timeline in enumerate(unit_timelines):
            mapping = unit_to_turn_mappings[unit_idx]
            if mapping is not None:
                try:
                    ai_turn = self.ai_turns[mapping.turn_idx]
                    if ai_turn.audio is not None and ai_turn.audio.audio_buffer is not None:
                        turn_audio_buffer = ai_turn.audio.audio_buffer
                        if isinstance(turn_audio_buffer, bytes):
                            turn_audio_segment = construct_audio_segment(turn_audio_buffer)
                        elif isinstance(turn_audio_buffer, AudioSegment):
                            turn_audio_segment = turn_audio_buffer
                        else:
                            continue
                        
                        start_ms = int(mapping.start_time_in_turn * 1000)
                        end_ms = int(mapping.end_time_in_turn * 1000)
                        audio_slice = turn_audio_segment[start_ms:end_ms]
                        unit_ai_audio_b64[unit_idx] = audio_to_base64(audio_slice)
                except Exception:
                    pass
        
        # 6. 构建 HTML
        escaped_sys_prompt = html_module.escape(self.sys_prompt_text or "")
        escaped_prefix_query = html_module.escape(self.prefix_query or "")
        escaped_video_path = html_module.escape(self.video_path or "")

        video_meta_items = ""
        if self.has_video:
            frame_count_text = str(len(video_frames_data)) if video_frames_data else "0"
            video_meta_items = f'''
            <div class="meta-item">
                <strong>Video Frames</strong>
                <span>{frame_count_text} 帧</span>
            </div>
            <div class="meta-item">
                <strong>Video FPS</strong>
                <span>{video_fps:.2f}</span>
            </div>
'''

        video_preview_html = ""
        if video_frames_data:
            ref_frame_html = ""
            if ref_frame_preview:
                ref_frame_html = f'''
                <div class="ref-frame-card">
                    <div class="video-preview-header">
                        <span>🖼️ Reference Frame</span>
                    </div>
                    <div class="ref-frame-stage">
                        <img src="{ref_frame_preview}" alt="reference frame">
                    </div>
                </div>
'''

            video_preview_html = f'''
            <div class="media-preview-section">
                <div class="video-preview-card">
                    <div class="video-preview-header">
                        <span>📹 Duplex Video Preview</span>
                        <span class="video-frame-counter" id="videoFrameCounter">Frame 1/{len(video_frames_data)}</span>
                    </div>
                    <div class="video-stage">
                        <img id="videoFramePlayer" src="{video_frames_data[0]}" alt="当前视频帧">
                    </div>
                    <div class="video-meta-row">
                        <span>FPS: {video_fps:.2f}</span>
                        <span>Frames: {len(video_frames_data)}</span>
                        <span>Window: {self.start_time:.2f}s - {self.end_time:.2f}s</span>
                    </div>
                    <div class="video-source">源视频: {escaped_video_path if escaped_video_path else "(无)"}</div>
                </div>
                {ref_frame_html}
            </div>
'''
        elif self.has_video:
            video_preview_html = f'''
            <div class="media-preview-section">
                <div class="video-preview-card video-preview-empty">
                    <div class="video-preview-header">
                        <span>📹 Duplex Video Preview</span>
                    </div>
                    <div class="video-empty-text">当前样本声明有视频，但没有可展示的帧数据。</div>
                    <div class="video-source">源视频: {escaped_video_path if escaped_video_path else "(无)"}</div>
                </div>
            </div>
'''
        
        html_content = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Duplex Train Unit 自动播放可视化</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #1a1a2e;
            color: #eee;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        h1 {{
            color: #4CAF50;
            border-bottom: 2px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #64b5f6;
            margin-top: 25px;
            font-size: 18px;
        }}
        
        /* 播放控制区 */
        .player-section {{
            background: linear-gradient(135deg, #16213e 0%, #1a1a2e 100%);
            padding: 20px;
            border-radius: 12px;
            margin-bottom: 20px;
            border: 1px solid #333;
        }}
        .player-controls {{
            display: flex;
            align-items: center;
            gap: 15px;
            margin-bottom: 15px;
        }}
        .play-btn {{
            width: 60px;
            height: 60px;
            border-radius: 50%;
            background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
            color: white;
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        .play-btn:hover {{
            transform: scale(1.1);
            box-shadow: 0 4px 15px rgba(76, 175, 80, 0.4);
        }}
        .time-display {{
            font-family: 'Courier New', monospace;
            font-size: 24px;
            color: #4CAF50;
            min-width: 120px;
        }}
        .progress-container {{
            flex: 1;
            height: 8px;
            background: #333;
            border-radius: 4px;
            cursor: pointer;
            position: relative;
        }}
        .progress-bar {{
            height: 100%;
            background: linear-gradient(90deg, #4CAF50, #8BC34A);
            border-radius: 4px;
            width: 0%;
            transition: width 0.1s linear;
        }}
        .progress-thumb {{
            position: absolute;
            top: 50%;
            transform: translate(-50%, -50%);
            width: 16px;
            height: 16px;
            background: #4CAF50;
            border-radius: 50%;
            left: 0%;
            box-shadow: 0 2px 6px rgba(0,0,0,0.3);
        }}
        
        /* 系统信息区 */
        .info-section {{
            background: #16213e;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 15px;
            border: 1px solid #333;
        }}
        .info-section h3 {{
            margin: 0 0 10px 0;
            color: #ff9800;
            font-size: 14px;
        }}
        .info-section pre {{
            margin: 0;
            white-space: pre-wrap;
            word-wrap: break-word;
            font-size: 13px;
            color: #ccc;
            max-height: 150px;
            overflow-y: auto;
        }}
        .audio-label {{
            display: flex;
            align-items: center;
            gap: 10px;
            margin-top: 10px;
        }}
        .audio-label span {{
            color: #ff9800;
            font-size: 14px;
        }}
        audio {{
            height: 35px;
        }}

        .media-preview-section {{
            display: grid;
            grid-template-columns: minmax(0, 3fr) minmax(220px, 1fr);
            gap: 16px;
            margin-bottom: 18px;
        }}
        .video-preview-card, .ref-frame-card {{
            background: #0f0f23;
            border: 1px solid #333;
            border-radius: 10px;
            padding: 14px;
        }}
        .video-preview-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            color: #64b5f6;
            font-size: 14px;
            margin-bottom: 10px;
        }}
        .video-frame-counter {{
            color: #bbb;
            font-size: 12px;
        }}
        .video-stage, .ref-frame-stage {{
            background: #000;
            border-radius: 8px;
            overflow: hidden;
            min-height: 240px;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .video-stage img, .ref-frame-stage img {{
            display: block;
            max-width: 100%;
            max-height: 480px;
            object-fit: contain;
        }}
        .video-meta-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            color: #bbb;
            font-size: 12px;
            margin-top: 10px;
        }}
        .video-source {{
            color: #888;
            font-size: 12px;
            margin-top: 8px;
            word-break: break-all;
        }}
        .video-preview-empty {{
            display: flex;
            flex-direction: column;
            justify-content: center;
            min-height: 180px;
        }}
        .video-empty-text {{
            color: #888;
            font-size: 13px;
        }}
        
        /* Meta 信息 */
        .meta-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 10px;
            margin-bottom: 20px;
        }}
        .meta-item {{
            background: #16213e;
            padding: 12px;
            border-radius: 6px;
            border-left: 3px solid #4CAF50;
        }}
        .meta-item strong {{
            color: #888;
            font-size: 12px;
            display: block;
            margin-bottom: 4px;
        }}
        .meta-item span {{
            color: #fff;
            font-size: 16px;
        }}
        
        /* MSG 区域 */
        .msg-section {{
            background: #0f0f23;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            border: 1px solid #333;
            max-height: 200px;
            overflow-y: auto;
        }}
        .msg-section pre {{
            margin: 0;
            white-space: pre-wrap;
            word-wrap: break-word;
            font-family: 'Courier New', monospace;
            font-size: 11px;
            color: #aaa;
        }}
        
        /* Units 时间轴 */
        .timeline-container {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 20px;
        }}
        .unit-chip {{
            padding: 8px 12px;
            border-radius: 20px;
            font-size: 12px;
            cursor: pointer;
            transition: all 0.3s;
            border: 2px solid transparent;
        }}
        .unit-chip.listen {{
            background: #2d2d44;
            color: #ff9800;
        }}
        .unit-chip.turn {{
            background: #1b3a1b;
            color: #4CAF50;
        }}
        .unit-chip.active {{
            border-color: #fff;
            transform: scale(1.1);
            box-shadow: 0 4px 15px rgba(255,255,255,0.2);
        }}
        .unit-chip.played {{
            opacity: 0.6;
        }}
        
        /* 对话时间轴（显示 AI/User overlap）*/
        .conversation-timeline {{
            background: #0f0f23;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
            border: 1px solid #333;
        }}
        .timeline-row {{
            display: flex;
            align-items: center;
            margin-bottom: 12px;
        }}
        .timeline-label {{
            width: 80px;
            font-size: 14px;
            font-weight: bold;
        }}
        .timeline-label.ai {{
            color: #4CAF50;
        }}
        .timeline-label.user {{
            color: #ff9800;
        }}
        .timeline-label.overlap {{
            color: #f44336;
        }}
        .timeline-track {{
            flex: 1;
            height: 24px;
            background: #1a1a2e;
            border-radius: 4px;
            position: relative;
            overflow: hidden;
        }}
        .timeline-segment {{
            position: absolute;
            height: 100%;
            border-radius: 3px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 10px;
            color: #fff;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}
        .timeline-segment.ai {{
            background: linear-gradient(135deg, #4CAF50, #2E7D32);
        }}
        .timeline-segment.user {{
            background: linear-gradient(135deg, #ff9800, #e65100);
        }}
        .timeline-segment.overlap {{
            background: linear-gradient(135deg, #f44336, #c62828);
            border: 2px solid #fff;
            animation: pulse 1s infinite;
        }}
        @keyframes pulse {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.7; }}
        }}
        .overlap-info {{
            background: #2d1f1f;
            border: 1px solid #f44336;
            border-radius: 8px;
            padding: 12px;
            margin-top: 10px;
        }}
        .overlap-info h4 {{
            color: #f44336;
            margin: 0 0 8px 0;
            font-size: 14px;
        }}
        .overlap-detail {{
            color: #ccc;
            font-size: 12px;
            margin: 4px 0;
        }}
        
        /* 当前 Unit 详情 */
        .current-unit-detail {{
            background: #16213e;
            padding: 20px;
            border-radius: 12px;
            border: 2px solid #4CAF50;
            min-height: 200px;
        }}
        .current-unit-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
        }}
        .current-unit-title {{
            font-size: 20px;
            color: #4CAF50;
        }}
        .current-unit-time {{
            color: #888;
        }}
        .unit-content {{
            background: #0f0f23;
            padding: 12px;
            border-radius: 6px;
            margin-bottom: 12px;
        }}
        .unit-content-label {{
            color: #64b5f6;
            font-size: 12px;
            margin-bottom: 5px;
        }}
        .unit-content pre {{
            margin: 0;
            white-space: pre-wrap;
            font-size: 12px;
            color: #ccc;
        }}
        .unit-text-display {{
            font-size: 24px;
            color: #fff;
            padding: 15px;
            background: #1b3a1b;
            border-radius: 8px;
            text-align: center;
            min-height: 60px;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .unit-text-display.listen {{
            background: #3a2d1b;
            color: #ff9800;
        }}
        
        .dual-audio {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
            margin-top: 15px;
        }}
        .audio-box {{
            background: #0f0f23;
            padding: 12px;
            border-radius: 8px;
        }}
        .audio-box-label {{
            color: #888;
            font-size: 12px;
            margin-bottom: 8px;
        }}
        .audio-box audio {{
            width: 100%;
        }}
        
        /* 新增：AI Turns 音频列表样式 */
        .turns-audio-list {{
            background: #16213e;
            padding: 20px;
            border-radius: 12px;
            margin-bottom: 20px;
            border: 1px solid #333;
        }}
        .turn-audio-item {{
            background: #0f0f23;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 12px;
            border-left: 4px solid #4CAF50;
        }}
        .turn-audio-header {{
            display: flex;
            gap: 15px;
            align-items: center;
            margin-bottom: 8px;
        }}
        .turn-idx {{
            background: #4CAF50;
            color: white;
            padding: 4px 12px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 14px;
        }}
        .turn-time {{
            color: #888;
            font-size: 13px;
        }}
        .turn-text-preview {{
            color: #ccc;
            font-size: 13px;
            margin-bottom: 10px;
            padding: 8px;
            background: #1a1a2e;
            border-radius: 4px;
            max-height: 60px;
            overflow-y: auto;
        }}
        .turn-audio-player audio {{
            width: 100%;
            height: 40px;
        }}
        .no-audio {{
            color: #666;
            font-style: italic;
        }}
        
        /* 新增：Units 音频详情样式 */
        .units-audio-detail {{
            background: #16213e;
            padding: 20px;
            border-radius: 12px;
            margin-bottom: 20px;
            border: 1px solid #333;
        }}
        .unit-audio-item {{
            background: #0f0f23;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 12px;
        }}
        .unit-audio-item.listen {{
            border-left: 4px solid #ff9800;
        }}
        .unit-audio-item.speak {{
            border-left: 4px solid #4CAF50;
        }}
        .unit-audio-header {{
            display: flex;
            gap: 10px;
            align-items: center;
            margin-bottom: 8px;
            flex-wrap: wrap;
        }}
        .unit-idx-badge {{
            background: #333;
            color: white;
            padding: 3px 10px;
            border-radius: 4px;
            font-size: 13px;
            font-weight: bold;
        }}
        .unit-time-badge {{
            color: #888;
            font-size: 12px;
        }}
        .unit-type-badge {{
            padding: 3px 10px;
            border-radius: 4px;
            font-size: 12px;
        }}
        .listen-badge {{
            background: #3a2d1b;
            color: #ff9800;
        }}
        .speak-badge {{
            background: #1b3a1b;
            color: #4CAF50;
        }}
        .unit-text-content {{
            color: #ccc;
            font-size: 13px;
            margin-bottom: 10px;
            padding: 6px 10px;
            background: #1a1a2e;
            border-radius: 4px;
        }}
        .unit-audio-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
        }}
        .unit-audio-cell {{
            background: #1a1a2e;
            padding: 12px;
            border-radius: 6px;
        }}
        .audio-cell-label {{
            color: #64b5f6;
            font-size: 12px;
            margin-bottom: 8px;
        }}
        .unit-audio-cell audio {{
            width: 100%;
            height: 36px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🎙️ Duplex Train Unit 自动播放可视化</h1>
        
        <!-- 系统信息 -->
        <div class="info-section">
            <h3>📋 System Prompt</h3>
            <pre>{escaped_sys_prompt if escaped_sys_prompt else "(无)"}</pre>
        </div>
        
        <div class="info-section">
            <h3>💬 Prefix Query</h3>
            <pre>{escaped_prefix_query if escaped_prefix_query else "(无)"}</pre>
            <div class="audio-label">
                <span>🎵 Reference Audio:</span>
                {"<audio controls><source src='data:audio/wav;base64," + ref_audio_b64 + "' type='audio/wav'></audio>" if ref_audio_b64 else "<span style='color:#666'>(无)</span>"}
            </div>
        </div>
        
        <!-- Meta 信息 -->
        <div class="meta-grid">
            <div class="meta-item">
                <strong>总时长</strong>
                <span>{self.duration:.2f} 秒</span>
            </div>
            <div class="meta-item">
                <strong>AI Turns</strong>
                <span>{len(self.ai_turns)} 轮</span>
            </div>
            <div class="meta-item">
                <strong>Units</strong>
                <span>{len(unit_timelines)} 个</span>
            </div>
            <div class="meta-item">
                <strong>Unit Duration</strong>
                <span>{unit_duration} 秒/unit</span>
            </div>
            {video_meta_items}
        </div>
        
        <!-- 对话时间轴（显示 AI/User 和 Overlap）-->
        <h2>🎯 对话时间轴</h2>
        <div class="conversation-timeline">
'''
        
        # 生成 AI turns 时间轴
        html_content += f'''            <div class="timeline-row">
                <div class="timeline-label ai">🤖 AI</div>
                <div class="timeline-track">
'''
        for i, turn in enumerate(self.ai_turns):
            left_pct = (turn.start / self.duration) * 100
            width_pct = ((turn.end - turn.start) / self.duration) * 100
            turn_text = turn.text[:15] + "..." if turn.text and len(turn.text) > 15 else (turn.text or "")
            html_content += f'''                    <div class="timeline-segment ai" style="left: {left_pct:.2f}%; width: {width_pct:.2f}%;" title="Turn {i}: {turn.start:.1f}s - {turn.end:.1f}s">{turn.start:.1f}s</div>
'''
        html_content += '''                </div>
            </div>
'''
        
        # 如果有打断信息，显示用户打断和 overlap
        if self.interrupt_info:
            # 用户打断时间轴
            html_content += f'''            <div class="timeline-row">
                <div class="timeline-label user">👤 User</div>
                <div class="timeline-track">
'''
            for info in self.interrupt_info:
                user_start = info['interrupt_time']
                user_end = user_start + info['user_duration']
                left_pct = (user_start / self.duration) * 100
                width_pct = ((user_end - user_start) / self.duration) * 100
                html_content += f'''                    <div class="timeline-segment user" style="left: {left_pct:.2f}%; width: {width_pct:.2f}%;" title="User: {user_start:.1f}s - {user_end:.1f}s">{user_start:.1f}s</div>
'''
            html_content += '''                </div>
            </div>
'''
            
            # Overlap 时间轴
            html_content += f'''            <div class="timeline-row">
                <div class="timeline-label overlap">⚡ Overlap</div>
                <div class="timeline-track">
'''
            for info in self.interrupt_info:
                overlap_start = info['interrupt_time']
                overlap_end = info['ai_stop_time']
                overlap_duration = overlap_end - overlap_start
                left_pct = (overlap_start / self.duration) * 100
                width_pct = (overlap_duration / self.duration) * 100
                html_content += f'''                    <div class="timeline-segment overlap" style="left: {left_pct:.2f}%; width: {width_pct:.2f}%;" title="Overlap: {overlap_start:.1f}s - {overlap_end:.1f}s ({overlap_duration:.1f}s)">{overlap_duration:.1f}s</div>
'''
            html_content += '''                </div>
            </div>
'''
            
            # 详细信息
            html_content += '''            <div class="overlap-info">
                <h4>⚡ 打断详情 (User Interruption)</h4>
'''
            for i, info in enumerate(self.interrupt_info):
                overlap_duration = info['ai_stop_time'] - info['interrupt_time']
                html_content += f'''                <div class="overlap-detail">
                    Turn {info['turn_idx']}: 用户从 <b>{info['interrupt_time']:.2f}s</b> 开始说话，AI 在 <b>{info['ai_stop_time']:.2f}s</b> 停止，重叠 <b style="color:#f44336">{overlap_duration:.2f}s</b>
                </div>
'''
            html_content += '''            </div>
'''
        else:
            html_content += '''            <div style="color:#666; font-size:12px; margin-top:10px;">
                (本样本没有用户打断)
            </div>
'''
        
        html_content += f'''        </div>
        
        <!-- 播放控制 -->
        <div class="player-section">
            {video_preview_html}
            <div class="player-controls">
                <button class="play-btn" id="playBtn" onclick="togglePlay()">▶</button>
                <div class="time-display" id="timeDisplay">0:00 / {int(self.duration)}:{int((self.duration % 1) * 100):02d}</div>
                <div class="progress-container" id="progressContainer" onclick="seekTo(event)">
                    <div class="progress-bar" id="progressBar"></div>
                    <div class="progress-thumb" id="progressThumb"></div>
                </div>
            </div>
            <audio id="mainAudio" style="display:none;">
                <source src="data:audio/wav;base64,{full_audio_b64}" type="audio/wav">
            </audio>
        </div>
        
        <!-- MSG -->
        <h2>📝 完整 Message</h2>
        <div class="msg-section">
            <pre>{escaped_msg_string}</pre>
        </div>
        
        <!-- Units 时间轴 -->
        <h2>⏱️ Units 时间轴 (点击跳转)</h2>
        <div class="timeline-container" id="timeline">
'''
        
        # 生成 unit chips
        for unit_idx, timeline in enumerate(unit_timelines):
            mapping = unit_to_turn_mappings[unit_idx]
            is_listen = mapping is None
            chip_class = "listen" if is_listen else "turn"
            text_events = timeline.get_text_events()
            text_preview = "".join([event['text'] for event in text_events])[:10] if text_events else "👂"
            
            html_content += f'''            <div class="unit-chip {chip_class}" id="chip-{unit_idx}" onclick="jumpToUnit({unit_idx})" title="Unit {unit_idx}: {timeline.start_time:.1f}s - {timeline.end_time:.1f}s">
                {unit_idx}: {text_preview if text_preview else ("👂" if is_listen else "🔊")}
            </div>
'''
        
        html_content += '''        </div>
        
        <!-- 当前 Unit 详情 -->
        <h2>🔍 当前 Unit 详情</h2>
        <div class="current-unit-detail" id="currentUnitDetail">
            <div class="current-unit-header">
                <div class="current-unit-title" id="currentUnitTitle">Unit 0</div>
                <div class="current-unit-time" id="currentUnitTime">0.00s - 1.00s</div>
            </div>
            <div class="unit-text-display" id="unitTextDisplay">
                点击播放开始
            </div>
            <div class="unit-content">
                <div class="unit-content-label">Unit String:</div>
                <pre id="unitStringPre"></pre>
            </div>
            <div class="dual-audio">
                <div class="audio-box">
                    <div class="audio-box-label">🎤 输入音频 (User)</div>
                    <audio id="inputAudioPlayer" controls></audio>
                </div>
                <div class="audio-box">
                    <div class="audio-box-label">🔊 输出音频 (AI)</div>
                    <audio id="outputAudioPlayer" controls></audio>
                </div>
            </div>
        </div>
'''

        # ===================== 新增：AI Turns 音频列表 =====================
        html_content += '''
        <!-- AI Turns 音频列表 -->
        <h2>🎙️ AI Turns 音频列表</h2>
        <div class="turns-audio-list">
'''
        
        # 准备每个 AI turn 的完整音频 base64
        for turn_idx, ai_turn in enumerate(self.ai_turns):
            turn_audio_b64 = ""
            try:
                if ai_turn.audio is not None and ai_turn.audio.audio_buffer is not None:
                    turn_audio_b64 = audio_to_base64(ai_turn.audio.audio_buffer)
            except Exception as e:
                print(f"Turn {turn_idx} 音频转换失败: {e}")
            
            turn_text_preview = ai_turn.text[:50] + "..." if ai_turn.text and len(ai_turn.text) > 50 else (ai_turn.text or "(无文本)")
            escaped_turn_text = html_module.escape(turn_text_preview)
            turn_duration = ai_turn.end - ai_turn.start
            
            html_content += f'''            <div class="turn-audio-item">
                <div class="turn-audio-header">
                    <span class="turn-idx">Turn {turn_idx}</span>
                    <span class="turn-time">{ai_turn.start:.2f}s - {ai_turn.end:.2f}s ({turn_duration:.2f}s)</span>
                </div>
                <div class="turn-text-preview">{escaped_turn_text}</div>
                <div class="turn-audio-player">
                    {"<audio controls><source src='data:audio/wav;base64," + turn_audio_b64 + "' type='audio/wav'></audio>" if turn_audio_b64 else "<span class='no-audio'>(无音频)</span>"}
                </div>
            </div>
'''
        
        html_content += '''        </div>
'''

        # ===================== 新增：Units 输入/输出音频详情 =====================
        html_content += '''
        <!-- Units 输入/输出音频详情 -->
        <h2>🔊 Units 音频详情</h2>
        <div class="units-audio-detail">
'''
        
        # 为每个 unit 准备输入音频（从 raw_audio 切片）和输出音频（从 ai_turn 切片）
        for unit_idx, timeline in enumerate(unit_timelines):
            mapping = unit_to_turn_mappings[unit_idx]
            is_listen = mapping is None
            
            unit_start = timeline.start_time
            unit_end = timeline.end_time
            
            # 输入音频：从 raw_audio 切片（用户说话的音频）
            input_audio_b64 = ""
            try:
                if self.has_audio and self.raw_audio is not None and self.raw_audio.audio_buffer is not None:
                    raw_buffer = self.raw_audio.audio_buffer
                    if isinstance(raw_buffer, bytes):
                        raw_segment = construct_audio_segment(raw_buffer)
                    elif isinstance(raw_buffer, AudioSegment):
                        raw_segment = raw_buffer
                    else:
                        raw_segment = None
                    
                    if raw_segment is not None:
                        start_ms = int(unit_start * 1000)
                        end_ms = int(unit_end * 1000)
                        input_slice = raw_segment[start_ms:end_ms]
                        input_audio_b64 = audio_to_base64(input_slice)
            except Exception as e:
                print(f"Unit {unit_idx} 输入音频切片失败: {e}")
            
            # 输出音频：如果有映射到 AI turn，则从 ai_turn 切片
            output_audio_b64 = unit_ai_audio_b64.get(unit_idx, "")
            
            # 文本预览
            text_events = timeline.get_text_events()
            text_content = "".join([event['text'] for event in text_events]) if text_events else ""
            text_preview = text_content[:30] + "..." if len(text_content) > 30 else text_content
            escaped_text_preview = html_module.escape(text_preview) if text_preview else ("👂 Listen" if is_listen else "🔊")
            
            unit_class = "listen" if is_listen else "speak"
            
            html_content += f'''            <div class="unit-audio-item {unit_class}">
                <div class="unit-audio-header">
                    <span class="unit-idx-badge">Unit {unit_idx}</span>
                    <span class="unit-time-badge">{unit_start:.2f}s - {unit_end:.2f}s</span>
                    <span class="unit-type-badge {"listen-badge" if is_listen else "speak-badge"}">{"👂 Listen" if is_listen else "🔊 Speak"}</span>
                </div>
                <div class="unit-text-content">{escaped_text_preview}</div>
                <div class="unit-audio-grid">
                    <div class="unit-audio-cell">
                        <div class="audio-cell-label">🎤 输入 (混合音频切片)</div>
                        {"<audio controls><source src='data:audio/wav;base64," + input_audio_b64 + "' type='audio/wav'></audio>" if input_audio_b64 else "<span class='no-audio'>(无)</span>"}
                    </div>
                    <div class="unit-audio-cell">
                        <div class="audio-cell-label">🔊 输出 (AI音频切片)</div>
                        {"<audio controls><source src='data:audio/wav;base64," + output_audio_b64 + "' type='audio/wav'></audio>" if output_audio_b64 else "<span class='no-audio'>" + ("(Listen状态，无输出)" if is_listen else "(无)") + "</span>"}
                    </div>
                </div>
            </div>
'''
        
        html_content += '''        </div>
    </div>
    
    <script>
'''
        
        # 注入 JavaScript 数据
        import json as json_module
        html_content += f'''
        // Units 数据
        const unitsData = {json_module.dumps(units_data, ensure_ascii=False)};
        const totalDuration = {self.duration};
        const unitDuration = {unit_duration};
        const videoFrames = {json_module.dumps(video_frames_data, ensure_ascii=False)};
        const videoFps = {video_fps};
        
        // Unit AI 音频 base64
        const unitAiAudioB64 = {json_module.dumps(unit_ai_audio_b64)};
'''
        
        html_content += '''
        // 播放状态
        let isPlaying = false;
        let currentUnitIdx = 0;
        let currentVideoFrameIdx = -1;
        
        const mainAudio = document.getElementById('mainAudio');
        const playBtn = document.getElementById('playBtn');
        const timeDisplay = document.getElementById('timeDisplay');
        const progressBar = document.getElementById('progressBar');
        const progressThumb = document.getElementById('progressThumb');

        function updateVideoFrame(currentTime) {
            if (!videoFrames.length) {
                return;
            }
            const framePlayer = document.getElementById('videoFramePlayer');
            const frameCounter = document.getElementById('videoFrameCounter');
            if (!framePlayer) {
                return;
            }
            const nextFrameIdx = Math.max(0, Math.min(Math.floor(currentTime * videoFps), videoFrames.length - 1));
            if (nextFrameIdx !== currentVideoFrameIdx) {
                framePlayer.src = videoFrames[nextFrameIdx];
                currentVideoFrameIdx = nextFrameIdx;
            }
            if (frameCounter) {
                frameCounter.textContent = `Frame ${nextFrameIdx + 1}/${videoFrames.length}`;
            }
        }
        
        // 格式化时间
        function formatTime(seconds) {
            const mins = Math.floor(seconds / 60);
            const secs = Math.floor(seconds % 60);
            const ms = Math.floor((seconds % 1) * 100);
            return `${mins}:${secs.toString().padStart(2, '0')}.${ms.toString().padStart(2, '0')}`;
        }
        
        // 切换播放
        function togglePlay() {
            if (isPlaying) {
                mainAudio.pause();
                playBtn.textContent = '▶';
            } else {
                mainAudio.play();
                playBtn.textContent = '⏸';
            }
            isPlaying = !isPlaying;
        }
        
        // 跳转到指定位置
        function seekTo(event) {
            const container = document.getElementById('progressContainer');
            const rect = container.getBoundingClientRect();
            const percent = (event.clientX - rect.left) / rect.width;
            mainAudio.currentTime = percent * totalDuration;
            updateVideoFrame(mainAudio.currentTime);
        }
        
        // 跳转到指定 unit
        function jumpToUnit(unitIdx) {
            const unit = unitsData[unitIdx];
            mainAudio.currentTime = unit.start;
            updateVideoFrame(unit.start);
            updateCurrentUnit(unitIdx);
            if (!isPlaying) {
                togglePlay();
            }
        }
        
        // 更新当前 unit 显示
        function updateCurrentUnit(unitIdx) {
            if (unitIdx === currentUnitIdx) return;
            
            // 更新 chips 状态
            document.querySelectorAll('.unit-chip').forEach((chip, idx) => {
                chip.classList.remove('active');
                if (idx < unitIdx) {
                    chip.classList.add('played');
                } else {
                    chip.classList.remove('played');
                }
            });
            const activeChip = document.getElementById(`chip-${unitIdx}`);
            if (activeChip) {
                activeChip.classList.add('active');
                activeChip.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
            }
            
            currentUnitIdx = unitIdx;
            const unit = unitsData[unitIdx];
            
            // 更新详情
            document.getElementById('currentUnitTitle').textContent = `Unit ${unitIdx}`;
            document.getElementById('currentUnitTime').textContent = `${unit.start.toFixed(2)}s - ${unit.end.toFixed(2)}s`;
            
            const textDisplay = document.getElementById('unitTextDisplay');
            if (unit.is_listen) {
                textDisplay.textContent = '👂 Listen...';
                textDisplay.className = 'unit-text-display listen';
            } else {
                textDisplay.textContent = unit.text || '🔊';
                textDisplay.className = 'unit-text-display';
            }
            
            document.getElementById('unitStringPre').textContent = unit.unit_string;
            
            // 更新音频
            const inputPlayer = document.getElementById('inputAudioPlayer');
            const outputPlayer = document.getElementById('outputAudioPlayer');
            
            // 输入音频（从完整音频切片 - 这里用 JS 实现比较复杂，暂时不播放）
            // 输出音频
            if (unitAiAudioB64[unitIdx]) {
                outputPlayer.src = 'data:audio/wav;base64,' + unitAiAudioB64[unitIdx];
            } else {
                outputPlayer.src = '';
            }
        }
        
        // 时间更新事件
        mainAudio.addEventListener('timeupdate', function() {
            const currentTime = mainAudio.currentTime;
            const percent = (currentTime / totalDuration) * 100;
            
            progressBar.style.width = percent + '%';
            progressThumb.style.left = percent + '%';
            timeDisplay.textContent = formatTime(currentTime) + ' / ' + formatTime(totalDuration);
            updateVideoFrame(currentTime);
            
            // 找到当前 unit
            for (let i = 0; i < unitsData.length; i++) {
                if (currentTime >= unitsData[i].start && currentTime < unitsData[i].end) {
                    updateCurrentUnit(i);
                    break;
                }
            }
        });
        
        mainAudio.addEventListener('ended', function() {
            isPlaying = false;
            playBtn.textContent = '▶';
        });
        
        // 初始化
        updateCurrentUnit(0);
        updateVideoFrame(0);
    </script>
</body>
</html>'''
        
        # 保存文件
        if output_path is not None:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"自动播放 HTML 可视化已保存到: {output_path}")
        
        return html_content
        

#!/usr/bin/env python
"""
Duplex Converter 可视化工具
从 TurnAwareDuplexTrainUnit 生成 HTML 可视化
"""
import os
import json
import base64
import io
import numpy as np
from PIL import Image
from datetime import datetime


def create_video_from_frames(frames_list, audio_path: str, output_video_path: str, fps: float = 10.0):
    """从帧列表和音频创建视频"""
    import subprocess
    import tempfile
    
    if not frames_list or len(frames_list) == 0:
        print("没有帧，无法创建视频")
        return False
    
    temp_dir = tempfile.mkdtemp()
    
    try:
        # 保存所有帧为图片
        for i, frame in enumerate(frames_list):
            frame_path = os.path.join(temp_dir, f"frame_{i:06d}.png")
            
            if isinstance(frame, np.ndarray):
                img = Image.fromarray(frame.astype(np.uint8))
                img.save(frame_path)
            elif isinstance(frame, dict) and 'frame' in frame:
                frame_data = frame['frame']
                if isinstance(frame_data, str):
                    img_data = base64.b64decode(frame_data)
                    img = Image.open(io.BytesIO(img_data))
                    img.save(frame_path)
            elif isinstance(frame, str):
                img_data = base64.b64decode(frame)
                img = Image.open(io.BytesIO(img_data))
                img.save(frame_path)
        
        # 使用 ffmpeg 合成视频
        frame_pattern = os.path.join(temp_dir, "frame_%06d.png")
        
        cmd = [
            'ffmpeg', '-y',
            '-framerate', str(fps),
            '-i', frame_pattern,
            '-i', audio_path,
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac',
            '-shortest',
            output_video_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"视频创建成功: {output_video_path}")
            return True
        else:
            print(f"视频创建失败: {result.stderr}")
            return False
            
    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


def visualize_turn_aware_unit(unit: TurnAwareDuplexTrainUnit, output_dir: str = "./duplex_vis"):
    """可视化 TurnAwareDuplexTrainUnit 的内容"""
    
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. 保存基本信息
    info = {
        "video_path": unit.video_path,
        "start_time": unit.start_time,
        "end_time": unit.end_time,
        "duration": unit.duration,
        "has_video": unit.has_video,
        "has_audio": unit.has_audio,
        "has_ai_audio": unit.has_ai_audio,
        "num_ai_turns": len(unit.ai_turns) if unit.ai_turns else 0,
        "raw_video_fps": unit.raw_video_fps
    }
    
    # 保存 AI turns 信息
    if unit.ai_turns:
        info["ai_turns"] = []
        for i, turn in enumerate(unit.ai_turns):
            turn_info = {
                "index": i,
                "start": turn.start,
                "end": turn.end,
                "text": turn.text,
                "num_tokens": len(turn.text_with_time.text_with_time) if turn.text_with_time else 0
            }
            
            if turn.text_with_time and turn.text_with_time.text_with_time:
                turn_info["sample_tokens"] = []
                for j, twt in enumerate(turn.text_with_time.text_with_time[:5]):
                    token_info = {
                        "text": twt.text,
                        "start": twt.start,
                        "end": twt.end
                    }
                    if hasattr(twt, 'prefix_punc'):
                        token_info["prefix_punc"] = twt.prefix_punc
                    if hasattr(twt, 'suffix_punc'):
                        token_info["suffix_punc"] = twt.suffix_punc
                    turn_info["sample_tokens"].append(token_info)
                    
            info["ai_turns"].append(turn_info)
    
    json_path = os.path.join(output_dir, f"{timestamp}_info.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"保存基本信息到: {json_path}")
    
    # 2. 保存音频
    audio_tracks = {}
    
    if unit.raw_audio and unit.raw_audio.audio_buffer:
        audio_path = os.path.join(output_dir, f"{timestamp}_raw_audio.wav")
        with open(audio_path, 'wb') as f:
            f.write(unit.raw_audio.audio_buffer)
        audio_tracks['raw_audio'] = f"{timestamp}_raw_audio.wav"
        print(f"保存混合音频到: {audio_path}")
    
    if unit.ai_turns:
        audio_tracks['ai_turns'] = []
        for i, turn in enumerate(unit.ai_turns):
            if turn.audio and turn.audio.audio_buffer:
                ai_audio_path = os.path.join(output_dir, f"{timestamp}_ai_turn_{i}.wav")
                with open(ai_audio_path, 'wb') as f:
                    f.write(turn.audio.audio_buffer)
                audio_tracks['ai_turns'].append({
                    'index': i,
                    'file': f"{timestamp}_ai_turn_{i}.wav",
                    'start': turn.start,
                    'end': turn.end
                })
                print(f"保存 AI Turn {i} 音频到: {ai_audio_path}")
    
    info['audio_tracks'] = audio_tracks
    
    # 3. 保存部分视频帧
    if unit.raw_frame:
        frames = []
        if hasattr(unit.raw_frame, 'frame_list'):
            frames = unit.raw_frame.frame_list
        elif isinstance(unit.raw_frame, list):
            frames = unit.raw_frame
            
        if frames:
            for i in range(min(5, len(frames))):
                frame = frames[i]
                frame_path = os.path.join(output_dir, f"{timestamp}_frame_{i}.png")
                
                if isinstance(frame, np.ndarray):
                    img = Image.fromarray(frame.astype(np.uint8))
                    img.save(frame_path)
                    print(f"保存帧 {i} 到: {frame_path}")
                elif isinstance(frame, dict) and 'frame' in frame:
                    frame_data = frame['frame']
                    if isinstance(frame_data, str):
                        img_data = base64.b64decode(frame_data)
                        img = Image.open(io.BytesIO(img_data))
                        img.save(frame_path)
                        print(f"保存帧 {i} 到: {frame_path}")
                elif isinstance(frame, str):
                    img_data = base64.b64decode(frame)
                    img = Image.open(io.BytesIO(img_data))
                    img.save(frame_path)
                    print(f"保存帧 {i} 到: {frame_path}")
    
    # 4. 生成视频
    video_path = None
    if unit.raw_frame and unit.raw_audio:
        frames = []
        if hasattr(unit.raw_frame, 'frame_list'):
            frames = unit.raw_frame.frame_list
        elif isinstance(unit.raw_frame, list):
            frames = unit.raw_frame
        
        if frames and len(frames) > 0:
            audio_path = os.path.join(output_dir, f"{timestamp}_raw_audio.wav")
            video_path = os.path.join(output_dir, f"{timestamp}_output.mp4")
            
            print(f"生成视频 ({len(frames)} 帧)...")
            success = create_video_from_frames(frames, audio_path, video_path, fps=10.0)
            
            if success:
                video_size = os.path.getsize(video_path) / (1024 * 1024)
                print(f"  视频大小: {video_size:.2f} MB")
    
    # 5. 生成 HTML
    html_content = generate_duplex_html(unit, timestamp, has_video=video_path is not None)
    html_path = os.path.join(output_dir, f"{timestamp}_visualization.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    print(f"生成 HTML 可视化: {html_path}")
    
    return json_path, html_path


def generate_duplex_html(unit: TurnAwareDuplexTrainUnit, timestamp: str, has_video: bool = False) -> str:
    """生成 HTML 可视化内容"""
    html = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>TurnAwareDuplexTrainUnit - {timestamp}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .section {{
            background-color: white;
            padding: 20px;
            margin-bottom: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1, h2 {{ color: #333; }}
        .info-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px;
        }}
        .info-item {{
            padding: 10px;
            background-color: #f8f9fa;
            border-radius: 4px;
        }}
        .turn {{
            border: 1px solid #dee2e6;
            padding: 15px;
            margin-bottom: 15px;
            border-radius: 4px;
            background-color: #f8f9fa;
        }}
        .token {{
            display: inline-block;
            padding: 2px 6px;
            margin: 2px;
            background-color: #e3f2fd;
            border-radius: 3px;
            font-family: monospace;
        }}
        .frame-container {{
            display: flex;
            gap: 10px;
            overflow-x: auto;
        }}
        .frame-item {{
            min-width: 200px;
            text-align: center;
        }}
        .frame-item img {{
            max-width: 200px;
            border: 1px solid #ddd;
            border-radius: 4px;
        }}
    </style>
</head>
<body>
    <h1>TurnAwareDuplexTrainUnit 可视化</h1>
    
    <div class="section">
        <h2>基本信息</h2>
        <div class="info-grid">
            <div class="info-item"><strong>视频路径:</strong> {unit.video_path}</div>
            <div class="info-item"><strong>时长:</strong> {unit.duration:.2f}s</div>
            <div class="info-item"><strong>开始时间:</strong> {unit.start_time:.2f}s</div>
            <div class="info-item"><strong>结束时间:</strong> {unit.end_time:.2f}s</div>
            <div class="info-item"><strong>有视频:</strong> {'是' if unit.has_video else '否'}</div>
            <div class="info-item"><strong>有音频:</strong> {'是' if unit.has_audio else '否'}</div>
            <div class="info-item"><strong>有AI音频:</strong> {'是' if unit.has_ai_audio else '否'}</div>
            <div class="info-item"><strong>AI轮数:</strong> {len(unit.ai_turns) if unit.ai_turns else 0}</div>
        </div>
    </div>
"""
    
    # AI Turns
    if unit.ai_turns:
        html += """
    <div class="section">
        <h2>AI Turns</h2>
"""
        for i, turn in enumerate(unit.ai_turns):
            html += f"""
        <div class="turn">
            <h3>Turn {i}</h3>
            <p><strong>时间:</strong> {turn.start:.2f}s - {turn.end:.2f}s</p>
            <p><strong>文本:</strong> {turn.text}</p>
"""
            if turn.text_with_time and turn.text_with_time.text_with_time:
                html += f"""
            <p><strong>Token 数量:</strong> {len(turn.text_with_time.text_with_time)}</p>
            <p><strong>前 10 个 Token:</strong></p>
            <div>
"""
                for j, twt in enumerate(turn.text_with_time.text_with_time[:10]):
                    text = twt.text
                    if hasattr(twt, 'prefix_punc'):
                        text = twt.prefix_punc + text
                    if hasattr(twt, 'suffix_punc'):
                        text = text + twt.suffix_punc
                    html += f'<span class="token" title="{twt.start:.3f}s - {twt.end:.3f}s">{text}</span>'
                
                if len(turn.text_with_time.text_with_time) > 10:
                    html += f'<span>... 还有 {len(turn.text_with_time.text_with_time) - 10} 个 tokens</span>'
                html += """
            </div>
"""
            html += """
        </div>
"""
        html += """
    </div>
"""
    
    # 音频
    if unit.raw_audio:
        html += f"""
    <div class="section">
        <h2>混合音频</h2>
        <audio controls>
            <source src="{timestamp}_raw_audio.wav" type="audio/wav">
        </audio>
    </div>
"""
    
    # 视频
    if has_video:
        html += f"""
    <div class="section">
        <h2>完整视频</h2>
        <video controls style="max-width: 100%;">
            <source src="{timestamp}_output.mp4" type="video/mp4">
        </video>
    </div>
"""
    
    # 视频帧样例
    if unit.raw_frame:
        frames_list = []
        if hasattr(unit.raw_frame, 'frame_list'):
            frames_list = unit.raw_frame.frame_list
        elif isinstance(unit.raw_frame, list):
            frames_list = unit.raw_frame
        
        if frames_list:
            html += f"""
    <div class="section">
        <h2>视频帧样例（前5帧）</h2>
        <div class="frame-container">
"""
            for i in range(min(5, len(frames_list))):
                html += f"""
            <div class="frame-item">
                <img src="{timestamp}_frame_{i}.png" alt="Frame {i}">
                <p>帧 {i}</p>
            </div>
"""
            html += """
        </div>
    </div>
"""
    
    html += """
</body>
</html>
"""
    
    return html


if __name__ == "__main__":
    print("Duplex 可视化工具")
    print("使用方式: from scripts.tools.visualize_duplex import visualize_turn_aware_unit")
