from __future__ import annotations
import math
import os
import base64
from pathlib import Path
from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode
from modelbest_audio_dataset.utils.audio import construct_audio_segment, slice_audio_segment, save_bytes_to_mp3, slice_audio_bytes
import json
import numpy as np
import random

from typing import List, Literal, Iterator, Type, Dict, Any, Union, Generator, Optional, Tuple
from pydantic import Field, BaseModel, field_serializer
from modelbest_audio_dataset.core.shared import BaseTrainUnit
from modelbest_audio_dataset.utils.conversation_utils import get_prompt, get_QA_Prompt, get_language, get_isolated_ASR_Prompt, DIRTY_ASR_DATASETS
from modelbest_audio_dataset.utils.metrics_common import split_mixed_text, calculate_alignment_errors
from modelbest_audio_dataset.utils.audio import get_audio_duration, get_audio_segment_duration
from pydub import AudioSegment
import io
from itertools import groupby
from operator import itemgetter
import tempfile
import subprocess
import datetime
from PIL import Image
import shutil
import base64
import re


class UnitTimeline:
    """
    管理单个unit的时间线事件
    """

    def __init__(self, unit_idx: int, start_time: float, end_time: float):
        self.unit_idx = unit_idx
        self.start_time = start_time
        self.end_time = end_time
        self.events: List[Dict[str, Any]] = []

    def add_image(
        self,
        time: float = 0.0,
        duration: float = 1.0,
        vision_token_rate: float = 1.0,
    ):
        """添加 image 事件，兼容 Huanyu 的可配置 unit 时长。"""
        self.events.append({
            'type': 'image',
            'time': time,
            'content': '<image>' * max(round(vision_token_rate * duration), 0),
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
        """添加 audio 事件，并允许调用方传入精确的整数 token 数。"""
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
        self.sort_events()
        content_parts = ['<unit>']
        for event in self.events:
            if event['type'] == 'image' and event['is_masked']:
                continue
            content_parts.append(event['content'])
        content_parts.append('</unit>')
        return ''.join(content_parts)

    def get_audio_events(self):
        """获取所有audio事件"""
        return [e for e in self.events if e['type'] == 'audio']

    def get_text_events(self):
        """获取所有text事件"""
        return [e for e in self.events if e['type'] == 'text']

    def update_audio_speaker(self, event_idx: int, speaker: str):
        """更新指定audio事件的speaker"""
        if event_idx < len(self.events) and self.events[event_idx]['type'] == 'audio':
            event = self.events[event_idx]
            event['speaker'] = speaker
            event['content'] = f'<{speaker}_audio>'


class AudioSegmentFilterConfig(BaseModel):
    audio_min_duration: float = Field(
        default=3, description="音频最小时长")
    audio_max_duration: float = Field(
        default=120, description="音频最大时长")


class FrameContent(BaseModel):
    type: Literal['frame_list']
    frame_list: Any
    fps: float = 1.0
    stack_pattern: Optional[List[int]] = None  # 帧采样 stack 模式，如 [1,4,4,4,4]
    # Explicit cadence for online presampling, independent of the source FPS.
    step_sec: Optional[float] = None
    qwen35_source_fps: Optional[float] = None

    def __repr__(self) -> str:
        data = {
            "type": self.type,
            "frame_list": f"<frame_list of size {len(self.frame_list)}>" if self.frame_list is not None else None,
            "fps": self.fps,
            "stack_pattern": self.stack_pattern
        }
        return json.dumps(data, ensure_ascii=False)

    def save(self, save_dir: str, save_name: str, save_format: str = 'pil'):
        """
        保存帧列表到指定目录
        
        Args:
            save_dir: 保存目录
            save_name: 保存名称（不包含扩展名）
            save_format: 保存格式，'pil' 或 'base64'
        """
        os.makedirs(save_dir, exist_ok=True)
        
        if save_format == 'base64':
            # 保存为base64格式的JSON文件
            frame_data = []
            for i, frame in enumerate(self.frame_list):
                img = frame['frame']
                if isinstance(img, Image.Image):
                    # 将PIL图像转换为base64
                    buffer = io.BytesIO()
                    img.save(buffer, format='PNG')
                    img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
                    frame_data.append({
                        'index': i,
                        'frame': img_base64,
                        'timestamp': frame.get('timestamp', i),
                        'metadata': frame.get('metadata', {})
                    })
                elif isinstance(img, str) and img.startswith('data:image'):
                    # 已经是base64格式
                    frame_data.append({
                        'index': i,
                        'frame': img,
                        'timestamp': frame.get('timestamp', i),
                        'metadata': frame.get('metadata', {})
                    })
                else:
                    # 其他格式，尝试转换为base64
                    try:
                        if hasattr(img, 'tobytes'):
                            # numpy array
                            img_pil = Image.fromarray(img)
                            buffer = io.BytesIO()
                            img_pil.save(buffer, format='PNG')
                            img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
                            frame_data.append({
                                'index': i,
                                'frame': img_base64,
                                'timestamp': frame.get('timestamp', i),
                                'metadata': frame.get('metadata', {})
                            })
                        else:
                            # 其他格式，记录错误
                            frame_data.append({
                                'index': i,
                                'frame': None,
                                'error': f'Unsupported image format: {type(img)}',
                                'timestamp': frame.get('timestamp', i),
                                'metadata': frame.get('metadata', {})
                            })
                    except Exception as e:
                        frame_data.append({
                            'index': i,
                            'frame': None,
                            'error': str(e),
                            'timestamp': frame.get('timestamp', i),
                            'metadata': frame.get('metadata', {})
                        })
            
            # 保存为JSON文件
            save_path = os.path.join(save_dir, f"{save_name}_base64.json")
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'frame_count': len(frame_data),
                    'frames': frame_data,
                    'format': 'base64',
                    'fps': self.fps
                }, f, ensure_ascii=False, indent=2)
            
        elif save_format == 'pil':
            # 保存为PIL图像文件
            for i, frame in enumerate(self.frame_list):
                img = frame['frame']
                
                if isinstance(img, Image.Image):
                    # 直接保存PIL图像
                    save_path = os.path.join(save_dir, f"{save_name}_frame_{i:04d}.png")
                    img.save(save_path)
                elif hasattr(img, 'tobytes'):
                    # numpy array，转换为PIL图像
                    img_pil = Image.fromarray(img)
                    save_path = os.path.join(save_dir, f"{save_name}_frame_{i:04d}.png")
                    img_pil.save(save_path)
                elif isinstance(img, str) and img.startswith('data:image'):
                    # base64格式，解码后保存
                    try:
                        # 移除data:image/xxx;base64,前缀
                        if ',' in img:
                            img_data = img.split(',', 1)[1]
                        else:
                            img_data = img
                        
                        img_bytes = base64.b64decode(img_data)
                        img_pil = Image.open(io.BytesIO(img_bytes))
                        save_path = os.path.join(save_dir, f"{save_name}_frame_{i:04d}.png")
                        img_pil.save(save_path)
                    except Exception as e:
                        print(f"Error decoding base64 image for frame {i}: {e}")
                else:
                    print(f"Unsupported image format for frame {i}: {type(img)}")
        else:
            raise ValueError(f"Unsupported save_format: {save_format}. Use 'pil' or 'base64'")


class AudioContent(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    type: Literal['audio']
    audio_buffer: bytes | AudioSegment

    def __repr__(self) -> str:
        if self.audio_buffer is None:
            audio_buffer_repr = None
        else:
            try:
                audio_buffer_repr = f"<audio_buffer of size {len(self.audio_buffer)} bytes>"
            except Exception:
                audio_buffer_repr = f"<audio_buffer of type {type(self.audio_buffer).__name__}>"
        
        data = {
            "type": self.type,
            "audio_buffer": audio_buffer_repr
        }
        return json.dumps(data, ensure_ascii=False)
        
    def save(self, save_dir: str, save_name: str):
        if isinstance(self.audio_buffer, AudioSegment):
            self.audio_buffer.export(os.path.join(save_dir, save_name), format="mp3")
        elif isinstance(self.audio_buffer, bytes):
            with open(os.path.join(save_dir, save_name), "wb") as f:
                f.write(self.audio_buffer)
        else:
            raise RuntimeError(f"audio_buffer 类型错误: {type(self.audio_buffer)}")

class TextContent(BaseModel):
    type: Literal['text', 'tool_call', 'tool_response', 'think']
    text: str


class TextWithTime(BaseModel):
    text: str
    start: float
    end: float
    prefix_punc: str = ''
    suffix_punc: str = ''
    ctc_prob: float = 1  # 单个字的ctc概率
    asr_loss: float = 0.0  # 所在句子的asr loss
    is_dropped: bool = False  # 基于CTC概率的字符级drop标记
    drop_reason: Optional[str] = None  # CTC drop的原因
    speaker_ids: List[int] = []  # 说话人ID列表（可能多人同时说话）

    def get_text(self):
        return f"{self.prefix_punc}{self.text}{self.suffix_punc}"


class TextWithTimeContent(BaseModel):
    type: Literal['text_with_time']
    text: str
    text_with_time: List[TextWithTime]
    avg_asr_loss: float = 0.0  # 所在句子的asr loss
    asr_drop: bool = False  # 基于ASR loss的区间级drop标记
    asr_drop_reason: Optional[str] = None  # ASR drop的原因

    @property
    def end(self) -> float:
        """最后一个字的结束时间"""
        return self.text_with_time[-1].end

    def save(self, save_dir: str, save_name: str):
        with open(os.path.join(save_dir, save_name), 'w') as f:
            json.dump(self.model_dump(), f, ensure_ascii=False, indent=4)


class MMConvRawItem(BaseModel):
    role: str  # SPK # ENV #
    start: float
    end: float


class MMConvChatItem(BaseModel):
    role: Literal['user', 'assistant', 'system']
    start: float
    end: float
    content: List[Union[FrameContent, AudioContent,
                        TextContent, TextWithTimeContent]]


class MMPairRawTrainUnit(BaseTrainUnit):
    '''原始多模态AudioVideoTextPairs, 可以用来拼接成 ASR/TTS/AudioCaption 的 流式和turn数据, packer里通过usage区分'''
    text_list: Optional[List[Union[TextContent, TextWithTimeContent]]] = None  # 可能有时间戳 可能没有时间戳
    audio_list: Optional[List[AudioContent]] = None  # 目前不可能没有Audio
    frame_list: Optional[List[FrameContent]] = None  # 目前可能没有Frame
    duration: Optional[List[float]] = None  # 不一定有用, 或者作为一个标签 区分流式和非流式
    raw: Any = None

    def asr_to_conv(self, dataset_name: str = '') -> 'MMConvTurnTrainUnit':
        """将ASR数据转换为Conv数据"""
        if not self.text_list or not self.audio_list:
            raise ValueError("text_list 和 audio_list 不能为空")
        
        conversations = []
        # 判断文本是否包含中文字符
        text = self.text_list[0].text
        text = text.replace(
            'Based on the audio you provided, the transcript of the audio in Engilish is:', '').strip()
        if dataset_name == "aishell_1.train-1-to-30":
            text = text.replace(' ', '')
        language = get_language(text)
        prompt = get_prompt('ASR', language=language, text=text, dataset_name=dataset_name)
        # print(f'dataset_name: {dataset_name}')
        if 'librispeech.train' in dataset_name:
            text = text.lower()
            prompt += ' Please output in lower case without punctuation.'
        
        if 'libriheavy_norm' in dataset_name:
            text = text.lower()
            prompt += ' Do not include punctuation.'

        conversations.append(
            MMConvChatItem(
                role='user',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=prompt),
                    AudioContent(
                        type='audio', audio_buffer=self.audio_list[0].audio_buffer)
                ]
            )
        )
        conversations.append(
            MMConvChatItem(
                role='assistant',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=text)
                ]
            )
        )
        result = MMConvTurnTrainUnit(
            conversations=conversations,
            duration=self.duration[0] if self.duration else 0.0,
            unit_idx=0
        )
        return result

    def asr_to_conv_distill(self, dataset_name: str = '') -> 'MMConvTurnTrainUnit':
        """
        将ASR数据转换为Conv数据，使用蒸馏的转录结果
        librispeech  不使用这个 usage
        """
        # from pdb import set_trace; set_trace()
        if len(self.text_list) >= 2:
            original_text = self.text_list[0].text
            new_asr_text = self.text_list[1].text
            if len(original_text) == 0:
                self.text_list[0].text = new_asr_text.split('|||')[0]
            elif len(new_asr_text) == 0:
                self.text_list[0].text = original_text
            elif len(original_text) > 0 and len(new_asr_text) > 0:
                new_asr_text, wer_stats = new_asr_text.split('|||')
                wer_stats = json.loads(wer_stats)  #  '{"wer": 0.0, "ins": 0, "del": 0, "sub": 0, "ref_len": 4, "hyp_len": 4}'
                deletions, insertions, substitutions = wer_stats['del'], wer_stats['ins'], wer_stats['sub']

                original_text_lang = get_language(original_text)
                new_asr_text_lang = get_language(new_asr_text)

                if original_text_lang =="zh" and new_asr_text_lang != "zh":
                    # new_asr_text 中可能包含错误翻译的中文
                    self.text_list[0].text = original_text
                elif original_text_lang != "zh" and new_asr_text_lang == "zh":
                    # original_text 中可能包含错误翻译的英文
                    self.text_list[0].text = new_asr_text
                elif insertions > substitutions:
                    self.text_list[0].text = new_asr_text
                    print(f"{original_text} -> {new_asr_text}, deletions: {deletions}, substitutions: {substitutions}, insertions: {insertions}, insertions > substitutions, 使用蒸馏文本")
                elif deletions >= 2 * substitutions and dataset_name.lower() in DIRTY_ASR_DATASETS:
                    self.text_list[0].text = new_asr_text
                    print(f"{original_text} -> {new_asr_text}, deletions: {deletions}, substitutions: {substitutions}, insertions: {insertions}, deletions >= 2 * substitutions, 使用蒸馏文本")
                elif substitutions > insertions + deletions and dataset_name.lower() in DIRTY_ASR_DATASETS:
                    self.text_list[0].text = new_asr_text
                    print(f"{original_text} -> {new_asr_text}, deletions: {deletions}, substitutions: {substitutions}, insertions: {insertions}, substitutions > insertions + deletions, 使用蒸馏文本")

        # 只保留第一个文本元素
        self.text_list = self.text_list[:1]
        result = self.asr_to_conv_distill_prompt_isolated(dataset_name)
        return result

    def asr_to_conv_v2(self, dataset_name: str = '') -> 'MMConvTurnTrainUnit':
        """
        将ASR数据转换为Conv数据，对aishell1、aishell2、fleurs_zh使用隔离的会议prompt
        """
        if not self.text_list or not self.audio_list:
            raise ValueError("text_list 和 audio_list 不能为空")
        
        conversations = []
        # 判断文本是否包含中文字符
        text = self.text_list[0].text
        text = text.replace(
            'Based on the audio you provided, the transcript of the audio in Engilish is:', '').strip()

        language = get_language(text)
        prompt = get_prompt('ASR', language=language, text=text, dataset_name=dataset_name)
        if dataset_name in ["aishell_1.train-1-to-30", "aishell-2", "fleurs_cn_msgs"]:
            text = text.replace(' ', '')
            prompts = [
                "请转写这段会议发言。",
                "识别并转写会议语音内容。",
                "请将会议发言转换为文字。",
                "转写会议讨论内容。",
                "请识别会议中的发言内容。",
                "听取会议发言并转写成文字。",
                "转写会议对话内容。",
                "请准确转写会议语音。",
                "识别会议讨论内容。",
                "将会议语音转换为文字。",
            ]
            prob = random.random()
            if prob < 0.5:
                prompt = random.choice(prompts)
        # print(f'dataset_name: {dataset_name}')
        if 'librispeech.train' in dataset_name:
            text = text.lower()
            prompt += ' Please output in lower case without punctuation.'
        
        if 'libriheavy_norm' in dataset_name:
            text = text.lower()
            prompt += ' Do not include punctuation.'

        conversations.append(
            MMConvChatItem(
                role='user',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=prompt),
                    AudioContent(
                        type='audio', audio_buffer=self.audio_list[0].audio_buffer)
                ]
            )
        )
        conversations.append(
            MMConvChatItem(
                role='assistant',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=text)
                ]
            )
        )
        result = MMConvTurnTrainUnit(
            conversations=conversations,
            duration=self.duration[0] if self.duration else 0.0,
            unit_idx=0
        )
        return result

    def asr_to_conv_prompt_isolated(self, dataset_name: str = '') -> 'MMConvTurnTrainUnit':
        """
        将ASR数据转换为Conv数据，
        策略：
        对wenetspeechl_normalover0.5_part5w_msgs、wenetspeech_stepaudio2、
        wenet4tts_stepaudio2、libriheavy_norm、peoples-speech、
        multilingual_librispeech_english_asr 使用各自的隔离prompt
        """
        if not self.text_list or not self.audio_list:
            raise ValueError("text_list 和 audio_list 不能为空")
        
        conversations = []
        # 判断文本是否包含中文字符
        text = self.text_list[0].text
        text = text.replace(
            'Based on the audio you provided, the transcript of the audio in Engilish is:', '').strip()
        if dataset_name == "aishell_1.train-1-to-30":
            text = text.replace(' ', '')
        language = get_language(text)
        prompt = get_isolated_ASR_Prompt(dataset_name=dataset_name, language=language, prob_threshold=1.0)
        # print(f'dataset_name: {dataset_name}')
        if 'librispeech.train' in dataset_name:
            text = text.lower()
            prompt += ' Please output in lower case without punctuation.'
        
        if 'libriheavy_norm' in dataset_name:
            text = text.lower()
            prompt += ' Please output in lower case without punctuation. Do not include punctuation.'


        conversations.append(
            MMConvChatItem(
                role='user',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=prompt),
                    AudioContent(
                        type='audio', audio_buffer=self.audio_list[0].audio_buffer)
                ]
            )
        )
        conversations.append(
            MMConvChatItem(
                role='assistant',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=text)
                ]
            )
        )
        result = MMConvTurnTrainUnit(
            conversations=conversations,
            duration=self.duration[0] if self.duration else 0.0,
            unit_idx=0
        )
        return result   

    def asr_to_conv_distill_prompt_isolated(self, dataset_name: str = '') -> 'MMConvTurnTrainUnit':
        """
        将ASR数据转换为Conv数据，
        策略：
        对aishell1_stepaudio2、aishell2_stepaudio2
        wenet_stepaudio2、wenet4tts_stepaudio2、tedlium_stepaudio2、
        fleurs_cn_stepaudio2、fleurs_en_stepaudio2 使用各自的隔离prompt
        librispeech_stepaudio2 不使用这个 usage
        """
        if not self.text_list or not self.audio_list:
            raise ValueError("text_list 和 audio_list 不能为空")
        
        conversations = []
        # 判断文本是否包含中文字符
        text = self.text_list[0].text
        text = text.replace(
            'Based on the audio you provided, the transcript of the audio in Engilish is:', '').strip()
        if "aishell1_stepaudio2" in dataset_name.lower():
            text = text.replace(' ', '')
        language = get_language(text)
        prompt = get_isolated_ASR_Prompt(dataset_name=dataset_name, language=language, prob_threshold=1.0)
        # print(f'dataset_name: {dataset_name}')
        if dataset_name.lower().startswith("librispeech_"):
            text = text.lower()
            prompt += ' Please output in lower case without punctuation.'
        elif language != 'zh':
            text = text.lower()
            prompt += ' Please output in lower case.'
        
        conversations.append(
            MMConvChatItem(
                role='user',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=prompt),
                    AudioContent(
                        type='audio', audio_buffer=self.audio_list[0].audio_buffer)
                ]
            )
        )
        conversations.append(
            MMConvChatItem(
                role='assistant',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=text)
                ]
            )
        )
        result = MMConvTurnTrainUnit(
            conversations=conversations,
            duration=self.duration[0] if self.duration else 0.0,
            unit_idx=0
        )
        return result   

    def multi_asr_to_conv_prompt_isolated_with_wer_filter(self, dataset_name: str = '') -> 'MMConvTurnTrainUnit':
        """
        将多个ASR结果通过WER分析选择更优版本后转换为Conv数据
        
        策略：比较原始标注(text_list[0])和新ASR结果(text_list[1])
        - 使用编辑距离算法计算编辑操作：插入、删除、替换
        - 使用 split_mixed_text 正确处理中英文混合文本：
          * 中文：字符级分割（每个汉字独立）
          * 英文：单词级分割（按空格分开）
        - 比较前去除标点符号，避免标点影响判断
        - 已知新ASR(text_list[1])的特点：
          * 显著降低删除错误（主要优势）
          * 会增加部分替换错误（次要劣势）
          * 会增加少量插入错误（较小劣势）
        - 决策策略：如果原始标注存在较多删除错误（插入 > 替换），则使用新ASR
          因为新ASR能显著改善删除问题，即使会带来一些替换错误，整体收益也是正向的
        
        Args:
            dataset_name: 数据集名称
        Returns:
            MMConvTurnTrainUnit: 转换后的Conv数据
        """
        if len(self.text_list) >= 2:
            original_text = self.text_list[0].text
            new_asr_text = self.text_list[1].text
            
            # 如果新ASR结果非空且原始文本也非空，进行WER分析
            if len(new_asr_text) > 0 and len(original_text) > 0:
                # 文本标准化：去除标点符号，统一空格
                original_clean = re.sub(r'[^\w\s\u4e00-\u9fff]', '', original_text)
                original_clean = re.sub(r'\s+', ' ', original_clean).strip()
                
                new_asr_clean = re.sub(r'[^\w\s\u4e00-\u9fff]', '', new_asr_text)
                new_asr_clean = re.sub(r'\s+', ' ', new_asr_clean).strip()
                
                # 只在标准化后的文本都非空时才进行比较
                if len(original_clean) > 0 and len(new_asr_clean) > 0:
                    # 使用 split_mixed_text 正确处理中英文混合文本
                    original_list = split_mixed_text(original_clean)
                    new_asr_list = split_mixed_text(new_asr_clean)
                    
                    # 计算对齐错误
                    insertions, deletions, substitutions = calculate_alignment_errors(
                        original_list, new_asr_list
                    )
                    
                    # 决策：如果 insertions > substitutions，说明补全的收益 > 替换错误的损失
                    
                    if insertions > substitutions:
                        print(f'original_text: {original_text} -> new_asr_text: {new_asr_text}, insertions: {insertions}, substitutions: {substitutions}, deletions: {deletions}, insertions > substitutions, 使用新ASR')
                        self.text_list[0].text = new_asr_text
                    # elif substitutions > 2:
                    #     print(f'original_text: {original_text} -> new_asr_text: {new_asr_text}, insertions: {insertions}, substitutions: {substitutions}, deletions: {deletions}, substitutions > 2, 使用新ASR')
                    #     self.text_list[0].text = new_asr_text
                    # elif deletions > 2:
                    #     print(f'original_text: {original_text} -> new_asr_text: {new_asr_text}, insertions: {insertions}, substitutions: {substitutions}, deletions: {deletions}, deletions > 2, 使用新ASR')
                    #     self.text_list[0].text = new_asr_text
                    # else: 替换错误占主导，保留原始标注
                elif len(new_asr_clean) > 0:
                    # 原始文本标准化后为空，使用新ASR
                    print(f"len(new_asr_clean) > 0, 原始文本标准化后为空，使用新ASR")
                    self.text_list[0].text = new_asr_text
                else:
                    print(f'original_clean不为空，保留原始文本')
                    self.text_list[0].text = original_text
                # else: 新ASR标准化后为空，保留原始文本

            elif len(new_asr_text) > 0:
                # 原始文本为空但新ASR有结果，直接使用新版本
                print(f'original_text: {original_text} -> new_asr_text: {new_asr_text}, 原始文本为空但新ASR有结果，直接使用新版本')
                self.text_list[0].text = new_asr_text
            # else: 原始文本非空但新ASR为空，保留原始文本
        
        # 只保留第一个文本元素
        self.text_list = self.text_list[:1]
        result = self.asr_to_conv_prompt_isolated(dataset_name)
        return result

    def QA_to_conv(self, usage: Optional[str] = None) -> 'MMConvTurnTrainUnit':
        """将QA数据转换为Conv数据"""
        if not self.text_list or not self.audio_list:
            raise ValueError("text_list 和 audio_list 不能为空")
        
        # print(f'qa prompt for {usage}: {get_QA_Prompt(usage)}')
        conversations = []
        conversations.append(
            MMConvChatItem(
                role='user',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=get_QA_Prompt(usage)),
                    AudioContent(
                        type='audio', audio_buffer=self.audio_list[0].audio_buffer)
                ]
            )
        )
        conversations.append(
            MMConvChatItem(
                role='assistant',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=self.text_list[0].text)
                ]
            )
        )
        result = MMConvTurnTrainUnit(
            conversations=conversations,
            duration=self.duration[0] if self.duration else 0.0,
            unit_idx=0
        )
        return result

    def mimic_to_conv(self) -> 'MMConvTurnTrainUnit':
        """将数据转换为 Mimic 任务格式
        user: 请复述以下音频 + 音频
        assistant: 音频 + 文本
        """
        if not self.text_list or not self.audio_list:
            raise ValueError("text_list 和 audio_list 不能为空")
        
        from modelbest_audio_dataset.utils.conversation_utils import get_Mimic_Prompt
        
        conversations = []
        # User 回合：提示词 + 音频
        conversations.append(
            MMConvChatItem(
                role='user',
                start=0,
                end=0,
                content=[
                    TextContent(type='text', text=get_Mimic_Prompt(self.text_list[0].text)),
                    AudioContent(
                        type='audio', audio_buffer=self.audio_list[0].audio_buffer)
                ]
            )
        )
        
        # Assistant 回合：音频 + 文本
        conversations.append(
            MMConvChatItem(
                role='assistant',
                start=0,
                end=0,
                content=[
                    AudioContent(
                        type='audio', audio_buffer=self.audio_list[0].audio_buffer),
                    TextContent(type='text', text=self.text_list[0].text)
                ]
            )
        )
        
        result = MMConvTurnTrainUnit(
            conversations=conversations,
            duration=self.duration[0] if self.duration else 0.0,
            unit_idx=0
        )
        return result


class MMConvRawTrainUnit(BaseTrainUnit):
    '''原始多模态Conv数据,有所有的必要信息记录, 没有处理成可以直接用来训练的数据,可以手动变成双工或者单工,或者进行一些Start_end长度补齐和拼接操作'''
    raw_conversations: List[MMConvRawItem]  # SD 信息, 原始的说话人和时间戳
    raw_frame_list: Optional[FrameContent] = None  # 所有的Frame
    raw_audio_buffer: AudioContent  # 原始的单音轨所有音轨
    vocal_audio_buffer: AudioContent  # 人声音轨
    other_audio_buffer: AudioContent  # 其他音轨
    # 所有的TextWithTime, 里面也包含了某个时刻给出来的 prompt, 存在某些时刻先prompt, 某些时刻后prompt的情况
    raw_text_with_time: TextWithTimeContent
    duration: float

    def get_raw_msg(self) -> str:
        """根据现在的raw_conversations返回一个原始的拼成直接能tokenizer apply_chat_template的消息"""
        '''
        IM_Turn_Schema: 预测出来 Listen 就不解码, 预测出来 Speak 就开始解码, 预测出来直接是im_end就要切换状态 
        <im_s>user  [in_T]<IMG><A_L><A_L><A_S><im_e>
        <im_s>ai    <out_T><im_e>
        <im_s>user  <A_L><A_L><IMG>......
        
        IM_Duplex_Schema: 预测出来 Listen 就不解码, 预测出来 Speak 就开始解码, 预测出来直接是im_end就要切换状态 
        <im_s>user  [in_T]<IMG><A_L><A_L><A_S><im_e>
        <im_s>ai    <out_T><A_L><A_L><IMG><A_S><out_T><A_L><A_L><A_S><im_e>
        <im_s>user  <A_L><A_L><IMG>......
        
        Unit_Duplex_Schema: 预测出来 Listen 就不解码, 预测出来 Speak 就开始解码, 直到预测出来im_end停止
        <unit>[<in_T>]<IMG><A_L><A_L><A_S><out_T><A_L><A_L></unit>
        <unit>[<in_T>]<IMG><A_L><A_L><A_L><A_L><A_L><A_S><out_T></unit>
        
        <unit>[<in_T>]<IMG><A><L><A><L><A><out_T><A><L><A><L></unit>
        <unit>[<in_T>]<IMG><A><L><A><L><A><L><A><L><A><L><A><out_T><A><L><A><L></unit>
        
        Unit_Duplex_Schema_V1实现:
            Raw Conv -> 先传出来AI由谁扮演
                选择出来一个 RawAudio + BGM 一个重新组合 ReInAudio
                用vocal 和 conv 组合出来一个 Vocal_Text list
                一个 user text with time(部分User替换成BGM) 和 一个 assistant text with time(全部AI尽量替换成BGM)
            duration -> 切成Unit, 每个 1s
            {
                in text with time (然后我会选择给到end时间的那个unit) # 这个先不要
                1/fps * image_placeholder
                1/audiochunk * audio_placeholder # 这个 也是个 list， 然后好和 out text 形成正确的交错
                out text with time 以及来源那个 Vocal_Text， 然后这个 后面会和 audio placeholder交错
            }
            返回这个unit和Raw Conv所产生出的
                raw_msg
                    unit直接join起来
                Frame_list
                    这个没有任何特别的操作
                ReInAudio_List
                    切成30s一段的, 通过ReInAudio
                ReOutAudioTextPosition_list
                    切成每个大概的Vocal_Text单元 grouped起来的, 
                    能通过这个 和 最终的 unit join起来的过程, 得到每个加进去的文字和其对应的位置和其对应的音频是哪条
                    记录的是 Audio / Text / LLM上Text的Position
                    
        Unit_Duplex_Schema_V2实现:
            加入User_TextWithTime 的 Vocal_Text 支持 训练 user的生成
            加入听到自己声音 / 这样就能看到 overlap的部分,打断就更可能了
            ReOutAudioTextPosition_list
                直接只有一个, 然后通过交错输入[长语音交错输入的支持]来实现整个
            最后返回这个 unit拼接成的raw_msg 和 ReInAudio一个整体的, 然后改一下Whisper Encoder 变成滑窗 30S的, 和 ReOutAudio拼接成一个整体的, 和一个 ReOutText拼接成一个整体的(还能找到都要用哪些片段的Bound)
        '''
        # TODO: 实现具体逻辑
        return ""


class MMConvTurnTrainUnit(BaseTrainUnit):
    '''已经全部处理好可以直接用来训练的数据的conv数据,但是可能现在不适合一些双工训练的设计,所以说双工的情况下需要使用MMConvRawTrainUnit来确保'''
    conversations: List[MMConvChatItem]  # 如果是 chatitem 存在 start 和 end 的数据, 那就需要保证 start 和 end 能被audiochunk整除
    duration: float
    sample_id: str = ""

    def to_convs(self, usage: str = '') -> List[List[Dict[str, Any]]]:
        """将对话转换为列表格式。

        Args:
            usage: 使用场景标识

        Returns:
            List[List[Dict[str, Any]]]: 转换后的对话列表
        """
        # 先转换为字典格式
        convs_raw = self.dict()["conversations"]

        # 处理 assistant 轮中的 text_with_time 和 audio 内容
        for conv in convs_raw:
            if conv["role"] != 'assistant':
                continue

            # 找到 text_with_time/text 和 audio 内容
            text_content = None
            audio_content = None
            text_index = None

            for i, content in enumerate(conv["content"]):
                if content["type"] == "text_with_time" or content["type"] == "text":
                    text_content = content
                    text_index = i
                elif content["type"] == "audio":
                    audio_content = content

            # 如果同时存在，则合并内容
            if text_content and audio_content:
                # 复制除 type 外的所有字段到 audio
                text_dict = dict(text_content)
                text_dict.pop("type")
                audio_content.update(text_dict)

                # 删除原始的文本内容
                if text_index is not None:
                    conv["content"].pop(text_index)
        return convs_raw

    def recover_ctc_texts_qa(self, input_text, align_result, usage: str = ''):
        '''
        将 ctc 和原始文本对齐 （针对 qa 数据集）
        
        因为 ctc 可能会省略空格，需要让 ctc 的结果拼起来等于原始文本
        '''
        # 检查align_result是否满足每个token的start和stop都不是None
        for token in align_result:
            if token['start'] is None or token['end'] is None:
                return []
        # 检查align_result是否满足每个token的start小于stop，且上一个token的stop小于下一个token的start
        for i in range(len(align_result)):
            if align_result[i]['start'] >= align_result[i]['end']:
                return []
            if i > 0 and align_result[i-1]['end'] > align_result[i]['start']:
                return []
        recovered_texts = []
        ori_text = input_text
        # import pdb; pdb.set_trace()
        for i, token in enumerate(align_result):
            text = token['prefix_punc'] + token['text'] + token['suffix_punc']
            if text == '':
                continue
            # 判断text是否是ori_text的前缀，如果不是，就给text加空格，再看是否是ori_text的前缀
            # FC 数据（omni_datapipe Step3）twt 单位是秒；跟其他逻辑区分开，不影响其他逻辑
            divisor = 1 if has_usage_mode(usage, "ITER_FC_CONV") else 1000
            for j in range(3):
                if ori_text.startswith(text):
                    recovered_texts.append({'start': float(token['start']) / divisor, 'end': float(token['end']) / divisor, 'text': text})
                    ori_text = ori_text[len(text):]
                    break
                text = ' ' + text
        # import pdb; pdb.set_trace()
        if ''.join([t['text'] for t in recovered_texts]) != input_text:
            return []
        return recovered_texts
        
    def to_convs_with_ctc(self, usage: str = '') -> List[List[Dict[str, Any]]]:
        """将对话转换为列表格式。

        Args:
            usage: 使用场景标识

        Returns:
            List[List[Dict[str, Any]]]: 转换后的对话列表
        """
        # 先转换为字典格式
        convs_raw = self.dict()["conversations"]

        # 处理 assistant 轮中的 text_with_time 和 audio 内容
        for conv in convs_raw:
            if conv["role"] != 'assistant':
                continue

            # 找到 text_with_time/text 和 audio 内容
            text_content = None
            audio_content = None
            text_index = None
            ctc_missing = True

            for i, content in enumerate(conv["content"]):
                if content["type"] == "text":
                    text_content = content
                    text_index = i
                elif content["type"] == "text_with_time":
                    text = content["text"]
                    align_result = content.get("text_with_time", None)
                    if align_result is not None:
                        # 如果有 ctc 对齐结果，则进行对齐
                        recovered_texts = self.recover_ctc_texts_qa(text, align_result, usage=usage)
                        if recovered_texts:
                            ctc_missing = False
                            text_content = {
                                "type": "text_with_time",
                                "text": text,
                                "ctc": recovered_texts  
                            }
                    text_index = i
                elif content["type"] == "audio":
                    audio_content = content

            # 如果同时存在，则合并内容
            if text_content and audio_content:
                # 复制除 type 外的所有字段到 audio
                if text_content["type"] == "text_with_time":
                    text_dict = text_content
                else:
                    text_dict = dict(text_content)
                text_dict.pop("type")
                audio_content.update(text_dict)

                # 删除原始的文本内容
                if text_index is not None:
                    conv["content"].pop(text_index)
            
            if not audio_content:
                ctc_missing = False

        return convs_raw, ctc_missing

    def apply_sliding_window(self, window_size: float = 40.0, step_size: float = 10.0) -> List['MMConvTurnTrainUnit']:
        """
        对当前的MMConvTurnTrainUnit应用滑动窗口，生成多个窗口化的训练单元
        
        Args:
            window_size: 滑动窗口大小（秒）
            step_size: 滑动窗口步长（秒）
            
        Returns:
            List[MMConvTurnTrainUnit]: 滑动窗口后的训练单元列表
        """
        result_units = []
        
        # 计算窗口数量
        num_windows = int((self.duration - window_size) / step_size) + 1
        
        for i in range(num_windows):
            window_start = i * step_size
            window_end = window_start + window_size
            
            # 确保不超过原数据时长
            if window_end > self.duration:
                window_end = self.duration
                #window_start = max(0, window_end - window_size)
            duration = window_end - window_start
            
            if duration < 5:
                continue
            # 创建新的对话列表
            windowed_conversations = []
            
            for conv in self.conversations:
                # 复制对话项，但需要重新设置时间戳
                if conv.role == 'system':
                    # System消息的时间戳始终为0
                    new_conv = MMConvChatItem(
                        role=conv.role,
                        start=0.0,
                        end=0.0,
                        content=[]
                    )
                elif conv.role == 'user':
                    # User消息的时间戳为滑动窗口的时间区间
                    new_conv = MMConvChatItem(
                        role=conv.role,
                        start=window_start,
                        end=window_end,
                        content=[]
                    )
                elif conv.role == 'assistant':
                    # Assistant消息的时间戳为user的end时间
                    new_conv = MMConvChatItem(
                        role=conv.role,
                        start=window_end,
                        end=window_end,
                        content=[]
                    )
                
                # 处理内容
                for content in conv.content:
                    if content.type == 'audio':
                        # 切割音频
                        sliced_audio_bytes = slice_audio_bytes(
                            content.audio_buffer, 
                            window_start, 
                            window_end
                        )
                        new_content = AudioContent(
                            type='audio',
                            audio_buffer=sliced_audio_bytes
                        )
                        new_conv.content.append(new_content)
                        
                    elif content.type == 'frame_list':
                        # 切割视频帧
                        fps = 10  # 假设帧率为10fps，与原函数保持一致
                        start_frame_idx = int(window_start * fps)
                        end_frame_idx = int(window_end * fps)
                        
                        if hasattr(content, 'frame_list') and content.frame_list:
                            sliced_frames = content.frame_list[start_frame_idx:end_frame_idx]
                            new_content = FrameContent(
                                type='frame_list',
                                frame_list=sliced_frames
                            )
                            new_conv.content.append(new_content)
                        
                    elif content.type == 'text':
                        # 对于文本内容，需要调整时间范围
                        if conv.role == 'assistant':
                            # 解析文本中的时间戳事件
                            adjusted_text = self._adjust_text_timestamps(
                                content.text, 
                                window_start, 
                                window_end
                            )
                            new_content = TextContent(
                                type='text',
                                text=adjusted_text
                            )
                            new_conv.content.append(new_content)
                        else:
                            # 对于非assistant的文本内容，直接复制
                            new_content = TextContent(
                                type='text',
                                text=content.text
                            )
                            new_conv.content.append(new_content)
                
                windowed_conversations.append(new_conv)
            

            # 创建新的训练单元
            windowed_unit = MMConvTurnTrainUnit(
                conversations=windowed_conversations,
                duration=duration,
                unit_idx=self.unit_idx
            )
            
            # 滑动窗口检查：如果AI回复没有事件，跳过这个窗口
            has_valid_events = False
            for conv in windowed_conversations:
                if conv.role == 'assistant':
                    for content in conv.content:
                        if content.type == 'text' and content.text.strip() and content.text != "No events detected.":
                            has_valid_events = True
                            break
                    break
            
            if has_valid_events:
                result_units.append(windowed_unit)
        
        return result_units
    
    def _adjust_text_timestamps(self, text: str, window_start: float, window_end: float) -> str:
        """
        调整文本中的时间戳以适应滑动窗口
        
        Args:
            text: 包含时间戳的原始文本
            window_start: 窗口开始时间
            window_end: 窗口结束时间
            
        Returns:
            str: 调整后的文本
        """
        import re
        
        # 匹配 "From X.Xs to Y.Ys: event" 格式的文本
        pattern = r'From (\d+\.?\d*)s to (\d+\.?\d*)s: (.+?)(?=\n|$)'
        
        def adjust_timestamp(match):
            start_time = float(match.group(1))
            end_time = float(match.group(2))
            event_text = match.group(3)
            
            # 检查事件是否与当前窗口有重叠
            if end_time <= window_start or start_time >= window_end:
                # 事件完全不在窗口范围内，跳过
                return None
            
            # 将时间戳调整为相对于窗口开始时间的相对时间，并截断到窗口范围内
            adjusted_start = max(start_time, window_start) - window_start
            adjusted_end = min(end_time, window_end) - window_start
            
            return f"From {adjusted_start:.2f}s to {adjusted_end:.2f}s: {event_text}"
        
        # 找到所有匹配的事件
        adjusted_events = []
        for match in re.finditer(pattern, text):
            adjusted_event = adjust_timestamp(match)
            if adjusted_event:
                adjusted_events.append(adjusted_event)
        
        # 如果没有事件在窗口范围内，返回"No events detected."
        if not adjusted_events:
            return "No events detected."
        
        return '\n'.join(adjusted_events)


class MMDuplexRawTrainUnit(BaseTrainUnit):
    '''双工多模态对话训练单元，包含带时间戳的对话内容、原始帧列表、人声音频和其他音频'''
    conv_with_time: Dict[str, TextWithTimeContent]  # 说话人key和对应的带时间戳文本内容
    vocal_audio: Dict[str, AudioContent]  # 说话人key(默认All)和对应的人声音频
    video_path: str  # 视频路径
    duration: float  # 总时长

    def check(self) -> None:
        """检查数据的合理性"""
        pass

    def get_raw_msg(self) -> str:
        """根据对话内容返回可以直接用于tokenizer apply_chat_template的消息"""
        pass

    def estimate_token_length(self) -> int:
        """估计对话的token长度"""
        pass


class MMDuplexConvTrainUnit(BaseTrainUnit):
    '''双工多模态对话训练单元，包含带时间戳的对话内容、原始帧列表、人声音频和其他音频'''
    conv_with_time: Dict[str, TextWithTimeContent]  # 说话人key和对应的带时间戳文本内容
    raw_frame_list: Optional[FrameContent] = None  # 所有帧
    vocal_audio: Dict[str, AudioContent]  # 说话人key(默认All)和对应的人声音频
    other_audio: AudioContent  # 其他音频
    raw_audio: AudioContent  # 原始音频
    duration: float  # 总时长

    def check(self) -> None:
        """检查数据的合理性"""
        pass

    def get_raw_msg(self) -> str:
        """根据对话内容返回可以直接用于tokenizer apply_chat_template的消息"""
        pass

    def estimate_token_length(self) -> int:
        """估计对话的token长度"""
        pass


class TextWithTimeContentWithSpk(BaseModel):
    type: Literal['text_with_time_with_spk']
    text_with_time_list: List[TextWithTimeContent]  # 沉默3s 一轮
    speaker_id: str
    # raw 来说这个是 id
    # segment来说 目前只有两种 'user' 和 'ai'


class AudioContentWithSpk(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    type: Literal['audio_with_spk']
    audio_buffer: AudioSegment | bytes
    speaker_id: str

    def __repr__(self) -> str:
        if self.audio_buffer is None:
            audio_buffer_repr = None
        else:
            try:
                audio_buffer_repr = f"<audio_buffer of size {len(self.audio_buffer)} bytes>"
            except Exception:
                audio_buffer_repr = f"<audio_buffer of type {type(self.audio_buffer).__name__}>"
        
        data = {
            "type": self.type,
            "audio_buffer": audio_buffer_repr,
            "speaker_id": self.speaker_id
        }
        return json.dumps(data, ensure_ascii=False)

    @property
    def audio_duration(self) -> float:
        if isinstance(self.audio_buffer, AudioSegment):
            return get_audio_segment_duration(self.audio_buffer)
        elif isinstance(self.audio_buffer, bytes):
            return get_audio_duration(self.audio_buffer)
        else:
            raise RuntimeError(f"audio_buffer 类型错误: {type(self.audio_buffer)}")
    
    def save(self, save_dir: str, save_name: str):
        if isinstance(self.audio_buffer, AudioSegment):
            self.audio_buffer.export(os.path.join(save_dir, save_name), format="mp3")
        elif isinstance(self.audio_buffer, bytes):
            with open(os.path.join(save_dir, save_name), "wb") as f:
                f.write(self.audio_buffer)
        else:
            raise RuntimeError(f"audio_buffer 类型错误: {type(self.audio_buffer)}")
        
import math
from modelbest_audio_dataset.utils.audio import construct_audio_segment, slice_audio_segment
from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode
from collections import defaultdict

class MultiTracksRawConv_for_save(BaseModel):
    raw_msg: str
    input_audio: bytes
    
    video_path: str
    video_start_time: float
    video_end_time: float

    ref_audio: bytes
    system_prompt: str
    prefix_query: str

    def from_MultiTracksRawConv(self, usage, multi_tracks_raw_conv: 'MultiTracksRawConv')->'MultiTracksRawConv_for_save':
        data, item = multi_tracks_raw_conv.to_duplex_data(usage)
        self.raw_msg = data['msg']
        self.input_audio = data['input_audio_list'].audio_buffer
        self.video_path = multi_tracks_raw_conv.video_path
        self.video_start_time = multi_tracks_raw_conv.start_time
        self.video_end_time = multi_tracks_raw_conv.end_time
        self.ref_audio = data['sys_prompt_audio'].audio_buffer
        self.system_prompt = data['sys_prompt_text']
        self.prefix_query = data['prefix_query']

class MultiTracksRawConv(BaseTrainUnit):
    # 文本轨道， 每个都是 一个SPK，然后每个 Text都有CTC结果
    text_tracks_with_spk: List[TextWithTimeContentWithSpk]
    # 人声轨道， 每个都是 一个SPK，然后每个 Audio都有CTC结果 # 目前的无标注数据只有一个轨道
    vocal_tracks_with_spk: List[AudioContentWithSpk] = None
    raw_audio: Optional[AudioContent] = None  # 原始音频，可不填
    bgm_audio: Optional[AudioContent] = None  # 背景音乐，可不填
    raw_frame: Optional[Union[FrameContent, List[Any]]
                        ] = None  # 原始帧, 兼容列表和FrameContent # 原始帧，可不填
    has_video: bool = False  # 是否有视频
    has_audio: bool = True  # 是否有音频
    has_multi_speakers: bool = True  # 是否有多个说话人
    video_path: str = ''  # 视频文件路径
    video_offset: float = 0.0  # 视频起始偏置（秒），用于从长视频中提取特定片段
    start_time: float = 0.0  # 音频在原始视频的开始时间戳
    end_time: float = 0.0  # 在原始视频的时间戳
    duration: float = 0.0  # 对话总时间
    raw_video_fps: float = 10  # 原始视频的帧率

    ai_speaker_id: str = ''  # ai说话人id，一般填'ai'
    ref_audio_list: Optional[List[AudioContentWithSpk]
                             ] = None  # 参考音频列表 随机取一个 ai的 片段，不重，取最后的
    ref_frame: Optional[Union[FrameContent, List[Any]]
                        ] = None  # 参考帧, 兼容列表和FrameContent # 参考帧，可不填

    prefix_query: str = ''  # 前缀查询，可不填

    debug: bool = False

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

        def _serialize_audio_list(audio_list: Optional[List[AudioContentWithSpk]]) -> Any:
            if audio_list is None:
                return None
            return [json.loads(repr(audio)) for audio in audio_list]  # 解析嵌套的JSON字符串

        def _serialize_text_tracks(text_tracks: List[TextWithTimeContentWithSpk]) -> Any:
            return [{"speaker_id": track.speaker_id, "text_count": len(track.text_with_time_list)} for track in text_tracks]

        data = {
            "text_tracks_with_spk": _serialize_text_tracks(self.text_tracks_with_spk),
            "vocal_tracks_with_spk": _serialize_audio_list(self.vocal_tracks_with_spk),
            "raw_audio": json.loads(repr(self.raw_audio)) if self.raw_audio else None,
            "bgm_audio": json.loads(repr(self.bgm_audio)) if self.bgm_audio else None,
            "raw_frame": _serialize_frame(self.raw_frame),
            "ref_frame": _serialize_frame(self.ref_frame),
            "ref_audio_list": _serialize_audio_list(self.ref_audio_list),
            "duration": self.duration,
            "has_video": self.has_video,
            "has_audio": self.has_audio,
            "has_multi_speakers": self.has_multi_speakers,
            "video_path": self.video_path,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "raw_video_fps": self.raw_video_fps,
            "ai_speaker_id": self.ai_speaker_id,
            "prefix_query": self.prefix_query,
            "debug": self.debug
        }
        return json.dumps(data, ensure_ascii=False, indent=2)

    def get_sys_prompt_text(self, usage: str = '', dataset_name: str = '') -> str:
        """
        返回系统提示文本
        """
        if not usage and not dataset_name:
            raise ValueError("dataset_name and usage cannot be empty")
        if usage and dataset_name:
            raise ValueError("dataset_name and usage cannot be both not empty")

        # 1. 确定媒体类型
        if self.has_audio and self.has_video:
            media_type = 'Omni'
        elif self.has_audio:
            media_type = 'Audio'
        elif self.has_video:
            media_type = 'Video'
        else:
            raise ValueError(
                f"has_multi_speakers: {self.has_multi_speakers}, has_audio: {self.has_audio}, has_video: {self.has_video} not supported")

        # 2. 检查特定 usage 模式 (ASR)
        if has_usage_mode(usage, 'ASR'):
            return f'Streaming {media_type} Transcription!'
        if has_usage_mode(usage, 'AV_EVENT'):
            return f'Streaming Audio Visual Event!'

        # 3. 根据多说话人标识确定模式 (Conversation)
        if self.has_multi_speakers:
            return f'Streaming {media_type} Conversation!'
        
        # 4. 处理 Caption 模式
        prompt_parts = ['Streaming', media_type, 'Caption']
        
        # 对 Omni 和 Video 的 Caption 模式，有概率增加后缀
        if media_type in ['Omni', 'Video'] and random.random() < 0.8:
            suffix_map = {
                'caption_free': 'Free',
                'caption_anno': 'Annotation',
                'caption_compete': 'Competition',
            }
            for mode, suffix in suffix_map.items():
                if has_usage_mode(usage, mode):
                    prompt_parts.append(suffix)
                    break
        
        prompt_parts[-1] += '!'
        return ' '.join(prompt_parts)

    def to_duplex_data(
        self,
        usage: str,
        sample_idx: int = -1,
        audio_fps: int = 10,
        audio_token_rate: float = 10.0,
        unit_duration: float = 1.0,
        vision_token_rate: float = 1.0,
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
        """
        # 1. 生成 unit 时间线
        is_asr_mode = has_usage_mode(usage, 'ASR')
        drop_user_text = not is_asr_mode
        relative_time_mode = "end_time" if is_asr_mode else "start_time"

        if is_asr_mode and self.raw_audio is None:
            raise ValueError("raw_audio is None in ASR mode")

        unit_timelines, _ = self.get_unit_duplex_raw_msg_with_timeline(
            unit_duration=unit_duration,
            audio_fps=audio_fps,
            audio_token_rate=audio_token_rate,
            drop_user_text=drop_user_text,
            right_closed=True,
            video_fps=vision_token_rate,
            relative_time_mode=relative_time_mode
        )

        # 2. 准备输入音频
        input_audio = None
        if self.has_audio:
            if self.raw_audio is not None:
                if not is_asr_mode and has_usage_mode(usage, "AV_EVENT"):
                    print(f'AV_Event mode, use raw_audio')
                    input_audio = self.raw_audio
                elif not is_asr_mode:
                    input_audio = self.get_input_audio_wo_ai()
                else:
                    input_audio = self.raw_audio
            elif self.vocal_tracks_with_spk:
                for track in self.vocal_tracks_with_spk:
                    if track.speaker_id == 'user' or track.speaker_id == 'USER':
                        input_audio = track
                        break
        
        # 此部分有副作用，会修改 self.has_audio 并覆盖 input_audio
        if has_usage_mode(usage, 'no_audio_caption') and not self.has_multi_speakers:
            input_audio = None
            self.has_audio = False

        # 3. 准备输入视频帧
        input_frame = None
        if self.raw_frame is not None and self.has_video:
            input_frame = self.get_input_frame(target_fps=1)
            if input_frame is None:
                raise ValueError("input_frame is None")
        # 4. 准备参考音频
        sys_prompt_audio = None
        if self.ref_audio_list:
            for ref_audio in self.ref_audio_list:
                if ref_audio.speaker_id == self.ai_speaker_id:
                    sys_prompt_audio = ref_audio.audio_buffer
                    break
        
        # 5. 构建 data 和 item 字典
       #print("msg:", self.timelines_to_string_duplex(unit_timelines))
        data = {
            'msg': self.timelines_to_string_duplex(unit_timelines),
            'input_audio_list': input_audio,
            'input_frame_list': input_frame,
            'sys_prompt_audio': sys_prompt_audio,
            'sys_prompt_text': self.get_sys_prompt_text(usage),
            'prefix_query': self.prefix_query
        }

        item = {
            "sample_idx": sample_idx,
            "has_msg": True,
            "duplex": True,
            "drop_user_text": drop_user_text,
            "has_vision_input": self.has_video,
            "has_audio_input": self.has_audio,
            "train_unit": self, # 返回原始的train unit供检查
        }
        
        
        return data, item

    def get_input_audio_wo_ai(self) -> AudioContent:
        """
        返回「去掉 AI 台词」后的音频：

        1. 以 raw_audio 作为底噪；
        2. 找到 text_tracks_with_spk 里所有 speaker == self.ai_speaker_id（或 'ai'）的
           文本时间片段（start-end）；
        3. 把这些区间替换成 bgm_audio 对应时间段；
           - 若 bgm_audio 为空，则用同长度静音填充；
        4. 返回新的 AudioContent。
        """
        if self.raw_audio is None:
            raise ValueError("raw_audio 为空，无法生成结果")

        raw_seg = self.raw_audio_segment
        bgm_seg = self.bgm_audio_segment(len(raw_seg), raw_seg.frame_rate)

        # ------- 1. 收集所有 AI 说话区间（毫秒） -------
        ai_ranges: List[Tuple[int, int]] = []
        for track in self.text_tracks_with_spk:
            if track.speaker_id == self.ai_speaker_id or track.speaker_id.lower() == "ai":
                for ttc in track.text_with_time_list:
                    for twt in ttc.text_with_time:
                        start_ms = int((twt.start) * 1000)
                        end_ms = int((twt.end) * 1000)
                        if end_ms > self.duration * 1000:
                            end_ms = int(self.duration * 1000)
                        ai_ranges.append((start_ms, end_ms))

        if not ai_ranges:
            raise                     # 没有 AI 段，直接返回

        # ------- 2. 合并重叠/相邻区间 -------
        ai_ranges.sort(key=itemgetter(0))
        merged: List[List[int]] = []
        for s, e in ai_ranges:
            if not merged or s > merged[-1][1]:
                merged.append([s, e])
            else:                                       # 与上一段重叠/相接
                merged[-1][1] = max(merged[-1][1], e)

        # ------- 3. 拼接结果音频 -------
        result_parts: List[AudioSegment] = []
        cursor = 0
        for s, e in merged:
            if s > cursor:                              # 原始非-AI 段
                result_parts.append(raw_seg[cursor:s])
            result_parts.append(bgm_seg[s:e])           # 替换成 BGM
            cursor = e
        if cursor < len(raw_seg):                       # 结尾剩余
            result_parts.append(raw_seg[cursor:])

        result_audio = sum(result_parts, AudioSegment.empty())
        return AudioContent(type="audio", audio_buffer=result_audio)

    def get_input_frame(self, target_fps: int) -> FrameContent:
        """
        在 raw_video_fps = 10 且 target_fps ∈ {1,2,5,10} 时，
        用固定步长整除采样帧。

        示例：
            duration = 21.11
            raw_fps  = 10
            target_fps = 2
            → step = 10 // 2 = 5
            → indices = 0, 5, 10, …, 210   (共 43 帧)
        """
        if self.raw_frame is None:
            raise ValueError("raw_frame 为空")
        if target_fps not in (1, 2, 5, 10):
            raise ValueError("target_fps 只能是 1/2/5/10")
        if self.raw_video_fps != 10:
            raise ValueError("目前假设 raw_video_fps 为 10")

        if isinstance(self.raw_frame, FrameContent):
            raw_frames: list = self.raw_frame.frame_list
        else:
            raw_frames: list = self.raw_frame
        # 10→1:10, 10→2:5, 10→5:2, 10→10:1
        step = int(self.raw_video_fps // target_fps)
        # floor(duration * 10)
        max_idx = int(self.duration * self.raw_video_fps)
        indices = list(range(0, max_idx + 1, step))         # ≤ max_idx
        expected_cnt = int(self.duration * target_fps) + 1  # floor + 1

        # --- 校验和修复 ---
        if len(indices) != expected_cnt:
            print(f"采样数量不一致：got {len(indices)}, expected {expected_cnt}")
            return None
        
        # 检查索引是否超出范围
        if indices[-1] >= len(raw_frames):
            # 计算超出的帧数差距
            gap = indices[-1] - (len(raw_frames) - 1) if len(raw_frames) > 0 else indices[-1] + 1
            
            if gap < 20 and len(raw_frames) > 0:
                # 差距小于10帧时，允许重复最后一帧来补齐
                if random.random() < 0.01:
                    print(f"最大索引 {indices[-1]} 超出 raw_frames 长度 {len(raw_frames)}，差距 {gap} 帧 < 20，使用最后一帧补齐")
                sampled = []
                for idx in indices:
                    if idx >= len(raw_frames):
                        sampled.append(raw_frames[-1])
                    else:
                        sampled.append(raw_frames[idx])
            else:
                # 差距太大或无帧可用，报错
                print(f"最大索引 {indices[-1]} 超出 raw_frames 长度 {len(raw_frames)}，差距 {gap} 帧 >= 10，无法修复")
                return None
        else:
            # 索引正常，直接采样
            sampled = [raw_frames[i] for i in indices]

        return FrameContent(type="frame_list", frame_list=sampled)

    def get_unit_duplex_raw_msg_with_timeline(self, 
                                            unit_duration: float = 1.0,
                                            audio_fps: int = 10,
                                            audio_token_rate: int = 10,
                                            user_speaker_keywords: List[str] = ['user', 'human', '用户'],
                                            drop_user_text: bool = False,
                                            right_closed: bool = False,
                                            video_fps: float = 1.0,
                                            relative_time_mode: str = "start_time"
                                            ) -> Tuple[List[UnitTimeline], List[Any]]:
        """
        TODO： 应该 text在 audio 前和在 audio 后要考虑进去， 现在是只考虑 text在 audio 后
        基于 UnitTimeline 对象的 Unit_Duplex_Schema_V1 实现

        返回 UnitTimeline 对象列表，便于后续处理和时间信息提取

        Returns:
            Tuple[List[UnitTimeline], List[Any]]: (unit_timelines, all_text_events)
        """
        if not self.text_tracks_with_spk or self.duration <= 0:
            return [], []

        if self.debug:
            print(f"DEBUG: 开始构建基于UnitTimeline的Unit Duplex Raw MSG")
            print(f"  - self.duration: {self.duration}秒")
            print(f"  - unit_duration: {unit_duration}秒")
            print(f"  - audio_fps: {audio_fps}")

        # Whisper 的旧时间轴按 100ms 量化；Huanyu 的 960ms unit 不能再把
        # 0.96 截成 0.9，否则每个完整 unit 会少掉一段实际音频。
        if abs(float(unit_duration) - 1.0) < 1e-6 and abs(float(audio_token_rate) - 10.0) < 1e-6:
            self.duration = math.floor(self.duration * 10) / 10
        num_units = int(math.ceil(self.duration / unit_duration))
        if self.debug:
            print(f"  - 计算得到units数量: {num_units}")
        
        # 2. 如果有多条text_tracks_with_spk，进行字符级处理
        if len(self.text_tracks_with_spk) > 1:
            self._process_multi_speaker_char_level(user_speaker_keywords)
        
        # 3. 提取所有细粒度的文本时间事件
        all_text_events_before_filter = []
        for spk_track in self.text_tracks_with_spk:
            speaker_id = str(spk_track.speaker_id).lower()
            is_user = any(
                keyword in speaker_id for keyword in user_speaker_keywords)
            speaker_label = 'user' if is_user else 'assistant'
            
            for text_content in spk_track.text_with_time_list:
                if getattr(text_content, 'asr_drop', False):
                    continue

                for i, text_with_time in enumerate(text_content.text_with_time):
                    # if getattr(text_with_time, 'is_dropped', False):
                    #     continue
                    
                    # 对于AI speaker，跳过第一个字如果以句号、问号、感叹号结束
                    # hard code
                    if (speaker_label == 'assistant' and i == 0 and 
                        text_with_time.suffix_punc in ['.', '!', '?', '。', '！', '？']):
                        if self.debug:
                            print(f"    跳过AI speaker首个字带结束标点: '{text_with_time.get_text()}'")
                        continue
                    
                    # 优先使用floor，但避免时间冲突
                    start_floor = math.floor(text_with_time.start * 10) / 10
                    end_floor = math.floor(text_with_time.end * 10) / 10
                    
                    # 检查是否需要使用ceil来避免时间冲突
                    if (all_text_events_before_filter and 
                        start_floor <= all_text_events_before_filter[-1]['start']):
                        start = math.ceil(text_with_time.start * 10) / 10
                        if self.debug:
                            print(f"    使用ceil避免时间冲突: {start_floor} -> {start}")
                    else:
                        start = start_floor
                    
                    end = end_floor
                    if end > self.duration:
                        end = self.duration
                    if text_with_time.text.strip():
                        all_text_events_before_filter.append({
                            'time': start if relative_time_mode == "start_time" else end,
                            'text': text_with_time.get_text(),
                            'speaker': speaker_label,
                            'is_user': is_user,
                            'duration': end - start,
                            'start': start,
                            'end': end,
                            'raw_start': text_with_time.start,
                            'raw_end': text_with_time.end
                        })

        if self.debug:
            print(f"  - 提取到文本事件: {len(all_text_events_before_filter)}个")
        
        # 2.5. 根据 drop_user_text 参数过滤用户文本
        if drop_user_text:
            all_text_events = [event for event in all_text_events_before_filter if not event['is_user']]
            if self.debug:
                print(f"  - 过滤用户文本后: {len(all_text_events)}个")
        else:
            all_text_events = all_text_events_before_filter
        
        # 3. 创建UnitTimeline对象列表
        unit_timelines = []

        for unit_idx in range(num_units):
            unit_start = unit_idx * unit_duration
            unit_end = (unit_idx + 1) * unit_duration
            actual_unit_duration = min(
                unit_duration, self.duration - unit_start)

            if self.debug:
                print(
                    f"\n  构建Unit {unit_idx+1}: {unit_start:.1f}s - {min(unit_end, self.duration):.1f}s")

            timeline = UnitTimeline(
                unit_idx, unit_start, unit_start + actual_unit_duration)

            # 添加image placeholder
            if video_fps > 0 and self.raw_frame is not None:
                timeline.add_image(
                    time=0.0,
                    duration=actual_unit_duration,
                    vision_token_rate=video_fps,
                )

            # 添加 audio placeholders。旧 Whisper 路径每个 100ms 格固定 1 token；
            # Huanyu 是 12 token / 0.96s，不能对每格执行 int(12.5*0.1)，
            # 否则会退化成 10 token/s。按 unit 内累计边界分配 token，保证
            # 每个完整 0.96s unit 恰好生成 12 个 <audio>。
            huanyu_timeline = (
                abs(float(unit_duration) - 1.0) >= 1e-6
                or abs(float(audio_token_rate) - 10.0) >= 1e-6
            )
            if actual_unit_duration <= 0:
                actual_audio_count = 0
            elif huanyu_timeline:
                # unit_duration=0.96 and audio_fps=1 must still emit one
                # event; floor(0.96) silently drops the complete unit.
                actual_audio_count = max(
                    1, math.ceil(actual_unit_duration * audio_fps)
                )
            else:
                actual_audio_count = math.floor(actual_unit_duration * audio_fps)
            audio_interval = 1.0 / audio_fps
            # Huanyu waveforms pad the final unit to unit_duration, so its
            # timeline must reserve the same full-unit audio token budget.
            unit_audio_tokens = (
                int(round(unit_duration * float(audio_token_rate)))
                if huanyu_timeline else None
            )
            for audio_idx in range(actual_audio_count):
                audio_time = audio_idx * audio_interval
                if audio_time < actual_unit_duration:
                    event_duration = min(
                        audio_interval, actual_unit_duration - audio_time
                    )
                    token_count = None
                    if unit_audio_tokens is not None and actual_audio_count > 0:
                        token_count = (
                            int(round(unit_audio_tokens * (audio_idx + 1) / actual_audio_count))
                            - int(round(unit_audio_tokens * audio_idx / actual_audio_count))
                        )
                    timeline.add_audio(
                        time=audio_time,
                        duration=event_duration,
                        audio_token_rate=audio_token_rate,
                        token_count=token_count,
                    )

            # 添加文本事件
            if right_closed:
                unit_text_events = [
                    event for event in all_text_events
                    if unit_start < event['time'] <= min(unit_end, self.duration)
                ]
            else:
                unit_text_events = [
                    event for event in all_text_events
                    if unit_start <= event['time'] < min(unit_end, self.duration)
                ]

            for text_event in unit_text_events:
                if relative_time_mode == "start_time":
                    relative_time = text_event['time'] - unit_start
                elif relative_time_mode == "end_time":
                    relative_time = text_event['end'] - unit_start
                else:
                    raise ValueError(f"Invalid relative_time_mode: {relative_time_mode}")
                
                timeline.add_text(
                    time=relative_time,
                    text=text_event['text'],
                    speaker=text_event['speaker'],
                    duration=text_event['duration'],
                    start=text_event['start'],
                    end=text_event['end'],
                    raw_start=text_event['raw_start'],
                    raw_end=text_event['raw_end']
                )

            unit_timelines.append(timeline)

        if self.debug:
            print(f"\n  创建了 {len(unit_timelines)} 个UnitTimeline对象")

        return unit_timelines, all_text_events

    def _process_multi_speaker_char_level(self, user_speaker_keywords: List[str]):
        """
        处理多说话人的字符级标注：
        1. 铺平所有字符级标注并按时间排序
        2. 处理相邻重复字符，保留时长最长的
        3. 重新组织回text_tracks_with_spk格式
        """
        if self.debug:
            print(f"  - 开始字符级多说话人处理")
        
        # 1. 铺平所有字符级标注
        all_chars = []
        for spk_track in self.text_tracks_with_spk:
            speaker_id = str(spk_track.speaker_id).lower()
            is_user = any(keyword in speaker_id for keyword in user_speaker_keywords)
            speaker_label = 'user' if is_user else 'assistant'
            
            for text_content in spk_track.text_with_time_list:
                if getattr(text_content, 'asr_drop', False):
                    continue
                    
                for text_with_time in text_content.text_with_time:
                    all_chars.append({
                        'text_with_time': text_with_time,
                        'speaker_id': spk_track.speaker_id,
                        'speaker_label': speaker_label,
                        'is_user': is_user,
                        'text_content_parent': text_content  # 保留父引用
                    })
        
        all_chars.sort(key=lambda x: x['text_with_time'].start)
        
        filtered_chars = []
        i = 0
        while i < len(all_chars):
            current_char = all_chars[i]
            current_text = current_char['text_with_time'].text.strip()
            
            duplicates = [current_char]
            j = i + 1
            while (j < len(all_chars) and 
                   all_chars[j]['text_with_time'].text.strip() == current_text and
                   current_text and  # 非空字符
                   all_chars[j]['speaker_label'] != current_char['speaker_label']):
                duplicates.append(all_chars[j])
                j += 1
            
            if len(duplicates) > 1:
                selected_char = max(duplicates, key=lambda x: x['text_with_time'].end - x['text_with_time'].start)
                filtered_chars.append(selected_char)
                if self.debug:
                    print(f"      重复字符 '{current_text}': 保留 {selected_char['speaker_label']}")
            else:
                filtered_chars.append(current_char)
            
            i = j
        
        if self.debug:
            print(f"    - 过滤后剩余 {len(filtered_chars)} 个字符")
        
        speaker_chars = defaultdict(list)
        for char_info in filtered_chars:
            speaker_id = char_info['speaker_id']
            speaker_chars[speaker_id].append(char_info)
        
        new_text_tracks = []
        for speaker_id, chars in speaker_chars.items():
            chars.sort(key=lambda x: x['text_with_time'].start)
            
            if chars:
                text_with_time_list = [char_info['text_with_time'] for char_info in chars]
                
                full_text = ''.join([twt.get_text() for twt in text_with_time_list])
                
                text_content = TextWithTimeContent(
                    type='text_with_time',
                    text=full_text,
                    text_with_time=text_with_time_list
                )
                
                new_track = TextWithTimeContentWithSpk(
                    type='text_with_time_with_spk',
                    text_with_time_list=[text_content],
                    speaker_id=speaker_id
                )
                new_text_tracks.append(new_track)
        
        self.text_tracks_with_spk = new_text_tracks
        
        if self.debug:
            print(f"    - 重建了 {len(new_text_tracks)} 个说话人的文本轨道")

    def timelines_to_string(self, timelines: List[UnitTimeline]) -> str:
        """将UnitTimeline对象列表转换为字符串，动态添加BOS/EOS标记并合并相邻AI文本"""
        if not timelines:
            return ""

        initial_parts = []
        for timeline in timelines:
            timeline_str = timeline.to_string()

            initial_parts.append(timeline_str)

        initial_string = ''.join(initial_parts)

        processed_string = self._add_bos_eos_based_on_tokens(initial_string)

        return processed_string

    def timelines_to_string_duplex(self, timelines: List[UnitTimeline]) -> str:
        """将UnitTimeline对象列表转换为字符串，动态添加BOS/EOS标记并合并相邻AI文本"""
        if not timelines:
            return ""

        # 第一步：生成基本字符串（每个timeline独立处理BOS/EOS）
        initial_parts = []
        for timeline in timelines:
            # 对于纯audio或纯text的timeline，直接使用基本字符串
            timeline_str = timeline.to_string()

            initial_parts.append(timeline_str)

        initial_string = ''.join(initial_parts)

        return initial_string

    def _add_bos_eos_based_on_tokens(self, text: str) -> str:
        """基于token分析添加BOS/EOS，模拟原始方法的逻辑"""
        import re

        if self.debug:
            print(f"\n    执行基于token的BOS/EOS插入")

        # 创建token序列
        tokens = []
        current_pos = 0

        patterns = [
            (r'<unit>', 'unit_start'),
            (r'</unit>', 'unit_end'),
            (r'<image>', 'image'),
            (r'<user_audio>', 'user_audio'),
            (r'<ai_audio>', 'ai_audio'),
            (r'<audio>', 'audio'),
            (r'<text speaker=\'assistant\'[^>]*>[^<]+</text>', 'ai_text'),
            (r'<text speaker=\'user\'[^>]*>[^<]+</text>', 'user_text'),
            (r'<bos>', 'bos'),
            (r'<eos>', 'eos'),
        ]

        while current_pos < len(text):
            matched = False
            for pattern, token_type in patterns:
                match = re.match(pattern, text[current_pos:])
                if match:
                    tokens.append({
                        'type': token_type,
                        'start': current_pos,
                        'end': current_pos + match.end(),
                        'content': match.group()
                    })
                    current_pos += match.end()
                    matched = True
                    break

            if not matched:
                current_pos += 1

        # 分析转换模式并插入BOS/EOS
        insertions = []

        for i in range(len(tokens) - 1):
            current_token = tokens[i]
            next_idx = i + 1
            next_token = tokens[next_idx]
            while (next_token['type'] == 'unit_start' or next_token['type'] == 'unit_end' or next_token['type'] == 'image') and next_idx < len(tokens) - 1:
                next_idx += 1
                next_token = tokens[next_idx]

            # user_audio到ai_text的转换 → 插入BOS
            if current_token['type'] == 'user_audio' and next_token['type'] == 'ai_text':
                insertions.append({
                    'position': current_token['end'],
                    'content': '<bos>',
                    'type': 'bos'
                })
                if self.debug:
                    print(f"      插入BOS: user_audio → ai_text")
            # ai_text到user_audio的转换 → 插入EOS
            elif current_token['type'] == 'ai_text' and next_token['type'] == 'user_audio':
                insertions.append({
                    'position': current_token['end'],
                    'content': '<eos>',
                    'type': 'eos'
                })
                if self.debug:
                    print(f"      插入EOS: ai_text → user_audio")

        # 检查最后一个token
        if tokens and tokens[-2]['type'] == 'ai_text':
            insertions.append({
                'position': tokens[-2]['end'],
                'content': '<eos>',
                'type': 'eos'
            })
            if self.debug:
                print(f"      插入EOS: 最后的ai_text")

        # 按位置倒序插入
        insertions.sort(key=lambda x: x['position'], reverse=True)

        processed_text = text
        for insertion in insertions:
            pos = insertion['position']
            content = insertion['content']
            processed_text = processed_text[:pos] + \
                content + processed_text[pos:]

        if self.debug:
            print(f"    插入了 {len(insertions)} 个BOS/EOS标记")

        return processed_text

    def extract_input_media_timeline_info(self,
                                          processed_timelines: List[UnitTimeline]):
        pass

    def truncate_to_duration(self, target_duration: float) -> 'MultiTracksRawConv':
        """根据目标时长截断MultiTracksRawConv对象的所有轨道
        
        Args:
            target_duration: 目标时长（秒）
            
        Returns:
            截断后的新MultiTracksRawConv对象
        """
        if target_duration >= self.duration:
            # 如果目标时长大于等于当前时长，直接返回副本
            return self.model_copy(deep=True)
        
        # 1. 截断文本轨道
        truncated_text_tracks = []
        for track in self.text_tracks_with_spk:
            truncated_text_contents = []
            for text_content in track.text_with_time_list:
                # 过滤ASR drop的内容
                if getattr(text_content, 'asr_drop', False):
                    continue
                
                # 截断文本时间戳
                truncated_text_with_time = []
                for twt in text_content.text_with_time:
                    if twt.start >= target_duration:
                        break
                    if twt.end > target_duration:
                        # 如果结束时间超过目标时长，调整结束时间
                        truncated_twt = twt.model_copy()
                        truncated_twt.end = target_duration
                        truncated_text_with_time.append(truncated_twt)
                        break
                    else:
                        truncated_text_with_time.append(twt)
                
                if truncated_text_with_time:
                    # 重新构建文本内容
                    truncated_text = ''.join([twt.get_text() for twt in truncated_text_with_time])
                    truncated_content = TextWithTimeContent(
                        type='text_with_time',
                        text=truncated_text,
                        text_with_time=truncated_text_with_time,
                        avg_asr_loss=text_content.avg_asr_loss,
                        asr_drop=text_content.asr_drop,
                        asr_drop_reason=text_content.asr_drop_reason
                    )
                    truncated_text_contents.append(truncated_content)
            
            if truncated_text_contents:
                truncated_track = TextWithTimeContentWithSpk(
                    type='text_with_time_with_spk',
                    text_with_time_list=truncated_text_contents,
                    speaker_id=track.speaker_id
                )
                truncated_text_tracks.append(truncated_track)
        
        # 2. 截断音频轨道
        truncated_vocal_tracks = []
        if self.vocal_tracks_with_spk:
            for vocal_track in self.vocal_tracks_with_spk:
                if vocal_track.audio_buffer:
                    truncated_audio = self._truncate_audio(vocal_track.audio_buffer, target_duration)
                    if truncated_audio:
                        truncated_vocal_track = AudioContentWithSpk(
                            type='audio_with_spk',
                            audio_buffer=truncated_audio,
                            speaker_id=vocal_track.speaker_id
                        )
                        truncated_vocal_tracks.append(truncated_vocal_track)
        
        # 3. 截断原始音频
        truncated_raw_audio = None
        if self.raw_audio and self.raw_audio.audio_buffer:
            truncated_raw_audio_buffer = self._truncate_audio(self.raw_audio.audio_buffer, target_duration)
            if truncated_raw_audio_buffer:
                truncated_raw_audio = AudioContent(
                    type='audio',
                    audio_buffer=truncated_raw_audio_buffer
                )
        
        # 4. 截断背景音频
        truncated_bgm_audio = None
        if self.bgm_audio and self.bgm_audio.audio_buffer:
            truncated_bgm_audio_buffer = self._truncate_audio(self.bgm_audio.audio_buffer, target_duration)
            if truncated_bgm_audio_buffer:
                truncated_bgm_audio = AudioContent(
                    type='audio',
                    audio_buffer=truncated_bgm_audio_buffer
                )
        
        # 5. 截断视频帧
        truncated_raw_frame = None
        if self.raw_frame:
            truncated_raw_frame = self._truncate_frames(self.raw_frame, target_duration)
        
        # 6. 截断参考音频
        truncated_ref_audio_list = None
        if self.ref_audio_list:
            truncated_ref_audio_list = []
            for ref_audio in self.ref_audio_list:
                if ref_audio.audio_buffer:
                    truncated_ref_audio_buffer = self._truncate_audio(ref_audio.audio_buffer, target_duration)
                    if truncated_ref_audio_buffer:
                        truncated_ref_audio = AudioContentWithSpk(
                            type='audio_with_spk',
                            audio_buffer=truncated_ref_audio_buffer,
                            speaker_id=ref_audio.speaker_id
                        )
                        truncated_ref_audio_list.append(truncated_ref_audio)
        
        # 7. 截断参考帧
        truncated_ref_frame = None
        if self.ref_frame:
            truncated_ref_frame = self._truncate_frames(self.ref_frame, target_duration)
        
        # 创建新的MultiTracksRawConv对象
        return MultiTracksRawConv(
            text_tracks_with_spk=truncated_text_tracks,
            vocal_tracks_with_spk=truncated_vocal_tracks,
            raw_audio=truncated_raw_audio,
            bgm_audio=truncated_bgm_audio,
            raw_frame=truncated_raw_frame,
            has_video=self.has_video,
            has_audio=self.has_audio,
            has_multi_speakers=self.has_multi_speakers,
            video_path=self.video_path,
            start_time=self.start_time,
            end_time=self.start_time + target_duration,
            duration=target_duration,
            raw_video_fps=self.raw_video_fps,
            ai_speaker_id=self.ai_speaker_id,
            ref_audio_list=truncated_ref_audio_list,
            ref_frame=truncated_ref_frame,
            prefix_query=self.prefix_query,
            debug=self.debug,
            unit_idx=self.unit_idx
        )
    
    def _truncate_audio(self, audio_buffer: Union[bytes, AudioSegment], target_duration: float) -> Optional[Union[bytes, AudioSegment]]:
        """截断音频到指定时长
        
        Args:
            audio_buffer: 音频数据
            target_duration: 目标时长（秒）
            
        Returns:
            截断后的音频数据
        """
        try:
            if isinstance(audio_buffer, bytes):
                from modelbest_audio_dataset.utils.audio import slice_audio_bytes
                return slice_audio_bytes(audio_buffer, start_second=0, end_second=target_duration)
            elif isinstance(audio_buffer, AudioSegment):
                target_duration_ms = int(target_duration * 1000)
                if len(audio_buffer) > target_duration_ms:
                    return audio_buffer[:target_duration_ms]
                else:
                    return audio_buffer
            else:
                print(f"警告：不支持的音频格式: {type(audio_buffer)}")
                return None
        except Exception as e:
            print(f"音频截断失败: {e}")
            return None
    
    def _truncate_frames(self, frames: Union[FrameContent, List[Any]], target_duration: float) -> Optional[Union[FrameContent, List[Any]]]:
        """截断视频帧到指定时长
        
        Args:
            frames: 视频帧数据
            target_duration: 目标时长（秒）
            
        Returns:
            截断后的视频帧数据
        """
        try:
            if isinstance(frames, FrameContent):
                frame_list = frames.frame_list
            else:
                frame_list = frames
            
            if not frame_list:
                return frames
            
            # 计算目标帧数
            target_frame_count = int(target_duration * self.raw_video_fps)
            
            if len(frame_list) > target_frame_count:
                truncated_frame_list = frame_list[:target_frame_count]
            else:
                truncated_frame_list = frame_list
            
            if isinstance(frames, FrameContent):
                return FrameContent(type='frame_list', frame_list=truncated_frame_list)
            else:
                return truncated_frame_list
        except Exception as e:
            print(f"视频帧截断失败: {e}")
            return frames

    def find_clean_audio_segments(self, min_duration: float = 10.0, max_duration: float = 15.0, max_overlap: float = 1.0) -> List[AudioContentWithSpk]:
        """
        为每个说话人找到最纯净的音频片段。
        要求：
        1. 片段长度在10-15秒之间（可以是多个片段组合）
        2. 没有被ASR drop
        3. 与其他说话人的重叠时间不超过1秒

        Args:
            min_duration: 最小片段时长（秒）
            max_duration: 最大片段时长（秒）
            max_overlap: 允许的最大重叠时间（秒）

        Returns:
            List[AudioContentWithSpk]: 每个说话人的纯净音频片段列表
        """
        if not self.raw_audio or not self.raw_audio.audio_buffer:
            return []

        clean_segments = []

        # 1. 首先找出所有说话人的时间范围
        speaker_ranges = {}  # speaker_id -> List[(start, end)]
        for track in self.text_tracks_with_spk:
            speaker_id = track.speaker_id
            if speaker_id not in speaker_ranges:
                speaker_ranges[speaker_id] = []

            for text_content in track.text_with_time_list:
                # 跳过被ASR drop的内容
                if getattr(text_content, 'asr_drop', False):
                    continue

                # 获取有效的时间段（没有被CTC drop的片段）
                valid_segments = [seg for seg in text_content.text_with_time
                                  if not getattr(seg, 'is_dropped', False)]

                if valid_segments:
                    start_time = min(seg.start for seg in valid_segments)
                    end_time = max(seg.end for seg in valid_segments)
                    speaker_ranges[speaker_id].append((start_time, end_time))

        # 2. 对每个说话人，找到合适的片段组合
        for speaker_id, ranges in speaker_ranges.items():
            if not ranges:
                continue

            # 合并重叠的时间段
            ranges.sort(key=lambda x: x[0])
            merged_ranges = []
            current_start, current_end = ranges[0]

            for start, end in ranges[1:]:
                if start <= current_end:  # 有重叠
                    current_end = max(current_end, end)
                else:
                    merged_ranges.append((current_start, current_end))
                    current_start, current_end = start, end
            merged_ranges.append((current_start, current_end))

            # 3. 尝试找到合适的片段组合
            selected_ranges = []
            total_duration = 0.0

            # 首先尝试找到单个长片段
            longest_range = max(merged_ranges, key=lambda x: x[1] - x[0])
            if longest_range[1] - longest_range[0] >= min_duration:
                # 如果最长片段超过min_duration，随机截取一段
                start_time, end_time = longest_range
                if end_time - start_time > max_duration:
                    max_start = end_time - max_duration
                    start_time = start_time + \
                        (max_start - start_time) * random.random()
                    end_time = start_time + max_duration
                selected_ranges = [(start_time, end_time)]
                total_duration = end_time - start_time
            else:
                # 如果最长片段不够长，尝试组合多个片段
                # 按长度排序，优先选择较长的片段
                sorted_ranges = sorted(
                    merged_ranges, key=lambda x: x[1] - x[0], reverse=True)

                for start, end in sorted_ranges:
                    # 检查这个片段与其他已选片段的重叠情况
                    segment_overlap = 0.0
                    for sel_start, sel_end in selected_ranges:
                        overlap_start = max(start, sel_start)
                        overlap_end = min(end, sel_end)
                        if overlap_end > overlap_start:
                            segment_overlap += overlap_end - overlap_start

                    # 如果重叠时间在允许范围内，添加这个片段
                    if segment_overlap <= max_overlap:

                        selected_ranges.append((start, end))
                        total_duration += (end - start) - segment_overlap

                        # 如果总时长已经足够，停止添加
                        if total_duration >= min_duration:
                            break

            # 4. 如果找到了合适的片段组合，提取音频
            if selected_ranges and total_duration >= min_duration:
                try:

                    # 加载完整音频
                    if isinstance(self.raw_audio.audio_buffer, bytes):
                        audio = AudioSegment.from_file(io.BytesIO(
                            self.raw_audio.audio_buffer), format="wav")
                    elif isinstance(self.raw_audio.audio_buffer, AudioSegment):
                        audio = self.raw_audio.audio_buffer
                    else:
                        raise ValueError(
                            f"raw_audio.audio_buffer 类型不正确: {type(self.raw_audio.audio_buffer)}")

                    # 合并所有选中的片段
                    combined_segment = AudioSegment.empty()
                    for start, end in selected_ranges:
                        # 前后各向内缩进0.1秒并取整
                        start_adjusted = math.ceil(
                            (start + 0.1) * 10) / 10  # 向上取整到0.1秒
                        end_adjusted = math.floor(
                            (end - 0.1) * 10) / 10     # 向下取整到0.1秒

                        # 确保调整后的时间有效
                        if end_adjusted > start_adjusted:
                            start_ms = int(start_adjusted * 1000)
                            end_ms = int(end_adjusted * 1000)
                            end_ms = min(end_ms, len(audio))

                            if start_ms < len(audio) and end_ms > start_ms:
                                segment = audio[start_ms:end_ms]
                                combined_segment += segment

                    # 如果总时长超过max_duration，随机截取一段
                    if len(combined_segment) > max_duration * 1000:
                        max_start = len(combined_segment) - max_duration * 1000
                        start_ms = int(random.random() * max_start)
                        combined_segment = combined_segment[start_ms:start_ms + int(
                            max_duration * 1000)]

                    # 转换为字节
                    buffer = io.BytesIO()
                    combined_segment.export(buffer, format="wav")
                    audio_bytes = buffer.getvalue()

                    # 创建AudioContentWithSpk对象
                    clean_segments.append(AudioContentWithSpk(
                        type='audio_with_spk',
                        audio_buffer=audio_bytes,
                        speaker_id=speaker_id
                    ))

                    if self.debug:
                        print(f"找到说话人 {speaker_id} 的音频片段:")
                        print(f"  使用 {len(selected_ranges)} 个片段组合")
                        print(f"  总时长: {len(combined_segment)/1000:.2f}s")
                        for i, (start, end) in enumerate(selected_ranges):
                            print(
                                f"  片段{i+1}: {start:.2f}s - {end:.2f}s (时长: {end-start:.2f}s)")

                except Exception as e:
                    if self.debug:
                        print(f"提取音频片段失败: {e}")
            else:
                if self.debug:
                    print(f"没有找到说话人 {speaker_id} 的纯净音频片段")

        return clean_segments

    def save(self, save_dir: str, save_name: str):
        """
        保存 MultiTracksRawConv 到指定目录。
        会保存JSON数据和各音频轨道。

        Args:
            save_dir: 保存目录路径
            save_name: 保存文件名前缀
        """
        save_dir_path = Path(save_dir)
        os.makedirs(save_dir_path, exist_ok=True)

        # 保存简化的JSON表示
        json_save_path = save_dir_path / f"{save_name}.json"
        with open(json_save_path, "w", encoding="utf-8") as f:
            f.write(repr(self))

        # 保存各说话人的音频轨道（截取 start_time 到 end_time）
        if self.vocal_tracks_with_spk:
            for i, vocal_track in enumerate(self.vocal_tracks_with_spk):
                speaker_id = vocal_track.speaker_id
                # 处理音频数据并截取指定时间段
                audio_bytes = self._convert_audio_to_bytes(
                    vocal_track.audio_buffer)
                if audio_bytes:
                    # 如果有有效的时间范围，则截取音频
                    if self.end_time > self.start_time and self.end_time > 0:
                        try:
                            audio_bytes = slice_audio_bytes(
                                audio_bytes, self.start_time, self.end_time)
                        except Exception as e:
                            print(f"警告：截取说话人 {speaker_id} 的音频失败: {e}")

                    audio_save_path = save_dir_path / \
                        f"{save_name}.vocal_{speaker_id}_{i}.mp3"
                    save_bytes_to_mp3(audio_bytes, str(audio_save_path))

        # 保存参考音频
        if self.ref_audio_list:
            for i, ref_audio in enumerate(self.ref_audio_list):
                speaker_id = ref_audio.speaker_id
                # 处理参考音频数据
                audio_bytes = self._convert_audio_to_bytes(
                    ref_audio.audio_buffer)
                if audio_bytes:
                    ref_audio_save_path = save_dir_path / \
                        f"{save_name}.ref_{speaker_id}_{i}.mp3"
                    save_bytes_to_mp3(audio_bytes, str(ref_audio_save_path))

        # 保存原始音频（截取 start_time 到 end_time）
        if self.raw_audio and self.raw_audio.audio_buffer:
            audio_bytes = self._convert_audio_to_bytes(
                self.raw_audio.audio_buffer)
            if audio_bytes:
                # 如果有有效的时间范围，则截取音频
                duration = self.end_time - self.start_time
                real_duration = get_audio_duration(audio_bytes)
                if abs(real_duration - duration) > 1:
                    print(f"WARNING: raw_audio duration mismatch: {real_duration} - {duration}")
                    if self.end_time > self.start_time and self.end_time > 0:
                        try:
                            audio_bytes = slice_audio_bytes(
                                audio_bytes, self.start_time, self.end_time)
                        except Exception as e:
                            print(f"警告：截取原始音频失败: {e}")

                raw_audio_save_path = save_dir_path / \
                    f"{save_name}.raw_audio.mp3"
                save_bytes_to_mp3(audio_bytes, str(raw_audio_save_path))

        # 保存BGM音频（截取 start_time 到 end_time）
        if self.bgm_audio and self.bgm_audio.audio_buffer:
            audio_bytes = self._convert_audio_to_bytes(
                self.bgm_audio.audio_buffer)
            if audio_bytes:
                # 如果有有效的时间范围，则截取音频
                if self.end_time > self.start_time and self.end_time > 0:
                    try:
                        audio_bytes = slice_audio_bytes(
                            audio_bytes, self.start_time, self.end_time)
                    except Exception as e:
                        print(f"警告：截取BGM音频失败: {e}")

                bgm_audio_save_path = save_dir_path / \
                    f"{save_name}.bgm_audio.mp3"
                save_bytes_to_mp3(audio_bytes, str(bgm_audio_save_path))

    def save_as_mp4(self, save_path: str, fps: int = 10, font_size: int = 24):
        import cv2, numpy as np, tempfile, subprocess
        from PIL import Image, ImageDraw, ImageFont
        from modelbest_audio_dataset.utils.audio import construct_audio_segment
        
        if not self.raw_frame:
            raise ValueError("raw_frame is None, cannot generate video")
        frames = self.raw_frame.frame_list if isinstance(self.raw_frame, FrameContent) else self.raw_frame
        if not frames:
            raise ValueError("frames list is empty, cannot generate video")
            
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_video_path = os.path.join(temp_dir, "temp_video.mp4")
            temp_audio_path = os.path.join(temp_dir, "temp_audio.wav")
            
            text_events = []
            for track in self.text_tracks_with_spk:
                for text_content in track.text_with_time_list:
                    if text_content.text_with_time:
                        # 有时间戳的文本，按时间戳处理
                        for twt in text_content.text_with_time:
                            if twt.text.strip():
                                text_events.append({'start': twt.start, 'end': twt.end, 'text': twt.text.strip(), 'speaker': track.speaker_id})
                    else:
                        # 没有时间戳的文本，显示1秒钟
                        if text_content.text.strip():
                            text_events.append({'start': 0.0, 'end': 1.0, 'text': text_content.text.strip(), 'speaker': track.speaker_id})
            text_events.sort(key=lambda x: x['start'])
            
            audio_data = None
            if self.vocal_tracks_with_spk:
                # 合并所有说话人的音频轨道
                combined_audio = None
                for vocal_track in self.vocal_tracks_with_spk:
                    if vocal_track.audio_buffer:
                        if isinstance(vocal_track.audio_buffer, bytes):
                            track_audio = construct_audio_segment(vocal_track.audio_buffer)
                        else:
                            track_audio = vocal_track.audio_buffer
                        
                        if combined_audio is None:
                            combined_audio = track_audio
                        else:
                            # 叠加音频轨道
                            combined_audio = combined_audio.overlay(track_audio)
                
                if combined_audio:
                    buffer = io.BytesIO()
                    combined_audio.export(buffer, format="wav")
                    audio_data = buffer.getvalue()
                    with open(temp_audio_path, 'wb') as f:
                        f.write(audio_data)
            
            total_frames = int(self.duration * fps)
            print(f"视频处理: 原始帧数={len(frames)}, 目标帧数={total_frames}, 时长={self.duration}s")
            if len(frames) < total_frames:
                frames.extend([frames[-1]] * (total_frames - len(frames)))
                print(f"扩展帧数到: {len(frames)}")
            elif len(frames) > total_frames:
                frames = frames[:total_frames]
                print(f"截断帧数到: {len(frames)}")
            
            first_frame_data = frames[0]
            # 处理opencv_extract_frames_fps返回的字典格式
            if isinstance(first_frame_data, dict) and 'frame' in first_frame_data:
                first_frame = first_frame_data['frame']
            else:
                first_frame = first_frame_data
            
            # 尝试解码base64
            first_frame = self._decode_frame_from_base64(first_frame)
            if first_frame is None:
                print("警告：无法解码第一帧，跳过视频处理")
                return
            
            if isinstance(first_frame, np.ndarray):
                height, width = first_frame.shape[:2]
            elif isinstance(first_frame, Image.Image):
                width, height = first_frame.size
            else:
                if hasattr(first_frame, 'size'):
                    width, height = first_frame.size
                else:
                    print(f"警告：无法确定帧大小，first_frame类型：{type(first_frame)}，跳过视频处理")
                    return
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))
            
            font = ImageFont.load_default()
            # 尝试加载更好的字体，优先中文字体
            font_paths = [
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # 中文字体
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",     # 中文字体粗体
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",         # 英文字体
                "/System/Library/Fonts/Arial.ttf"                          # macOS字体
            ]

            for font_path in font_paths:
                if os.path.exists(font_path):
                    try:
                        font = ImageFont.truetype(font_path, font_size)
                        print(f"成功加载字体: {font_path}")
                        break
                    except Exception as e:
                        print(f"加载字体失败 {font_path}: {e}")
                        continue
            
            for frame_idx in range(total_frames):
                current_time = frame_idx / fps
                frame_data = frames[frame_idx] if frame_idx < len(frames) else frames[-1]
                
                if isinstance(frame_data, dict) and 'frame' in frame_data:
                    frame = frame_data['frame']
                else:
                    frame = frame_data
                
                # 尝试解码base64
                frame = self._decode_frame_from_base64(frame)
                if frame is None:
                    print(f"警告：无法解码第{frame_idx}帧，跳过")
                    continue
                
                pil_image = None
                if isinstance(frame, Image.Image):
                    pil_image = frame
                elif isinstance(frame, np.ndarray):
                    if frame.dtype != np.uint8:
                        frame = (frame * 255).astype(np.uint8)
                    pil_image = Image.fromarray(frame)
                else:
                    try:
                        if hasattr(frame, 'convert'):
                            pil_image = frame.convert('RGB')
                        else:
                            frame_array = np.array(frame)
                            if frame_array.dtype == object or len(frame_array.shape) == 0:
                                print(f"警告：无效的帧数据类型: {type(frame)}，跳过")
                                continue
                            if frame_array.dtype != np.uint8:
                                frame_array = (frame_array * 255).astype(np.uint8)
                            pil_image = Image.fromarray(frame_array)
                    except Exception as e:
                        print(f"警告：无法转换帧到PIL Image，错误：{e}，跳过")
                        continue
                
                if pil_image is None:
                    print(f"警告：第{frame_idx}帧处理失败，跳过")
                    continue
                
                draw = ImageDraw.Draw(pil_image)
                current_texts = [e for e in text_events if e['start'] <= current_time <= e['end']]
                
                if current_texts:
                    y_offset = height - 100
                    for text_event in current_texts:
                        text = f"{text_event['speaker']}: {text_event['text']}"
                        bbox = draw.textbbox((0, 0), text, font=font)
                        text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
                        
                        bg_bbox = [(width - text_width) // 2 - 10, y_offset - text_height - 10, 
                                  (width - text_width) // 2 + text_width + 10, y_offset + 10]
                        overlay = Image.new('RGBA', pil_image.size, (0, 0, 0, 0))
                        ImageDraw.Draw(overlay).rectangle(bg_bbox, fill=(0, 0, 0, 128))
                        pil_image = Image.alpha_composite(pil_image.convert('RGBA'), overlay).convert('RGB')
                        
                        draw = ImageDraw.Draw(pil_image)
                        draw.text(((width - text_width) // 2, y_offset - text_height), text, font=font, fill='white')
                        y_offset -= text_height + 20
                
                out.write(cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR))
            
            out.release()
            
            if audio_data and os.path.exists(temp_audio_path):
                cmd = ['ffmpeg', '-y', '-i', temp_video_path, '-i', temp_audio_path, '-c:v', 'libx264', '-c:a', 'aac', '-shortest', save_path]
                result = subprocess.run(cmd, check=True, capture_output=True)
                print(f"MP4生成成功: {save_path}")
            else:
                print("无音频数据，保存纯视频")
                import shutil
                shutil.copy2(temp_video_path, save_path)

    def save_as_mkv(self, save_path: str, fps: int = 10,only_mkv: bool = False):
        """
        将数据保存为多轨道 MKV 文件。

        - 视频轨: 原始视频帧。
        - 音频轨 1: get_input_audio_wo_ai() 的结果 (无 AI 语音)。
        - 音频轨 2: 原始音频 (raw_audio)。
        - 字幕轨: 仅包含 AI 说话人的对话 (SRT 格式)。
        """
        import cv2
        import numpy as np
        import tempfile
        import subprocess
        import datetime
        from PIL import Image
        from pathlib import Path
        import shutil

        # 为验证文件设置输出路径
        output_path = Path(save_path)
        output_dir = output_path.parent
        base_name = output_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)

        def _seconds_to_srt_time_format(seconds: float) -> str:
            """将秒转换为 SRT 时间格式 HH:MM:SS,ms"""
            hours, remainder = divmod(seconds, 3600)
            minutes, remainder = divmod(remainder, 60)
            secs, millis = divmod(remainder, 1)
            return f"{int(hours):02}:{int(minutes):02}:{int(secs):02},{int(millis*1000):03}"

        with tempfile.TemporaryDirectory() as temp_dir:
            ffmpeg_inputs = []
            stream_maps = []
            file_counter = 0
            audio_stream_idx = 0  # 动态音频流索引

            # 1. 处理视频轨 (无字幕)
            if self.raw_frame:
                frames = self.raw_frame.frame_list if isinstance(self.raw_frame, FrameContent) else self.raw_frame
                if frames:
                    temp_video_path = os.path.join(temp_dir, "temp_video.mp4")
                    ffmpeg_inputs.extend(['-i', temp_video_path])
                    stream_maps.extend(['-map', f'{file_counter}:v:0', '-c:v', 'libx264'])
                    file_counter += 1

                    first_frame_data = frames[0]
                    if isinstance(first_frame_data, dict) and 'frame' in first_frame_data:
                        first_frame = first_frame_data['frame']
                    else:
                        first_frame = first_frame_data
                    
                    # 尝试解码base64
                    first_frame = self._decode_frame_from_base64(first_frame)
                    if first_frame is None:
                        print("警告：无法解码第一帧，跳过视频处理")
                        return
                    
                    if isinstance(first_frame, np.ndarray):
                        height, width = first_frame.shape[:2]
                    elif isinstance(first_frame, Image.Image):
                        width, height = first_frame.size
                    else:
                        if hasattr(first_frame, 'size'):
                            width, height = first_frame.size
                        else:
                            print(f"警告：无法确定帧大小，first_frame类型：{type(first_frame)}，跳过视频处理")
                            return

                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))
                    
                    total_frames = int(self.duration * fps)
                    for frame_idx in range(total_frames):
                        frame_data = frames[frame_idx] if frame_idx < len(frames) else frames[-1]
                        if isinstance(frame_data, dict) and 'frame' in frame_data:
                            frame = frame_data['frame']
                        else:
                            frame = frame_data
                        
                        # 尝试解码base64
                        frame = self._decode_frame_from_base64(frame)
                        if frame is None:
                            print(f"警告：无法解码第{frame_idx}帧，跳过")
                            continue
                        
                        pil_image = None
                        if isinstance(frame, Image.Image):
                            pil_image = frame
                        elif isinstance(frame, np.ndarray):
                            if frame.dtype != np.uint8:
                                frame = (frame * 255).astype(np.uint8)
                            pil_image = Image.fromarray(frame)
                        else:
                            try:
                                if hasattr(frame, 'convert'):
                                    pil_image = frame.convert('RGB')
                                else:
                                    frame_array = np.array(frame)
                                    if frame_array.dtype == object or len(frame_array.shape) == 0:
                                        print(f"警告：无效的帧数据类型: {type(frame)}，跳过")
                                        continue
                                    if frame_array.dtype != np.uint8:
                                        frame_array = (frame_array * 255).astype(np.uint8)
                                    pil_image = Image.fromarray(frame_array)
                            except Exception as e:
                                print(f"警告：无法转换帧到PIL Image，错误：{e}，跳过")
                                continue
                        
                        if pil_image is None:
                            print(f"警告：第{frame_idx}帧处理失败，跳过")
                            continue
                        
                        pil_image = pil_image.convert('RGB')
                        out.write(cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR))
                    out.release()
                    
                    # 保存验证视频文件
                    final_video_path = output_dir / f"{base_name}.video.mp4"
                    shutil.copy2(temp_video_path, final_video_path)
                    print(f"已保存验证视频: {final_video_path}")
            
            # 2. 处理音频轨
            # 音轨 1: Input Audio (No AI)
            try:
                if self.raw_audio is not None:
                    input_audio_wo_ai = self.get_input_audio_wo_ai()
                for track in self.vocal_tracks_with_spk:
                    if track.speaker_id == 'user' or track.speaker_id == 'USER':
                        input_audio_wo_ai = track
                        break
                if input_audio_wo_ai and input_audio_wo_ai.audio_buffer:
                    audio_bytes = self._convert_audio_to_bytes(input_audio_wo_ai.audio_buffer)
                    temp_audio1_path = os.path.join(temp_dir, "audio1.wav")
                    with open(temp_audio1_path, 'wb') as f:
                        f.write(audio_bytes)
                    
                    # 保存验证音频文件 (无AI)
                    final_audio1_path = output_dir / f"{base_name}.no_ai_audio.wav"
                    shutil.copy2(temp_audio1_path, final_audio1_path)
                    print(f"已保存验证音频 (无 AI): {final_audio1_path}")
                    
                    ffmpeg_inputs.extend(['-i', temp_audio1_path])
                    stream_maps.extend(['-map', f'{file_counter}:a:0', '-c:a', 'aac', f'-metadata:s:a:{audio_stream_idx}', 'title=Input (No AI)'])
                    file_counter += 1
                    audio_stream_idx += 1
            except Exception as e:
                print(f"处理音轨1 (no AI) 失败: {e}")

            # 音轨 2: Raw Audio
            if self.raw_audio and self.raw_audio.audio_buffer:
                audio_bytes = self._convert_audio_to_bytes(self.raw_audio.audio_buffer)
                temp_audio2_path = os.path.join(temp_dir, "audio2.wav")
                with open(temp_audio2_path, 'wb') as f:
                    f.write(audio_bytes)

                # 保存验证音频文件 (原始)
                final_audio2_path = output_dir / f"{base_name}.raw_audio.wav"
                shutil.copy2(temp_audio2_path, final_audio2_path)
                print(f"已保存验证音频 (原始): {final_audio2_path}")

                ffmpeg_inputs.extend(['-i', temp_audio2_path])
                stream_maps.extend(['-map', f'{file_counter}:a:0', '-c:a', 'aac', f'-metadata:s:a:{audio_stream_idx}', 'title=Raw Audio'])
                file_counter += 1
                audio_stream_idx += 1
            
            # 3. 处理字幕轨 (AI Speaker)
            ai_texts = []
            for track in self.text_tracks_with_spk:
                if str(track.speaker_id).lower() == str(self.ai_speaker_id).lower() or str(track.speaker_id).lower() == 'ai':
                    for text_content in track.text_with_time_list:
                        if text_content.text_with_time:
                            start_time = text_content.text_with_time[0].start
                            end_time = text_content.text_with_time[-1].end
                            text = text_content.text
                            if text.strip():
                                ai_texts.append({'start': start_time, 'end': end_time, 'text': text})
            
            if ai_texts:
                temp_srt_path = os.path.join(temp_dir, "subs.srt")
                with open(temp_srt_path, 'w', encoding='utf-8') as f:
                    for i, sub in enumerate(ai_texts):
                        f.write(f"{i+1}\n")
                        f.write(f"{_seconds_to_srt_time_format(sub['start'])} --> {_seconds_to_srt_time_format(sub['end'])}\n")
                        f.write(f"{sub['text']}\n\n")

                # 保存验证字幕文件
                final_srt_path = output_dir / f"{base_name}.ai_subs.srt"
                shutil.copy2(temp_srt_path, final_srt_path)
                print(f"已保存验证字幕: {final_srt_path}")
                
                ffmpeg_inputs.extend(['-i', temp_srt_path])
                stream_maps.extend(['-map', f'{file_counter}:s:0', '-c:s', 'copy', '-metadata:s:s:0', 'language=eng', '-metadata:s:s:0', 'title=AI Speaker'])
                file_counter += 1

            # 4. 执行 ffmpeg 命令
            if not ffmpeg_inputs:
                print("无有效输入，无法生成 MKV 文件。")
                return

            cmd = ['ffmpeg', '-y', *ffmpeg_inputs, *stream_maps, save_path]
            try:
                print(f"执行 FFmpeg 命令: {' '.join(cmd)}")
                result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                print(f"MKV 文件生成成功: {save_path}")
            except subprocess.CalledProcessError as e:
                print(f"FFmpeg 执行失败，返回码: {e.returncode}")
                print(f"FFmpeg stdout:\n{e.stdout}")
                print(f"FFmpeg stderr:\n{e.stderr}")

            if only_mkv:
                # 把所有都删了，除了 mkv
                for file in os.listdir(output_dir):
                    if not file.endswith(".mkv"):
                        os.remove(os.path.join(output_dir, file))

    def _convert_audio_to_bytes(self, audio_buffer: Union[bytes, AudioSegment]) -> Optional[bytes]:
        """
        将音频数据转换为bytes格式。

        Args:
            audio_buffer: 音频数据，可以是bytes或AudioSegment

        Returns:
            Optional[bytes]: 转换后的字节数据，转换失败时返回None
        """
        try:
            if isinstance(audio_buffer, bytes):
                return audio_buffer
            elif isinstance(audio_buffer, AudioSegment):
                # 将AudioSegment转换为bytes
                buffer = io.BytesIO()
                audio_buffer.export(buffer, format="wav")
                return buffer.getvalue()
            else:
                print(f"警告：不支持的音频格式: {type(audio_buffer)}")
                return None
        except Exception as e:
            print(f"音频转换失败: {e}")
            return None

    def to_conv_turn_unit(self, ai_speaker_id: str) -> 'MMConvTurnTrainUnit':
        """
        将 MultiTracksRawConv 转换为 MMConvTurnTrainUnit。
        该方法以AI的发言时间点作为分割标准来构建对话轮次。

        1. 找到AI的文本轨道，将其发言时间段作为"锚点"。
        2. 在AI发言间隙的时间段被定义为"用户轮次"。
        3. 每个轮次都包含对应的音视频切片。
        4. 只有AI轮次包含文本内容（TextContent），用户轮次不含文本。

        Args:
            ai_speaker_id: 指定扮演 AI 角色的说话人 ID。

        Returns:
            一个 MMConvTurnTrainUnit 实例。
        """
        ai_segments = []
        self.raw_frame = self.get_input_frame(target_fps=1)
        for track in self.text_tracks_with_spk:
            if str(track.speaker_id) == str(ai_speaker_id) or str(track.speaker_id).lower() == "ai":
                for text_content in track.text_with_time_list:
                    if getattr(text_content, 'asr_drop', False) or not text_content.text.strip():
                        continue
                    
                    # 检查 text_with_time 是否为空
                    if text_content.text_with_time and len(text_content.text_with_time) > 0:
                        start_time = round(text_content.text_with_time[0].start, 1)
                        end_time = round(text_content.text_with_time[-1].end, 1)
                    else:
                        # 如果时间戳信息缺失，跳过这个文本内容或使用默认值
                        print(f"警告：文本内容缺少时间戳信息: '{text_content.text}'")
                        continue  # 跳过这个text_content，继续处理下一个

                    if end_time <= start_time:
                        if text_content.end_time > text_content.start_time:
                            end_time = start_time + 0.1
                        else:
                            continue

                    ai_segments.append({
                        'start': start_time,
                        'end': end_time,
                        'text': text_content.text
                    })
        if len(ai_segments) == 0:
            return None
        # 按开始时间排序AI片段
        ai_segments.sort(key=itemgetter('start'))

        ai_audio_buffer = None
        user_audio_buffer = None
        if self.vocal_tracks_with_spk:
            user_tracks = []
            for track in self.vocal_tracks_with_spk:
                is_ai = str(track.speaker_id) == str(ai_speaker_id) or str(track.speaker_id).lower() == "ai"
                if is_ai:
                    ai_audio_buffer = track.audio_buffer
                else:
                    user_audio_buffer = track.audio_buffer


        conversations = []
        last_end_time = 0.0
        system_prompt = "You are a helpful assistant. You can accept video, audio and text input and output voice and text."
        conv = MMConvChatItem(role='system', start=0.0, end=0.0, content=[TextContent(type='text', text=system_prompt)])
        conversations.append(conv)
        for segment in ai_segments:
            ai_start = round(segment['start'], 1)
            ai_end = round(segment['end'], 1)
            ai_text = segment['text']

            # 1. 创建用户轮次 (在AI说话之前)
            if ai_start > last_end_time:
                # 确保时间段有效
                user_turn_start = last_end_time
                user_turn_end = ai_start
                if user_turn_end > user_turn_start:
                    conversations.append(self._create_turn_chat_item(
                        role='user',
                        start_time=user_turn_start,
                        end_time=user_turn_end,
                        text=None,
                        audio_buffer=user_audio_buffer
                    ))

            # 2. 创建AI轮次
            conversations.append(self._create_turn_chat_item(
                role='assistant',
                start_time=ai_start,
                end_time=ai_end,
                text=ai_text,
                audio_buffer=ai_audio_buffer
            ))
            
            last_end_time = ai_end

        return MMConvTurnTrainUnit(
            conversations=conversations,
            duration=self.duration,
            unit_idx=self.unit_idx
        )

    def _create_turn_chat_item(self, role: str, start_time: float, end_time: float, text: Optional[str], audio_buffer: Optional[Union[bytes, AudioSegment]]) -> 'MMConvChatItem':
        """辅助函数：根据给定信息创建一个 MMConvChatItem，并切分音视频。"""
        content_list: List[Union[FrameContent, AudioContent, TextContent, TextWithTimeContent]] = []

        # 如果有文本，则添加 TextContent
        if text:
            content_list.append(TextContent(type='text', text=text))

        # 切分并添加音频 (左闭右开)
        if self.has_audio and audio_buffer:
            try:
                sliced_audio_bytes = slice_audio_bytes(
                    audio_buffer,
                    start_second=start_time,
                    end_second=end_time
                )
                if sliced_audio_bytes:
                    content_list.append(AudioContent(type='audio', audio_buffer=sliced_audio_bytes))
            except Exception as e:
                if self.debug:
                    print(f"Warning: Audio slicing failed for turn {role} ({start_time}-{end_time}): {e}")

        # 切分并添加视频帧 (左闭右开)
        if self.has_video and self.raw_frame:
            frame_list = self.raw_frame.frame_list if isinstance(self.raw_frame, FrameContent) else self.raw_frame
            if frame_list:
                # 使用 math.floor 来确保我们不会超出范围
                start_frame_idx = math.floor(start_time * 1)
                end_frame_idx = math.floor(end_time * 1)
                
                start_frame_idx = max(0, start_frame_idx)
                end_frame_idx = min(len(frame_list), end_frame_idx)

                if start_frame_idx < end_frame_idx:
                    sliced_frames = frame_list[start_frame_idx:end_frame_idx]
                    content_list.append(FrameContent(type='frame_list', frame_list=sliced_frames))

        return MMConvChatItem(
            role=role,
            start=start_time,
            end=end_time,
            content=content_list
        )

    # 在MultiTracksRawConv类中添加一个辅助方法来处理base64解码
    def _decode_frame_from_base64(self, frame_data):
        """
        从base64字符串解码图像帧
        """
        import io
        
        if isinstance(frame_data, str):
            try:
                # 尝试base64解码
                image_bytes = base64.b64decode(frame_data)
                image = Image.open(io.BytesIO(image_bytes))
                return image
            except Exception as e:
                print(f"Base64解码失败: {e}")
                return None
        elif isinstance(frame_data, np.ndarray):
            # 检查是否是Unicode字符串数组
            if frame_data.dtype.kind == 'U':
                try:
                    # 尝试解码第一个元素
                    base64_str = str(frame_data.flat[0])
                    image_bytes = base64.b64decode(base64_str)
                    image = Image.open(io.BytesIO(image_bytes))
                    return image
                except Exception as e:
                    print(f"Unicode数组base64解码失败: {e}")
                    return None
            else:
                return frame_data
        else:
            return frame_data

    def iter_sliding_windows(self, window_size: float = 40.0, step_size: float = 10.0, dataset_type: str = "default"):
        """
        滑动窗口生成器，将当前MultiTracksRawConv实例按滑动窗口切分
        
        Args:
            window_size: 窗口大小（秒），默认40秒
            step_size: 步长（秒），默认10秒
            dataset_type: 数据集类型，用于选择合适的处理方法 ("default", "unav")
            
        Returns:
            List[MultiTracksRawConv]: 所有窗口的数据实例列表
        """
        if self.duration <= 0:
            raise ValueError("数据时长必须大于0")
            
        if window_size <= 0 or step_size <= 0:
            raise ValueError("窗口大小和步长必须大于0")
            
        # 计算窗口数量
        num_windows = int((self.duration - window_size) / step_size) + 1
        # print("-" * 100)
        # print(f"窗口数量: {num_windows}")
        
        windows = []  # 存储所有窗口的列表
        
        if num_windows <= 0:
            # 如果总时长小于窗口大小，返回一个覆盖全部时长的窗口
            # print("总时长小于窗口大小，返回一个覆盖全部时长的窗口")
            # print("duration:", self.duration)
            windows.append(self._create_windowed_instance(0.0, int(self.duration), dataset_type))
            return windows
            
        for i in range(num_windows):
            window_start = i * step_size
            window_end = min(window_start + window_size, int(self.duration))
            # print(f"窗口开始时间: {window_start}, 窗口结束时间: {window_end}")
            # print("duration:", self.duration)
            # print(f"窗口时长: {window_end - window_start}")
            
            # 确保窗口有效
            if window_end <= window_start:
                break
                
            windows.append(self._create_windowed_instance(window_start, window_end, dataset_type))
        
        # print(f"✅ 成功创建 {len(windows)} 个窗口")
        return windows
    
    def _create_windowed_instance(self, window_start: float, window_end: float, dataset_type: str = "default"):
        """
        创建指定时间窗口的MultiTracksRawConv实例
        
        Args:
            window_start: 窗口开始时间（秒）
            window_end: 窗口结束时间（秒）
            dataset_type: 数据集类型，用于选择合适的处理方法
            
        Returns:
            MultiTracksRawConv: 窗口数据实例
        """
        window_duration = window_end - window_start
        
        # 1. 根据数据集类型选择合适的文本轨道处理函数
        if dataset_type.lower() == "unav":
            windowed_text_tracks = self._slice_text_tracks_unav(window_start, window_end)
        else:
            windowed_text_tracks = self._slice_text_tracks(window_start, window_end)
        
        # 2. 处理原始音频
        windowed_raw_audio = self._slice_audio(self.raw_audio, window_start, window_end)
        
        # 3. 处理视频帧
        windowed_raw_frame = self._slice_frames(window_start, window_end)
        
        # 4. 创建新实例，时间戳重置为窗口内的相对时间
        windowed_instance = MultiTracksRawConv(
            text_tracks_with_spk=windowed_text_tracks,
            raw_audio=windowed_raw_audio,
            raw_frame=windowed_raw_frame,
            has_video=self.has_video,
            has_audio=self.has_audio,
            has_multi_speakers=self.has_multi_speakers,
            video_path=self.video_path,
            start_time=0.0,                    # 重置为0，窗口内的相对起始时间
            end_time=window_duration,          # 重置为窗口时长，窗口内的相对结束时间
            duration=window_duration,          # 窗口时长
            unit_idx=0,                        # 添加必需的unit_idx参数
            prefix_query=self.prefix_query,
        )
        
        return windowed_instance
    
    def _slice_text_tracks(self, window_start: float, window_end: float):
        """
        切分文本轨道到指定时间窗口
        
        Args:
            window_start: 窗口开始时间（秒）
            window_end: 窗口结束时间（秒）
            
        Returns:
            List[TextWithTimeContentWithSpk]: 切分后的文本轨道
        """
        windowed_tracks = []
        
        for track in self.text_tracks_with_spk:
            windowed_contents = []
            
            for text_content in track.text_with_time_list:
                windowed_text_with_time = []
                
                for text_with_time in text_content.text_with_time:
                    # 检查时间片段是否与窗口重叠
                    if text_with_time.end > window_start and text_with_time.start < window_end:
                        # 调整时间戳到窗口相对时间
                        adjusted_start = max(0, text_with_time.start - window_start)
                        adjusted_end = min(window_end - window_start, text_with_time.end - window_start)
                        
                        if adjusted_end > adjusted_start:
                            windowed_text = TextWithTime(
                                start=adjusted_start,
                                end=adjusted_end,
                                text=text_with_time.text
                            )
                            windowed_text_with_time.append(windowed_text)
                
                # 如果有有效的文本片段，创建TextWithTimeContent
                if windowed_text_with_time:
                    windowed_content = TextWithTimeContent(
                        type='text_with_time',
                        text=text_content.text,
                        text_with_time=windowed_text_with_time
                    )
                    windowed_contents.append(windowed_content)
            
            # 如果有有效的内容，创建轨道
            if windowed_contents:
                windowed_track = TextWithTimeContentWithSpk(
                    type='text_with_time_with_spk',
                    text_with_time_list=windowed_contents,
                    speaker_id=track.speaker_id
                )
                windowed_tracks.append(windowed_track)
        
        return windowed_tracks
    
    def _slice_audio(self, audio_content, window_start: float, window_end: float):
        """
        切分音频内容到指定时间窗口
        
        Args:
            audio_content: AudioContent或None
            window_start: 窗口开始时间（秒）
            window_end: 窗口结束时间（秒）
            
        Returns:
            AudioContent或None: 切分后的音频内容
        """
        if audio_content is None:
            return None
            
        try:
            if isinstance(audio_content.audio_buffer, bytes):
                from modelbest_audio_dataset.utils.audio import slice_audio_bytes
                sliced_bytes = slice_audio_bytes(
                    audio_content.audio_buffer, 
                    start_second=window_start, 
                    end_second=window_end
                )
                return AudioContent(type='audio', audio_buffer=sliced_bytes)
            elif isinstance(audio_content.audio_buffer, AudioSegment):
                start_ms = int(window_start * 1000)
                end_ms = int(window_end * 1000)
                sliced_segment = audio_content.audio_buffer[start_ms:end_ms]
                return AudioContent(type='audio', audio_buffer=sliced_segment)
            else:
                print(f"警告：不支持的音频格式: {type(audio_content.audio_buffer)}")
                return None
        except Exception as e:
            print(f"音频切分失败: {e}")
            return None
    
    def _slice_frames(self, window_start: float, window_end: float):
        """
        切分视频帧到指定时间窗口
        
        Args:
            window_start: 窗口开始时间（秒）
            window_end: 窗口结束时间（秒）
            
        Returns:
            FrameContent或List或None: 切分后的视频帧
        """
        if self.raw_frame is None:
            return None
            
        try:
            # 计算帧索引范围
            start_frame_idx = int(window_start * self.raw_video_fps)
            end_frame_idx = int(window_end * self.raw_video_fps)
            
            if isinstance(self.raw_frame, FrameContent):
                frame_list = self.raw_frame.frame_list
                if start_frame_idx < len(frame_list):
                    sliced_frames = frame_list[start_frame_idx:min(end_frame_idx, len(frame_list))]
                    return FrameContent(type='frame_list', frame_list=sliced_frames)
                else:
                    return FrameContent(type='frame_list', frame_list=[])
            else:
                # 假设是列表
                if start_frame_idx < len(self.raw_frame):
                    return self.raw_frame[start_frame_idx:min(end_frame_idx, len(self.raw_frame))]
                else:
                    return []
        except Exception as e:
            print(f"视频帧切分失败: {e}")
            return None

    def _slice_text_tracks_unav(self, window_start: float, window_end: float):
        """
        专门为UnAV数据集切分文本轨道的函数
        UnAV数据集的时间戳特点：start=1.00, end=1.00 代表第1-2秒的时间段
        
        Args:
            window_start: 窗口开始时间（秒）
            window_end: 窗口结束时间（秒）
            
        Returns:
            List[TextWithTimeContentWithSpk]: 切分后的文本轨道
        """
        windowed_tracks = []
        
        for track in self.text_tracks_with_spk:
            windowed_contents = []
            
            for text_content in track.text_with_time_list:
                windowed_text_with_time = []
                
                for text_with_time in text_content.text_with_time:
                    # UnAV数据集的特殊处理：start和end相等，表示某一秒的标记
                    time_marker = text_with_time.start  # start和end相等，取start作为时间标记
                    
                    # 计算实际的时间段：时间标记n代表第n到n+1秒
                    actual_start = time_marker  # 例如：1.0代表1.0-2.0秒
                    actual_end = time_marker + 1.0
                    
                    # 检查这个时间段是否与窗口重叠
                    if actual_end > window_start and actual_start < window_end:
                        # 调整时间戳到窗口相对时间
                        adjusted_start = max(0, actual_start - window_start)
                        adjusted_end = min(window_end - window_start, actual_end - window_start)
                        
                        if adjusted_end > adjusted_start:
                            # 创建新的时间标记，使用调整后的开始时间作为标记
                            windowed_text = TextWithTime(
                                start=adjusted_start,
                                end=adjusted_start,  # UnAV格式：start和end相等
                                text=text_with_time.text
                            )
                            windowed_text_with_time.append(windowed_text)
                
                # 如果有有效的文本片段，创建TextWithTimeContent
                if windowed_text_with_time:
                    windowed_content = TextWithTimeContent(
                        type='text_with_time',
                        text=text_content.text,
                        text_with_time=windowed_text_with_time
                    )
                    windowed_contents.append(windowed_content)
            
            # 如果有有效的内容，创建轨道
            if windowed_contents:
                windowed_track = TextWithTimeContentWithSpk(
                    type='text_with_time_with_spk',
                    text_with_time_list=windowed_contents,
                    speaker_id=track.speaker_id
                )
                windowed_tracks.append(windowed_track)
        
        return windowed_tracks

    def to_av_event_conv_unit(self) -> 'MMConvTurnTrainUnit':
        """
        将 MultiTracksRawConv 转换为专门用于AV Event检测的 MMConvTurnTrainUnit。
        该方法创建一个单轮对话：用户提供音视频，AI回答事件检测结果。

        数据结构:
        1. System轮次: AV Event Detection系统提示
        2. User轮次: 包含完整的音频和视频帧
        3. Assistant轮次: 包含格式化的事件检测结果

        Returns:
            一个 MMConvTurnTrainUnit 实例，如果没有事件数据则返回 None。
        """
        conversations = []
        
        # 1. System prompt - AV Event Detection指令
        system_prompt = """AV Event Detection!
You are an audio event detection assistant. Analyze the given audio segments and identify the events along with their timestamps strictly in the format:
"From [start_time]s to [end_time]s: [event_label]\""""
        
        conversations.append(MMConvChatItem(
            role='system',
            start=0.0,
            end=0.0,
            content=[TextContent(type='text', text=system_prompt)]
        ))
        
        # 2. User轮次 - 提供音视频数据
        user_content = []
        
        # 添加视频帧
        if self.raw_frame:
            if isinstance(self.raw_frame, FrameContent):
                user_content.append(self.raw_frame)
            else:
                # 如果是列表格式，转换为FrameContent
                user_content.append(FrameContent(type='frame_list', frame_list=self.raw_frame))
        
        # 添加音频
        if self.raw_audio:
            user_content.append(AudioContent(type='audio', audio_buffer=self.raw_audio.audio_buffer))
        
        # 如果既没有音频也没有视频，返回None
        if not user_content:
            return None
            
        conversations.append(MMConvChatItem(
            role='user',
            start=0.0,
            end=self.duration,
            content=user_content
        ))
        
        # 3. Assistant轮次 - 事件检测结果
        # 从AI文本轨道中提取事件描述并格式化
        if not self.text_tracks_with_spk:
            return None
            
        ai_track = None
        for track in self.text_tracks_with_spk:
            if str(track.speaker_id).lower() == "ai":
                ai_track = track
                break
                
        if not ai_track or not ai_track.text_with_time_list:
            return None
        
        # 构建事件检测结果文本
        event_lines = []
        
        # 收集所有事件和时间段
        all_events = []
        for text_content in ai_track.text_with_time_list:
            for text_with_time in text_content.text_with_time:
                if text_with_time.text.strip():
                    # UnAV数据集中start和end相等表示该秒的事件
                    start_time = text_with_time.start
                    end_time = text_with_time.end
                    
                    # 如果start和end相等，表示是该秒的事件，转换为时间段
                    if start_time == end_time:
                        # 将该秒的标记转换为1秒时间段
                        actual_start = start_time
                        actual_end = start_time + 1.0
                    else:
                        actual_start = start_time
                        actual_end = end_time
                    
                    events = text_with_time.text.split(', ')  # 处理多个事件
                    for event in events:
                        if event.strip():
                            all_events.append({
                                'start': actual_start,
                                'end': actual_end,
                                'event': event.strip()
                            })
        
        # 按开始时间排序
        all_events.sort(key=lambda x: x['start'])
        
        # 合并连续的相同事件
        merged_events = []
        for event in all_events:
            if (merged_events and 
                merged_events[-1]['event'] == event['event'] and 
                abs(merged_events[-1]['end'] - event['start']) < 1.1):  # 允许1秒的间隔
                # 合并连续事件
                merged_events[-1]['end'] = event['end']
            else:
                merged_events.append(event.copy())
        
        # 格式化为目标格式
        for event in merged_events:
            event_line = f"From {event['start']:.1f}s to {event['end']:.1f}s: {event['event']}"
            event_lines.append(event_line)
        
        if not event_lines:
            return None
            
        assistant_text = '\n'.join(event_lines)
        print("assistant_text:", assistant_text)
        
        conversations.append(MMConvChatItem(
            role='assistant',
            start=0.0,
            end=self.duration,
            content=[TextContent(type='text', text=assistant_text)]
        ))
        
        return MMConvTurnTrainUnit(
            conversations=conversations,
            duration=self.duration,
            unit_idx=self.unit_idx
        )

    def save_as_av_event_mp4(self, save_path: str, fps: int = 10, font_size: int = 24):
        """
        为AV Event数据格式特制的MP4保存方法。
        处理start='1.00' end='1.00'这种时间标记，表示第1秒(1s-2s)的事件。
        
        Args:
            save_path: MP4文件保存路径
            fps: 视频帧率，默认10
            font_size: 字体大小，默认24
        """
        import cv2, numpy as np, tempfile, subprocess
        from PIL import Image, ImageDraw, ImageFont
        from modelbest_audio_dataset.utils.audio import construct_audio_segment
        import re
        
        print(f"开始生成AV Event MP4: {save_path}")
        
        if not self.raw_frame:
            raise ValueError("raw_frame is None, cannot generate video")
        frames = self.raw_frame.frame_list if isinstance(self.raw_frame, FrameContent) else self.raw_frame
        if not frames:
            raise ValueError("frames list is empty, cannot generate video")
            
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_video_path = os.path.join(temp_dir, "temp_video.mp4")
            temp_audio_path = os.path.join(temp_dir, "temp_audio.wav")
            
            # 解析AV Event格式的时间事件
            event_timeline = []
            if self.text_tracks_with_spk:
                for track in self.text_tracks_with_spk:
                    if str(track.speaker_id).lower() == "ai" or str(track.speaker_id).lower() == "assistant":
                        for text_content in track.text_with_time_list:
                            for text_with_time in text_content.text_with_time:
                                if text_with_time.text.strip():
                                    start_time = text_with_time.start
                                    end_time = text_with_time.end
                                    
                                    # AV Event特殊逻辑：start == end 表示该秒的事件
                                    if start_time == end_time:
                                        # 将时间点转换为时间段 (例如: 1.00 -> 1.0s-2.0s)
                                        actual_start = start_time
                                        actual_end = start_time + 1.0
                                    else:
                                        actual_start = start_time
                                        actual_end = end_time
                                    
                                    # 处理多个事件（用逗号分隔）
                                    events = text_with_time.text.split(', ')
                                    for event in events:
                                        event = event.strip()
                                        if event:
                                            event_timeline.append({
                                                'start': actual_start,
                                                'end': actual_end,
                                                'text': event,
                                                'speaker': track.speaker_id
                                            })
            
            # 按开始时间排序事件
            event_timeline.sort(key=lambda x: x['start'])
            print(f"解析到 {len(event_timeline)} 个事件")
            
            # 处理音频
            audio_data = None
            if self.raw_audio and self.raw_audio.audio_buffer:
                try:
                    if isinstance(self.raw_audio.audio_buffer, bytes):
                        combined_audio = construct_audio_segment(self.raw_audio.audio_buffer)
                    else:
                        combined_audio = self.raw_audio.audio_buffer
                    
                    # 保存音频到临时文件
                    buffer = io.BytesIO()
                    combined_audio.export(buffer, format="wav")
                    audio_data = buffer.getvalue()
                    with open(temp_audio_path, 'wb') as f:
                        f.write(audio_data)
                    print(f"音频时长: {len(combined_audio) / 1000.0:.2f}s")
                except Exception as e:
                    print(f"音频处理失败: {e}")
            
            # 计算视频参数
            total_frames = int(self.duration * fps)
            print(f"视频处理: 原始帧数={len(frames)}, 目标帧数={total_frames}, 时长={self.duration}s, fps={fps}")
            
            # 调整帧数
            if len(frames) < total_frames:
                # 重复最后一帧填充
                frames.extend([frames[-1]] * (total_frames - len(frames)))
                print(f"扩展帧数到: {len(frames)}")
            elif len(frames) > total_frames:
                # 截断多余帧
                frames = frames[:total_frames]
                print(f"截断帧数到: {len(frames)}")
            
            # 获取第一帧确定视频尺寸
            first_frame_data = frames[0]
            if isinstance(first_frame_data, dict) and 'frame' in first_frame_data:
                first_frame = first_frame_data['frame']
            else:
                first_frame = first_frame_data
            
            # 解码base64帧
            first_frame = self._decode_frame_from_base64(first_frame)
            if first_frame is None:
                print("警告：无法解码第一帧，跳过视频处理")
                return
            
            # 确定视频尺寸
            if isinstance(first_frame, np.ndarray):
                height, width = first_frame.shape[:2]
            elif isinstance(first_frame, Image.Image):
                width, height = first_frame.size
            else:
                print(f"警告：无法确定帧大小，first_frame类型：{type(first_frame)}")
                return
            
            print(f"视频尺寸: {width}x{height}")
            
            # 设置视频编码器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))
            
            # 加载字体
            font = ImageFont.load_default()
            font_paths = [
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/System/Library/Fonts/Arial.ttf"
            ]
            
            for font_path in font_paths:
                if os.path.exists(font_path):
                    try:
                        font = ImageFont.truetype(font_path, font_size)
                        print(f"成功加载字体: {font_path}")
                        break
                    except Exception as e:
                        continue
            
            # 生成每一帧
            for frame_idx in range(total_frames):
                current_time = frame_idx / fps
                frame_data = frames[frame_idx] if frame_idx < len(frames) else frames[-1]
                
                # 解码帧数据
                if isinstance(frame_data, dict) and 'frame' in frame_data:
                    frame = frame_data['frame']
                else:
                    frame = frame_data
                
                frame = self._decode_frame_from_base64(frame)
                if frame is None:
                    print(f"警告：无法解码第{frame_idx}帧，跳过")
                    continue
                
                # 转换为PIL Image
                pil_image = None
                if isinstance(frame, Image.Image):
                    pil_image = frame
                elif isinstance(frame, np.ndarray):
                    if frame.dtype != np.uint8:
                        frame = (frame * 255).astype(np.uint8)
                    pil_image = Image.fromarray(frame)
                else:
                    try:
                        if hasattr(frame, 'convert'):
                            pil_image = frame.convert('RGB')
                        else:
                            frame_array = np.array(frame)
                            if frame_array.dtype != np.uint8:
                                frame_array = (frame_array * 255).astype(np.uint8)
                            pil_image = Image.fromarray(frame_array)
                    except Exception as e:
                        print(f"警告：无法转换第{frame_idx}帧: {e}")
                        continue
                
                if pil_image is None:
                    continue
                
                # 确保图像是RGB模式
                if pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')
                
                # 添加事件文本叠加
                draw = ImageDraw.Draw(pil_image)
                
                # 查找当前时间的活跃事件
                active_events = []
                for event in event_timeline:
                    if event['start'] <= current_time < event['end']:
                        active_events.append(event)
                
                # 在底部显示当前活跃的事件
                if active_events:
                    y_offset = height - 120  # 从底部开始
                    
                    for event in active_events:
                        # 格式化事件文本
                        event_text = f"🎵 {event['text']} ({event['start']:.1f}s-{event['end']:.1f}s)"
                        
                        # 计算文本尺寸
                        bbox = draw.textbbox((0, 0), event_text, font=font)
                        text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
                        
                        # 创建半透明背景
                        x_pos = (width - text_width) // 2
                        bg_bbox = [x_pos - 15, y_offset - text_height - 10, 
                                  x_pos + text_width + 15, y_offset + 10]
                        
                        # 绘制背景
                        overlay = Image.new('RGBA', pil_image.size, (0, 0, 0, 0))
                        overlay_draw = ImageDraw.Draw(overlay)
                        overlay_draw.rectangle(bg_bbox, fill=(0, 0, 0, 160))  # 黑色半透明背景
                        
                        # 合并背景
                        pil_image = Image.alpha_composite(pil_image.convert('RGBA'), overlay).convert('RGB')
                        
                        # 重新创建draw对象（因为图像变了）
                        draw = ImageDraw.Draw(pil_image)
                        
                        # 绘制文本
                        draw.text((x_pos, y_offset - text_height), event_text, 
                                font=font, fill=(255, 255, 255))  # 白色文字
                        
                        y_offset -= text_height + 25  # 下一个事件的位置
                
                # 在右上角显示时间戳
                time_text = f"{current_time:.1f}s"
                time_bbox = draw.textbbox((0, 0), time_text, font=font)
                time_width, time_height = time_bbox[2] - time_bbox[0], time_bbox[3] - time_bbox[1]
                
                # 时间戳背景
                time_bg = [width - time_width - 20, 10, width - 10, time_height + 20]
                overlay = Image.new('RGBA', pil_image.size, (0, 0, 0, 0))
                overlay_draw = ImageDraw.Draw(overlay)
                overlay_draw.rectangle(time_bg, fill=(0, 0, 0, 120))
                pil_image = Image.alpha_composite(pil_image.convert('RGBA'), overlay).convert('RGB')
                
                # 绘制时间戳
                draw = ImageDraw.Draw(pil_image)
                draw.text((width - time_width - 15, 15), time_text, font=font, fill=(255, 255, 255))
                
                # 写入视频帧
                cv2_frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                out.write(cv2_frame)
            
            out.release()
            print("视频编码完成")
            
            # 合并音视频
            try:
                if audio_data and os.path.exists(temp_audio_path):
                    print("正在合并音视频...")
                    cmd = ['ffmpeg', '-y', '-i', temp_video_path, '-i', temp_audio_path, 
                           '-c:v', 'libx264', '-c:a', 'aac', '-shortest', save_path]
                    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                    print(f"✅ AV Event MP4生成成功: {save_path}")
                else:
                    print("无音频数据，保存纯视频")
                    import shutil
                    shutil.copy2(temp_video_path, save_path)
                    print(f"✅ 纯视频MP4生成成功: {save_path}")
            except subprocess.CalledProcessError as e:
                print(f"❌ FFmpeg错误: {e}")
                print(f"错误输出: {e.stderr}")
                # 备用方案：只保存视频
                import shutil
                shutil.copy2(temp_video_path, save_path)
                print(f"⚠️ 备用方案：已保存纯视频: {save_path}")
            except Exception as e:
                print(f"❌ 文件操作错误: {e}")

from modelbest_audio_dataset.utils.audio_tensor import AudioTensor

from pydantic import BaseModel, ConfigDict
from typing import Literal, List

class PM(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

class TextWithTimeContentWithRole(BaseModel):
    text_with_time_list: List[TextWithTimeContent]
    role: Literal['all', 'assistant', 'user_wo_assistant']

class AudioContentWithRole(PM):
    audio_buffer: bytes | AudioTensor
    role: Literal['all', 'assistant', 'user_wo_assistant', 'all_vocal']

class FrameContentWithRole(BaseModel):
    frame_list: List[Any]
    role: Literal['all', 'assistant', 'user_wo_assistant']

class RefAudioItem(PM):
    """参考音频项，存储speaker_id和对应的参考音频"""
    speaker_id: int
    audio_buffer: bytes | AudioTensor
    duration: float  # 参考音频的时长（秒）
    source_start: float  # 从原始音频中提取的起始时间
    source_end: float  # 从原始音频中提取的结束时间

class MetaInfo(BaseModel):
    """元信息类，封装所有非音视频内容的元数据"""
    window_id: Optional[int] = None  # 滑窗后的窗口ID
    video_path: Optional[str] = None  # 视频文件路径
    video_start_time: Optional[float] = None  # 视频片段的绝对开始时间（秒）
    video_end_time: Optional[float] = None  # 视频片段的绝对结束时间（秒）
    raw_video_fps: float = 10.0  # 视频的帧率
    prefix_query: str = ''
    suffix_query: str = ''
    source_id: Optional[str] = None  # 原始数据源ID
    dataset_name: Optional[str] = None  # 数据集名称

    has_audio: bool = False
    has_video: bool = False

class MultiTracksTrainUnit_V2(BaseTrainUnit):
    # DUPLEX_ASR / MIMICK 
    #   ASR : 在文本的 end time 或在往后shift 后说出文本， 音轨input用全部原声, 没有output
    #   MIMICK : 在文本的 end time 或在往后shift 后说出文本， 音轨input用全部原声, 
    #           有output，是全部的vocal（静音片段可能要切除），需要设置所有refaudio，并且每次切换角色需要说出切换成哪个SPK，再继续ASR
     
    # DUPLEX_TTS / CAPTION # 只进行单说话人的
    #   TTS ： sysprompt 中有全量的文本内容，预测时在文本的 start time 或者 更往前shift 后说出文本，音轨 input用背景音乐， output是全部的vocal （静音片段可能要切除）
    #   CAPTION ： 有video输入，文本的 start time 或者 更往前shift 后说出文本，音轨 input用背景音乐， output是全部的vocal （静音片段可能要切除） # 可能需要掩盖字幕

    # DUPLEX_ROLEPLAY
    #   ROLEPLAY : 选择 扮演其中之一的人，input 将切除所有这个人的vocal，output则是全部的vocal。文本预测是这个人的所有 start time
    
    # DUPLEX_RANDOMPLAY
    #   RANDOMPLAY : 类似 mimick，但是 文本的时间改成了start time 往前，同时不是全长都要mimick，而是随机选择 spk轮次 mimick

    # SLIDING_WINDOW 在 预训练时候使用， sft时候大概率舍弃play相关的任务，使用conviterv3

    # play 任务 可以 TO_SIMPLEX 用正在发生的所有话 直接挖去形式
    # ASR / MIMICK / TTS / CAPTION 可以 TO_SIMPLEX 用正在发生的所有text的其他模态提前给出来实现
    model_config = ConfigDict(arbitrary_types_allowed=True)
    text_tracks_with_role: List[TextWithTimeContentWithRole]
    audio_tracks_with_role: List[AudioContentWithRole] = None
    visual_tracks_with_role: List[FrameContentWithRole] = None

    duration: float = 0.0  # 对话总时间
    ref_audio: bytes | AudioTensor = None  # AI speaker的参考音频
    ref_audio_list: List[RefAudioItem] = None  # 非负speaker的参考音频列表
    
    meta_info: MetaInfo = None  # 元信息
    debug: bool = False

    def generate_subtitles(self, role: str = 'all') -> List[Tuple[float, float, str, List[int]]]:
        """生成字幕段落
        
        `TextWithTimeContent` 为粒度，每个内容生成一个字幕段：
        - 起止时间取该内容的首尾 `TextWithTime` 的 `start/end`
        - 文本优先使用 `content.text`；缺失时按 `text_with_time` 拼接
        - 说话人从该内容内部 `speaker_ids` 汇总去重
        
        Args:
            role: 要使用的文本轨道角色
            
        Returns:
            List of (start_time, end_time, text, speaker_ids)
        """
        # 找到对应角色的文本轨道
        text_track = next((t for t in self.text_tracks_with_role if t.role == role), None)
        if not text_track:
            return []
        
        subtitles: List[Tuple[float, float, str, List[int]]] = []
        
        track_duration = float(getattr(self, 'duration', 0.0) or 0.0)

        for content in text_track.text_with_time_list:
            twt_list = getattr(content, 'text_with_time', None) or []
            if not twt_list:
                continue
            # 原始相对时间可能出现负数或超出窗口，字幕需裁剪为非负并且不超过本单元时长
            raw_start = float(twt_list[0].start or 0.0)
            raw_end = float(twt_list[-1].end or 0.0)
            start_time = max(0.0, raw_start)
            end_time = raw_end
            if track_duration > 0.0:
                end_time = min(track_duration, end_time)
            # 若裁剪后区间无效，尝试在内容内部寻找一个有效的覆盖范围；否则跳过
            if end_time <= start_time:
                valid_spans: List[Tuple[float, float]] = []
                for w in twt_list:
                    ws = float(getattr(w, 'start', 0.0) or 0.0)
                    we = float(getattr(w, 'end', 0.0) or 0.0)
                    s_clamp = max(0.0, ws)
                    e_clamp = we if track_duration <= 0.0 else min(track_duration, we)
                    if e_clamp > s_clamp:
                        valid_spans.append((s_clamp, e_clamp))
                if valid_spans:
                    start_time = min(s for s, _ in valid_spans)
                    end_time = max(e for _, e in valid_spans)
                else:
                    continue
            # 文本
            text_value = getattr(content, 'text', None)
            if not text_value:
                text_value = ''.join((w.prefix_punc or '') + w.text + (w.suffix_punc or '') for w in twt_list).strip()
            # 说话人
            speakers_set = set()
            for w in twt_list:
                if hasattr(w, 'speaker_ids') and w.speaker_ids:
                    for sid in w.speaker_ids:
                        speakers_set.add(sid)
            subtitles.append((start_time, end_time, text_value, sorted(list(speakers_set))))
        
        return subtitles
    
    def save_srt(self, output_path: str, role: str = 'all'):
        """保存SRT格式字幕文件
        
        Args:
            output_path: 输出文件路径
            role: 要使用的文本轨道角色
        """
        subtitles = self.generate_subtitles(role)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, (start, end, text, speaker_ids) in enumerate(subtitles, 1):
                # 转换时间格式
                start_time = f"{int(start//3600):02d}:{int((start%3600)//60):02d}:{start%60:06.3f}".replace('.', ',')
                end_time = f"{int(end//3600):02d}:{int((end%3600)//60):02d}:{end%60:06.3f}".replace('.', ',')
                
                # 添加speaker信息
                if speaker_ids:
                    speaker_info = f"[Speaker: {', '.join(map(str, speaker_ids))}] "
                else:
                    speaker_info = "[Speaker: Unknown] "
                
                # 写入SRT格式
                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{speaker_info}{text}\n")
                f.write("\n")
    
    def save_mkv_visualization(self, output_path: str, text_role: str = 'all', audio_role: str = 'all'):
        """保存MKV可视化文件，包含音频、字幕和空白视频
        
        Args:
            output_path: 输出文件路径
            text_role: 用于字幕的文本轨道角色
            audio_role: 用于音频的音频轨道角色
        """
        import subprocess
        import tempfile
        import os
        
        # 获取音频轨道
        audio_track = next((t for t in self.audio_tracks_with_role if t.role == audio_role), None) if self.audio_tracks_with_role else None
        if not audio_track:
            raise ValueError(f"找不到角色为 '{audio_role}' 的音频轨道")
        
        # 生成字幕
        subtitles = self.generate_subtitles(text_role)
        if not subtitles:
            print(f"警告：角色 '{text_role}' 没有生成字幕")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # 保存音频文件
            audio_path = os.path.join(temp_dir, "audio.wav")
                
            if isinstance(audio_track.audio_buffer, AudioTensor):
                audio_track.audio_buffer.to_path(audio_path)
                audio_track.audio_buffer.to_path('/home/cuijunbo/lib/train/test.wav')
            else:
                with open(audio_path, 'wb') as f:
                    f.write(audio_track.audio_buffer)

            
            # 保存字幕文件
            subtitle_path = os.path.join(temp_dir, "subtitles.srt")
            if subtitles:
                self.save_srt(subtitle_path, text_role)
            
            # 创建空白视频（黑色背景）
            # 使用ffmpeg创建一个黑色视频流
            video_cmd = [
                'ffmpeg', '-y',
                '-f', 'lavfi',
                '-i', f'color=c=black:s=1280x720:d={self.duration}',  # 黑色视频，720p分辨率
                '-i', audio_path,  # 音频输入
            ]
            
            # 如果有字幕，添加字幕输入
            if subtitles:
                video_cmd.extend(['-i', subtitle_path])
                video_cmd.extend([
                    '-map', '0:v',  # 映射视频流
                    '-map', '1:a',  # 映射音频流
                    '-map', '2:s',  # 映射字幕流
                ])
            else:
                video_cmd.extend([
                    '-map', '0:v',  # 映射视频流
                    '-map', '1:a',  # 映射音频流
                ])
            
            video_cmd.extend([
                '-c:v', 'libx264',  # 视频编码
                '-preset', 'fast',
                '-crf', '23',
                '-c:a', 'aac',  # 音频编码
                '-b:a', '192k',
            ])
            
            if subtitles:
                video_cmd.extend([
                    '-c:s', 'srt',  # 字幕编码
                    '-metadata:s:s:0', 'language=chi',  # 字幕语言
                ])
            
            video_cmd.append(output_path)
            
            try:
                result = subprocess.run(video_cmd, check=True, capture_output=True, text=True)
                print(f"MKV文件已保存到: {output_path}")
                
                # 同时保存独立的SRT文件
                if subtitles:
                    srt_output = output_path.replace('.mkv', '.srt')
                    self.save_srt(srt_output, text_role)
                    print(f"字幕文件已保存到: {srt_output}")
                
                return True
                
            except subprocess.CalledProcessError as e:
                print(f"FFmpeg错误: {e.stderr}")
                # 至少尝试保存字幕文件
                if subtitles:
                    srt_output = output_path.replace('.mkv', '.srt')
                    self.save_srt(srt_output, text_role)
                    print(f"字幕文件已单独保存到: {srt_output}")
                return False

    def sliding_windows_simple(self, window_sec: float = 120.0, step_sec: float = 60.0) -> List["MultiTracksTrainUnit_V2"]:
        """最简单滑窗（纯 Tensor 版）：仅保证切分点为整秒，不做标点对齐。
        - 起点: n*step 的整数秒
        - 终点: 起点+window 的整数秒，裁剪到整体 duration 内
        - 处理所有轨道：all, assistant, user_wo_assistant, all_vocal
        - 只使用 AudioTensor 切片；完全不涉及 bytes/pydub/缓存
        """
        import time
        t_sliding_start = time.time()

        if window_sec <= 0 or step_sec <= 0:
            return []

        duration = float(getattr(self, 'duration', 0.0) or 0.0)
        if duration <= 0:
            return []

        # print(f"[性能-滑窗] 总时长: {duration:.2f}秒, 窗口: {window_sec}秒, 步长: {step_sec}秒")

        # 没有 'all' 文本轨则不产出窗口
        role_all = next((t for t in (self.text_tracks_with_role or []) if t.role == 'all'), None)
        if not role_all:
            return []

        sub_units: List[MultiTracksTrainUnit_V2] = []
        n = 0
        total_window_count = int((duration + step_sec - 1) / step_sec)  # 预估窗口数
        # print(f"[性能-滑窗] 预计生成 {total_window_count} 个窗口")

        t_windows_start = time.time()
        while True:
            t_window_start = time.time()
            s = int(n * step_sec)
            n += 1
            if s >= duration:
                break
            e = int(s + window_sec)
            if e > duration:
                e = int(duration)
            if e <= s:
                break

            # ---------- 文本裁剪（时间平移到窗口起点） ----------
            t_text = time.time()
            new_text_tracks: List[TextWithTimeContentWithRole] = []
            for track in (self.text_tracks_with_role or []):
                text_contents: List[TextWithTimeContent] = []
                for orig_content in (track.text_with_time_list or []):
                    orig_words = orig_content.text_with_time or []
                    if not orig_words:
                        continue

                    content_start = float(orig_words[0].start) if orig_words[0].start is not None else 0.0
                    content_end = float(orig_words[-1].end) if orig_words[-1].end is not None else 0.0
                    if content_end <= s or content_start >= e:
                        continue

                    rel_words: List[TextWithTime] = []
                    for w in orig_words:
                        if w.start is None or w.end is None:
                            continue
                        ws = float(w.start)
                        we = float(w.end)
                        if we <= s or ws >= e:
                            continue
                        rel_words.append(TextWithTime(
                            text=w.text,
                            start=ws - float(s),
                            end=we - float(s),
                            prefix_punc=w.prefix_punc,
                            suffix_punc=w.suffix_punc,
                            ctc_prob=w.ctc_prob,
                            asr_loss=w.asr_loss,
                            is_dropped=w.is_dropped,
                            drop_reason=w.drop_reason,
                            speaker_ids=w.speaker_ids,
                        ))
                    if rel_words:
                        seg_text = ''.join([(w.prefix_punc or '') + w.text + (w.suffix_punc or '') for w in rel_words])
                        text_contents.append(TextWithTimeContent(
                            type='text_with_time',
                            text=seg_text,
                            text_with_time=rel_words
                        ))

                if text_contents:
                    new_text_tracks.append(
                        TextWithTimeContentWithRole(
                            unit_idx=len(new_text_tracks),
                            text_with_time_list=text_contents,
                            role=track.role
                        )
                    )

            # 没有任何文本内容则跳过该窗口
            if not new_text_tracks:
                continue

            # if n <= 3:
                # print(f"[性能-滑窗] 窗口{n-1} 文本处理: {time.time() - t_text:.3f}秒")

            # ---------- 音频裁剪（AudioTensor） ----------
            t_audio = time.time()
            new_audio_tracks: List[AudioContentWithRole] = []
            audio_slice_times = []

            for audio_track in (self.audio_tracks_with_role or []):
                # 现在只支持 tensor：audio_track.audio 必须是 AudioTensor
                src_tensor: AudioTensor = audio_track.audio_buffer
                t_slice = time.time()
                sliced_tensor = src_tensor.slice(float(s), float(e), unit="sec", copy=False)
                slice_time = time.time() - t_slice

                # 仅记录一次简单的性能日志
                audio_slice_times.append((audio_track.role, slice_time, src_tensor.wav.nbytes / (1024 * 1024)))

                # 新的 AudioContentWithRole（已改为 tensor 结构，无 unit_idx）
                new_audio_tracks.append(
                    AudioContentWithRole(
                        audio_buffer=sliced_tensor,
                        role=audio_track.role
                    )
                )

            # if n <= 3:
                # print(f"[性能-滑窗] 窗口{n-1} 音频处理: {time.time() - t_audio:.3f}秒")
                # for role, slice_time, size_mb in audio_slice_times:
                    # print(f"  - {role}轨道: {slice_time:.3f}秒, 原轨内存≈{size_mb:.2f}MB")

            # ---------- MetaInfo ----------
            t_meta = time.time()
            window_meta = MetaInfo(
                window_id=len(sub_units),
                video_path=self.meta_info.video_path if self.meta_info else None,
                video_start_time=float(s),
                video_end_time=float(e),
                raw_video_fps=self.meta_info.raw_video_fps if self.meta_info else 10.0,
                prefix_query=self.meta_info.prefix_query if self.meta_info else '',
                suffix_query=self.meta_info.suffix_query if self.meta_info else '',
                source_id=self.meta_info.source_id if self.meta_info else None,
                dataset_name=self.meta_info.dataset_name if self.meta_info else None,
            )

            sub = MultiTracksTrainUnit_V2(
                unit_idx=len(sub_units),
                text_tracks_with_role=new_text_tracks,
                audio_tracks_with_role=new_audio_tracks,
                visual_tracks_with_role=[],
                duration=float(e - s),
                ref_audio=self.ref_audio,          # 假设为 AudioTensor 或 None
                ref_audio_list=self.ref_audio_list,  # 其中元素可持有 AudioTensor
                meta_info=window_meta,
                debug=self.debug,
            )

            # if n <= 3:
                # print(f"[性能-滑窗] 窗口{n-1} 创建MetaInfo: {time.time() - t_meta:.3f}秒")
                # print(f"[性能-滑窗] 窗口{n-1} 总耗时: {time.time() - t_window_start:.3f}秒")

            sub_units.append(sub)

        # print(f"[性能-滑窗] 生成所有窗口耗时: {time.time() - t_windows_start:.3f}秒")
        # print(f"[性能-滑窗] sliding_windows_simple总耗时: {time.time() - t_sliding_start:.3f}秒, 生成{len(sub_units)}个窗口")

        return sub_units

    def get_unit_duplex_raw_msg_with_timeline(self, 
                                              unit_duration: float = 1.0,
                                              audio_fps: int = 10,
                                              audio_token_rate: int = 10,
                                              text_role: str = 'all',
                                              right_closed: bool = False,
                                              video_fps: float = 1.0,
                                              relative_time_mode: str = "start_time"
                                              ) -> Tuple[List[UnitTimeline], List[Any]]:
        """
        基于 UnitTimeline 对象生成时间线，V2版本实现
        
        Args:
            unit_duration: 每个unit的时长（秒）
            audio_fps: 音频帧率（每秒多少个音频占位符）
            audio_token_rate: 音频token生成率
            text_role: 使用哪个文本轨道（'all', 'assistant', 'user_wo_assistant'）
            drop_user_text: 是否丢弃用户文本
            right_closed: 时间区间是否右闭
            video_fps: 视频帧率
            relative_time_mode: 相对时间模式（'start_time' 或 'end_time'）
            
        Returns:
            (unit_timelines, all_text_events) 元组
        """
        import math
        
        # 获取对应的文本轨道
        text_track = next((t for t in self.text_tracks_with_role if t.role == text_role), None)
        if not text_track or self.duration <= 0:
            return [], []
            
        if self.debug:
            print(f"DEBUG: 开始构建基于UnitTimeline的Unit Duplex Raw MSG")
            print(f"  - self.duration: {self.duration}秒")
            print(f"  - unit_duration: {unit_duration}秒")
            print(f"  - audio_fps: {audio_fps}")
            print(f"  - text_role: {text_role}")
        
        # Whisper 的旧路径按 100ms 量化；Huanyu 的 960ms unit 必须保留原始
        # duration，否则 0.96s 会被截成 0.9s，最终少生成一个音频 token。
        if abs(float(unit_duration) - 1.0) < 1e-6 and abs(float(audio_token_rate) - 10.0) < 1e-6:
            duration = math.floor(self.duration * 10) / 10
        else:
            duration = float(self.duration)
        num_units = int(math.ceil(duration / unit_duration))
        if self.debug:
            print(f"  - 计算得到units数量: {num_units}")
        
        # 2. 提取所有文本事件
        all_text_events_before_filter = []
        for content in text_track.text_with_time_list:
            # 遍历每个word
            for i, word in enumerate(content.text_with_time):
                # 优先使用floor，但避免时间冲突
                start_floor = math.floor(word.start * 10) / 10
                end_floor = math.ceil(word.end * 10) / 10
                
                # 检查是否需要使用ceil来避免时间冲突
                if (all_text_events_before_filter and 
                    start_floor <= all_text_events_before_filter[-1]['start']):
                    start = math.ceil(word.start * 10) / 10
                    if self.debug:
                        print(f"    使用ceil避免时间冲突: {start_floor} -> {start}")
                else:
                    start = start_floor
                
                end = end_floor
                if end > duration:
                    end = duration
                    
                if word.text.strip():
                    all_text_events_before_filter.append({
                        'time': start if relative_time_mode == "start_time" else end,
                        'text': (word.prefix_punc or '') + word.text + (word.suffix_punc or ''),
                        'speaker': word.speaker_ids,
                        'duration': end - start,
                        'start': start,
                        'end': end,
                        'raw_start': word.start,
                        'raw_end': word.end
                    })
        
        if self.debug:
            print(f"  - 提取到文本事件: {len(all_text_events_before_filter)}个")
        
        all_text_events = all_text_events_before_filter
        
        # 3. 创建UnitTimeline对象列表
        unit_timelines = []
        
        for unit_idx in range(num_units):
            unit_start = unit_idx * unit_duration
            unit_end = (unit_idx + 1) * unit_duration
            actual_unit_duration = min(unit_duration, duration - unit_start)
            
            if self.debug:
                print(f"\n  构建Unit {unit_idx+1}: {unit_start:.1f}s - {min(unit_end, duration):.1f}s")
            
            timeline = UnitTimeline(unit_idx, unit_start, unit_start + actual_unit_duration)
            
            # 添加image placeholder
            if video_fps > 0 and self.visual_tracks_with_role:
                timeline.add_image(
                    time=unit_start,
                    duration=actual_unit_duration,
                    vision_token_rate=video_fps,
                )
            
            # 添加audio placeholders
            huanyu_timeline = (
                abs(float(unit_duration) - 1.0) >= 1e-6
                or abs(float(audio_token_rate) - 10.0) >= 1e-6
            )
            if actual_unit_duration <= 0:
                actual_audio_count = 0
            elif huanyu_timeline:
                actual_audio_count = max(
                    1, math.ceil(actual_unit_duration * audio_fps)
                )
            else:
                actual_audio_count = math.floor(actual_unit_duration * audio_fps)
            audio_interval = 1.0 / audio_fps
            for audio_idx in range(actual_audio_count):
                audio_time = audio_idx * audio_interval
                if audio_time < actual_unit_duration:
                    event_duration = min(
                        audio_interval, actual_unit_duration - audio_time
                    )
                    token_count = None
                    if huanyu_timeline and actual_audio_count > 0:
                        # Match the padded waveform's full final unit.
                        unit_audio_tokens = int(
                            round(unit_duration * float(audio_token_rate))
                        )
                        token_count = (
                            int(round(unit_audio_tokens * (audio_idx + 1) / actual_audio_count))
                            - int(round(unit_audio_tokens * audio_idx / actual_audio_count))
                        )
                    timeline.add_audio(
                        time=audio_time,
                        duration=event_duration,
                        audio_token_rate=audio_token_rate,
                        token_count=token_count,
                    )
            
            # 添加文本事件
            if right_closed:
                unit_text_events = [
                    event for event in all_text_events
                    if unit_start < event['time'] <= min(unit_end, duration)
                ]
            else:
                raise ValueError(f"Invalid right_closed: {right_closed}")
            
            for text_event in unit_text_events:
                if relative_time_mode == "start_time":
                    relative_time = text_event['time'] - unit_start
                elif relative_time_mode == "end_time":
                    relative_time = text_event['end'] - unit_start
                else:
                    raise ValueError(f"Invalid relative_time_mode: {relative_time_mode}")
                
                timeline.add_text(
                    time=relative_time,
                    text=text_event['text'],
                    speaker=text_event['speaker'],
                    duration=text_event['duration'],
                    start=text_event['start'],
                    end=text_event['end'],
                    raw_start=text_event['raw_start'],
                    raw_end=text_event['raw_end']
                )
            
            unit_timelines.append(timeline)
        
        if self.debug:
            print(f"\n  创建了 {len(unit_timelines)} 个UnitTimeline对象")
        
        return unit_timelines, all_text_events
    
    def timelines_to_string_duplex(self, timelines: List[UnitTimeline]) -> str:
        """将UnitTimeline对象列表转换为字符串"""
        if not timelines:
            return ""
        
        # 生成基本字符串
        parts = []
        for timeline in timelines:
            timeline_str = timeline.to_string()
            parts.append(timeline_str)
        
        return ''.join(parts)
    
    def get_sys_prompt_text(self, usage: str = '', dataset_name: str = '') -> str:
        """
        返回系统提示文本
        """
        from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode
        import random
        
        # 1. 确定媒体类型
        has_audio = bool(self.audio_tracks_with_role)
        has_video = bool(self.visual_tracks_with_role)
        
        if has_audio and has_video:
            media_type = 'Omni'
        elif has_audio:
            media_type = 'Audio'
        elif has_video:
            media_type = 'Video'
        else:
            raise ValueError(f"No audio or video tracks found")
        
        # 2. 检查特定 usage 模式
        if has_usage_mode(usage, 'ASR'):
            return f'Streaming {media_type} Transcription!'
        if has_usage_mode(usage, 'AV_EVENT'):
            return f'Streaming Audio Visual Event!'
        
        # 3. 判断是否有多说话人（检查是否有多个不同的speaker_id）
        has_multi_speakers = False
        all_speaker_ids = set()
        for track in self.text_tracks_with_role:
            for content in track.text_with_time_list:
                for word in content.text_with_time:
                    if hasattr(word, 'speaker_ids') and word.speaker_ids:
                        all_speaker_ids.update(word.speaker_ids)
        
        if len(all_speaker_ids) > 1:
            has_multi_speakers = True
        
        if has_multi_speakers:
            return f'Streaming {media_type} Conversation!'
        
        # 4. 处理 Caption 模式
        prompt_parts = ['Streaming', media_type, 'Caption']
        
        # 对 Omni 和 Video 的 Caption 模式，有概率增加后缀
        if media_type in ['Omni', 'Video'] and random.random() < 0.8:
            suffix_map = {
                'caption_free': 'Free',
                'caption_anno': 'Annotation',
                'caption_compete': 'Competition',
            }
            for mode, suffix in suffix_map.items():
                if has_usage_mode(usage, mode):
                    prompt_parts.append(suffix)
                    break
        
        prompt_parts[-1] += '!'
        return ' '.join(prompt_parts)
    
    def to_duplex_data(
                       self,
                       usage: str, 
                       sample_idx: int = -1, 
                       audio_fps: int = 10, 
                       audio_token_rate: float = 10.0,
                       unit_duration: float = 1.0,
                       dataset_name: str = '') -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        生成双工训练数据，V2版本实现
        
        Args:
            usage: 使用场景标识
            sample_idx: 样本索引
            audio_fps: 音频帧率
            audio_token_rate: 音频token生成率
            
        Returns:
            (data, item) 元组，包含训练数据和元信息
        """
        from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode
        assert has_usage_mode(usage, 'ASR') or has_usage_mode(usage, 'Random_play'), "not supported usage"
        
        if has_usage_mode(usage, 'ASR'):
            input_role = 'all'
            output_role = 'all'
            relative_time_mode = "end_time"
        
        # V2使用'all'轨道作为默认文本源
        unit_timelines, _ = self.get_unit_duplex_raw_msg_with_timeline(
            unit_duration=unit_duration,
            audio_fps=audio_fps,
            audio_token_rate=audio_token_rate,
            text_role=output_role,  # V2使用role参数
            right_closed=True,
            relative_time_mode=relative_time_mode
        )
        
        # 2. 准备输入音频
        for audio_track in self.audio_tracks_with_role:
            if audio_track.role == input_role:
                input_audio = AudioContent(type='audio', audio_buffer=audio_track.audio_buffer.to_bytes())
                self.meta_info.has_audio = True
                break

        # 3. 准备输入视频帧
        # 4. 准备参考音频
        # 5. 获取prefix_query（从meta_info中）
        
        
        # 6. 构建 data 和 item 字典
        data = {
            'msg': self.timelines_to_string_duplex(unit_timelines),
            'input_audio_list': input_audio,
            'input_frame_list': None,
            'sys_prompt_audio': None,
            'sys_prompt_text': self.get_sys_prompt_text(usage),
            'prefix_query': ''
        }
        
        item = {
            "sample_idx": sample_idx,
            "has_msg": True,
            "duplex": True,
            "has_vision_input": False,
            "has_audio_input": self.meta_info.has_audio
        }
        
        return data, item
