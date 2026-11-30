from __future__ import annotations
from typing import List, Dict, Any, Generator, Optional, Literal, Tuple, Union
import random
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
# [data-audio migration — 方案 C] torchaudio 顶层 import 在 msadapter 下会崩（加载
# C++ 原生库 libtorchaudio）。本文件唯一的 torchaudio 用法（MelSpectrogramFeatures 的
# 梅尔频谱）已改为 numpy/librosa 实现，这里改成惰性代理仅为兼容潜在的其它引用。
from minicpmo_lazy_torchaudio import torchaudio
import librosa
import math
import io
import re
import json
from collections import defaultdict
import soundfile as sf
import traceback
import gc
import pickle
import io
import os
import glob
from transformers import AutoTokenizer
from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PaddingStrategy, PreTokenizedInput, TextInput
from transformers import WhisperFeatureExtractor, BertTokenizerFast
from modelbest_sdk.dataset.thrift_wrapper.messages import Content, Audio, Msg, DocType
from multimodal_common.tokenizers.omni_tokenizer import OmniTokenizerFastWrapper
from multimodal_common.tokenizers.caterpillar_tokenizer import Qwen2TokenizerFastWrapper
from multimodal_common.utils.logger import init_logger

logger = init_logger(__name__)


class _OrderedFbank:
    def __init__(self, extractor, workers):
        if workers < 1 or workers > 8:
            raise ValueError('OMNI_AUDIO_FBANK_WORKERS must be between 1 and 8')
        self.extractor = extractor
        self.serial = extractor._np_extract_fbank_features
        self.workers = workers
        self._pool = None
        self._pid = None

    def __call__(self, waveforms, device='cpu'):
        # Dither consumes global RNG; preserve the original serial RNG sequence.
        if (self.workers == 1 or len(waveforms) < 2 or device != 'cpu'
                or getattr(self.extractor, 'dither', 0.0) != 0.0):
            return self.serial(waveforms, device)
        if os.environ.get('OMNI_CPU_PREPROCESS_PROCESSES', '0') != '0':
            from ..cpu_preprocess_pool import ordered_cpu_map
            tasks = [('fbank', (w, self.extractor.n_fft,
                               self.extractor.hop_length, self.extractor.mel_filters))
                     for w in waveforms]
            return np.array(ordered_cpu_map(tasks, self.workers))
        if self._pid != os.getpid():
            # Never reuse a parent's executor after the CPU feeder forks.
            self._pool = ThreadPoolExecutor(max_workers=self.workers,
                                            thread_name_prefix='audio_fbank')
            self._pid = os.getpid()
        # Bound queued work to workers; map preserves input order. Only numpy
        # runs in these threads, never msadapter or the stateful item builder.
        chunks = np.array_split(waveforms, min(self.workers, len(waveforms)))
        return np.concatenate(list(self._pool.map(self._extract, chunks)), axis=0)

    def _extract(self, waveforms):
        return self.serial(waveforms, 'cpu')

    def close(self):
        if self._pool is not None and self._pid == os.getpid():
            self._pool.shutdown(wait=True)
        self._pool = None
        self._pid = None


def get_ASR_Prompt(dataset_name, language=''):
    text_prompts = [
        "请仔细听取音频片段，并将内容准确记录下来。",
        "请认真聆听这段音频，然后将其内容转录。",
        "请用心听完音频，并将听到的内容完整地转录出来。",
        "请仔细听这段音频片段，并将其内容逐字记录。",
        "请细心听取音频内容，并将其准确转写出来。",
        "请耐心聆听音频片段，并将所有细节记录下来。",
        "Please listen to the audio snippet carefully and transcribe the content.",
        "Carefully listen to the given audio and write down its content verbatim.",
        "Please pay close attention to the audio and transcribe what you hear accurately.",
        "Please focus on the audio clip and write down everything you hear.",
        "Please listen to the audio carefully and transcribe it with high precision.",
        "Listen to the audio sample and transcribe its contents clearly and accurately.",
        "Listen to the provided audio and transcribe it, ensuring no detail is missed."
    ]
    audio_prompts = [
    ]
    
    # choice = random.choice([0, 1])
    choice = 0
    ret = None
    if choice == 0:
        if language=='zh':
            ret = random.choice(text_prompts[:6])
        else:
            ret = random.choice(text_prompts[6:])
    else:
        ret = random.choice(audio_prompts)    
    if dataset_name in ('aishell_1_ASR_train-shards_0_2', 'aishell_2_train-shards_0_2'):
        ret += random.choice([' 不需要标点符号。', ' No need for punctuation marks.'])
    return ret

def get_Mimic_Prompt():
    text_prompts = [
        '请复读以下语音',
        "Please repeat each user's speech, including voice style and speech content.",
    ]
    audio_prompts = [
    ]
    
    # choice = random.choice([0, 1])
    choice = 0
    if choice == 0:
        return random.choice(text_prompts)
    else:
        return random.choice(audio_prompts)

def get_Relay_Prompt():
    text_prompts = [
        '请模仿音频中的语音语调，读出下列文本内容。',
        'Please read the following text, imitating the voice style of the audio speech.',
    ]
    audio_prompts = [
    ]
    
    # choice = random.choice([0, 1])
    choice = 0
    if choice == 0:
        return random.choice(text_prompts)
    else:
        return random.choice(audio_prompts)

def get_QA_Prompt(dataset_name):
    if "-shards" in dataset_name:
        dataset_name = dataset_name.split('-shards')[0]
    elif "-all" in dataset_name:
        dataset_name = dataset_name.split('-all')[0]

    prompt_list_dict = {
        "wavcaps_caption_train": 
            [ 
                "please listen carefully to the content of the audio and roughly guess and summarize what the sound is doing, providing as many possibilities as possible.",
                "Listen carefully to the sounds in the audio and attempt to summarize their activities, suggesting as many possibilities as possible.",
                "Please analyze the audio carefully and guess what actions the sounds are performing, listing as many possibilities as you can.",
                "Please listen attentively to the audio and try to summarize its content, offering as many guesses as you can.",
                "While listening to the audio, please carefully speculate and summarize the activities of the sounds, providing as many possibilities as possible."
            ],
        "aac_macs_train":
            [
                "Based on the audio, speculate on the scene and suggest some possible main content.",
                "Please guess the scene from the audio and provide several possibilities for the main content.",
                "Based on this audio, infer the scene and list some possibilities for its main content.",
                "Please analyze the audio, guess the scene, and suggest some possibilities regarding the main content.",
                "Try to guess the scene based on the audio and present several possibilities for the main content."
            ],
        "clotho_dev":
            [ 
                "Suggest some possibilities for the main content based on the audio.",
                "Please list a few possibilities for the main content based on the audio.",
                "Provide some possibilities regarding the main content based on this audio.",
                "Please speculate on several possibilities for the main content based on the audio.",
                "After listening to the audio, try to present some possibilities for the main content."
            ],
        "audiocaps": # 仅一个caption
            [ 
                "Summarize the main content of the audio.",
                "Please sum up the main content of the audio.",
                "Provide the most possible main content of this audio.",
                "Please speculate the main content based on the audio.",
                "After listening to the audio, try to present the main content."
            ],
        "meld_train":
            [
                "Identify the speech content and speculate on the emotions and sentiment involved.",
                "Please analyze the spoken content and infer the emotions and sentiments expressed.",
                "Recognize the speech content and try to guess the emotions and sentiments conveyed.",
                "Please discern the speech content and speculate on the emotional and sentiment states.",
                "Identify the content of the speech and estimate the emotions and sentiments conveyed."
            ],
        "vocalsound_normalover1_train":
            [
                "Based on the speaker's content, speculate on their gender, condition, age range, and health status.",
                "Please analyze the speaker's content and make guesses about their gender, state, age group, and health condition.",
                "Based on what this speaker has said, infer their gender, physical state, age range, and health condition.",
                "Based on the content from this speaker, speculate on their gender, state, age category, and health condition.",
                "Estimate the speaker's gender, physical state, age range, and health condition based on their content."
            ],  
        "commonvoice_gender_age_en_train":
            [
                "Based on the speaker's content, speculate on their gender, age range.",
                "Please analyze the speaker's content and make guesses about their gender and age group.",
                "Based on what this speaker has said, infer their gender, age range.",
                "Based on the content from this speaker, speculate on their gender and age category.",
                "Estimate the speaker's gender and age range based on their content."
            ],
        "commonvoice_gender_age_zh_train": # 语音内容为中文，但分类结果是英文
            [
                "Based on the speaker's content, speculate on their gender, age range.",
                "Please analyze the speaker's content and make guesses about their gender and age group.",
                "Based on what this speaker has said, infer their gender, age range.",
                "Based on the content from this speaker, speculate on their gender and age category.",
                "Estimate the speaker's gender and age range based on their content."
            ],
        "iemocap_train":
            [
                "Based on the audio, please infer the speaker’s emotions and identify the content of the speech.",
                "Please analyze the audio to estimate the speaker’s emotions and recognize what they are saying.",
                "From the audio, kindly deduce the speaker’s emotional state and identify the speech content.",
                "Using the audio, please try to infer the speaker's emotions and determine what is being spoken.",
                "Please infer the emotions and spoken content by analyzing the audio.",
            ],
        "m3ed_train":
            [
                "基于这段音频，判断说话人的情感、年龄、性别，并识别文本内容。",
                "分析这段音频，估计说话人的情感、年龄、性别、并识别语音说了什么。",
                "从音频中仔细分析说话人的情感状态、年龄、性别，并识别语音的文字内容。",
                "使用这段音频来尝试推断说话人的情感、年龄、性别，并识别出这段语音说了什么。",
                "通过分析这段语音，推断说话人的情感、年龄、性别和语音内容。",
            ],
        "audioset_train":
            [
                "Use one or a few keywords to describe the content or scene of this audio.",
                "Please characterize this sound’s content or setting with one or several key terms.",
                "Describe the content or scene of this audio segment using one or more keywords.",
                "Utilize one or multiple keywords to convey the audio's content or the associated scene.",
                "Provide a description of the content or atmosphere of this sound with a single keyword or a few key phrases.",
            ],
        "cochlscene_train":
            [
                "Use one word to describe the scene of this audio.",
                "Please characterize this sound’s setting with one key term.",
                "Describe the scene of this audio segment using one keyword.",
                "Utilize one keyword to convey the audio's scene.",
                "Provide a description of the scene of this sound with a single keyword.",
            ],
        "tut2017_train_ASR":
            [
                "Use one or several words to describe the scene of this audio.",
                "Please characterize this sound’s setting with one or several key terms.",
                "Describe the scene of this audio segment using one or more keywords.",
                "Utilize one or multiple keywords to convey the audio's scene.",
                "Provide a description of the scene of this sound with a single keyword or a few key phrases.",
            ],
        "covosten2zh_train":
            [
                "请将音频内容识别出来并翻译成中文。",
                "请识别音频中的语言并将其翻译成汉语。",
                "请听取音频，识别语言并翻译成中文。",  
                "请将音频中的语言识别出来并翻译成汉语。",
                "请听音频内容，识别语言并翻译成中文。",
            ],  
        "covostzh2en_train":
            [
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
                "Please identify the language in the audio and translate it into English.",
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
            ],
        "covost_en2zh_single":
            [
                "请将音频内容识别出来并翻译成中文。",
                "请识别音频中的语言并将其翻译成汉语。",
                "请听取音频，识别语言并翻译成中文。",  
                "请将音频中的语言识别出来并翻译成汉语。",
                "请听音频内容，识别语言并翻译成中文。",
            ],  
        "covost_zh2en_single":
            [
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
                "Please identify the language in the audio and translate it into English.",
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
            ],
        # 采样
        "covosten2zh_100":
            [
                "请将音频内容识别出来并翻译成中文。",
                "请识别音频中的语言并将其翻译成汉语。",
                "请听取音频，识别语言并翻译成中文。",  
                "请将音频中的语言识别出来并翻译成汉语。",
                "请听音频内容，识别语言并翻译成中文。",
            ],  
        "covostzh2en_100":
            [
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
                "Please identify the language in the audio and translate it into English.",
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
            ],
        "cochlscene_50":
            [
                "Use one word to describe the scene of this audio.",
                "Please characterize this sound’s setting with one key term.",
                "Describe the scene of this audio segment using one keyword.",
                "Utilize one keyword to convey the audio's scene.",
                "Provide a description of the scene of this sound with a single keyword.",
            ],
        "cochlscene_shuffle":
            [
                "Use one word to describe the scene of this audio.",
                "Please characterize this sound’s setting with one key term.",
                "Describe the scene of this audio segment using one keyword.",
                "Utilize one keyword to convey the audio's scene.",
                "Provide a description of the scene of this sound with a single keyword.",
            ],
        "desed": # 仅一个标签
            [ 
                "Use one keyword to describe the content or scene of this audio.",
                "Please characterize this sound’s content or setting with one key term.",
                "Describe the content or scene of this audio segment using one keyword.",
                "Utilize one keyword to convey the audio's content or the associated scene.",
                "Provide a description of the content or atmosphere of this sound with a single keyword.",
            ],
        "vocalsound_50":
            [
                "Based on the speaker's content, speculate on their gender, condition, age range, and health status.",
                "Please analyze the speaker's content and make guesses about their gender, state, age group, and health condition.",
                "Based on what this speaker has said, infer their gender, physical state, age range, and health condition.",
                "Based on the content from this speaker, speculate on their gender, state, age category, and health condition.",
                "Estimate the speaker's gender, physical state, age range, and health condition based on their content."
            ],  

    }
    if dataset_name not in prompt_list_dict:
        return ""
    return random.choice(prompt_list_dict[dataset_name])

def has_punctuation(text):
    # 正则表达式：匹配英文和中文标点符号
    pattern = r'[，。！？；：、．.,!?:;]'
    if re.search(pattern, text):
        return True
    else:
        return False

def is_chinese(text_content):
    if len(re.findall(r'[\u4e00-\u9fff]+', text_content)) > 0:
        return True
    else:
        return False

def has_chinese_and_english(text):
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]')
    english_pattern = re.compile(r'\b[a-zA-Z]+\b')
    has_chinese = bool(chinese_pattern.search(text))
    has_english = bool(english_pattern.search(text))
    return has_chinese and has_english

def len_continuous_english_sequence(text):
    tokens = re.findall(r'[\u4e00-\u9fff]|[a-zA-Z]+', text)
    max_count = 0
    current_count = 0
    for token in tokens:
        if re.match(r'[a-zA-Z]+', token):  # Check if the token is an English word
            current_count += 1
            max_count = max(max_count, current_count)
        else:
            current_count = 0  # Reset count if not an English word
    return max_count

def langdetect(sentence):
    if len(re.findall(r'[\u4e00-\u9fff]+', sentence)) > 0:
        return 'zh-cn'
    else:
        return 'en'
    
def detect_main_language(text_content):
    text_content = text_content.replace(' ', '')
    chinese_characters = re.findall(r'[\u4e00-\u9fff\u3400-\u4dbf\u20000-\u2a6df\u2a700-\u2b73f\u2b740-\u2b81f\u2b820-\u2ceaf\u2ceb0-\u2ebef]', text_content)
    english_characters = re.findall(r'[a-zA-Z]', text_content)
    
    num_chinese = len(chinese_characters)
    num_english = len(english_characters)
    
    total_characters = len(text_content)
    
    if total_characters == 0:
        chinese_ratio = 0
        english_ratio = 0
    else:
        chinese_ratio = num_chinese / total_characters
        english_ratio = num_english / total_characters

    if english_ratio > 0.8:
        return "English"
    elif chinese_ratio > 0.5:
        return "Chinese"
    else:
        return "Other"

def filter_dup_line(sentence):
    lang = langdetect(sentence)
    flag = True
    max_count, length = limit_repeated_words(sentence, lang)
    if length > 3:
        if max_count / length > 0.5:
            flag = False

    return flag

def limit_repeated_words(sentence, lang):
    sentence = re.sub(r'[^\w\s\u4e00-\u9fff]', '', sentence)
    if lang == 'en':
        words = sentence.split()
    elif lang == 'zh-cn':
        words = list(sentence)
    length = len(words)
    prev_word = None
    count = 0
    max_times = 0

    for word in words:
        if word == prev_word:
            count += 1
        else:
            count = 1
            prev_word = word
        if count > max_times:
            max_times = count

    return max_times, length

def filter_dup_punctuation(content):
    flag = True
    reg_punc = r"[,，.。;；?？:：!！\'\"“‘]{2,}"
    # 这里加一个或者以这些符号开始
    if re.search(reg_punc, content):
        flag = False

    return flag

def audio_seconds_token_rate(audio_seconds, tokens):
    flag = True
    rate = audio_seconds/tokens
    
    if rate < 0.09 and rate > 0.71:
        flag = False
        
    return flag

def filter_special_punc(content):
    special_punc = r"[（）【】<202d><202c>‡‖‒†]"
    cleaned_content = re.sub(special_punc, ' ', content)
    return cleaned_content

def merge_adjacent_conversations(conversations, trim_last_user=True):
    if not conversations:
        return []

    # for conv in conversations:
    #     if conv['role'] == 'system':
    #         conv['role'] = 'user'

    merged_conversations = conversations
    # current_role = conversations[0]['role']
    # current_content = []

    # for conversation in conversations:
    #     role = conversation['role']
    #     if role == current_role:
    #             current_content.extend(conversation['content'])
    #     else:
    #             merged_conversations.append({'role': current_role, 'content': current_content})
    #             current_role = role
    #             current_content = conversation['content']

    # if current_role == 'assistant':
    #     merged_conversations.append({'role': current_role, 'content': current_content})
    
    # if not trim_last_user and current_role == 'user':
    #     merged_conversations.append({'role': current_role, 'content': current_content})


    for conv in merged_conversations:
        texts = []
        audios = []
        for content in conv['content']:
            if 'text' in content:
                texts.append(content['text'])
            if 'audio_buffer' in content:
                audios.append(content['audio_buffer'])
        
        if conv['role'] == 'assistant':
            combined_content = []
            conbined_audio_buffer = None
            conbined_text = ' '.join(texts)
            conbined_text = conbined_text.replace('  ', ' ')
            
            if len(audios) > 1:
                conbined_audio_buffer = concat_audio_segments(audios, return_wav=False)
            elif len(audios) == 1:
                conbined_audio_buffer = audios[0]
            
            if has_chinese_and_english(conbined_text):
                if len_continuous_english_sequence(conbined_text) > 2:
                    return []
            if texts:
                if not filter_dup_line(conbined_text):
                    return []
                item = {
                    'type': 'text',
                    'text': conbined_text,
                }
                if conbined_audio_buffer and calculate_audio_duration(audio_buffer=conbined_audio_buffer)>1:
                    if calculate_audio_duration(audio_buffer=conbined_audio_buffer) < 2 and random.random() < 0.2:
                        pass
                    else:
                        item['audio_buffer'] = conbined_audio_buffer
                combined_content.append(item)
            conv['content'] = combined_content
        else:  # user
            pass
            # combined_content = []
            # conbined_text = ' '.join(texts)
            # conbined_text = conbined_text.replace('  ', ' ').strip()
            # conbined_audio_buffer = concat_audio_segments(audios, return_wav=False)
            # if texts != '':
            #     combined_content.append({'type': 'text', 'text': conbined_text})
            # if audios:
            #     conbined_audio_buffer = concat_audio_segments(audios, return_wav=False)
            #     combined_content.append({'type': 'audio_buffer', 'audio_buffer': conbined_audio_buffer})
            # conv['content'] = combined_content
    merged_conversations = handle_conversations(merged_conversations)
    return merged_conversations

def get_interval(tokens):
    prev_time = None
    intervals_time = []
    intervals_idx = []
    for idx, item in enumerate(tokens):
        if item.stop:
            prev_time = int(item.stop)/1000
        if has_punctuation(item.text):
            intervals_time.append(prev_time)
            intervals_idx.append(idx)
    if len(intervals_time) < 2:
        return None, None, None
    sample_idx = random.randint(0, len(intervals_time) - 2) # exclude last one
    head, tail = "", ""
    for idx, item in enumerate(tokens):
        if not is_chinese(item.text):
            item.text = item.text + ' '
        if idx > intervals_idx[sample_idx]:
            tail += item.text
        else:
            head += item.text
    return intervals_time[sample_idx], head.strip(), tail.strip()

def calculate_audio_duration(audio_buffer) -> float:
    """
    使用 librosa 计算音频缓冲区的持续时间。

    参数：
    - audio_buffer: bytes 类型的音频数据（如 WAV 文件的二进制内容）。
    
    返回：
    - float: 音频的持续时间（秒）。
    """
    try:
        buffer = io.BytesIO(audio_buffer)
        y, sr = librosa.load(buffer, sr=None, mono=True)  # sr=None 保持原采样率
        s = y.shape[0] // sr
        buffer.seek(0)
        buffer.close()

        return math.ceil(s)

    except Exception as e:
        print(f"Error calculating duration: {e}")
        return 0.0

def extract_audio_segment(audio_buffer, start_time, duration):
    """
    使用 librosa 从音频缓冲区中提取指定时间段的片段。
    
    参数：
        audio_buffer: bytes 类型的音频数据（如 WAV 文件的二进制内容）or tuple(numpy.ndarray, sample_rate)。
        start_time: 开始时间（秒）。
        duration: 提取的片段持续时间（秒）。
    
    返回：
        bytes: 提取的音频片段的二进制数据。
    """
    try:
        if isinstance(audio_buffer, tuple):
            y, sr = audio_buffer
        else:
            buffer = io.BytesIO(audio_buffer)
            y, sr = librosa.load(buffer, sr=None, mono=True)
            buffer.seek(0)
            buffer.close()

        start_sample = int(start_time * sr)
        end_sample = int((start_time + duration) * sr)

        segment = y[start_sample:end_sample]

        segment_buffer = io.BytesIO()
        sf.write(segment_buffer, segment, sr, format='WAV')
        buffer = segment_buffer.getvalue()
        segment_buffer.seek(0)
        segment_buffer.close()

        return buffer

    except Exception as e:
        print(f"Error extracting audio segment: {e}")
        return None

def generate_dummy_audio():
    sample_rate = 16000
    duration = 1  
    audio_data = np.zeros(int(sample_rate * duration))
    byte_io = io.BytesIO()
    sf.write(byte_io, audio_data, sample_rate, format='WAV')
    wav_bytes = byte_io.getvalue()
    byte_io.seek(0)
    byte_io.close()
    return wav_bytes

def concat_audio_segments(audio_buffers, return_wav=False):
    """
    将多个音频片段拼接成一个长片段 
    args：
        audio_buffers: list[bytes] 类型的音频数据（如 WAV 文件的二进制内容）。
    return：
        bytes or tuple(numpy.ndarray,sr): 拼接的音频片段的数据。
    """
    try:
        res = []
        for audio_buffer in audio_buffers:
            audio_data = io.BytesIO(audio_buffer)
            y, sr = librosa.load(audio_data, sr=None, mono=True)
            res.append(y)
            audio_data.seek(0)
            audio_data.close()
        res = np.concatenate(res)
        if return_wav:
            return (res,sr)

        res_buffer = io.BytesIO()
        sf.write(res_buffer, res, sr, format='WAV')
        buffer = res_buffer.getvalue()
        res_buffer.seek(0)
        res_buffer.close()

        return buffer
    except Exception as e:
        logger.warning(f"Error concat audio segments: {e}")
        return None

def trim_audio(audio_bytes, lowerbound=5, upperbound=10):
    with io.BytesIO(audio_bytes) as buf:
        audio, sr = librosa.load(buf, sr=None)
    audio_length_seconds = len(audio) / sr
    if audio_length_seconds <= lowerbound:
        return audio_bytes
    target_length_seconds = np.random.uniform(lowerbound, min(upperbound, audio_length_seconds))
    target_length_samples = int(target_length_seconds * sr)
    max_start_sample = len(audio) - target_length_samples
    start_sample = np.random.randint(0, max_start_sample + 1)
    end_sample = start_sample + target_length_samples
    trimmed_audio = audio[start_sample:end_sample]
    with io.BytesIO() as output_buffer:
        sf.write(output_buffer, trimmed_audio, sr, format='WAV')
        trimmed_audio_bytes = output_buffer.getvalue()
    return trimmed_audio_bytes

def load_speaker(speaker_id, speaker_dir='/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/4o_voice', target_sr=16000):
    speaker_path = os.path.join(speaker_dir, str(speaker_id))
    mp3_files = [f for f in os.listdir(speaker_path) if f.endswith('.mp3')]
    if not mp3_files:
        print(f"No MP3 files found for speaker {speaker_id} in directory {speaker_path}")
        return None
    selected_mp3 = random.choice(mp3_files)
    mp3_path = os.path.join(speaker_path, selected_mp3)
    audio, sr = librosa.load(mp3_path, sr=None)
    if sr != target_sr:
        audio = librosa.resample(audio, sr, target_sr)
    with io.BytesIO() as wav_buffer:
        sf.write(wav_buffer, audio, sr, format='WAV')
        speaker_audio_bytes = wav_buffer.getvalue()
        return speaker_audio_bytes

def get_random_gpt4o_prompts(prompt_dir='3o_prompts'):
    # current_dir = os.path.dirname(os.path.abspath(__file__))
    # prompt_path = os.path.join(current_dir, prompt_dir)
    # if not os.path.exists(prompt_path):
    #     raise ValueError(f"提示词目录 {prompt_path} 不存在")
    if prompt_dir == '3o_prompts':
        prompt_path = '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/3o_prompts/'
    elif prompt_dir == '4o_prompts':
        prompt_path = '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/4o_prompts/'
    elif prompt_dir == 'tone_color':
        prompt_path = '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/tone/'
    elif prompt_dir == 'tone_4o':
        prompt_path = '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/tone_4o/'
    elif prompt_dir == 'ENUseZH':
        prompt_path = '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/4o_prompt_for_eval_zh'
    # prompt_path = '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/3o_prompts/'

    prompt_files = [f for f in os.listdir(prompt_path) if os.path.join(prompt_path, f).endswith('.wav')]

    if not prompt_files:
        raise ValueError(f"提示词目录 {prompt_path} 为空")
    
    chosen_file = random.choice(prompt_files)
    
    with open(os.path.join(prompt_path, chosen_file), 'rb') as f:
        prompt_bytes = f.read()

    duration = calculate_audio_duration(prompt_bytes)
    if duration > 10:
        random_start = random.randint(0, duration - 7)
        prompt_bytes = extract_audio_segment(prompt_bytes, random_start, 7)
    return prompt_bytes

def load_audio_prompts(prompt_dir='3o_prompts'):
    prompt_base = '/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/'
    if isinstance(prompt_dir, str):
            prompt_dir = [prompt_dir]
    
    prompt_files = []
    for d in prompt_dir:
        prompt_path = os.path.join('/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/data/', d) # 3o_prompts or 4o_prompts
        prompt_files.extend(glob.glob(prompt_path + '/**/*.wav', recursive=True))
        prompt_files.extend(glob.glob(prompt_path + '/**/*.mp3', recursive=True))

    if not prompt_files:
        raise ValueError(f"Audio prompt path {prompt_path} is empty.")
    
    audio_prompts = []
    for fname in prompt_files:
        with open(os.path.join(prompt_path, fname), 'rb') as f:
            prompt_bytes = f.read()
            audio_prompts.append(prompt_bytes)
    logger.info(f"Load audio prompts: {len(audio_prompts)}")
    return audio_prompts

def has_user_and_assistant(conversations):
    roles = set(c['role'] for c in conversations)
    return 'user' in roles and 'assistant' in roles

def is_within_llm_token_limit(estimated_tokens, max_tokens, threshold=0.8):
    """
    判断 estimated_tokens 是否在 max_tokens 的 threshold 比例范围内。

    :param estimated_tokens: int, 估算的 LLM token 数量
    :param max_tokens: int, LLM 最大允许的 token 数
    :param threshold: float, 阈值比例，默认为 0.8
    :return: bool, 如果 estimated_tokens 小于 max_tokens 的 threshold 值，则返回 True
    """
    # 如果 不满足 返回 True
    return estimated_tokens < (max_tokens * threshold)

class BaseProcessor:
    def __init__(self, prompt: str, requires_audio_input: bool, requires_audio_output: bool, llm_audio_token_rate=25, llm_max_token=4096, llm_tokenizer=None, **kwargs):
        self.inference_mode = False
        self.llm_audio_token_rate = llm_audio_token_rate
        self.llm_max_token = llm_max_token
        self.llm_tokenizer = llm_tokenizer
        self.prompt = prompt
        self.requires_audio_input = requires_audio_input
        self.requires_audio_output = requires_audio_output
        self.max_tts_audios = 30
        self.dataset_name = kwargs.get("dataset_name", None)
        # self.audio_prompt = get_random_gpt4o_prompts()
        self.audio_dummy = generate_dummy_audio()
    def validate_data(self, data):
        if not data.messages:
            raise ValueError(f"Data is empty. Skipped, a new dataset item will be used, training will not halt. in {self.dataset_name}")

    def process_message(self, msg, conversations, estimated_llm_token_num) -> int:
        raise NotImplementedError

    def create_conversation_entries(self, audio_buffer, text, role, user_audio_buffer=None):
        entries = []
        if role == "User":
            if self.requires_audio_input and audio_buffer:
                if user_audio_buffer:
                    entries.append({"role": "user", "content": [
                        {"type": "audio", "audio_buffer": audio_buffer},
                        {"type": "audio", "audio_buffer": user_audio_buffer}
                    ]})
                else:
                    entries.append({"role": "user", "content": [
                            {"type": "text", "text": text},
                            {"type": "audio", "audio_buffer": audio_buffer}
                        ]})
            else:
                entries.append({"role": "user", "content": [{"type": "text", "text": text}]})
        elif role == "AI" and self.requires_audio_output:
            entries.append({"role": "assistant", "content": [{"type": "text", "text": text, "audio_buffer": audio_buffer}]})
        else:
            entries.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        return entries
    
    def generate_dummy_audio(self):
        sample_rate = 16000
        duration = 1  
        audio_data = np.zeros(int(sample_rate * duration))
        byte_io = io.BytesIO()
        sf.write(byte_io, audio_data, sample_rate, format='WAV')
        wav_bytes = byte_io.getvalue()
        byte_io.seek(0)
        byte_io.close()
        return wav_bytes
    def extract_audio_segment(self, audio_buffer, start_time, duration):
        """
        使用 librosa 从音频缓冲区中提取指定时间段的片段。
        
        参数：
            audio_buffer: bytes 类型的音频数据（如 WAV 文件的二进制内容）or tuple(numpy.ndarray, sample_rate)。
            start_time: 开始时间（秒）。
            duration: 提取的片段持续时间（秒）。
        
        返回：
            bytes: 提取的音频片段的二进制数据。
        """
        try:
            if isinstance(audio_buffer, tuple):
                y, sr = audio_buffer
            else:
                audio_data = io.BytesIO(audio_buffer)
                y, sr = librosa.load(audio_data, sr=None, mono=True)
                audio_data.seek(0)
                audio_data.close()

            start_sample = int(start_time * sr)
            end_sample = int((start_time + duration) * sr)

            segment = y[start_sample:end_sample]

            segment_buffer = io.BytesIO()
            sf.write(segment_buffer, segment, sr, format='WAV')

            buffer = segment_buffer.getvalue()
            segment_buffer.seek(0)
            segment_buffer.close()
            return buffer

        except Exception as e:
            print(f"Error extracting audio segment: {e}")
            return None

    def concat_audio_segments(self, audio_buffers, return_wav=True):
        """
        将多个音频片段拼接成一个长片段 
        args：
            audio_buffers: list[bytes] 类型的音频数据（如 WAV 文件的二进制内容）。
        return：
            bytes or tuple(numpy.ndarray,sr): 拼接的音频片段的数据。
        """
        try:
            res = []
            for audio_buffer in audio_buffers:
                audio_data = io.BytesIO(audio_buffer)
                y, sr = librosa.load(audio_data, sr=None, mono=True)
                res.append(y)
                audio_data.seek(0)
                audio_data.close(0)

            res = np.concatenate(res)
            if not return_wav:
                return (res,sr)

            res_buffer = io.BytesIO()
            sf.write(res_buffer, res, sr, format='WAV')
            buffer = res_buffer.getvalue()
            res_buffer.seek(0)
            res_buffer.close()
            return buffer
        except Exception as e:
            logger.warning(f"Error concat audio segments: {e}")
            return None

        except Exception as e:
            print(f"Error extracting audio segment: {e}")
            return None
    def calculate_audio_duration(self, audio_buffer) -> float:
        """
        使用 librosa 计算音频缓冲区的持续时间。

        参数：
        - audio_buffer: bytes 类型的音频数据（如 WAV 文件的二进制内容）。
        
        返回：
        - float: 音频的持续时间（秒）。
        """
        try:
            audio_data = io.BytesIO(audio_buffer)

            y, sr = librosa.load(audio_data, sr=None, mono=True)  # sr=None 保持原采样率

            audio_data.seek(0)
            audio_data.close()
            return librosa.get_duration(y=y, sr=sr)
        except Exception as e:
            print(f"Error calculating duration: {e}")
            return 0.0
    def tokenize_text(self, text: str) -> int:
        return len(self.llm_tokenizer.encode(text))

    def initialize_conversation(self, prompt: str, audio_buffer=None, suffix = None, role="system") -> Tuple[List[Dict[str, Any]], int]:
        """
        初始化对话，根据是否有音频决定是否添加音频内容。
        """
        content = [{"type": "text", "text": prompt}]

        if audio_buffer:
            content.append({"type": "audio", "audio_buffer": audio_buffer})

        if suffix is not None:
            content.append({"type": "text", "text": suffix})

        conversations = [{"role": role, "content": content}]

        text_prompt_tokens = self.llm_tokenizer.encode(prompt+suffix) if suffix else self.llm_tokenizer.encode(prompt)
        duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0

        estimated_llm_token_num = len(text_prompt_tokens) + 20 + duration * self.llm_audio_token_rate

        return conversations, estimated_llm_token_num

    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        if self.inference_mode:
            random.seed(42)
        self.validate_data(data)

        used_num_msgs = 0
        while used_num_msgs < len(data.messages):
            # if random.random() < 0.001:
            #     audio_prompt = self.audio_prompt
            #     text_prompt = get_VoiceCloning_Prompt_v2()
            #     conversations, estimated_llm_token_num = self.initialize_conversation(text_prompt, audio_buffer=audio_prompt)
            # if random.random() < 0.001:
            #     audio_prompt = self.audio_dummy
            #     text_prompt = get_VoiceCloning_Prompt_v2()
            #     conversations, estimated_llm_token_num = self.initialize_conversation(text_prompt, audio_buffer=audio_prompt)
            # else:
            conversations, estimated_llm_token_num = [] , 0
            num_tts_audios = 0
            for msg in data.messages[used_num_msgs:]:
                if num_tts_audios >= self.max_tts_audios:
                    break
                used_num_msgs += 1

                try:
                    new_tokens = self.process_message(msg, conversations, estimated_llm_token_num)
                except Exception as e:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in {e}")
                    break
                
                if new_tokens == 0:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in new token == 0 in {self.dataset_name}")
                    break
                if new_tokens == -1:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in tokens out of max_length in {self.dataset_name}")
                    # used_num_msgs -= 1
                    break
                if new_tokens == -1:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in tokens out of max_length")
                    # used_num_msgs -= 1
                    break
                estimated_llm_token_num += new_tokens
                num_tts_audios += 1
                
                if (is_within_llm_token_limit(estimated_tokens=estimated_llm_token_num, max_tokens=self.llm_max_token, threshold=0.9)
                    and has_user_and_assistant(conversations) and random.random() > 0.2):
                        conversations = merge_adjacent_conversations(conversations)
                        yield [conversations,{'has_audio_input': True}]
                        conversations = []
                        break
            if is_within_llm_token_limit(estimated_tokens=estimated_llm_token_num, max_tokens=self.llm_max_token, threshold=0.9) and has_user_and_assistant(conversations):
                conversations = merge_adjacent_conversations(conversations)
                yield [conversations,{'has_audio_input': True}]
                conversations = []
        if is_within_llm_token_limit(estimated_tokens=estimated_llm_token_num, max_tokens=self.llm_max_token, threshold=0.9) and has_user_and_assistant(conversations):
            conversations = merge_adjacent_conversations(conversations)
            yield [conversations,{'has_audio_input': True}]
        

class ASRProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=True, requires_audio_output=False, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
        # with open("/datasets/zhihu-hdfs/user/tc_agi/wanghaoyu/data/audio_prompt/data.pickle", 'rb') as f:
        #     self.audio_prompt_dict = pickle.load(f)

    def process_message(self, msg, conversations, estimated_llm_token_num) -> int:
        audio_buffer = msg.content[0].value.wav
        text_content = msg.content[0].value.text
        if self.dataset_name == 'aishell_1_ASR_train-shards_0_1_1':
            text_content = text_content.replace(' ','')
        if len(re.findall(r'[\u4e00-\u9fff]+', text_content)) > 0:
            prompt = get_ASR_Prompt(self.dataset_name, language='zh')
        else:
            prompt = get_ASR_Prompt(self.dataset_name)

        text_content = text_content.replace('Based on the audio you provided, the transcript of the audio in Engilish is:', '').strip()

        if "audio_prompt" not in self.dataset_name:
            duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
            if duration > 30 or duration < 0.2:
                return 0
            tokens_text = self.tokenize_text(text_content)
            token_prompt = self.tokenize_text(prompt)
            tokens = tokens_text + token_prompt
            new_tokens = tokens_text + token_prompt  + duration * self.llm_audio_token_rate + 20
            if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
            # if (new_tokens + estimated_llm_token_num) > self.llm_max_token * 0.8:
                if random.random() < 0.01:
                    print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
                return -1
            
            conversations.extend(self.create_conversation_entries(audio_buffer, prompt, "User"))
            conversations.extend(self.create_conversation_entries(audio_buffer, text_content, "AI"))
            return new_tokens
        else:
            raise ValueError(f"Audio prompt not supported in {self.dataset_name}")
        # else:
        #     audio_prompt_buffer = random.choice(self.audio_prompt_dict[prompt])
        #     audio_prompt_duration = calculate_audio_duration(audio_prompt_buffer)
        #     duration = audio_prompt_duration + calculate_audio_duration(audio_buffer) if audio_buffer else 0
        #     if duration > 30 or duration < 0.2:
        #         return 0
        #     tokens_text = self.tokenize_text(text_content)
        #     new_tokens = tokens_text + duration * self.llm_audio_token_rate + 20
        #     if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
        #     # if (new_tokens + estimated_llm_token_num) > self.llm_max_token * 0.8:
        #         if random.random() < 0.01:
        #             print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
        #         return -1
            
        #     conversations.extend(self.create_conversation_entries(audio_buffer, prompt, "User", user_audio_buffer=audio_prompt_buffer))
        #     conversations.extend(self.create_conversation_entries(audio_buffer, text_content, "AI"))
        #     return new_tokens

class ASRNormProcessor(ASRProcessor):
    def process_message(self, msg, conversations, estimated_llm_token_num) -> int:
        audio_buffer = msg.content[0].value.wav
        text_content = msg.content[0].value.text
        if self.dataset_name == 'aishell_1_ASR_train-shards_0_2':
            text_content = text_content.replace(' ','')
        if len(re.findall(r'[\u4e00-\u9fff]+', text_content)) > 0:
            prompt = get_ASR_Prompt(self.dataset_name, language='zh') + " 英文请全小写"
        else:
            prompt = get_ASR_Prompt(self.dataset_name) + " Please output in lower case."

        duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
        if duration > 30 or duration < 0.2:
            return 0
        tokens_text = self.tokenize_text(text_content)
        token_prompt = self.tokenize_text(prompt)
        tokens = tokens_text + token_prompt
        new_tokens = tokens_text + token_prompt  + duration * self.llm_audio_token_rate + 20
        
        if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return 0
        
        conversations.extend(self.create_conversation_entries(audio_buffer, prompt, "User"))
        conversations.extend(self.create_conversation_entries(audio_buffer, text_content.lower(), "AI"))
        return new_tokens

class MimicProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
    def process_message(self, msg, conversations, estimated_llm_token_num) -> int:
        text_content = msg.content[0].value.text
        text_content = text_content.replace("Based on the audio you provided, the transcript of the audio in Engilish is: ", "")
        if len(msg.content) > 1 and msg.content[1].value.wav:
            audio_buffer = msg.content[1].value.wav
        else:
            audio_buffer = msg.content[0].value.wav
            
        if 'giga' in self.dataset_name or 'wenet' in self.dataset_name:
            if len(re.findall(r'[\u4e00-\u9fff]+', text_content)) > 0:
                prompt = get_ASR_Prompt(self.dataset_name, language='zh')
            else:
                prompt = get_ASR_Prompt(self.dataset_name)
        else:
            prompt = get_Mimic_Prompt()
            
        duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
        
        if duration > 30 or duration < 0.5:
            return 0
        tokens_text = self.tokenize_text(text_content)
        token_prompt = self.tokenize_text(prompt)
        tokens = tokens_text + token_prompt
        new_tokens = tokens_text + token_prompt  + duration * self.llm_audio_token_rate + 20
        
        if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens_text + token_prompt} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return 0
        for role in ["User", "AI"]:
            if role == "User":
                audio_buffer = msg.content[0].value.wav
                text_content = prompt
            elif role == "AI":
                text_content = msg.content[0].value.text
                if len(msg.content) > 1 and msg.content[1].value.wav:
                    audio_buffer = msg.content[1].value.wav
                else:
                    audio_buffer = msg.content[0].value.wav
            if self.requires_audio_input and audio_buffer is None:
                return 0
            
            conversations.extend(self.create_conversation_entries(audio_buffer, text_content, role))
        return new_tokens
    
class WXMimicProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
    def process_message(self, msg, conversations, estimated_llm_token_num) -> int:
        if "speak" not in msg.role.lower():
            return -5
        text_content = msg.content[0].value.text
        if len(msg.content) > 1 and msg.content[1].value.wav:
            audio_buffer = msg.content[1].value.wav
        else:
            audio_buffer = msg.content[0].value.wav
            
        if 'giga' in self.dataset_name or 'wenet' in self.dataset_name:
            if len(re.findall(r'[\u4e00-\u9fff]+', text_content)) > 0:
                prompt = get_ASR_Prompt(self.dataset_name, language='zh')
            else:
                prompt = get_ASR_Prompt(self.dataset_name)
        else:
            prompt = get_Mimic_Prompt()
            
        duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
        if duration < 0.5:
            return -2
        
        # if not filter_dup_line(text_content):
            # return -4
        if not filter_dup_punctuation(text_content):
            return -4
        
        text_content = filter_special_punc(text_content)

        if duration >= 30 or duration < 0.5:
            return 0
        
        tokens_text = self.tokenize_text(text_content)
        token_prompt = self.tokenize_text(prompt)
        tokens = tokens_text + token_prompt
        new_tokens = tokens_text + token_prompt  + duration * self.llm_audio_token_rate + 20
        if not audio_seconds_token_rate(duration, tokens):
            return -3
        if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token,threshold=0.2):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens_text + token_prompt} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return 0
        for role in ["User", "AI"]:
            if role == "User":
                audio_buffer = msg.content[0].value.wav
                text = prompt
            elif role == "AI":
                text = text_content
                if len(msg.content) > 1 and msg.content[1].value.wav:
                    audio_buffer = msg.content[1].value.wav
                else:
                    audio_buffer = msg.content[0].value.wav
            if self.requires_audio_input and audio_buffer is None:
                return 0
            
            conversations.extend(self.create_conversation_entries(audio_buffer, text, role))
        return new_tokens
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        conversations = []
        
        used_num_msgs = 0
        while used_num_msgs < len(data.messages):
            conversations, estimated_llm_token_num = [] , 0
            num_tts_audios = 0
            for msg in data.messages[used_num_msgs:]:
                if num_tts_audios >= 15:
                    break
                used_num_msgs += 1

                try:
                    new_tokens = self.process_message(msg, conversations, estimated_llm_token_num)
                except Exception as e:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in {e}")
                    break
                if new_tokens == 0:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in new token == 0 in {self.dataset_name}")
                    break
                if new_tokens == -1:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in tokens out of max_length in {self.dataset_name}")
                    break
                if new_tokens == -5:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in no spk {self.dataset_name}")
                    break

                estimated_llm_token_num += new_tokens
                num_tts_audios += 1
                
                if (is_within_llm_token_limit(estimated_tokens=estimated_llm_token_num, max_tokens=self.llm_max_token, threshold=0.9)
                    and has_user_and_assistant(conversations)):
                        yield [conversations,{'has_audio_input': True}]
                        conversations = []
                        break
                
            if is_within_llm_token_limit(estimated_tokens=estimated_llm_token_num, max_tokens=self.llm_max_token, threshold=0.9) and has_user_and_assistant(conversations):
                yield [conversations,{'has_audio_input': True}]
                conversations = []
        if is_within_llm_token_limit(estimated_tokens=estimated_llm_token_num, max_tokens=self.llm_max_token, threshold=0.9) and has_user_and_assistant(conversations):
            yield [conversations,{'has_audio_input': True}]

class WXCMimicProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
    def process_message(self, msg, conversations, estimated_llm_token_num) -> int:
        if msg.role != 'AI':
            return -6
        # print(msg.role)
        text_content = msg.content[0].value.text
        # print(text_content)
        if len(text_content) < 1:
            return -6
        if len(msg.content) > 1 and msg.content[1].value.wav:
            audio_buffer = msg.content[1].value.wav
        else:
            audio_buffer = msg.content[0].value.wav
        
        if not filter_dup_line(text_content):
            return -1
        if not filter_dup_punctuation(text_content):
            return -2
        text_content = filter_special_punc(text_content)
        if has_chinese_and_english(text_content):
            if len_continuous_english_sequence(text_content) > 2:
                return -3
        main_language = detect_main_language(text_content)
        # print(f"text_content: {text_content}")
        print(f"main_language: {main_language}")
        if main_language == 'Other':
            return -4
        if main_language == 'Chinese':
            text_content = text_content.replace(' ', '')
        if main_language == 'English':
            if all(len(word) == 1 for word in text_content.split()):
                # print(f"all len 1: {text_content}")
                return -5
            text_content = re.sub(r'\s+', ' ', text_content).strip()
        if 'giga' in self.dataset_name or 'wenet' in self.dataset_name:
            if len(re.findall(r'[\u4e00-\u9fff]+', text_content)) > 0:
                prompt = get_ASR_Prompt(self.dataset_name, language='zh')
            else:
                prompt = get_ASR_Prompt(self.dataset_name)
        else:
            prompt = get_Mimic_Prompt()
        duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
        
        if duration > 30 or duration < 0.5:
            return 0
        tokens_text = self.tokenize_text(text_content)
        token_prompt = self.tokenize_text(prompt)
        tokens = tokens_text + token_prompt
        new_tokens = tokens_text + token_prompt  + duration * self.llm_audio_token_rate + 20
        
        if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens_text + token_prompt} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return 0
        for role in ["User", "AI"]:
            if role == "User":
                audio_buffer = msg.content[0].value.wav
                text = prompt
            elif role == "AI":
                text = text_content
                if len(msg.content) > 1 and msg.content[1].value.wav:
                    audio_buffer = msg.content[1].value.wav
                else:
                    audio_buffer = msg.content[0].value.wav
            if self.requires_audio_input and audio_buffer is None:
                return 0
            
            conversations.extend(self.create_conversation_entries(audio_buffer, text, role))
        return new_tokens
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        conversations = []
        metadata = None
        metadata_msg = data.messages[-1]
        metadata = metadata_msg.content[0].value.text
        metadata_dict = json.loads(metadata)
        scalar_metric = calculate_quality_score(metadata_dict)
        
        if scalar_metric < METRIC_THRESHOLD: # 不符合要求的数据 不yield
            return
        
        used_num_msgs = 0
        while used_num_msgs < len(data.messages):
            conversations, estimated_llm_token_num = [] , 0
            num_tts_audios = 0
            for msg in data.messages[used_num_msgs:]:
                if msg.role == "METADATA":
                    used_num_msgs += 1
                    continue # metadata couldn't be processed
                if num_tts_audios >= self.max_tts_audios:
                    break
                used_num_msgs += 1

                try:
                    new_tokens = self.process_message(msg, conversations, estimated_llm_token_num)
                except Exception as e:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in {e}")
                    break
                
                if new_tokens == 0:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in new token == 0 in {self.dataset_name}")
                    break

                if new_tokens == -1:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in tokens out of max_length in {self.dataset_name}")
                    break

                estimated_llm_token_num += new_tokens
                num_tts_audios += 1
                
                if (is_within_llm_token_limit(estimated_tokens=estimated_llm_token_num, max_tokens=self.llm_max_token, threshold=0.9)
                    and has_user_and_assistant(conversations) and random.random() > 0.2):
                        yield [conversations,{'has_audio_input': True}]
                        conversations = []
                        break
                
            if is_within_llm_token_limit(estimated_tokens=estimated_llm_token_num, max_tokens=self.llm_max_token, threshold=0.9) and has_user_and_assistant(conversations):
                yield [conversations,{'has_audio_input': True}]
                conversations = []
        
        if is_within_llm_token_limit(estimated_tokens=estimated_llm_token_num, max_tokens=self.llm_max_token, threshold=0.9) and has_user_and_assistant(conversations):
            yield [conversations,{'has_audio_input': True}]

class RelayProcessor(MimicProcessor):
    def __init__(self, **kwargs):
        if "prompt" not in kwargs:
            self.prompt = "You are a helpful assistant. You can accept audio and text input and output voice and text."
        if "requires_audio_input" not in kwargs:
            requires_audio_input=True
            self.requires_audio_input = requires_audio_input
        if "requires_audio_output" not in kwargs:
            requires_audio_output=True
            self.requires_audio_output = requires_audio_output
        super().__init__(**kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
    def process_message(self, msg, conversations, estimated_llm_token_num) -> int:
        text_content = msg.content[0].value.text
        audio_buffer = msg.content[0].value.wav
        align_result = msg.content[0].value.tokens
        # print(f'text_content: {text_content}')
        duration = self.calculate_audio_duration(audio_buffer) if audio_buffer else 0
        # print(f'duration: {duration}')
        if duration > 30 or duration < 0.5:
            return 0
        split_time, head_text, tail_text = get_interval(align_result)
        # print(f'split_time: {split_time}, head: {head_text}, tail: {tail_text}')
        if not split_time:
            # print(f'run as MimicProcessor')
            return super().process_message(msg, conversations, estimated_llm_token_num)
        sample_rate = 16000

        buffer = io.BytesIO(audio_buffer)
        from multimodal_common.dataset.audio._omni_audio_frontend import _omni_load_resample
        speaker_audio_waveform, sr = _omni_load_resample(
            buffer, sample_rate, omni=getattr(self.llm_tokenizer, "qwen_omni_tokens", False))
        buffer.seek(0)
        buffer.close()

        split_sample = int(split_time * sr)
        head_audio = speaker_audio_waveform[:split_sample]
        tail_audio = speaker_audio_waveform[split_sample:]

        byte_io = io.BytesIO()
        sf.write(byte_io, head_audio, sample_rate, format='WAV')
        head_wav = byte_io.getvalue()
        byte_io.seek(0)
        byte_io.close()

        byte_io = io.BytesIO()
        sf.write(byte_io, tail_audio, sample_rate, format='WAV')
        tail_wav = byte_io.getvalue()
        byte_io.seek(0)
        byte_io.close()

        prompt = get_Relay_Prompt()  

        tokens_text = self.tokenize_text(head_text + tail_text)
        token_prompt = self.tokenize_text(prompt)
        tokens = tokens_text + token_prompt
        new_tokens = tokens_text + token_prompt  + duration * self.llm_audio_token_rate + 20
        
        if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens_text + token_prompt} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return 0
        for role in ["User", "AI"]:
            if role == "User":
                audio_buffer = head_wav
                text_content = prompt + '\n' + tail_text
            elif role == "AI":
                audio_buffer = tail_wav
                text_content = tail_text
            if self.requires_audio_input and audio_buffer is None:
                # print('none audio input')
                return 0
            conversations.extend(self.create_conversation_entries(None, text_content, role))

        return new_tokens

class RandomPlayProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.roles = ["User", "AI"]
    def process_message(self, msg, conversations, estimated_llm_token_num,role) -> int:
        audio_buffer = None
        if role == "User":
            audio_buffer = msg.content[0].value.wav
            text_content = ''
        elif role == "AI":
            text_content = msg.content[0].value.text
            if len(msg.content) > 1 and msg.content[1].value.wav:
                audio_buffer = msg.content[1].value.wav
            else:
                audio_buffer = msg.content[0].value.wav

        tokens = self.tokenize_text(text_content)
        duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
        if role == "AI" and duration < 0.5:
            return 0

        new_tokens = tokens + duration * self.llm_audio_token_rate + 20
            
        if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return 0
        
        conversations.extend(self.create_conversation_entries(audio_buffer, text_content, role))

        return new_tokens
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        if self.inference_mode:
            random.seed(42)
        self.validate_data(data)

        used_num_msgs = 0
        if len(data.messages) < 10:
            return
        while used_num_msgs < len(data.messages):
            prompt = get_VoiceCloning_Prompt_v2()
            suffix = [
                'Continue the monologue.',
                "请继续进行独白。",
            ]
            suffix = random.choice(suffix)
            audio_prompt = data.messages[0].content[0].value.wav
            used_num_msgs += 1
            conversations, estimated_llm_token_num = self.initialize_conversation(prompt, audio_buffer=audio_prompt, suffix=suffix)
            num_tts_audios = 0
            role = ["User","AI"]
            idx = 0
            for msg in data.messages[used_num_msgs:]:
                if num_tts_audios >= self.max_tts_audios:
                    break
                used_num_msgs += 1
                
                try:
                    new_tokens = self.process_message(msg, conversations, estimated_llm_token_num,role = role[idx%2])
                    # new_tokens = self.process_message(msg, conversations, estimated_llm_token_num,role = 'AI')
                    idx = idx + 1
                except Exception as e:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in {e}")
                    break
                
                if new_tokens == 0:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in new token == 0")
                    break
                estimated_llm_token_num += new_tokens
                num_tts_audios += 1
                
            if is_within_llm_token_limit(estimated_llm_token_num, self.llm_max_token):
                    # conversations = merge_adjacent_conversations(conversations)
                    # if has_user_and_assistant(conversations):
                    yield [conversations,{'has_audio_input': True}]
                    conversations = []
        if is_within_llm_token_limit(estimated_llm_token_num, self.llm_max_token):
            # conversations = merge_adjacent_conversations(conversations)
            # if has_user_and_assistant(conversations):
            yield [conversations,{'has_audio_input': True}]

def get_VoiceCloning_Prompt_v2():
    prefix_prompts = [
        "Clone the voice in the provided audio prompt.",
        "Mimic the speaker's voice from the audio sample.",
        "Generate speech in the same voice as the audio prompt.",
        "Replicate the tone and style from the input audio.",
        "Use the voice in the audio prompt to synthesize new content.",
        "模仿输入音频中的声音特征。",
        "克隆音频提示中的音色以生成语音。",
        "根据输入的音频提示生成相似的语音。",
        "模仿音频样本的音色并生成新的内容。",
        "使用音频提示中的声音生成语音内容。"
    ]
    return random.choice(prefix_prompts)

def get_assistant_prompt():
    prompt_list = [
        "You are a helpful assistant with the above voice style.",
        "As an assistant, you will speak using this voice style.",
        "Your task is to be a helpful assistant using this voice pattern.",
        "Please assist users while maintaining this voice style.",
        "Act as a helpful assistant with the voice characteristics shown above.",
        "你是一个具有以上声音风格的AI助手。",
        "作为助手，你将使用这种声音风格说话。",
        "你的任务是用这种声音模式来当一个助手。",
        "请用这种声音风格来为用户提供帮助。",
        "扮演一个具有以上声音特征的助手。"
    ]
    return random.choice(prompt_list)

def get_assistant_prompt_no_ref_audio():
    prompt_list = [
        "You are a helpful assistant. You can accept video, audio and text input and output voice and text. ",
        "你是一个AI助手。你能接受视频，音频和文本输入并输出语音和文本。"
    ]
    return random.choice(prompt_list)

def get_RolePlay_Prompt():
    prompt_list = [
        "Try to role-play the character based on the audio prompt above.",
        "Please act as the person from the audio prompt and have a conversation with me.",
        "Role-play as the individual from the above audio and interact with me.",
        "Pretend to be the person described in the audio prompt above and talk to me.",
        "Imitate the character from the provided audio and engage in a dialogue with me.",
        "请扮演上面那个人的角色和我对话。",
        "假装你是上述音频中的人物，与我进行对话。",
        "根据上面的音频提示扮演角色并与我互动。",
        "模仿上面音频中的人物，与我展开一场对话。",
        "请根据上面的提示角色与我交流。"
    ]
    return random.choice(prompt_list)

def get_zoreshot_Prompt():
    prompt_list = [
        "读出下列文本内容。",
        "请阅读以下文本。",
        "请朗读下面的文字。",
        "请朗读以下内容。",
        "请阅读下面的文字。",
        "请朗读以下文本内容。",
        "Please read the text below.",
        "Read the text that follows.",
        "Please read the following passage.",
        "Read the passage below.",
        "Please read the text that follows.",
        "Read the following content.",
    ]
    return random.choice(prompt_list)

class VoiceCloningProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.roles = ["User", "AI"]
        self.dataset_name = kwargs.get("dataset_name", None)
    def process_message(self, msg, conversations, estimated_llm_token_num,role) -> int:
        audio_buffer = None
        if role == "User":
            audio_buffer = msg.content[0].value.wav
            text_content = ''
            prompt = get_VoiceCloning_Prompt_v2()
        elif role == "AI":
            text_content = msg.content[0].value.text
            if len(msg.content) > 1 and msg.content[1].value.wav:
                audio_buffer = msg.content[1].value.wav
            else:
                audio_buffer = msg.content[0].value.wav
            prompt = get_zoreshot_Prompt()
        if role == "AI":
            tokens = self.tokenize_text(text_content+text_content+ prompt)
            duration = calculate_audio_duration(audio_buffer)*2 if audio_buffer else 0

        else:
            tokens = self.tokenize_text(prompt)
            duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
    
        if duration < 0.5 and role == "User":
            return 0
        if role == "AI" and duration < 0.5:
            return 0
        new_tokens = tokens + duration * self.llm_audio_token_rate + 20
            
        if not is_within_llm_token_limit(estimated_llm_token_num+new_tokens, self.llm_max_token):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name} in {self.llm_max_token}")
            return 0
        if role == "User":
            conversations.extend(self.create_conversation_entries(audio_buffer, prompt, role))
        if role == "AI":
            conversations.extend(self.create_conversation_entries(None, prompt + text_content, 'User'))
            conversations.extend(self.create_conversation_entries(audio_buffer, text_content, 'AI'))
        return new_tokens
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        if self.inference_mode:
            random.seed(42)
        self.validate_data(data)

        used_num_msgs = 0
        # TODO: 可以先进行shuffle这样更好
        if len(data.messages) < 2:
            return
        elif len(data.messages) == 2:
            messagess = [data.messages]
        else:
            messagess = [data.messages, data.messages[1:]]
        for messages in messagess:
            while used_num_msgs < len(messages):
                conversations, estimated_llm_token_num = [], 0
                num_tts_audios = 0
                role = ["User","AI"]
                idx = 0
                for msg in messages[used_num_msgs:]:
                    if num_tts_audios >= self.max_tts_audios:
                        break
                    used_num_msgs += 1
                    
                    try:
                        new_tokens = self.process_message(msg, conversations, estimated_llm_token_num,role = role[idx%2])
                    except Exception as e:
                        if random.random() < 0.01:
                            print(f"Error processing message: {msg.content[0].value.text} in {e}")
                        break
                    
                    if new_tokens == 0:
                        if random.random() < 0.01:
                            print(f"Error processing message: {msg.content[0].value.text} in new token == 0")
                        # used_num_msgs -= 1
                        break
                    estimated_llm_token_num += new_tokens
                    idx = idx + 1
                    num_tts_audios += 1
                    
                if is_within_llm_token_limit(estimated_llm_token_num, self.llm_max_token):
                        if conversations[-1]['role'] == 'User':
                            conversations.pop()
                            # used_num_msgs -= 1
                        conversations = merge_adjacent_conversations(conversations)
                        if has_user_and_assistant(conversations):
                            yield [conversations,{'has_audio_input': True}]
                        else:
                            for conversation in conversations:
                                print(f'role: {conversation["role"]}, content: {conversation["content"][0]["text"]}')
                        conversations = []
            if is_within_llm_token_limit(estimated_llm_token_num, self.llm_max_token) and has_user_and_assistant(conversations):
                if conversations[-1]['role'] == 'User':
                    conversations.pop()
                conversations = merge_adjacent_conversations(conversations)
                if has_user_and_assistant(conversations):
                    yield [conversations,{'has_audio_input': True}]
                else:
                    for conversation in conversations:
                        print(f'role: {conversation["role"]}, content: {conversation["content"][0]["text"]}')

class RolePlayProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.stage = kwargs.get("stage", 'PT')
        self.dataset_name = kwargs.get("dataset_name", None)
        self.stage = 'sft'
        self.last_pick_role = None
    def analyze_roles(self, messages, start_idx, end_idx):
        """
        分析对话的角色，并根据角色数量判断模式。
        Args:
            messages: 对话消息列表，包含 role 和 content 等信息。
            start_idx: 分析的开始索引。
            end_idx: 分析的结束索引。

        Returns:
            mode: 对话模式 - '独白'、'对话' 或 '多人'。
            role_stats: 每个角色的说话次数、音频总时长，以及音频片段列表。
            prompt_audio: 如果 mode 为 '对话'，则返回选择的角色和音频片段；否则为 None。
            picked_role: 如果 mode 为 '对话'，则返回选定的角色。
        """
        role_stats = defaultdict(lambda: {'count': 0, 'total_duration': 0.0, 'audio_clips': []})

        for msg in messages[start_idx:end_idx]:
            role = msg.role
            # 需要确保 role 不是 None 或者 ‘’ 或者 Error
            if role is None or role == '' or role.lower() == 'error':
                continue
            wav = msg.content[0].value.wav

            role_stats[role]['count'] += 1
            role_stats[role]['audio_clips'].append(wav)    

        unique_roles = len(role_stats)

        if unique_roles == 1:
            mode = '独白'
        elif unique_roles in [2, 3, 4, 5]:
            mode = '对话'
        else:
            mode = '多人'
        if self.stage == 'PT':
            branch_mapping = {
                '独白': [(0.1, '独白'), (0.9, '对话')],
                '对话': [(0.1, '多人'), (0.9, '对话')],
                '多人': [(0.1, '对话'), (0.9, '多人')]
            }
        else:
            branch_mapping = {
                '独白': [(0, '独白'), (1, '对话')],
                '对话': [(0, '多人'), (1, '对话')],
                '多人': [(0, '对话'), (1, '多人')]
            }

        def select_branch(probabilities):
            rand_val = random.random()
            cumulative_prob = 0
            for prob, branch in probabilities:
                cumulative_prob += prob
                if rand_val < cumulative_prob:
                    return branch
            return probabilities[-1][1]  # Return last branch if none selected

        mode = select_branch(branch_mapping[mode])

        if unique_roles == 1 and len(role_stats[list(role_stats.keys())[0]]['audio_clips']) == 1:
            mode = '对话'
        prompt_audios = []
        picked_roles = []
        if mode == '对话':
            success = False
            other_messages = messages[:start_idx] + messages[end_idx:]
            # for _ in range(len(role_stats)):
            role_list = list(role_stats.keys())
            for role in role_list:
                picked_role = role
                random.shuffle(other_messages)
                for msg in other_messages:
                    if msg.role == picked_role:
                        # audio_clip = msg.content[0].value.wav
                        if len(msg.content) > 1 and msg.content[1].value.wav and random.random() < 0.5:
                            audio_clip = msg.content[1].value.wav
                        else:
                            audio_clip = msg.content[0].value.wav
                        duration = calculate_audio_duration(audio_clip)

                        if duration > 5:
                            prompt_audio = audio_clip
                            prompt_audios.append(prompt_audio)
                            picked_roles.append(picked_role)
                            success = True
                            break
                # if success:
                #     if random.random() < 0.001:
                #         print(f"picked_role: {picked_role}")
                #     break
            if not success:
                if random.random() < 0.001:
                    print(f"Failed to find a suitable audio clip for role {list(role_stats.keys())}")
                mode = '独白' if unique_roles == 1 else '多人'

        return mode, role_stats, prompt_audios, picked_roles
    
    def select_num_msgs(self, max_num_msgs):
        """
        1-10 范围占 50% 概率，10-40 范围占 50% 概率。
        """
        if max_num_msgs < 10:
            return random.randint(1, max_num_msgs)
        
        if random.random() < 0.1:
            return random.randint(1, min(10, max_num_msgs))
        else:
            return random.randint(10, max_num_msgs)
        
    def process_message(self, msg, conversations, estimated_llm_token_num,role) -> int:
        audio_buffer = None
        if role == 'Env':
            audio_buffer = msg.content[0].value.wav
            duration = self.calculate_audio_duration(audio_buffer) if audio_buffer else 0
            if duration > 0.3:
                role = 'User'
                self.last_pick_role = 'User'
            else:
                if self.stage == "PT":
                    role = "User"
                else:
                    return -9
                    role = "AI"
                    self.last_pick_role = 'Env'

        if role == "User":
            audio_buffer = msg.content[0].value.wav
            text_content = ''
        elif role == "AI":
            text_content = msg.content[0].value.text
            if len(msg.content) > 1 and msg.content[1].value.wav:
                audio_buffer = msg.content[1].value.wav
            else:
                audio_buffer = msg.content[0].value.wav

        tokens = self.tokenize_text(text_content)
        duration = self.calculate_audio_duration(audio_buffer) if audio_buffer else 0
        # if role == "AI" and ((tokens/ duration) > 10 or (tokens/ duration) < 1):
        #     return -3
        if role == "AI" and duration < 0.5:
            return -2
        # if role == "User" and duration < 0.5 and self.last_pick_role != 'User':
            # return -2

        if role == 'AI' and not filter_dup_line(text_content):
            return -4
        if role == 'AI' and not filter_dup_punctuation(text_content):
            return -4
        if role == 'AI':
            text_content = filter_special_punc(text_content)
            if not audio_seconds_token_rate(duration, tokens):
                return -3
        new_tokens = tokens + duration * self.llm_audio_token_rate + 20
        
        if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return -1
        
        conversations.extend(self.create_conversation_entries(audio_buffer, text_content.strip(), role))

        return new_tokens
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        if self.inference_mode:
            random.seed(42)
        self.validate_data(data)

        used_num_msgs = 0
        while used_num_msgs < len(data.messages):
            max_possible_msgs = len(data.messages)
            lens_msg = self.select_num_msgs(max_num_msgs=min(max_possible_msgs, 40))

            selected_branch, _, prompt_audios, AI_roles = self.analyze_roles(data.messages, used_num_msgs, used_num_msgs + lens_msg)
            pick_msgs = data.messages[used_num_msgs:used_num_msgs + lens_msg]
            if selected_branch == '独白':
                if self.stage == 'PT':
                    # prompt = get_VoiceCloning_Prompt_v2()
                    suffix = 'Rolepaly the person and continue the monologue.'
                    conversations, estimated_llm_token_num = self.initialize_conversation(suffix)
                else:
                    conversations, estimated_llm_token_num = [], 0
                    used_num_msgs += lens_msg
                    continue
                role = ["User","AI"]
                idx = 0
                for msg in pick_msgs:
                    used_num_msgs += 1
                    try:
                        new_tokens = self.process_message(msg, conversations, estimated_llm_token_num,role = role[idx%2])
                    except Exception as e:
                        if random.random() < 0.01:
                            logger.warning(f"Error processing message: {msg.content[0].value.text} in {e}")
                        break
                    
                    if new_tokens == -2:
                        if random.random() < 0.01:
                            logger.warning(f"Error processing message: {msg.content[0].value.text} in audio duration < 0.5")
                        continue
                    if new_tokens == -3:
                        if random.random() < 0.01:
                            logger.warning(f"Error processing message: {msg.content[0].value.text} in tokens/duration > 10 or < 3")
                        continue
                    if new_tokens == -1:
                        if random.random() < 0.01:
                            logger.warning(f"Error processing message: {msg.content[0].value.text} in tokens out of max_length")
                        # used_num_msgs -= 1
                        break
                    idx = idx + 1
                    estimated_llm_token_num += new_tokens
            elif selected_branch == '对话':
                for AI_role, prompt_audio in zip(AI_roles, prompt_audios):
                    prompt = get_VoiceCloning_Prompt_v2()
                    suffix = get_RolePlay_Prompt()
                    conversations, estimated_llm_token_num = self.initialize_conversation(prompt, audio_buffer=prompt_audio, suffix=suffix)
                    last_pick_role = None
                    for msg in pick_msgs:
                        used_num_msgs += 1
                        if msg.role == AI_role:
                            role = "AI"
                        elif msg.role is None:
                            role = "User"
                        elif 'speak' in msg.role.lower() or 'error' in msg.role.lower():
                            role = "User"
                        else:
                            if last_pick_role == AI_role:
                                role = "Env"
                            else:
                                role = "User"
                        self.last_pick_role = role
                        last_pick_role = msg.role
                        try:
                            new_tokens = self.process_message(msg, conversations, estimated_llm_token_num,role = role)
                        except Exception as e:
                            if random.random() < 0.001:
                                print(f"Error processing message: {msg.content[0].value.text} in {e}")
                            break
                        if new_tokens == -2:
                            if random.random() < 0.001:
                                print(f"Error processing message: {msg.content[0].value.text} in audio duration < 0.5")
                            break
                        if new_tokens == -3:
                            if random.random() < 0.001:
                                print(f"Error processing message: {msg.content[0].value.text} in tokens/duration > 10 or < 3")
                            break
                        if new_tokens == -1:
                            if random.random() < 0.001:
                                print(f"Error processing message: {msg.content[0].value.text} in tokens out of max_length")
                            continue
                        if new_tokens == -4:
                            if random.random() < 0.001:
                                print(f"Error processing message: {msg.content[0].value.text} in filter_dup_line")
                            break

                        estimated_llm_token_num += new_tokens
                    if estimated_llm_token_num < 0.8 * self.llm_max_token and has_user_and_assistant(conversations):
                        if "sft" in self.dataset_name:
                            conversations = merge_adjacent_conversations(conversations)
                        conversations = handle_conversations(conversations)
                        yield [conversations,{'has_audio_input': True}]
                    conversations = []
                if estimated_llm_token_num < 0.8 * self.llm_max_token and has_user_and_assistant(conversations):
                    if "sft" in self.dataset_name:
                        conversations = merge_adjacent_conversations(conversations)
                    conversations = handle_conversations(conversations)
                    yield [conversations,{'has_audio_input': True}]
                conversations = []
            elif selected_branch == '多人':
                role = ["User","AI"]
                if self.stage == 'PT':
                    conversations, estimated_llm_token_num = [], 0
                else:
                    conversations, estimated_llm_token_num = [], 0
                    used_num_msgs += lens_msg
                    continue
                idx = 0
                for msg in pick_msgs:
                    used_num_msgs += 1
                    
                    try:
                        new_tokens = self.process_message(msg, conversations, estimated_llm_token_num,role = role[idx%2])
                        idx = idx + 1
                    except Exception as e:
                        if random.random() < 0.01:
                            print(f"Error processing message: {msg.content[0].value.text} in {e}")
                        break
                    
                    if new_tokens == -2:
                        if random.random() < 0.01:
                            print(f"Error processing message: {msg.content[0].value.text} in new token == 0")
                        continue
                    if new_tokens == -1:
                        if random.random() < 0.01:
                            print(f"Error processing message: {msg.content[0].value.text} in new token == 0")
                        # used_num_msgs -= 1
                        break
                    estimated_llm_token_num += new_tokens
                
            if estimated_llm_token_num < 0.8 * self.llm_max_token and has_user_and_assistant(conversations):
                # if self.stage == 'PT':
                    # if random.random() < 0.1:
                        # conversations = merge_adjacent_conversations(conversations)
                    # if has_user_and_assistant(conversations):
                        # yield [conversations,{'has_audio_input': True}]
                    # conversations = []
                # else:
                conversations = merge_adjacent_conversations(conversations)
                    # if has_user_and_assistant(conversations):
                conversations = handle_conversations(conversations)
                yield [conversations,{'has_audio_input': True}]
                conversations = []
        if is_within_llm_token_limit(estimated_llm_token_num, self.llm_max_token) and has_user_and_assistant(conversations):
            conversations = merge_adjacent_conversations(conversations)
            conversations = handle_conversations(conversations)
            yield [conversations,{'has_audio_input': True}]

class OmniProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=True, requires_audio_output=True, **kwargs)
    def analyze_roles(self, messages, start_idx, end_idx):
        """
        分析对话的角色，并根据角色数量判断模式。
        Args:
            messages: 对话消息列表，包含 role 和 content 等信息。
            start_idx: 分析的开始索引。
            end_idx: 分析的结束索引。

        Returns:
            mode: 对话模式 - '独白'、'对话' 或 '多人'。
            role_stats: 每个角色的说话次数、音频总时长。
            prompt_audio: 如果 mode 为 '对话'，则返回选择的角色和音频片段；否则为 None。
            picked_role: 如果 mode 为 '对话'，则返回选定的角色。
        """
        role_stats = defaultdict(lambda: {'count': 0, 'total_duration': 0.0})

        for msg in messages[start_idx:end_idx]:
            role = msg.role
            if role is None or role == '' or role.lower() == 'error':
                continue
            duration = self.get_omni_msg_duration(msg)
            role_stats[role]['count'] += 1
            role_stats[role]['total_duration'] += duration
            #role_stats[role]['audio_clips'].append(wav)    

        unique_roles = len(role_stats)
        if unique_roles == 1:
            mode = '独白'
        # 拍脑袋的234
        elif unique_roles in [2, 3, 4]:
            mode = '对话'
        else:
            mode = '多人'

        prompt_audio = None
        picked_role = None
        success = False
        other_messages = messages[:start_idx] + messages[end_idx:]
        for _ in range(len(role_stats)):
            picked_role = self.select_role(role_stats)
            random.shuffle(other_messages) # Not always select the first one
            for msg in other_messages:
                if msg.role == picked_role:
                    duration = self.get_omni_msg_duration(msg)
                    if duration > 5:
                        start_time = random.uniform(0, duration - 5)
                        audio_clip = self.get_audio_from_omni_msg(msg, denoise=False, return_wav=False) # not save wav to save time
                        prompt_audio = self.extract_audio_segment(audio_clip, start_time, 5)
                        success = True
                        break
            if success:
                break

        if prompt_audio is None:
            logger.warning("Omni-pretrain data, no prompt_audio found.")
        return mode, role_stats, prompt_audio, picked_role

    def select_role(self,role_stats):
        role_scores = {}
        for role, stats in role_stats.items():
            count_weight = stats['count'] * 1.0
            duration_weight = stats['total_duration'] * 1.0
            role_scores[role] = count_weight + duration_weight

        total_score = sum(role_scores.values())
        probabilities = [score / total_score for score in role_scores.values()]
        selected_role = random.choices(list(role_scores.keys()), probabilities)[0]

        return selected_role
    def select_num_msgs(self, max_num_msgs):
        """
        1-10 范围占 50% 概率，10-40 范围占 50% 概率。
        """
        if max_num_msgs < 10:
            return random.randint(1, max_num_msgs)
        
        if random.random() < 0.2:
            return random.randint(1, min(10, max_num_msgs))
        else:
            return random.randint(10, max_num_msgs)

    def get_omni_msg_duration(self, msg):
        """
        omni msg: [audio, audio_denoise, img, audio, audio_denoise, img]
        """
        cnts = msg.content
        assert len(cnts) % 3 == 0, "Invalid msg, which shoud be audio,audio_denoise,img"
        duration = 0.0
        if len(cnts) == 0:
            return 0.0
        elif len(cnts) == 3:
            duration = self.calculate_audio_duration(cnts[0].value.wav)
        else:
            dstart = self.calculate_audio_duration(cnts[0].value.wav)
            dend = self.calculate_audio_duration(cnts[-3].value.wav)
            duration = dstart + dend + (len(cnts)//3 - 2)*1.0 # the middle segments 1s
        return duration

    def get_audio_from_omni_msg(self, msg, denoise=False, return_wav=True):
        """
        Get all audio segments in omni msg and concat to one audio
        omni msg: [audio, audio_denoise, img, audio, audio_denoise, img]
        """
        cnts = msg.content
        assert len(cnts) % 3 == 0, "Invalid msg, which shoud be audio,audio_denoise,img"
        
        start = 1 if denoise else 0
        audio_buffers = []
        for i in range(start, len(cnts), 3):
            assert cnts[i].dtype == DocType.AUDIO
            audio_buffers.append(cnts[i].value.wav)
        res = self.concat_audio_segments(audio_buffers, return_wav=return_wav)
        return res

    def process_message(self, msg, conversations, estimated_llm_token_num, role) -> int:
        """
        sstable msg to conversations, filter by duration and max_tokens
        omni msg: [audio, audio_denoise, img, audio, audio_denoise, img]
        """
        if role == 'AI':
            text_content = msg.content[0].value.text  # first audio segment save the whole text of this omni msg
            num_vision_tokens = 0
        else:
            text_content = '' # role User / Env no text
            num_imgs = len([1 for cnt in msg.content if cnt.dtype==DocType.IMG])
            num_vision_tokens = num_imgs * (64 + 2) # TODO fix hard code vision query_num 64
        num_tokens = self.tokenize_text(text_content)
        duration = self.get_omni_msg_duration(msg)
        #print(f"role: {role:4s}, duration: {duration:6.3f}, text:{msg.content[0].value.text}")

        if role == "AI" and ((num_tokens/ duration) > 20 or (num_tokens/ duration) < 1):
            return -3
        if role == "AI" and duration < 0.5:
            return -2
        if role == "User" and duration < 0.5:
            return -2
        if role in ["User", "Env"] and duration >= 30.0:
            return -4

        new_tokens = num_tokens + num_vision_tokens + duration * self.llm_audio_token_rate + 20
        if (new_tokens + estimated_llm_token_num) > self.llm_max_token:
            if random.random() < 0.01:
                logger.info(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return -1

        # convert msg to conversation
        entries = []
        if role == "User" or role == "Env": # audio in second units
            if self.requires_audio_input:
                cnts = []
                assert len(msg.content) % 3 == 0, "Invalid msg, which shoud be audio,audio_denoise,img"
                for i in range(0, len(msg.content), 3):
                    assert msg.content[i].dtype == DocType.AUDIO
                    assert msg.content[i+2].dtype == DocType.IMG
                    if i < (len(msg.content) - 3):
                        cnts.append({"type": "image", "image_buffer": msg.content[i+2].value})
                        cnts.append({"type": "audio", "audio_buffer": msg.content[i].value.wav})
                    else:  # last unit(less than 1s)
                        if role == "Env":
                            if self.calculate_audio_duration(msg.content[i].value.wav) < 0.5: 
                                continue # drop last unit
                            else: # Env role has img in last unit
                                cnts.append({"type": "image", "image_buffer": msg.content[i+2].value})
                        # User role no img in last unit(less than 1s)
                        cnts.append({"type": "audio", "audio_buffer": msg.content[i].value.wav})
                if len(cnts) > 0:
                    entries.append({"role": role.lower(), "content": cnts})
            else:
                logger.warning("Not supported without audio_input for omni data!")
        elif role == "AI":                 # audio not in second units
            if self.requires_audio_output:
                audio_buffer = self.get_audio_from_omni_msg(msg, denoise=True) # select denoise audio for tts
                if conversations[-1]["role"] == "assistant" and conversations[-1]["content"][0].get("audio_buffer", None) is not None:
                    ent = conversations.pop()
                    l_text  = ent["content"][0]["text"]
                    l_audio = ent["content"][0]["audio_buffer"]
                    text_content = l_text + " " + text_content
                    audio_buffer = self.concat_audio_segments([l_audio, audio_buffer])
                    #logger.info(f"concat prev assistant: {l_text}->{text_content}")
                ai_tokens = self.tokenize_text(text_content)
                if ai_tokens > 295:
                    logger.warning(f"concat ai tokens out of max_length of tts(300), ai token : {ai_tokens}, skipped. text: {text_content}")
                    return -1
                entries.append({"role": "assistant", "content": [{"type": "text", "text": text_content, "audio_buffer": audio_buffer}]})
            else:
                if conversations[-1]["role"] == "assistant" and conversations[-1]["content"][0].get("audio_buffer", None) is None:
                    ent = conversations.pop()
                    l_text  = ent["content"][0]["text"]
                    text_content = l_text + " " + text_content
                    #logger.info(f"concat prev assistant: {l_text}->{text_content}")
                entries.append({"role": "assistant", "content": [{"type": "text", "text": text_content}]})
        else:
            logger.warning(f"Invalid role: {role}, only User/Env/AI are supported.")
        # update conversations 
        conversations.extend(entries)

        return new_tokens

    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        if self.inference_mode:
            random.seed(42)
        self.validate_data(data)

        if data.messages[-1].role == 'METADATA':
            data.messages = data.messages[:-1]

        used_num_msgs = 0
        while used_num_msgs < len(data.messages):
            max_possible_msgs = len(data.messages)
            lens_msg = self.select_num_msgs(max_num_msgs=min(max_possible_msgs, 40))
            #print(f'lens_msg: {lens_msg}, tot: {max_possible_msgs}')

            # 调用 analyze_roles，确保不会超过消息总数
            selected_branch, _, prompt_audio, AI_role = self.analyze_roles(data.messages, used_num_msgs, used_num_msgs + lens_msg)
            pick_msgs = data.messages[used_num_msgs:used_num_msgs + lens_msg]

            conversations = []
            estimated_llm_token_num = 0

            if prompt_audio is not None:
                prompt = get_VoiceCloning_Prompt_v2()
                suffix = get_RolePlay_Prompt()
                conversations, estimated_llm_token_num = self.initialize_conversation(prompt, audio_buffer=prompt_audio, suffix=suffix)
            else:
                prompt = get_RolePlay_Prompt()
                conversations, estimated_llm_token_num = self.initialize_conversation(prompt=prompt)


            for msg in pick_msgs:
                used_num_msgs += 1
                if msg.role == AI_role:
                    role = "AI"
                elif msg.role and msg.role.lower() != "error":
                    role = "User"
                else:
                    role = "Env"
                #print(f"msg.role: {msg.role}, role: {role}")
                try:
                    new_tokens = self.process_message(msg, conversations, estimated_llm_token_num, role = role)
                except Exception as e:
                    if random.random() < 0.01:
                        logger.warning(f"Error processing message: {msg.content[0].value.text}\n{traceback.format_exc()}")
                    break
                if new_tokens == -2:
                    if random.random() < 0.01:
                        logger.warning(f"Error processing message: {msg.content[0].value.text} in audio duration < 0.5")
                    continue
                if new_tokens == -1:
                    if random.random() < 0.01:
                        logger.warning(f"Error processing message: {msg.content[0].value.text} in new token == -1")
                    # used_num_msgs -= 1
                    break
                if new_tokens == -3:
                    logger.warning(f"Error processing message: {msg.content[0].value.text}: tokens/duration > 20 or < 1")
                    break
                if new_tokens == -4:
                    logger.warning(f"processing message: {msg.content[0].value.text}, duration > 30 s, skipped")
                    break 

                estimated_llm_token_num += new_tokens
            
            picked_roles = set([c['role'] for c in conversations])
            if estimated_llm_token_num < 0.99 * self.llm_max_token and \
                'assistant' in picked_roles and ("user" in picked_roles or "env" in picked_roles):
                print(f"yield estimated_llm_token_num: {estimated_llm_token_num} lens: {len(conversations)}")
                yield [conversations,{'has_audio_input': True}]
                conversations = []                   
            else:
                print(f"drop, estimated_llm_token_num: {estimated_llm_token_num} lens: {len(conversations)}")
                pass
        picked_roles = set([c['role'] for c in conversations])
        if len(conversations) > 2 and estimated_llm_token_num < 0.9 * self.llm_max_token and \
            'assistant' in picked_roles and ("user" in picked_roles or "env" in picked_roles):
            # TODO: 融合对话
            yield [conversations,{'has_audio_input': True}]

class OmniSFTProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio, video and text input and output voice and text.",
            requires_audio_input=True,
            requires_audio_output=False, # do Not train tts for constructed omni-sft data
            **kwargs
        )
        self.audio_prompts_gpt4o = load_audio_prompts(prompt_dir=['4o_prompts', '4o_voice', '3o_ref_clips', '3o_voice'])

    def get_sft_role(self, role):
        if role is None or role == '' or role.lower() == 'error':
            role = 'Env'
        elif role.lower() == 'human' or role.lower() == 'user':
            role = 'User' 
        else:
            role = 'AI'
        return role

    def get_omni_sft_msg_duration(self, msg):
        """
        omni-sft msg: [audio, img, audio, audio_denoise, img]
        """
        cnts = msg.content
        assert len(cnts) % 2 == 0, "Invalid msg, which shoud be audio,img"
        duration = 0.0
        if len(cnts) == 0:
            return 0.0
        elif len(cnts) == 2:
            duration = self.calculate_audio_duration(cnts[0].value.wav)
        else:
            dstart = self.calculate_audio_duration(cnts[0].value.wav)
            dend = self.calculate_audio_duration(cnts[-2].value.wav)
            duration = dstart + dend + (len(cnts)//2 - 2)*1.0 # the middle segments 1s
        return duration

    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        self.validate_data(data)

        # check role
        roles = []
        for i, msg in enumerate(data.messages):
            role = self.get_sft_role(msg.role)
            if i == 0 and role == "AI":
                logger.warning("Omni SFT data, first role is AI, skipped")
                return None
            roles.append(role)
        if not ('AI' in set(roles)):
            logger.warning("Omni SFT data, no AI role, skipped")
            return None
        
        if random.random() < 0.5: # 50% as gpt-4o style
            audio_prompt = random.choice(self.audio_prompts_gpt4o)
            prompt = get_assistant_prompt_no_ref_audio() + get_VoiceCloning_Prompt_v2()
            suffix = get_assistant_prompt()
            conversations, estimated_llm_token_num = self.initialize_conversation(prompt, audio_buffer=audio_prompt, suffix=suffix, role="system")
        else:
            prompt = get_assistant_prompt_no_ref_audio()
            conversations, estimated_llm_token_num = self.initialize_conversation(prompt, role="system")

        convert = 'Convert' in self.dataset_name

        num_msgs = len(data.messages)
        for idx, msg in enumerate(data.messages):
            if len(msg.content) == 0:
                continue
            role = self.get_sft_role(msg.role)
            #print(f'role {role} text: {msg.content[0].value.text}, duration: {duration}')
            num_tokens = 0
            if role == "User" or role == "Env": # audio in second units
                duration = self.get_omni_sft_msg_duration(msg)
                
                if idx == 0 and role == "Env" and 'SYN_OMNISFT' in self.dataset_name: # First env
                    msg.content = msg.content[-int(20*2):] # truncated 20s
                
                elif duration > 30.0:
                    if idx == num_msgs -1: 
                        if random.random() < 0.01:
                            logger.warning(f"Omni SFT data, last msg duration({duration}) > 30 s, truncated")
                        msg.content = msg.content[:int(30*2)] # audio,image,audio,image
                    else:
                        logger.warning(f"Omni SFT data, user duration({duration}) > 30 s, skipped")
                        return None

                num_imgs = 0
                if self.requires_audio_input:
                    cnts = []
                    assert len(msg.content) % 2 == 0, "Invalid msg, which shoud be audio,img"
                    for i in range(0, len(msg.content), 2):
                        assert msg.content[i].dtype == DocType.AUDIO
                        assert msg.content[i+1].dtype == DocType.IMG
                        cnts.append({"type": "image", "image_buffer": msg.content[i+1].value})
                        cnts.append({"type": "audio", "audio_buffer": msg.content[i].value.wav})
                        num_imgs += 1
                    conversations.append({"role": role.lower(), "content": cnts})
                else:
                    logger.warning("Not supported without audio_input for omni sft data!")
                num_vision_tokens = num_imgs * (64 + 2) # TODO fix hard code vision query_num 64
                num_tokens = num_vision_tokens + duration * (self.llm_audio_token_rate+2) + 10
            elif role == "AI":                 # audio not in second units
                if isinstance(msg.content[0].value, bytes):
                    text_content = msg.content[0].value.decode('utf-8')
                else:
                    text_content = msg.content[0].value.text
                num_tokens = self.tokenize_text(text_content) + 10
                conversations.append({"role": "assistant", "content": [{"type": "text", "text": text_content}]})
            else:
                logger.warning(f"Invalid role: {role}, only User/Env/AI are supported.")
            
            # check max length 
            if (num_tokens + estimated_llm_token_num) > self.llm_max_token:
                logger.warning(f"Omni SFT data, overlength {num_tokens + estimated_llm_token_num} vs {self.llm_max_token}, drop this msg")
                conversations.pop()
                break
            estimated_llm_token_num += num_tokens

        # remove last none AI msgs TODO remove this when add listen/speak loss
        num = len(conversations)
        for i in range(num-1, -1, -1):
            if conversations[i]["role"] == "assistant":
                break
            else:
                conversations.pop(i)

        # check role again after drop msg
        roles = [c["role"] for c in conversations]
        if not ('assistant' in set(roles)):
            logger.warning("Omni SFT data, no AI role after drop msg, skipped")
            return None
        
        conversations[0]["omni_stage"] = "sft" # set omni_stage for item_builder
        #print(f"yield [conversations,{'has_audio_input': True}]: {estimated_llm_token_num}\n")
        yield [conversations,{'has_audio_input': True}]


class AudioToOmniSFTProcessor(OmniSFTProcessor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def merge_audio(self, message):
        audios = [] 
        for content in message.content:
            if content.dtype == DocType.AUDIO:
                buffer = io.BytesIO(content.value.wav)
                audio_np, sr = librosa.load(buffer, sr=None, mono=True)
                audios.append(audio_np)
                buffer.seek(0)
                buffer.close()
        audios = np.concatenate(audios)

        segment_buffer = io.BytesIO()
        sf.write(segment_buffer, audios, sr, format='WAV')
        buffer = segment_buffer.getvalue()
        segment_buffer.seek(0)
        segment_buffer.close()

        return buffer


    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        self.validate_data(data)


        # check role
        roles = []
        for i, msg in enumerate(data.messages):
            role = self.get_sft_role(msg.role)
            if i == 0 and role == "AI":
                logger.warning("Omni SFT data, first role is AI, skipped")
                return None
            roles.append(role)
        if len(roles) != 3 and roles != ['ENV', 'USER', 'AI']:
            logger.warning("Audio to Omni SFT data, role error, skipped")
            return None
        
        audio_prompt = self.merge_audio(data.messages[0])
        prompt = get_assistant_prompt_no_ref_audio() + get_VoiceCloning_Prompt_v2()
        suffix = get_assistant_prompt()
        conversations, estimated_llm_token_num = self.initialize_conversation(prompt, audio_buffer=audio_prompt, suffix=suffix, role="system")

        num_msgs = len(data.messages)
        for idx, msg in enumerate(data.messages[1:]):
            if len(msg.content) == 0:
                continue
            role = self.get_sft_role(msg.role)
            num_tokens = 0
            duration = self.get_omni_sft_msg_duration(msg)
            if duration > 30.0:
                logger.warning(f"Audio to Omni SFT data, user duration({duration}) > 30 s, skipped")
                return None
            if role == "User": # audio in second units
                num_imgs = 0
                if self.requires_audio_input:
                    cnts = []
                    assert len(msg.content) % 2 == 0, "Invalid msg, which shoud be audio,img"
                    for i in range(0, len(msg.content), 2):
                        assert msg.content[i].dtype == DocType.AUDIO
                        assert msg.content[i+1].dtype == DocType.IMG
                        cnts.append({"type": "image", "image_buffer": msg.content[i+1].value})
                        cnts.append({"type": "audio", "audio_buffer": msg.content[i].value.wav})
                        num_imgs += 1
                    conversations.append({"role": role.lower(), "content": cnts})
                else:
                    logger.warning("Not supported without audio_input for omni sft data!")
                num_vision_tokens = num_imgs * (64 + 2) # TODO fix hard code vision query_num 64
                num_tokens = num_vision_tokens + duration * (self.llm_audio_token_rate+2) + 10
            elif role == "AI":                 # audio not in second units
                text_content = msg.content[0].value.text
                audio_response = self.merge_audio(msg)
                num_tokens = self.tokenize_text(text_content) + 10
                conversations.append({"role": "assistant", "content": [{"type": "text", "text": text_content, "audio_buffer": audio_response}]})
            else:
                logger.warning(f"Invalid role: {role}, only User/Env/AI are supported.")
            
            # check max length 
            if (num_tokens + estimated_llm_token_num) > self.llm_max_token:
                logger.warning(f"Audio to Omni SFT data, overlength {num_tokens + estimated_llm_token_num} vs {self.llm_max_token}, drop this msg")
                conversations.pop()
                break
            estimated_llm_token_num += num_tokens

        # remove last none AI msgs TODO remove this when add listen/speak loss
        # num = len(conversations)
        # for i in range(num-1, -1, -1):
        #     if conversations[i]["role"] == "assistant":
        #         break
        #     else:
        #         conversations.pop(i)

        # check role again after drop msg
        roles = [c["role"] for c in conversations]
        if not ('assistant' in set(roles)):
            logger.warning("Omni SFT data, no AI role after drop msg, skipped")
            return None
        
        conversations[0]["omni_stage"] = "sft" # set omni_stage for item_builder
        #print(f"yield [conversations,{'has_audio_input': True}]: {estimated_llm_token_num}\n")
        yield [conversations,{'has_audio_input': True}]
    

class AudioQTextAProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=True, requires_audio_output=False, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
        self.xueqiuprompt = get_random_gpt4o_prompts('tone_4o')
        with open("/datasets/zhihu-hdfs/user/tc_agi/wanghaoyu/data/audio_prompt/data.pickle", 'rb') as f:
            self.audio_prompt_dict = pickle.load(f)

    def process_message(self, msg, conversations, estimated_llm_token_num, role = None) -> int:
        audio_buffer = None
        if role == "User" or role is None:
            audio_buffer = msg.content[0].value.wav
        elif role == "AI":
            audio_buffer = None
        try:
            if msg.content[0].dtype == DocType.TXT:
                text_content = msg.content[0].value.decode('utf-8')
            else:
                text_content = msg.content[0].value.text
                text_dict = json.loads(text_content)
                if not type(text_dict) == dict:
                    raise json.JSONDecodeError
                text_content = text_dict.get("transcript", text_content)
        except json.JSONDecodeError:
            text_content = text_content
        
        if "audio_prompt" not in self.dataset_name:
            prompt = get_QA_Prompt(self.dataset_name)
            
            duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
            if duration > 30 and role == 'User':
                duration = 30
            if duration < 0.2 and role == 'User':
                if 'showcase' not in self.dataset_name:
                    return 0
            tokens_text = self.tokenize_text(text_content)
            token_prompt = self.tokenize_text(prompt)
            tokens = tokens_text + token_prompt
            new_tokens = tokens_text + token_prompt  + duration * self.llm_audio_token_rate + 20
            
            if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
                if random.random() < 0.01:
                    print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
                return 0
            if role == 'User':
                conversations.extend(self.create_conversation_entries(audio_buffer, '', role))
            elif role == 'AI':
                conversations.extend(self.create_conversation_entries(audio_buffer, text_content, role))
            else:
                conversations.extend(self.create_conversation_entries(audio_buffer, prompt, 'User'))
                conversations.extend(self.create_conversation_entries(audio_buffer, text_content, 'AI'))
            return new_tokens
        
        else:
            prompt = get_QA_Prompt(self.dataset_name.split(":")[1])
            audio_prompt_buffer = random.choice(self.audio_prompt_dict[prompt])
            audio_prompt_duration = calculate_audio_duration(audio_prompt_buffer)
            duration = audio_prompt_duration + calculate_audio_duration(audio_buffer) if audio_buffer else 0
            if duration > 30 and role == 'User':
                duration = 30
            if duration < 0.2 and role == 'User':
                if 'showcase' not in self.dataset_name:
                    return 0
            tokens_text = self.tokenize_text(text_content)
            new_tokens = tokens_text + duration * self.llm_audio_token_rate + 20
            
            if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
                if random.random() < 0.01:
                    print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
                return 0
            
            conversations.extend(self.create_conversation_entries(audio_buffer, prompt, 'User', user_audio_buffer=audio_prompt_buffer))
            conversations.extend(self.create_conversation_entries(audio_buffer, text_content, 'AI'))
            return new_tokens
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        if self.inference_mode:
            random.seed(42)
        self.validate_data(data)

        used_num_msgs = 0
        if  data.messages[0].role in ['System', 'system']:
            used_num_msgs = 1
            audio_prompt = data.messages[0].content[0].value.wav
        else:
            audio_prompt = self.xueqiuprompt
        self.prompt = get_VoiceCloning_Prompt_v2()
        suffix = get_assistant_prompt()            
        while used_num_msgs < len(data.messages):
            if random.random() < 0.01:
                conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)
            else:
                conversations, estimated_llm_token_num = [], 0
            num_tts_audios = 0
            for msg in data.messages[used_num_msgs:]:
                if num_tts_audios >= self.max_tts_audios:
                    break
                used_num_msgs += 1
                if msg.role in ['user','User']:
                    role = "User"
                elif msg.role in ['assistant','AI']:
                    role = "AI"
                else:
                    role = None
                try:
                    new_tokens = self.process_message(msg, conversations, estimated_llm_token_num,role = role)
                except Exception as e:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in {e}")
                    break
                if new_tokens == 0:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in new token == 0")
                    # used_num_msgs -= 1
                    break
                if new_tokens == -1:
                    if random.random() < 0.01:
                        print(f"Error processing message: {msg.content[0].value.text} in new token == 0")
                    # used_num_msgs -= 1
                    break
                
                estimated_llm_token_num += new_tokens
                num_tts_audios += 1

            if is_within_llm_token_limit(estimated_llm_token_num, self.llm_max_token) and has_user_and_assistant(conversations):
                conversations = merge_adjacent_conversations(conversations)
                if has_user_and_assistant(conversations):
                    yield [conversations,{'has_audio_input': True}]
                conversations = []
            if 'showcase' in self.dataset_name or 'moss' in self.dataset_name or "multi" in self.dataset_name: # 前后关联
                break
        if has_user_and_assistant(conversations) and is_within_llm_token_limit(estimated_llm_token_num, self.llm_max_token):
            conversations = merge_adjacent_conversations(conversations)
            if has_user_and_assistant(conversations):
                yield [conversations,{'has_audio_input': True}]

def shuffle_user_ai_pairs(messages):
    user_messages = []
    ai_messages = []
    shuffled_messages = []

    last_role = None
    for msg in messages:
        if msg.role.lower() == 'user':
            if msg.content[0].value.text.strip() == '':
                continue
            if last_role == 'user':
                # print(f"Warning: Consecutive user messages detected: {msg}")
                return []
            user_messages.append(msg)
            last_role = 'user'
        elif msg.role.lower() == 'assistant' or msg.role.lower() == 'ai':
            if last_role == 'assistant':
                # print(f"Warning: Consecutive AI messages detected: {msg}")
                return []
            ai_messages.append(msg)
            last_role = 'assistant'
        else:
            print(f"Warning: Unknown role detected: {msg.role}")
            return []
    if len(user_messages) != len(ai_messages):
        print(f"Warning: Unequal number of user and AI messages. Users: {len(user_messages)}, AIs: {len(ai_messages)}")
        return []

    min_length = min(len(user_messages), len(ai_messages))
    user_messages = user_messages[:min_length]
    ai_messages = ai_messages[:min_length]

    paired_messages = list(zip(user_messages, ai_messages))

    random.shuffle(paired_messages)

    shuffled_messages = [msg for pair in paired_messages for msg in pair]

    return shuffled_messages
def ends_with_punctuation(s):
    """
    检查字符串是否以中英文标点符号结尾。

    参数：
    s (str): 要检查的字符串。

    返回：
    bool: 如果字符串以中英文标点符号结尾，返回 True；否则返回 False。
    """
    if not s:  # 空字符串返回 False
        return False

    # 定义中英文标点符号集合
    punctuation_set = set(
        r'''!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~，。？！：；“”‘’（）、《》【】·'''
    )

    # 检查最后一个字符是否在标点符号集合中
    return s[-1] in punctuation_set
def contains_digit(s):
    """
    检查字符串是否包含数字。

    参数：
    s (str): 要检查的字符串。

    返回：
    bool: 如果字符串包含数字，返回 True；否则返回 False。
    """
    if not s:  # 空字符串返回 False
        return False

    # 检查是否有数字
    return any(char.isdigit() for char in s)

class TextQAudioAProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text.", requires_audio_input=False, requires_audio_output=True, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
        if 'xueqiu' in self.dataset_name:
            self.audio_prompt = get_random_gpt4o_prompts()
        elif '4O' in self.dataset_name and 'tone_color' in self.dataset_name:
            self.audio_prompt = get_random_gpt4o_prompts('tone_4o')
        elif 'tone_color' in self.dataset_name:
            self.audio_prompt = get_random_gpt4o_prompts('tone_color')
        else:
            self.audio_prompt = None
        self.voice_dict = {}

        self.dataset_no_shuffled = ['4o','4O']
        
    def process_message(self, msg, conversations, estimated_llm_token_num, role) -> int:
        audio_buffer = None
        if role == "User":
            audio_buffer = None
            try:
                text_content = msg.content[0].value.text
                text_dict = json.loads(text_content)
                text_content = text_dict.get("transcript", text_content)
            except json.JSONDecodeError:
                text_content = text_content
        elif role == "AI":
            try:
                text_content = msg.content[0].value.text
                text_dict = json.loads(text_content)
                text_content = text_dict.get("transcript", text_content)
            except json.JSONDecodeError:
                text_content = text_content
            if len(msg.content) > 1 and msg.content[1].value.wav:
                audio_buffer = msg.content[1].value.wav
            else:
                audio_buffer = msg.content[0].value.wav

        if "4o" in self.dataset_name and not ends_with_punctuation(text_content) and role == "AI":
            return -6
        if "_num" in self.dataset_name and not contains_digit(text_content) and role == "AI":
            return -7
        if "vad" in self.dataset_name:
            if role == "AI":
                vad = text_dict['segments']
                start = vad[0]['start']
                end = vad[0]['end']
                audio_buffer = extract_audio_segment(audio_buffer, start, duration=end-start)
        tokens = self.tokenize_text(text_content)
        duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
        if role == "User" and tokens < 3:
            return -5
        if role == "AI" and duration < 0.5:
            return 0
        new_tokens = tokens + duration * self.llm_audio_token_rate + 20
        if role == "AI" and not filter_dup_line(text_content):
            return -4
        if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return -1
        
        conversations.extend(self.create_conversation_entries(audio_buffer, text_content, role))

        return new_tokens
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        if self.inference_mode:
            random.seed(42)
        self.validate_data(data)

        used_num_msgs = 0
        if self.audio_prompt is not None:
            self.prompt = get_VoiceCloning_Prompt_v2()
            conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, self.audio_prompt)
        else:
            conversations, estimated_llm_token_num = [], 0
        if data.messages[0].role in ['system', 'System']:
            if 'human' in self.dataset_name or '4o' in self.dataset_name or 'tone_color' in self.dataset_name:
                try:
                    # Speaker Name: shimmer
                    speaker_id = data.messages[0].content[0].value.text.split(':')[-1].strip()
                except:
                    speaker_id = None
                speaker_audio = self.voice_dict.get(speaker_id, None)
                rand = random.random()
                audio_prompt = None
                if not speaker_audio:
                    audio_prompt = trim_audio(data.messages[0].content[0].value.wav, lowerbound=5, upperbound=10)
                elif rand < 0.5:
                    audio_prompt = trim_audio(speaker_audio, lowerbound=5, upperbound=10)
                elif rand < 0.1:
                    audio_prompt = load_speaker(speaker_id)
                else:
                    audio_prompt = trim_audio(data.messages[0].content[0].value.wav, lowerbound=5, upperbound=10)
                self.voice_dict[speaker_id] = data.messages[-1].content[0].value.wav
                if audio_prompt is None:
                    audio_prompt = trim_audio(data.messages[0].content[0].value.wav, lowerbound=5, upperbound=10)
                self.prompt = get_VoiceCloning_Prompt_v2()
                suffix = get_assistant_prompt()
                conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)
            else:
                pass
            used_num_msgs += 1
        if 'tone_color' in self.dataset_name:
            if used_num_msgs == 0 or (used_num_msgs == 1 and random.random() < 0.5):
                if random.random() < 0.5:
                    self.prompt = get_VoiceCloning_Prompt_v2()
                    audio_prompt = self.audio_prompt
                    suffix = get_assistant_prompt()
                    conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)
                else:
                    if random.random() < 0.8 and '4O' in self.dataset_name:
                        self.prompt = 'Use the <reserved_43> voice.'
                    else:
                        self.prompt = 'Use the <reserved_53> voice.'
                    conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt)
            elif 'eval' in self.dataset_name:
                if random.random() < 0.5:
                    self.prompt = get_VoiceCloning_Prompt_v2()
                    audio_prompt = self.audio_prompt
                    suffix = get_assistant_prompt()
                    conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)
                else:
                    self.prompt = 'Use the <reserved_43> voice.'
                    conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt)

        # message会是一个user和AI的接连出现， 然后这两个是有关的，然后两两一组进行shuffle
        if not any(ds in self.dataset_name for ds in self.dataset_no_shuffled):
            messages = shuffle_user_ai_pairs(data.messages[used_num_msgs:])
        else:
            messages = data.messages[used_num_msgs:]
        if len(messages) == 0:
            print(f"Error: no messages in {self.dataset_name}")
            return
        for msg in messages:
            if msg.role.lower() == 'user':
                role = "User"
            else:
                role = "AI"
            try:
                new_tokens = self.process_message(msg, conversations, estimated_llm_token_num,role = role)
            except Exception as e:
                if random.random() < 0.01:
                    print(f"Error processing message: {msg.content[0].value.text} in {e}")
                break
            
            if new_tokens == -1:
                if random.random() < 0.01:
                    print(f"Error processing message: {msg.content[0].value.text} in new token == 0")
                break
            
            if new_tokens == -4:
                if random.random() < 0.01:
                    print(f"Error processing message: {msg.content[0].value.text} in filter_dup_line")
                break
            if new_tokens == -5:
                # if random.random() < 0.01:
                print(f"Error processing message: {msg.content[0].value.text} in tokens < 3")
                break
            if new_tokens == -6:
                if random.random() < 0.01:
                    print(f"Error processing message: {msg.content[0].value.text} in ends_with_punctuation")
                break
            if new_tokens == -7:
                continue
            estimated_llm_token_num += new_tokens
 
        if has_user_and_assistant(conversations=conversations) and is_within_llm_token_limit(estimated_llm_token_num, self.llm_max_token):
            if conversations[-1]['role'] == 'User':
                conversations.pop()
            conversations = merge_adjacent_conversations(conversations)
            yield [conversations,{'has_audio_input': True}]
        else:
            # print(f"TextQAudioAProcessor: estimated_llm_token_num: {estimated_llm_token_num} < {self.llm_max_token} in {self.dataset_name}")
            # for conv in conversations:
            #     print(f"role: {conv['role']}")
            #     for content in conv['content']:
            #         print(f"text: {content.get('text', '')}")
            pass

class AudioQAudioAProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text. This is your voice:", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
        self.roles = ["User", "AI"]
        if 'xueqiu' in self.dataset_name:
            self.audio_prompt = get_random_gpt4o_prompts()
        elif '4O' in self.dataset_name and 'tone_color' in self.dataset_name:
            self.audio_prompt = get_random_gpt4o_prompts('tone_4o')
        elif 'tone_color' in self.dataset_name:
            self.audio_prompt = get_random_gpt4o_prompts('tone_color')
        else:
            self.audio_prompt = None
        self.voice_dict = {}
    def process_message(self, msg, conversations, estimated_llm_token_num, role) -> int:
        audio_buffer = None
        if role == "User":
            audio_buffer = msg.content[0].value.wav
            text_content = ''
        elif role == "AI":
            try:
                text_content = msg.content[0].value.text
                text_dict = json.loads(text_content)
                text_content = text_dict.get("transcript", text_content)
            except json.JSONDecodeError:
                text_content = text_content
            if len(msg.content) > 1 and msg.content[1].value.wav:
                audio_buffer = msg.content[1].value.wav
            else:
                audio_buffer = msg.content[0].value.wav

        tokens = self.tokenize_text(text_content)
        duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
        if self.dataset_name == 'AudioQ_main_sft-all_1_6' and role == 'AI':
            if duration > 9:
                return 0
        if role == "AI" and duration < 0.5:
            return 0
        if "4o" in self.dataset_name.lower() and not ends_with_punctuation(text_content) and role == "AI":
            return -6
        if "_num" in self.dataset_name and not contains_digit(text_content) and role == "AI":
            return -7

        new_tokens = tokens + duration * self.llm_audio_token_rate + 20
            
        if not is_within_llm_token_limit(estimated_llm_token_num + new_tokens, self.llm_max_token):
            if random.random() < 0.01:
                print(f"tokens out of max_length text token : {tokens} audio tokens : {new_tokens-tokens} + {estimated_llm_token_num} in {self.dataset_name}")
            return -1
        
        conversations.extend(self.create_conversation_entries(audio_buffer, text_content, role))

        return new_tokens
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        if self.inference_mode:
            random.seed(42)
        self.validate_data(data)
        used_num_msgs = 0
        if  data.messages[0].role in ['system', 'System']:
            used_num_msgs += 1
            try:
                # Speaker Name: shimmer
                speaker_id = data.messages[0].content[0].value.text.split(':')[-1].strip()
            except:
                speaker_id = None
            speaker_audio = self.voice_dict.get(speaker_id, None)
            rand = random.random()
            audio_prompt = None
            if not speaker_audio:
                audio_prompt = trim_audio(data.messages[0].content[0].value.wav, lowerbound=5, upperbound=10)
            elif rand < 0.5:
                audio_prompt = trim_audio(speaker_audio, lowerbound=5, upperbound=10)
            elif rand < 0.1:
                audio_prompt = load_speaker(speaker_id)
            else:
                audio_prompt = trim_audio(data.messages[0].content[0].value.wav, lowerbound=5, upperbound=10)
            self.voice_dict[speaker_id] = data.messages[-1].content[0].value.wav
            if audio_prompt is None:
                audio_prompt = trim_audio(data.messages[0].content[0].value.wav, lowerbound=5, upperbound=10)
        else:
            audio_prompt = self.audio_prompt
        self.prompt = get_VoiceCloning_Prompt_v2()
        suffix = get_assistant_prompt()
        if audio_prompt is not None:
            conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)
        else:
            conversations, estimated_llm_token_num = [], 0
        if 'ENUseZH' in self.dataset_name:
            self.prompt = get_VoiceCloning_Prompt_v2()
            audio_prompt = get_random_gpt4o_prompts("ENUseZH")
            suffix = get_assistant_prompt()
            conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)
        if 'tone_color' in self.dataset_name:
            if "DefaultText" in self.dataset_name:
                self.prompt = 'Use the <reserved_43> voice.'
                conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt)
            elif "DefaultAudio" in self.dataset_name:
                self.prompt = get_VoiceCloning_Prompt_v2()
                audio_prompt = self.audio_prompt
                suffix = get_assistant_prompt()
                conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)
            elif "OriSYS" in self.dataset_name:
                pass
            
            elif used_num_msgs == 0 or (used_num_msgs == 1 and random.random() < 0.5):
                if random.random() < 0.5:
                    self.prompt = get_VoiceCloning_Prompt_v2()
                    audio_prompt = self.audio_prompt
                    suffix = get_assistant_prompt()
                    conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)
                else:
                    if random.random() < 0.5 and '4O' in self.dataset_name:
                        self.prompt = 'Use the <reserved_43> voice.'
                    else:
                        self.prompt = 'Use the <reserved_53> voice.'
                    conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt)
            elif 'eval' in self.dataset_name:
                if random.random() < 0.5:
                    self.prompt = get_VoiceCloning_Prompt_v2()
                    audio_prompt = self.audio_prompt
                    suffix = get_assistant_prompt()
                    conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)
                else:
                    self.prompt = 'Use the <reserved_43> voice.'
                    conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt)

        for msg in data.messages[used_num_msgs:]:
            if msg.role.lower() == 'user':
                role = "User"
            else:
                role = "AI"
            try:
                new_tokens = self.process_message(msg, conversations, estimated_llm_token_num,role = role)
            except Exception as e:
                if random.random() < 0.01:
                    print(f"Error processing message: {msg.content[0].value.text} in {e}")
                break
            
            if new_tokens == -1:
                if random.random() < 0.01:
                    print(f"Error processing message: {msg.content[0].value.text} in new token == 0")
                break
            if new_tokens == -5:
                # if random.random() < 0.01:
                print(f"Error processing message: {msg.content[0].value.text} in tokens < 3")
                break
            if new_tokens == -6:
                if random.random() < 0.01:
                    print(f"Error processing message: {msg.content[0].value.text} in ends_with_punctuation")
                break
            if new_tokens == -7:
                continue
            
            estimated_llm_token_num += new_tokens
                
        if is_within_llm_token_limit(estimated_llm_token_num, self.llm_max_token) and has_user_and_assistant(conversations):
            conversations = merge_adjacent_conversations(conversations)
            yield [conversations,{'has_audio_input': True}]
        else:
            # print(f"AudioQAudioAProcessor: estimated_llm_token_num: {estimated_llm_token_num} < {self.llm_max_token} in {self.dataset_name}")
            # print(f"condition1 : {estimated_llm_token_num < self.llm_max_token * 0.8}")
            # print(f"condition2 : {has_user_and_assistant(conversations)}")
            # for c in conversations:
            #     print(c['role'], c['content'][0]['text'])
            pass

class AudioQNoAProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="You are a helpful assistant. You can accept audio and text input and output voice and text. This is your voice:", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
        self.roles = ["User", "AI"]
        if 'xueqiu' in self.dataset_name:
            self.audio_prompt = get_random_gpt4o_prompts()
        elif '4o' in self.dataset_name:
            print("get 4o audio prompt")
            self.audio_prompt = get_random_gpt4o_prompts()
        elif 'tone_color' in self.dataset_name:
            self.audio_prompt = get_random_gpt4o_prompts('tone_color')
        else:
            self.audio_prompt = generate_dummy_audio()

    def process_message(self, msg, conversations, estimated_llm_token_num, role) -> int:
        audio_buffer = msg.content[0].value.wav
        text_content = ''
        conversations.extend(self.create_conversation_entries(audio_buffer, text_content, role))

    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        if self.inference_mode:
            random.seed(42)

        self.validate_data(data)

        used_num_msgs = 0
        audio_prompt = self.audio_prompt
        self.prompt = get_VoiceCloning_Prompt_v2()
        suffix = get_assistant_prompt()
        for msg in data.messages[used_num_msgs:]:
            conversations, estimated_llm_token_num = self.initialize_conversation(self.prompt, audio_prompt, suffix=suffix)

            role = "User"
            try:
                self.process_message(msg, conversations, estimated_llm_token_num,role = role)
            except Exception as e:
                if random.random() < 0.01:
                    print(f"Error processing message: {msg.content[0].value.text} in {e}")
                break

            conversations = merge_adjacent_conversations(conversations, trim_last_user=False)

            yield [conversations,{'has_audio_input': True}]

def handle_conversations(conversations, trim_last_user=True):
    if not conversations:
        return []

    for conv in conversations:
        if conv['role'] == 'system':
            conv['role'] = 'user'

    if trim_last_user:
        while conversations and conversations[-1]['role'] == 'user':
            conversations.pop()
    # 遍历conv 如果 user, 里面的 content 的type 是 text， 然后 text 是 空，那就删除，然后如果整个content是空，那这轮也要删除
    for conv in conversations:
        if conv['role'] == 'user':
            conv['content'] = [c for c in conv['content'] if c['type'] != 'text' or c['text'].strip() != '']
        if not conv['content']:
            conversations.remove(conv)

    return conversations

def calculate_quality_score(metadata_dict):
    turns = metadata_dict["metrics"]
    total_score = 0
    total_length = 0
    num_turns = len(turns)
    
    # 计算加权平均WER
    total_wer = 0
    for turn in turns:
        length = turn["audio_length_seconds"]
        total_wer += turn["wer"] * length
        total_length += length
    avg_wer = total_wer / total_length if total_length > 0 else 1
    
    # 重置total_length用于其他指标计算
    total_length = 0
    total_component_scores = 0
    total_scores_unweighted = 0
    
    for turn in turns:
        # WER得分 (1 - WER，越低越好)
        wer_score = 1 - min(1, turn["wer"])
        # DNSMOS得分
        dnsmos_score = turn["dnsmos_score"]
        # UTMOS得分
        utmos_score = turn["utmos_score"]
        # 三个指标直接相加
        turn_score = wer_score + dnsmos_score * 2 + utmos_score
        # 按音频长度加权
        length = turn["audio_length_seconds"]
        total_component_scores += turn_score * length
        total_scores_unweighted += turn_score
        total_length += length
    
    # 计算加权平均得分
    final_score = total_component_scores / total_length
    if num_turns < 3:
        final_score = final_score - 3
        
    return final_score

METRIC_THRESHOLD=7 # 7=过滤掉后30%数据
METRIC_THRESHOLD=9 #剩下前百分之25的数据
class CleanProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
        self.role_map = {
                "User": "user",
                "AI": "assistant", 
                "System": "system"
            }
        self.main_lan = []
        self.yielded = False
        
    def process_content(self, content):
        contents = []
        item = {}
        for i in range(len(content)):
            audio_buffer = content[i].value.wav
            duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
            if duration < 0.5:
                continue
            try:
                text_content = content[i].value.text
            except:
                text_content = content[i].value.decode('utf-8')
            try:
                text_dict = json.loads(text_content)
                text_content = text_dict.get("transcript", text_content)
            except:
                text_content = text_content
            if text_content.strip() == '':
                item = {"type": "audio", "audio_buffer": audio_buffer}
            else:
                item = {"type": "text", "text": text_content}
                # print(f"text_content: {text_content}")
                if audio_buffer is not None:
                    if not filter_dup_line(text_content):
                        continue
                    if not filter_dup_punctuation(text_content):
                        continue
                    text_content = filter_special_punc(text_content)
                    if has_chinese_and_english(text_content):
                        if len_continuous_english_sequence(text_content) > 2:
                            continue
                    main_language = detect_main_language(text_content)
                    # print(f"text_content: {text_content}")
                    # print(f"main_language: {main_language}")
                    if main_language == 'Other':
                        continue
                    if main_language == 'Chinese':
                        text_content = text_content.replace(' ', '')
                    if main_language == 'English':
                        continue
                        # if all(len(word) == 1 for word in text_content.split()):
                        #     # print(f"all len 1: {text_content}")
                        #     continue
                        # text_content = re.sub(r'\s+', ' ', text_content).strip()
                    if main_language not in self.main_lan:
                        # print(f"main_language: {main_language} not in {self.main_lan} skip : {text_content}")
                        continue
                    item["audio_buffer"] = audio_buffer
                    item["text"] = text_content

            contents.append(item)
        return contents
    
    def process_message(self, msg):
        turn = {}
        main_lans = []
        num = max(1, len(msg.content))
        for i in range(num):
            if msg.role == "METADATA":
                continue
            try:
                text_content = msg.content[i].value.text
            except:
                text_content = msg.content[i].value.decode('utf-8')
            try:
                text_dict = json.loads(text_content)
                text_content = text_dict.get("transcript", text_content)
            except:
                text_content = text_content
            if text_content.strip() == '':
                continue
            main_lan = detect_main_language(text_content)
            main_lans.append(main_lan)

        main_lan_counts = defaultdict(int)
        for main_lan in main_lans:
            main_lan_counts[main_lan] += 1
        self.main_lan = [lan for lan, count in main_lan_counts.items() if count > len(main_lans) / 3]

        role = self.role_map[msg.role]
        turn['role'] = role
        turn['content'] = self.process_content(msg.content)
        return turn
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        conversations = []
        metadata = None
        metadata_msg = data.messages[-1]
        metadata = metadata_msg.content[0].value.text
        metadata_dict = json.loads(metadata)
        # print(metadata)
        scalar_metric = calculate_quality_score(metadata_dict)
        
        if scalar_metric < METRIC_THRESHOLD and self.yielded: # 不符合要求的数据 不yield
            return
        
        for msg in data.messages:
            if msg.role == "METADATA":
                continue # metadata couldn't be processed
            if msg.role == "System":
                audio_prompt = None
                prompt = get_VoiceCloning_Prompt_v2()
                for i in range(len(msg.content)):
                    audio_buffer = msg.content[i].value.wav
                    duration = calculate_audio_duration(audio_buffer) if audio_buffer else 0
                    if duration > 0:
                        audio_prompt = audio_buffer
                        break
                suffix = get_RolePlay_Prompt()
                conversations, _ = self.initialize_conversation(prompt, audio_prompt, suffix=suffix)
                continue
            try:
                c = self.process_message(msg)
            except Exception as e:
                print(f"Error processing message: {msg.content[0].value.text} in {e}")
                continue
            if len(c['content']) > 0:
                conversations.append(c)

        conversations = handle_conversations(conversations)

        # 至少返回了一个数据
        if not self.yielded:
            self.yielded = True
        yield [conversations,{'has_audio_input': True}]

class DeProcessor(BaseProcessor):
    def __init__(self, **kwargs):
        super().__init__(prompt="", requires_audio_input=True, requires_audio_output=True, **kwargs)
        self.dataset_name = kwargs.get("dataset_name", None)
        self.role_map = {
                "User": "user",
                "AI": "assistant", 
                "System": "system"
            }
        self.audio_prompt = None
        self.text_prompt = 'Use the <reserved_43> voice.'
    def process_content(self, content, role=None):
        contents = []
        item = {}
        for i in range(len(content)):
            audio_buffer = content[i].value.wav
            try:
                text_content = content[i].value.text
            except:
                text_content = content[i].value.decode('utf-8')
            try:
                text_dict = json.loads(text_content)
                text_content = text_dict.get("transcript", text_content)
            except:
                text_content = text_content
            if text_content.strip() == '':
                item = {"type": "audio", "audio_buffer": audio_buffer}
            elif role == 'user' and audio_buffer is not None:
                item = {"type": "audio", "audio_buffer": audio_buffer}
            else:
                item = {"type": "text", "text": text_content}
                if audio_buffer is not None:
                    item["audio_buffer"] = audio_buffer

            contents.append(item)
        return contents
    
    def process_message(self, msg):
        turn = {}

        role = self.role_map[msg.role]
        turn['role'] = role
        turn['content'] = self.process_content(msg.content,role)

        if '4O' in self.dataset_name and 'tone_color' in self.dataset_name:
            self.audio_prompt = get_random_gpt4o_prompts('tone_4o')
            if role == 'user' and len(turn['content']) == 4 and turn['content'][1]['type'] == 'audio':
                if "DefaultText" in self.dataset_name:
                    turn['content'] = turn['content'][3:]
                    turn['content'].insert(0, {"type": "text", "text": self.text_prompt})
                elif "DefaultAudio" in self.dataset_name:
                    turn['content'][1]['audio_buffer'] = self.audio_prompt
                elif "OriSYS" in self.dataset_name:
                    pass
                else:
                    if random.random() < 0.5:
                        turn['content'] = turn['content'][3:]
                        turn['content'].insert(0, {"type": "text", "text": self.text_prompt})
                    elif random.random() < 0.5:
                        turn['content'][1]['audio_buffer'] = self.audio_prompt
                    else:
                        pass

        return turn
    
    def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
        conversations = []
        for msg in data.messages:
            try:
                c = self.process_message(msg)
            except Exception as e:
                print(f"Error processing message: {msg.content[0].value.text} in {e}")
                continue
            if len(c['content']) > 0:
                conversations.append(c)
        
        conversations = handle_conversations(conversations)
        conversations = merge_adjacent_conversations(conversations)
        yield [conversations,{'has_audio_input': True}]     

## 模型配套的 processor

def _force_numpy_fbank_under_msadapter(feature_extractor):
    """[data-audio migration — 方案 C] msadapter 下强制 WhisperFeatureExtractor 走 numpy 路径。

    问题（方案 C 文档 §摘要第 1 条的一处误判）：
    该文档称「APM 的 80 维梅尔特征来自 transformers 的 WhisperFeatureExtractor（numpy），
    不碰 torch」——**实际不然**。transformers 的 `WhisperFeatureExtractor.__call__` 里是：

        extract_fbank_features = (
            self._torch_extract_fbank_features if is_torch_available()
            else self._np_extract_fbank_features
        )

    只要 torch «可用» 就走 torch 路径，而 msadapter 正是**冒充 torch**的，于是
    `is_torch_available()` 恒为 True → 走 `_torch_extract_fbank_features` → `torch.stft`
    → msadapter/mindspore 的 STFT 落到昇腾上 → 实测报
    `RuntimeError: Lazy Async copy failed ... device name:Ascend`（数据进程没有完整设备
    上下文），含音频样本 100% 失败。这与该文档探针 4 已证实的「msadapter 的 stft 在昇腾
    算子编译失败」是同一个雷，只是文档误以为 APM 这条路不踩。

    修法：把实例上的 `_torch_extract_fbank_features` 指向 `_np_extract_fbank_features`
    （两者签名一致 `(waveform, device)`，且 transformers 自己的 docstring 明确二者
    在 1e-5 容差内等价——torch 路径只是为了 GPU 加速）。数据预处理本就该在 CPU 做。

    只在 msadapter 生效时打补丁：真 torch / GPU 侧保持原行为，避免与源仓库产生无谓差异。
    """
    is_msadapter = "msadapter" in (getattr(torch, "__file__", "") or "").lower()
    if not is_msadapter:
        return feature_extractor
    use_omni = os.environ.get("OMNI_DATALOADER") == "1"
    if use_omni:
        from .omni_whisper_fbank import install_omni_fbank_blocks
        install_omni_fbank_blocks(feature_extractor)
    np_impl = getattr(feature_extractor, "_np_extract_fbank_features", None)
    if np_impl is not None:
        workers = int(os.environ.get("OMNI_AUDIO_FBANK_WORKERS", "1")) if use_omni else 1
        if use_omni and workers != 1:
            np_impl = _OrderedFbank(feature_extractor, workers)
            feature_extractor._np_extract_fbank_features = np_impl
        feature_extractor._torch_extract_fbank_features = np_impl
    return feature_extractor


class MelSpectrogramFeatures(torch.nn.Module):
    """TTS 梅尔频谱（24kHz / 100 mel）。

    [data-audio migration — 方案 C：绕开 torchaudio]
    原实现用 `torchaudio.transforms.MelSpectrogram`，但 `import torchaudio` 在 msadapter
    (MindSpore) 下会因加载 C++ 原生库 libtorchaudio 而在 **import 期**崩溃
    （`torch.ops.load_library` → `ImportError: not support import any ops for now.`）。
    而这个梅尔本身是纯 Python（底层只调 torch.stft），根本不需要那个 C++ 库；
    msadapter 的 torch.stft 又在昇腾上算子编译失败（`Acl compile ... op_type_: STFT`）。
    因此改用 **纯 numpy/librosa 在 CPU 上算**（数据预处理本就该在 CPU 做）。
    详见 docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md 第五节。

    与 torchaudio 的数值口径逐项对齐（torchaudio 的默认值，不能用 librosa 的默认值）：
      - win_length = n_fft（torchaudio 默认 win_length=None → n_fft）
      - window     = hann，**periodic**（torch.hann_window 默认 periodic=True，
                     等价 librosa 的 'hann'，即 scipy get_window(sym=False)）
      - center     = (padding == "center")，pad_mode = **"reflect"**
                     （torch.stft 默认 reflect；而 **librosa.stft 默认 'constant'**，
                       必须显式传 reflect，否则边缘若干帧不一致）
      - power      = 1 → 取**幅值** |STFT|（不是能量平方）
      - f_min=0.0, f_max=sample_rate/2（torchaudio 默认 f_max=None → sr/2）
      - mel 刻度   = **htk=True**、**norm=None**
                     （torchaudio 默认 HTK 刻度且不归一化；而 librosa 默认 Slaney 刻度
                       + Slaney 归一化，不显式对齐会差很多）
    输出与原实现一致：log(clip(mel, min=1e-5))，dtype float32。
    """

    def __init__(
        self,
        sample_rate=24000,
        n_fft=1024,
        hop_length=256,
        n_mels=100,
        padding: Literal["center", "same"] = "center",
    ):
        super().__init__()
        if padding not in ["center", "same"]:
            raise ValueError("Padding must be 'center' or 'same'.")
        self.padding = padding
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.win_length = n_fft          # torchaudio: win_length=None → n_fft
        self.center = padding == "center"
        # 预计算 mel 滤波器组（确定性，避免每次调用重算）。(n_mels, 1 + n_fft // 2)
        self._mel_fb = librosa.filters.mel(
            sr=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            fmin=0.0,
            fmax=float(sample_rate) / 2.0,
            htk=True,      # 对齐 torchaudio 默认 mel_scale="htk"
            norm=None,     # 对齐 torchaudio 默认 norm=None
        ).astype(np.float32)

    def _mel_one(self, wav_np: np.ndarray) -> np.ndarray:
        """单条 1-D 波形 → (n_mels, T) 幅值梅尔（power=1）。"""
        stft = librosa.stft(
            wav_np,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window="hann",
            center=self.center,
            pad_mode="reflect",   # 对齐 torch.stft 默认；librosa 默认是 'constant'
        )
        mag = np.abs(stft).astype(np.float32)   # power=1 → 幅值
        return self._mel_fb @ mag               # (n_mels, T)

    def __call__(self, audio: "torch.Tensor") -> "torch.Tensor":
        """
        audio: Tensor([num_channels, num_samples]) 或 Tensor([num_samples])
        """
        # 直接调 forward：本类无 hook / 无需 autograd（纯 CPU 预处理），
        # 绕开 msadapter 的 nn.Module.__call__ 派发，行为与原 super().__call__ 等价。
        return self.forward(audio)

    def forward(self, audio: "torch.Tensor") -> "torch.Tensor":
        """
        audio: Tensor([num_channels, num_samples]) 或 Tensor([num_samples])
        返回: log(clip(mel, 1e-5))，shape (..., n_mels, T)，dtype float32
        """
        # → numpy（兼容 torch/msadapter tensor 与 np.ndarray 两种入参）
        if isinstance(audio, np.ndarray):
            wav = audio
        else:
            wav = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        wav = np.ascontiguousarray(wav, dtype=np.float32)

        if wav.ndim == 1:
            mel = self._mel_one(wav)
        elif wav.ndim == 2:
            # [num_channels, num_samples] → 逐通道后 stack，保持 torchaudio 的
            # (..., n_mels, time) 语义
            mel = np.stack([self._mel_one(ch) for ch in wav], axis=0)
        else:
            raise ValueError(
                f"MelSpectrogramFeatures 只支持 1-D/2-D 波形，收到 shape={wav.shape}"
            )

        # 与原实现一致：log(clip(mel, min=1e-5))；在 numpy 侧算完再转 tensor，
        # 完全不触发 msadapter 算子（含昇腾上会编译失败的 STFT）。
        features = np.log(np.clip(mel, 1e-5, None)).astype(np.float32)
        return torch.from_numpy(features)


class ChatTTSProcessor():
    def __init__(self, text_tokenizer):
        self.audio_processor = MelSpectrogramFeatures() # fixed, run on CPU
        self.text_tokenizer = text_tokenizer
    
    def __call__(self, text_list, audio_list):
        assert len(text_list) == len(audio_list)
        input_ids_varlen = []
        for text in text_list: # 很遗憾没有并行
            input_ids_ = self.text_tokenizer.encode(text, return_tensors="pt", add_special_tokens=False) # [1, seq_len]
            input_ids_ = input_ids_.squeeze(0) # [seq_len]
            input_ids_varlen.append(input_ids_)
        
        audio_features_varlen = []
        for audio in audio_list: # 这个是因为ChatTTS作者给出的代码就没有并行化 因为并行化可能会引入padding 再加上本身运算量不大，可以放在cpu上跑。（builder里跑）
            assert audio.shape.__len__() == 1 # [seq_len]
            try:
                mel = self.audio_processor(audio) # [100(num_mel_bins), seq_len_mel]
            except Exception as e:
                print("fuck! there is an error with audio waveform. If you use a dataset __getitem__, will skip and use next data as compensate, will not halt training.")
                raise e
            audio_features_varlen.append(mel)
        
        return {
            "tts_input_ids_varlen": input_ids_varlen, # 返回形状为List[Tensor]
            "tts_input_features_varlen": audio_features_varlen, # 返回形状为List[Tensor]
        }



class MiniCPMTTSProcessor():
    def __init__(self, text_tokenizer):
        self.audio_processor = MelSpectrogramFeatures() # fixed, run on CPU
        self.text_tokenizer = text_tokenizer
    
    def __call__(self, text_list, audio_list):
        assert len(text_list) == len(audio_list)
        input_ids_varlen = []
        for text in text_list: # 很遗憾没有并行
            input_ids_ = self.text_tokenizer.encode(text, return_tensors="pt", add_special_tokens=False) # [1, seq_len]
            input_ids_ = input_ids_.squeeze(0) # [seq_len]
            input_ids_varlen.append(input_ids_)
        
        audio_features_varlen = []
        for audio in audio_list: # 这个是因为ChatTTS作者给出的代码就没有并行化 因为并行化可能会引入padding 再加上本身运算量不大，可以放在cpu上跑。（builder里跑）
            assert audio.shape.__len__() == 1 # [seq_len]
            # try:
            #     mel = self.audio_processor(audio) # [100(num_mel_bins), seq_len_mel]
            # except Exception as e:
            #     print("fuck! there is an error with audio waveform. If you use a dataset __getitem__, will skip and use next data as compensate, will not halt training.")
            #     raise e
            audio_features_varlen.append(audio)
        
        return {
            "tts_input_ids_varlen": input_ids_varlen, # 返回形状为List[Tensor]
            "tts_input_features_varlen": audio_features_varlen, # 返回形状为List[Tensor]
        }



class MiniCPM3AudioProcessor(ProcessorMixin):
    r"""
    Constructs a MiniCPM3Audio processor which wraps a MiniCPM3Audio feature extractor and a MiniCPM3Audio tokenizer into a single processor.

    [`Qwen2AudioProcessor`] offers all the functionalities of [`WhisperFeatureExtractor`] and [`Qwen2TokenizerFast`]. See the
    [`~Qwen2AudioProcessor.__call__`] and [`~Qwen2AudioProcessor.decode`] for more information.

    Args:
        feature_extractor ([`WhisperFeatureExtractor`], *optional*):
            The feature extractor is a required input.
        tokenizer ([`Qwen2TokenizerFast`], *optional*):
            The tokenizer is a required input.
        chat_template (`Optional[str]`, *optional*):
                The Jinja template to use for formatting the conversation. If not provided, the default chat template
                is used.
    """

    attributes = ["feature_extractor", "tokenizer"]
    feature_extractor_class = "WhisperFeatureExtractor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, feature_extractor=None, tokenizer=None, chat_template=None):
        if chat_template is None:
            chat_template = self.default_chat_template
        super().__init__(feature_extractor, tokenizer, chat_template=chat_template)

    def __call__(
        self,
        text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
        audios: Union[np.ndarray, List[np.ndarray]] = None,
        padding: Union[bool, str, PaddingStrategy] = False,
        sampling_rate: Optional[int] = None,
        **kwargs,
    ) -> BatchFeature:
        """
        Main method to prepare for the model one or several sequences(s) and audio(s). This method forwards the `text`
        and `kwargs` arguments to Qwen2TokenizerFast's [`~Qwen2TokenizerFast.__call__`] if `text` is not `None` to encode
        the text. To prepare the audio(s), this method forwards the `audios` and `kwrags` arguments to
        WhisperFeatureExtractor's [`~WhisperFeatureExtractor.__call__`] if `audios` is not `None`. Please refer to the doctsring
        of the above two methods for more information.

        Args:
            text (`str`, `List[str]`, `List[List[str]]`):
                The sequence or batch of sequences to be encoded. Each sequence can be a string or a list of strings
                (pretokenized string). If the sequences are provided as list of strings (pretokenized), you must set
                `is_split_into_words=True` (to lift the ambiguity with a batch of sequences).
            audios (`np.ndarray`, `List[np.ndarray]`):
                The audio or batch of audios to be prepared. Each audio can be a NumPy array.
            padding (`bool`, `str` or [`~utils.PaddingStrategy`], *optional*, defaults to `False`):
                Select a strategy to pad the returned sequences (according to the model's padding side and padding
                index) among:
                - `True` or `'longest'`: Pad to the longest sequence in the batch (or no padding if only a single
                  sequence if provided).
                - `'max_length'`: Pad to a maximum length specified with the argument `max_length` or to the maximum
                  acceptable input length for the model if that argument is not provided.
                - `False` or `'do_not_pad'` (default): No padding (i.e., can output a batch with sequences of different
                  lengths).
            sampling_rate (`int`, defaults to 16000):
                The sampling rate at which the audio files should be digitalized expressed in hertz (Hz).
        """

        if text is None:
            raise ValueError("You need to specify either a `text` input to process.")
        inputs = self.tokenizer(text, padding=padding, **kwargs)
        
        if audios is not None:
            fbank_kwargs = {}
            extractor = self.feature_extractor
            if (os.environ.get("OMNI_DATALOADER") == "1"
                    and getattr(extractor, "_omni_fbank_blocks_installed", False)
                    and getattr(extractor, "dither", 0.0) == 0.0
                    and not kwargs.get("do_normalize")
                    and "max_length" not in kwargs
                    and isinstance(audios, (list, tuple)) and len(audios) > 0):
                # Keep the FFT boundary in zero padding without changing the truncation cap.
                longest = max(len(audio) for audio in audios)
                hop = extractor.hop_length
                fbank_kwargs["max_length"] = min(
                    extractor.n_samples,
                    ((longest + extractor.n_fft + hop - 1) // hop) * hop,
                )
            audio_inputs = self.feature_extractor(
                audios, sampling_rate=sampling_rate, return_attention_mask=True, padding="max_length", **fbank_kwargs, **kwargs
            )
            audio_inputs["feature_attention_mask"] = audio_inputs.pop(
                "attention_mask"
            )  # rename attention_mask to prevent conflicts later on
            inputs.update(audio_inputs)

        return BatchFeature(data={**inputs})

    def batch_decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to Qwen2TokenizerFast's [`~PreTrainedTokenizer.batch_decode`]. Please
        refer to the docstring of this method for more information.
        """
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to Qwen2TokenizerFast's [`~PreTrainedTokenizer.decode`]. Please refer to
        the docstring of this method for more information.
        """
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        feature_extractor_input_names = self.feature_extractor.model_input_names
        return list(dict.fromkeys(tokenizer_input_names + feature_extractor_input_names + ["feature_attention_mask"]))

    @property
    def default_chat_template(self):
        """
        This default vicuna template formats inputs in the form of a chat history. For each message in the chat history:
        * the template will output the role of the speaker followed by the content of the message.
        * content is a list of strings and audios.
        * If the content element is an audio, the template will output a sequence of <|AUDIO|> tokens

        Example:

        ```python
        messages = [
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {"role": "user", "content": [
                {"type": "audio", "audio_url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/glass-breaking-151256.mp3"},
                {"type": "text", "text": "What's that sound?"},
            ]},
            {"role": "assistant", "content": "It is the sound of glass shattering."},
            {"role": "user", "content": [
                {"type": "audio", "audio_url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/f2641_0_throatclearing.wav"},
                {"type": "text", "text": "How about this one?"},
            ]},
        ]

        result = template.render(messages=messages, add_generation_prompt=False)
        ```
        """
        # fmt: off
        # TODO: MiniCPM3 的 默认 sys——prompt
        return (
            "{% set audio_count = namespace(value=0) %}"
            "{% for message in messages %}"
                "<|im_start|>{{ message['role'] }}\n"
                "{% if message['content'] is string %}"
                    "{{ message['content'] }}<|im_end|>\n"
                "{% else %}"
                    "{% for content in message['content'] %}"
                        "{% if 'audio' in content or 'audio_url' in content %}"
                            "{% set audio_count.value = audio_count.value + 1 %}"
                            "<|audio_bos|><|audio|><|audio_eos|>\n"
                        "{% elif 'text' in content %}"
                            "{% if message['role'] == 'assistant' %}"
                                "{{ content['text'] }}"
                            "{% else %}"
                                "{{ content['text'] }}"
                            "{% endif %}"
                        "{% endif %}"
                    "{% endfor %}"
                    "<|im_end|>\n"
                "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
                "<|im_start|>assistant\n<|spk_bos|><|spk|><|spk_eos|><|tts_bos|>"
            "{% endif %}"
        )
        # fmt: on


class MiniCPM3AudioTTSProcessor():
    def __init__(self, llm_processor: MiniCPM3AudioProcessor, tts_processor: ChatTTSProcessor):
        self.llm_processor = llm_processor
        self.tts_processor = tts_processor
    
    def __call__(
        self, 
        llm_text_merged, 
        llm_audio_list, 
        tts_text_list, 
        tts_audio_list, 
        llm_sample_rate=None
    ):
        """
        Output:
        dict_keys(['input_ids', 'attention_mask', 'input_features', 'feature_attention_mask', 'tts_input_ids_varlen', 'tts_audio_features_varlen'])
        """
        
        assert llm_sample_rate is not None # 否则会有warning
        llm_inputs = self.llm_processor(text=llm_text_merged, audios=llm_audio_list, return_tensors="pt", sampling_rate=llm_sample_rate)
        tts_inputs = self.tts_processor(text_list=tts_text_list, audio_list=tts_audio_list)
        
        return {
            **llm_inputs,
            **tts_inputs,
        }
        
class MiniCPM3AudioTTSProcessorConfigurator:
    def __init__(self, 
                 llm_tokenizer_path, 
                 apm_processor_path, 
                 tts_text_tokenizer_path):
        """
        Initialize the processor configurator with necessary paths.
        
        Args:
        llm_tokenizer_path (str): Path to the LLM tokenizer.
        apm_processor_path (str): Path to the APM processor.
        tts_text_tokenizer_path (str): Path to the TTS tokenizer.
        """
        self.llm_tokenizer_path = llm_tokenizer_path
        self.apm_processor_path = apm_processor_path
        self.tts_text_tokenizer_path = tts_text_tokenizer_path

    def configure_llm_processor(self):
        """
        Configure the LLM processor.
        
        Returns:
        MiniCPM3AudioProcessor: An instance of the LLM audio processor.
        """
        cls_name = ""
        try:
            with open(os.path.join(self.llm_tokenizer_path, "tokenizer_config.json"),
                      encoding="utf-8") as _f:
                cls_name = (json.load(_f).get("tokenizer_class") or "")
        except Exception:
            pass
        if cls_name:
            use_qwen = "qwen" in cls_name.lower()
        else:
            use_qwen = "qwen" in self.llm_tokenizer_path.lower()
        if use_qwen:
            llm_tokenizer = Qwen2TokenizerFastWrapper.from_pretrained(self.llm_tokenizer_path)
        else:
            llm_tokenizer = OmniTokenizerFastWrapper.from_pretrained(self.llm_tokenizer_path)
        apm_processor = WhisperFeatureExtractor.from_pretrained(self.apm_processor_path)
        _force_numpy_fbank_under_msadapter(apm_processor)
        return MiniCPM3AudioProcessor(feature_extractor=apm_processor, tokenizer=llm_tokenizer)

    def configure_tts_processor(self):
        """
        Configure the TTS processor.
        
        Returns:
        ChatTTSProcessor: An instance of the TTS processor.
        """
        tts_text_tokenizer = BertTokenizerFast.from_pretrained(self.tts_text_tokenizer_path)
        return ChatTTSProcessor(text_tokenizer=tts_text_tokenizer)

    def configure_minicpmtts_processor(self):
        """
        Configure the TTS processor.
        
        Returns:
        ChatTTSProcessor: An instance of the TTS processor.
        """
        tts_text_tokenizer = BertTokenizerFast.from_pretrained(self.tts_text_tokenizer_path)
        return MiniCPMTTSProcessor(text_tokenizer=tts_text_tokenizer)

    def configure(self, llm_processor=None, tts_processor=None):
        """
        Configure the MiniCPM3AudioTTSProcessor using the provided paths.
        
        Returns:
        MiniCPM3AudioTTSProcessor: The combined processor for LLM and TTS.
        """
        if llm_processor is None:
            llm_processor = self.configure_llm_processor()
        
        if tts_processor is None:
            tts_processor = self.configure_tts_processor()
        
        return MiniCPM3AudioTTSProcessor(llm_processor=llm_processor, tts_processor=tts_processor)


# # 流式全双工 BEGIN
# from datetime import timedelta
# from pydub import AudioSegment
# import tempfile
# import os
# import cv2
# import ffmpeg
# # 流式全双工 END

# class FineVideoSSTableProcessor(BaseProcessor):
#     def __init__(self, **kwargs):
#         super().__init__(prompt="", requires_audio_input=True, requires_audio_output=True, **kwargs)
#         self.dataset_name = kwargs.get("dataset_name", None)
#         self.audio_chunk_length_s = 0.2  # 100ms audio bound
#         self.per_yield_duration_s = 10

#     def process(self, data) -> Generator[List[Dict[str, Any]], None, None]:
#         data = data.messages[0].content[0].value
#         mp4_bytes = data.wav
#         json_bytes = data.text
        
#         # print(f"mp4 size: {len(mp4_bytes)} bytes")
#         # print(f"json size: {len(json_bytes)} bytes")
        
#         json_data = json.loads(json_bytes)
#         activities = [act for scene in json_data.get("content_metadata", {}).get("scenes", []) for act in scene.get("activities", [])]
#         caption = json_data.get("timecoded_text_to_speech", [])
        
#         # TODO: 优化一下video和audio的读取，现在有点慢
#         frames_list, audio_chunks = self.extract_frames_and_audio(mp4_bytes)
#         # print(len(frames_list), len(audio_chunks))
        
#         max_duration_per_yield = self.per_yield_duration_s  # 每次返回 10 秒
        
#         # 随机开始时间 0s-5s
#         start_time = timedelta(seconds=random.uniform(0, 5))
        
#         # total_duration = max(frames_list[-1]['timestamp'], audio_chunks[-1]['timestamp'])  # 总时长
#         total_duration = audio_chunks[-1]['timestamp']  # 总时长
        
#         # Generate character timestamps assuming uniform speech rate
#         char_timestamps = self.generate_char_timestamps(caption, len(audio_chunks))

#         while start_time <= total_duration:
#             end_time = start_time + timedelta(seconds=max_duration_per_yield)

#             # 选取在当前时间窗口内的数据
#             frames_subset = [f for f in frames_list if start_time <= f['timestamp'] < end_time]
#             audio_subset = [a for a in audio_chunks if start_time <= a['timestamp'] < end_time]
            
#             char_timestamps_subset = [c for c in char_timestamps if start_time <= c['timestamp'] < end_time]
            
#             # Shift character timestamps by 2 seconds
#             for timestamp in char_timestamps_subset:
#                 timestamp['timestamp'] += timedelta(seconds=1.0)

#             processed_data = {
#                 'video': frames_subset,
#                 'audio_in': audio_subset,
#                 'activities': activities,
#                 'caption': caption,
#                 'char_timestamps': char_timestamps_subset
#             }

#             yield processed_data  # 产出当前 10s 片段

#             # break # for debug only
        
#             # 移动到下一个 10 秒窗口
#             start_time = end_time

#     def extract_frames_and_audio(self, mp4_bytes):
#         with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
#             temp_file.write(mp4_bytes)
#             temp_file_path = temp_file.name
        
#         try:
#             # --- 视频 ---
#             # frames_list = self.extract_frames(temp_file_path)
#             frames_list = [] # 先不加视频
            
#             # --- 音频 ---
#             audio_chunks = self.extract_audio(temp_file_path)
#             return frames_list, audio_chunks
#         finally:
#             import traceback
#             traceback.print_exc()
#             if os.path.exists(temp_file_path):
#                 os.remove(temp_file_path)

#     def extract_frames(self, video_path):
#         cap = cv2.VideoCapture(video_path)
#         if not cap.isOpened():
#             raise Exception(f"Cannot open video file: {video_path}")
        
#         fps = cap.get(cv2.CAP_PROP_FPS)
#         total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#         duration = total_frames / fps
        
#         frames_list = []
        
#         for second in range(int(duration) + 1):
#             frame_position = int(second * fps)
#             cap.set(cv2.CAP_PROP_POS_FRAMES, frame_position)
            
#             ret, frame = cap.read()
#             if ret:
#                 frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#                 frames_list.append({'timestamp': timedelta(seconds=second), 'content': frame_rgb, 'type': 'video'})
            
#             # if len(frames_list) == 1: # 视频解码真的很慢！
#             #     break

#         cap.release()
#         return frames_list

#     def extract_audio(self, video_path):
        
#         audio = AudioSegment.from_file(video_path, "mp4")
#         # convert to single channel and 16000 Hz
#         audio = audio.set_channels(1).set_frame_rate(16000)
#         # print audio shape
#         # print(f"audio shape: {audio.channels} channels, {audio.frame_rate} Hz, {audio.frame_width} bytes per sample")
#         duration_ms = len(audio)
#         # print(f"audio duration: {duration_ms} ms")     # 208306 ms
#         duration_sec = math.ceil(duration_ms / 1000)
        
#         print("reading video path:", video_path, "duration:", duration_sec, "seconds")
        
#         audio_chunks = []
#         audio_chunk_length_ms = self.audio_chunk_length_s * 1000
#         # [0, 200), [200, 400), [400, 600), ...]
#         num_chunks = int(duration_ms / audio_chunk_length_ms)
#         for chunk_idx in range(num_chunks):
#             start_ms = chunk_idx * audio_chunk_length_ms
#             end_ms = (chunk_idx + 1) * audio_chunk_length_ms
#             chunk = audio[start_ms:end_ms]
#             # print chunk shape
#             # print(f"chunk shape: {chunk.channels} channels, {chunk.frame_rate} Hz, {chunk.frame_width} bytes per sample")
#             # save timestamp in seconds
#             audio_chunks.append({'timestamp': timedelta(seconds=start_ms / 1000), 'content': chunk, 'type': 'audio'})
            
#             # if len(audio_chunks) > 5:
#                 # break
        
#         # concern: batch size become too large?
#         # todo: 前后30s的音频拼到一起，150个chunk, 统一过whisper, 过完之后再拆回去
#         # 1200 / 150

#         return audio_chunks

#     # def generate_char_timestamps(self, caption, total_audio_chunks):
        
#     #     from IPython import embed
#     #     exit_=False
#     #     embed()
#     #     if exit_:
#     #         exit(0)
        
#     #     return char_timestamps
    
#     def generate_char_timestamps(self, caption, total_audio_chunks):
#         char_timestamps = []
        
#         for seg in caption:
#             # 转换时间格式为秒
#             start_time = self._time_to_seconds(seg['start']) # 绝对时间
#             end_time = self._time_to_seconds(seg['end']) # 绝对时间
#             duration = end_time - start_time
            
#             # 使用LLM分词器进行分词
#             tokens = self.llm_tokenizer.encode(seg['text'])
#             num_tokens = len(tokens)
            
#             if num_tokens == 0:
#                 continue
            
#             # 计算每个token的持续时间
#             token_duration = duration / num_tokens # average
            
#             # 生成时间戳
#             current_start = start_time
#             for token in tokens:
#                 current_end = current_start + token_duration
#                 char_timestamps.append({
#                     'timestamp': timedelta(seconds=current_end), # @st 我已经改成end了
#                     'type': 'text',
#                     # 'end': timedelta(seconds=current_end),
#                     # 'content': self.llm_tokenizer.decode([token])  # 存储单个token
#                     'content': token,
#                     'text': self.llm_tokenizer.decode([token])
#                 })
#                 current_start = current_end
            
#             # 对齐最后一个token的结束时间
#             # char_timestamps[-1]['end'] = seg['end']
        
#         # from IPython import embed
#         # embed()
#         # exit(0)
        
#         # print(seg['text'])
#         # print([ct['content'] for ct in char_timestamps])
#         # exit(0)
        
#         return char_timestamps

#     def _time_to_seconds(self, time_str):
#         h, m, s = time_str.split(':')
#         return int(h)*3600 + int(m)*60 + float(s)

#     def _seconds_to_time(self, seconds):
#         hours = int(seconds // 3600)
#         minutes = int((seconds % 3600) // 60)
#         seconds = seconds % 60
#         return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"

