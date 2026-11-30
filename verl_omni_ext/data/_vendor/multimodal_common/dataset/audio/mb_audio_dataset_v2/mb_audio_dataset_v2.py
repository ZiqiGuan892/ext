from __future__ import annotations
from modelbest_audio_dataset.utils.conversation_utils import get_prompt, get_language, get_VoiceCloning_Prompt
from collections.abc import Mapping
from types import ModuleType, FunctionType
from collections.abc import Mapping, Sequence
from modelbest_audio_dataset.utils.conversation_utils import has_usage_mode
from multimodal_common.utils.audio_aug import AudioAugmentor
from modelbest_audio_dataset.utils.audio import construct_audio_segment, slice_audio_segment
import math
from copy import deepcopy
from modelbest_sdk.dataset.thrift_wrapper.dataset_checkpoint import Chunk
from modelbest_audio_dataset.datasets.omni_duplex.shared.converters import convert_omniChatMessages_to_mmConvTurnTrainUnit, OmniChatMessages
from modelbest_audio_dataset.datasets.mm_sstable.shared.iterators.iter_func import merge_multitrack_convs
from modelbest_audio_dataset.utils.tmp_iter_convs import iterate_conversation, iterate_reassemble_fv_activities_mm_data, pairs_to_conversations
import os

import random
import torch.utils.data as torch_data
import torch.distributed as dist
from typing import List, Iterator, Any, Optional, Generator, Union, Dict, Generator, List, Tuple

from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_data_register_v2 import mb_data_config_registry_v2, mb_data_filter_config_registry_v2
from multimodal_common.utils.logger import init_logger

from modelbest_audio_dataset.modelbest_sdk_toolkits import BatchPackerRegistry
from modelbest_audio_dataset.core.shared import MBDatasetCenter
from modelbest_audio_dataset.core.dataloader import (
    construct_dataloader, UDDWrap)
from modelbest_audio_dataset.modelbest_sdk_toolkits import (
    DatasetContext, DetailedDoc, BASE_DOC, MESSAGES)
from modelbest_audio_dataset.datasets.passage_level import (
    AudioASRTrainUnit,
    AudioTrainUnit,
    ASRTrainUnit,
    AllStaticRawTrainUnit,
    MultiTracksRawConv
)
from modelbest_audio_dataset.datasets.single_sk import (
    SKRawTrainUnit, SKMimickTrainUnit, SKVoiceCloneTrainUnit
)
from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
    MMConvTurnTrainUnit,
    MMConvChatItem,
    FrameContent,
    AudioContent,
    TextContent, TextWithTime,
    TextWithTimeContent,
    MMPairRawTrainUnit,
    MMConvRawTrainUnit
)
# from modelbest_audio_dataset.datasets.omni_duplex.shared.ensemble import OmniDuplexTrainUnit
from modelbest_audio_dataset.datasets.passage_level.shared.iterators.tts_iterator import TTSTrainUnit
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_data_register_v2 import TrainUnitFilterConfig, DEFAULT_TRAIN_UNIT_FILTER_CONFIG
from modelbest_audio_dataset.utils.audio import get_audio_duration, slice_audio_bytes, pad_audio_to_1s, get_metadata_of_wav_bytes, convert_to_wav, concat_audio_bytes
from modelbest_audio_dataset.utils.video_clip_ext import ceil_to_chunk
logger = init_logger()

# from multimodal_common.dataset.audio.mb_audio_dataset.mb_audio_processor import get_prompt as get_prompt

# 导入拼接函数


# from modelbest_audio_dataset.utils.tmp_iter_convs import iterate_duplex_multitrack_data, iterate_duplex_multitrack_data_2single_ver2,iterate_duplex_multitrack_data_ver2


random.seed(42)


def bokai_visualize(obj, *, max_depth: int = 10, _depth: int = 0, _seen: set | None = None, _key: str | None = "root", _str_limit: int = 200, _indent: str = "____",):
    """
    以树状结构打印任意 Python 对象。

    Parameters
    ----------
    obj : Any
        待可视化对象
    max_depth : int, default = 10
        递归展开的最大深度
    其余带下划线参数为内部递归使用，请勿手动传入
    """
    if _seen is None:
        _seen = set()

    prefix = _indent * _depth + (_key + ": " if _key is not None else "")

    # 只有可变容器 / 带 __dict__ 的对象才加入 _seen，用于循环引用检测
    is_trackable = (
        isinstance(obj, (Mapping, list, tuple, set))
        or hasattr(obj, "__dict__")
    )
    if is_trackable:
        obj_id = id(obj)
        if obj_id in _seen:
            print(f"{prefix}<recursion {type(obj).__name__}>")
            return
        _seen.add(obj_id)

    # 深度限制
    if _depth >= max_depth:
        print(f"{prefix}… (depth limit reached)")
        return

    # --- 各类型分支 ---------------------------------------------------------
    if isinstance(obj, Mapping):
        print(f"{prefix}dict len={len(obj)}")
        for k, v in obj.items():
            bokai_visualize(
                v,
                max_depth=max_depth,
                _depth=_depth + 1,
                _seen=_seen,
                _key=repr(k),
                _str_limit=_str_limit,
                _indent=_indent,
            )

    elif isinstance(obj, (list, tuple, set)):
        tname = type(obj).__name__
        print(f"{prefix}{tname} len={len(obj)}")
        for idx, item in enumerate(obj):
            bokai_visualize(
                item,
                max_depth=max_depth,
                _depth=_depth + 1,
                _seen=_seen,
                _key=f"[{idx}]",
                _str_limit=_str_limit,
                _indent=_indent,
            )

    elif isinstance(obj, (str, int, float, bool, type(None))):
        # 字符串过长截断
        if isinstance(obj, str) and len(obj) > _str_limit:
            val = repr(obj[:_str_limit] + "…")
        else:
            val = repr(obj)
        print(f"{prefix}{type(obj).__name__} {val}")

    elif isinstance(obj, (bytes, bytearray)):
        snippet = obj[:_str_limit]
        hex_str = " ".join(f"{b:02x}" for b in snippet)
        if len(obj) > _str_limit:
            hex_str += " …"
        print(f"{prefix}{type(obj).__name__} len={len(obj)} {hex_str}")

    elif isinstance(obj, (ModuleType, FunctionType, type)):
        print(f"{prefix}<{type(obj).__name__} {getattr(obj, '__name__', '')}>")

    else:  # 自定义对象
        if hasattr(obj, "__dict__"):
            print(f"{prefix}{type(obj).__name__}")
            for k, v in vars(obj).items():
                bokai_visualize(
                    v,
                    max_depth=max_depth,
                    _depth=_depth + 1,
                    _seen=_seen,
                    _key=k,
                    _str_limit=_str_limit,
                    _indent=_indent,
                )
        else:
            print(f"{prefix}{type(obj).__name__} (no attributes)")


# ----- tts iter 部分 -----
def tts_split_by_duration(units, min_len=20.0, max_len=30.0):
    """
    units  : List[(start, end)]，已按 start 升序。
    返回值 : List[List[(start, end)]]
        – 每段时长落在 [min_len, max_len]；
        – 若最后一段不足 min_len，则直接舍弃。
    """
    if not units:
        return []

    segments = []
    cur = [units[0]]
    seg_start = units[0]['start']

    max_len_random = random.randint(min_len, max_len)

    for u in units[1:]:
        new_len = u['end'] - seg_start
        if new_len <= max_len_random:
            cur.append(u)
            continue

        segments.append(cur)

        # 开启新片段
        max_len_random = random.randint(min_len, max_len)  # 新的max len 确保随机

        cur = [u]
        seg_start = u['start']

    # 只在达标时才保留最后一段
    if cur[-1]['end'] - cur[0]['start'] >= min_len:
        segments.append(cur)

    return segments


# ----- AR 文本+音频 自回归 部分 -----
AR_PROMPTS = [
    "Talk randomly in this person's tone.",
    "用这个人的声音随机说些什么。"
]

# ----- conv iter 部分 -----
CONV_ITER_SYSTEM_PROMPTS = [
    # "请用以上声音和用户对话。",
    "请用以上声音和用户对话。注意语气生动自然，不要像机器人一样。",
    # "Please use the above voice to talk with the user.",
    "Please use the above voice to talk with the user. Please be lively and natural, do not sound like a robot.",
]

CONV_ITER_SYSTEM_PROMPTS_NORMAL = [
    "请用以上声音和用户对话。",
    "请根据参考音频和用户对话。",
    "Please use the above voice to talk with the user.",
    "Please talk with the user based on the reference audio.",
]


CONV_ITER_LENGTH_CONTROL_PROMPTS = {
    "short": [
        "请尽量简略一些回复。",
        "Please reply in a concise manner.",
    ],
    "long": [
        "请尽量详细一些回复。",
        "Please reply in a detailed manner.",
    ],
    "normal": [
        "请保持适中详略程度回复。",
        "Please reply in a moderate manner.",
    ]
}


SIMPLEX_CONV_MERGE_CHAR_GAP = 1.0
SIMPLEX_CONV_MERGE_AI_TURN_GAP = 3.0
SIMPLEX_CONV_MIN_TURN = 1.0


def _collect_chars(multitrack: Any, speaker: str) -> List[Any]:
    """收集指定 speaker 的所有 TextWithTime 字符对象，按 start 排序"""
    chars: List[Any] = []
    for track in getattr(multitrack, "text_tracks_with_spk"):
        if getattr(track, "speaker_id") != speaker:
            continue
        for twt_content in getattr(track, "text_with_time_list"):
            chars.extend(getattr(twt_content, "text_with_time"))
    return sorted(chars, key=lambda c: getattr(c, "start"))


def _merge_chars(chars: List[Any], gap_th: float, speaker: str, max_dur: float) -> List[Dict]:
    if not chars:
        return []
    turns, cur = [], [chars[0]]
    cur_start = getattr(chars[0], "start")
    for prev, nxt in zip(chars, chars[1:]):
        gap_ok = getattr(nxt, "start") - getattr(prev, "end") <= gap_th
        dur_ok = getattr(nxt, "end") - cur_start <= max_dur
        if gap_ok and dur_ok:
            cur.append(nxt)
        else:
            turns.append(cur)
            cur = [nxt]
            cur_start = getattr(nxt, "start")
    turns.append(cur)

    merged = []
    for seq in turns:
        start, end = getattr(seq[0], "start"), getattr(seq[-1], "end")
        merged.append(dict(
            start=start,
            end=end,
            duration=end - start,
            text="".join(getattr(c, "text") for c in seq),
            chars=seq,
            speaker=speaker
        ))
    return merged


def _gap_has_user(gap_s: float, gap_e: float, user_turns: List[Dict]) -> bool:
    return any(t["start"] < gap_e and t["end"] > gap_s for t in user_turns)


def _merge_adjacent_ai(ai_turns: List[Dict], user_turns: List[Dict], ai_gap_th: float, max_dur: float,) -> List[Dict]:
    """
    - 相邻 AI-turn 之间 gap < ai_gap_th
    - gap 区间内 **无 user-turn**
    - 若合并后 duration > max_dur，则不再继续合并（直接开新 turn）
    """
    merged, i = [], 0
    while i < len(ai_turns):
        cur = ai_turns[i].copy()
        while (
            i + 1 < len(ai_turns)
            and ai_turns[i + 1]["start"] - cur["end"] < ai_gap_th
            and not _gap_has_user(cur["end"], ai_turns[i + 1]["start"], user_turns)
        ):
            nxt = ai_turns[i + 1]
            # 若设置了 max_dur，预判合并后长度
            if max_dur is not None and (nxt["end"] - cur["start"]) > max_dur:
                break      # 超出上限，停止合并
            # 继续合并
            cur["text"] += nxt["text"]
            cur["end"] = nxt["end"]
            cur["duration"] = cur["end"] - cur["start"]
            cur["chars"] += nxt["chars"]  # 字符列表拼接
            i += 1
        merged.append(cur)
        i += 1
    return merged


def _reassign_overlap(ai_chars: List[Any], user_chars: List[Any]) -> Tuple[List[Any], List[Any]]:
    """将与 user 字符重叠的 AI 字符全部划给 user"""
    ui = [(getattr(c, "start"), getattr(c, "end")) for c in user_chars]

    def is_overlap(c):
        s, e = getattr(c, "start"), getattr(c, "end")
        return any(not (e <= us or s >= ue) for us, ue in ui)

    new_user = user_chars + [c for c in ai_chars if is_overlap(c)]
    new_ai = [c for c in ai_chars if not is_overlap(c)]
    return sorted(new_ai, key=lambda c: getattr(c, "start")), \
        sorted(new_user, key=lambda c: getattr(c, "start"))


def _reassign_overlap_by_turn(ai_turns:  List[Dict], user_turns: List[Dict]) -> tuple[list[Any], list[Any]]:
    """返回 new_ai_chars, new_user_chars"""
    # 把 user_turns 的时间段收集成列表，便于快速判断
    u_intervals = [(t["start"], t["end"]) for t in user_turns]

    def overlaps_char(char):
        s, e = getattr(char, "start"), getattr(char, "end")
        return any(not (e <= us or s >= ue) for us, ue in u_intervals)

    # 拆回字符级别分流
    ai_chars_all = [c for t in ai_turns for c in t["chars"]]
    user_chars_all = [c for t in user_turns for c in t["chars"]]

    new_user = user_chars_all + [c for c in ai_chars_all if overlaps_char(c)]
    new_ai = [c for c in ai_chars_all if not overlaps_char(c)]

    return sorted(new_ai,   key=lambda c: getattr(c, "start")), \
        sorted(new_user, key=lambda c: getattr(c, "start"))


def get_blank_audio_bytes(duration, sample_rate=16000):
    """
    生成指定时长的静音音频数据
    :param duration: 时长（秒）
    :param sample_rate: 采样率
    :return: 静音音频数据
    """
    num_channels = 1
    sample_width = 2  # 16-bit
    sample_rate = 16000
    num_frames = int(sample_rate * duration)

    # WAV header
    riff_chunk_id = b'RIFF'
    riff_chunk_size = (36 + num_frames * num_channels *
                       sample_width).to_bytes(4, 'little')
    format = b'WAVE'

    fmt_chunk_id = b'fmt '
    fmt_chunk_size = (16).to_bytes(4, 'little')
    audio_format = (1).to_bytes(2, 'little')  # PCM
    num_channels_bytes = num_channels.to_bytes(2, 'little')
    sample_rate_bytes = sample_rate.to_bytes(4, 'little')
    byte_rate = (sample_rate * num_channels *
                 sample_width).to_bytes(4, 'little')
    block_align = (num_channels * sample_width).to_bytes(2, 'little')
    bits_per_sample = (sample_width * 8).to_bytes(2, 'little')

    data_chunk_id = b'data'
    data_chunk_size = (num_frames * num_channels *
                       sample_width).to_bytes(4, 'little')

    silence_header = riff_chunk_id + riff_chunk_size + format + \
        fmt_chunk_id + fmt_chunk_size + audio_format + \
        num_channels_bytes + sample_rate_bytes + byte_rate + \
        block_align + bits_per_sample + data_chunk_id + data_chunk_size

    silence_data = b'\x00' * (num_frames * num_channels * sample_width)
    silence_buffer = silence_header + silence_data
    return silence_buffer


def transform_and_concat_mp3_bytes(audio_buffer_list, delay):
    # 先转成wav然后使用concat_audio_bytes进行正确的拼接
    # 1. 转成wav
    wav_buffer_list = []
    for audio_buffer in audio_buffer_list:
        wav_buffer = convert_to_wav(audio_buffer)
        wav_buffer_list.append(wav_buffer)
    wav_buffer_list = [get_blank_audio_bytes(delay)] + wav_buffer_list
    # 2. 使用专用函数拼接wav
    audio_buffer = concat_audio_bytes(wav_buffer_list)
    return audio_buffer


def construct_vc(audio_buffer_list, reference_audio_buffer, ai_text, ctc_results, delay):
    audio_buffer = transform_and_concat_mp3_bytes(audio_buffer_list, delay)
    user_text = get_prompt('TTS') + ' ' + ai_text
    conv = [
        {
            "role": "user",
            "content": [{
                "type": "text",
                "text": get_prompt('VC')
            }, {
                "type": "audio",
                "audio_buffer": reference_audio_buffer
            }, {
                "type": "text",
                "text": user_text
            }]},
        {
            "role": "assistant",
            "content": [{
                "type": "audio",
                "text": ai_text,
                "audio_buffer": audio_buffer,
                "ctc": ctc_results
            }]}
    ]
    return conv


class MultiturnConvsBuffer:
    def __init__(self):
        self.buffer = []
        self.length = 0

    def __len__(self):
        return self.length

    def add_turn(self, new_conv):
        self.buffer.extend(new_conv)
        self.length += 1

    def get_conversations(self):
        return self.buffer

    def reset(self):
        self.buffer = []
        self.length = 0


class CustomAudioPacker:

    def __init__(self, batch_size, max_len, dataset_cnt, my_custom_param, delay=0,
                 **kwargs):
        """
        初始化函数必有参数:
            dataset_cnt 当前配置的数据集总数，以datasetInfo的总数自动计算，包括registered和other的之和
            batch_size 从dataloader构建时透传
            max_len 从dataloader构建时透传
            kwargs 用于接受其他参数，没有可能会报错
        自定义参数:
            my_custom_param 这是一个例子，从dataloader构建时透传
            ... 可添加其他参数
        """
        self.batch_size = batch_size
        self.max_len = max_len
        self.dataset_cnt = dataset_cnt
        self.my_custom_param = my_custom_param
        if "llm_tokenizer" in kwargs:
            self.llm_tokenizer = kwargs["llm_tokenizer"]
        else:
            self.llm_tokenizer = None
        if "audio_chunk_lenth" in kwargs:
            if kwargs["audio_chunk_lenth"] < 0:
                self.audio_chunk_lenth = 1
            else:
                self.audio_chunk_lenth = kwargs["audio_chunk_lenth"]
        else:
            self.audio_chunk_lenth = 1
        if "use_video" in kwargs:
            self.use_video = kwargs["use_video"]
        else:
            self.use_video = False
        self.delay = delay
        self.multiturn_buffer = MultiturnConvsBuffer()

        self.augmentor = AudioAugmentor(
            snr_db_range=(5, 20),
            prob_reverb=0.7,
            prob_noise=0.7,
            prob_real_rir=0.7,
            prob_sim_rir=0.3,
            rir_energy_threshold=0.98,
        )

        # 添加多轮拼接相关的缓存变量
        self._multitrack_cache = None
        self._cache_dataset_key = None

        # 添加Duplex_Multiturn相关的缓存变量 - 按语言分开缓存
        # {language: {'list': [], 'target_count': int, 'dataset_usage_key': str}}
        self._multiturn_caches = {}

        print(
            f"CustomAudioPacker init with batch_size: {batch_size}, max_len: {max_len}, dataset_cnt: {dataset_cnt}, my_custom_param: {my_custom_param}, use_video: {self.use_video}, audio_chunk_lenth: {self.audio_chunk_lenth}"
        )
        self.cnt = {'total': 0, 'start>end': 0, "上一个end>下一个start": 0}

    def _get_dataset_key(self, doc):
        """生成数据集标识，确保缓存的数据来自相关的数据源"""
        return f"{doc.dataset_info.name}_{doc.usage}"

    def _get_language_from_train_unit(self, train_unit):
        """从训练单元中提取语种信息，只使用get_language

        Returns:
            str: 语言代码（zh/en），默认为en
        """
        try:
            # 从文本轨道中提取文本进行语种检测
            if hasattr(train_unit, 'text_tracks_with_spk') and train_unit.text_tracks_with_spk:
                for text_track in train_unit.text_tracks_with_spk:
                    if hasattr(text_track, 'text_with_time_list') and text_track.text_with_time_list:
                        # 直接使用第一个有效文本进行检测
                        for twt_content in text_track.text_with_time_list:
                            if hasattr(twt_content, 'text') and twt_content.text.strip():
                                detected_lang = get_language(twt_content.text)
                                # 如果检测结果为空或者不是zh，默认为en
                                if not detected_lang or detected_lang != 'zh':
                                    detected_lang = 'en'
                                return detected_lang              # 没有文本时默认返回en
            return 'en'
        except Exception as e:
            if random.random() < 0.01:
                print(f"Error detecting language from train_unit: {e}")
            return 'en'

    def _get_dataset_key_with_language(self, doc, train_unit):
        """生成包含语种信息的数据集标识，确保缓存的数据来自相关的数据源且语种一致"""
        language = self._get_language_from_train_unit(train_unit)
        return f"{doc.dataset_info.name}_{doc.usage}_{language}"

    def _should_merge_multiturn(self, usage):
        """检查是否需要进行多轮拼接"""
        return has_usage_mode(usage, 'DUPLEX_Concat') or has_usage_mode(usage, 'Duplex_Multiturn')

    def _get_multiturn_count(self, usage):
        """获取多轮拼接的数量，Duplex_Multiturn模式下随机返回2-5"""
        if has_usage_mode(usage, 'Duplex_Multiturn'):
            return random.randint(2, 5)
        elif has_usage_mode(usage, 'DUPLEX_Concat'):
            return 2
        return 1

    def _merge_multiple_multitrack_convs(self, conv_list, max_total_duration=150, usage="DEFAULT_USAGE"):
        """合并多个MultiTracksRawConv对象，复用现有的merge_multitrack_convs函数

        Args:
            conv_list: MultiTracksRawConv对象列表
            max_total_duration: 总时长限制（秒），默认150秒
            usage: 使用场景标识，用于控制特殊处理

        Returns:
            合并后的MultiTracksRawConv对象，如果总时长超过限制则减少轮次
        """
        if len(conv_list) == 0:
            raise ValueError("conv_list cannot be empty")
        elif len(conv_list) == 1:
            return conv_list[0]

        # 对于Duplex_Multiturn模式，需要确保总时长不超过150s
        if max_total_duration is not None:
            # 计算累积时长，找到合适的轮次数量
            total_duration = 0
            valid_conv_list = []

            for conv in conv_list:
                conv_duration = getattr(conv, 'duration', 0)
                if total_duration + conv_duration <= max_total_duration:
                    valid_conv_list.append(conv)
                    total_duration += conv_duration
                else:
                    # 如果加上当前轮会超过限制，则停止添加
                    break

            # 根据有效对话列表计算每个unit的时长限制
            if len(valid_conv_list) > 0:
                max_single_duration = int(
                    max_total_duration / len(valid_conv_list))
            else:
                # 如果没有有效对话，使用原列表
                valid_conv_list = conv_list
                max_single_duration = max_total_duration

            conv_list = valid_conv_list

        else:
            # 无时长限制，传递一个很大的值来避免截断
            max_single_duration = 999999

        # 使用现有的merge_multitrack_convs函数，逐个合并
        merged_conv = conv_list[0]
        for i in range(1, len(conv_list)):
            merged_conv = merge_multitrack_convs(
                merged_conv, conv_list[i], max_single_duration=max_single_duration)

        return merged_conv

    def handle_convs(self, convs, ds_name="", v_token_rate=64, a_token_rate=25, duplex=False, sample_idx=None, udd_trace_info=None, usage="DEFAULT_USAGE"):
        """
        处理 conversation，返回处理后的数据。

        处理流程：
        1. 合并连续相同role的对话
        2. 对于每个 conversation 中的每一轮（conv）：
        - 如果 conv['role'] == 'user'，对 audio 类型的内容：
            如果其时长超过 30s，则切分为多个连续的 audio segment，
            每段不超过 30s，依次放入新的 content 列表中；
            如果 role 不是 'user'，则不对 audio 内容进行切分，直接保留原有内容。
        - 对 text 类型的内容，直接保留。
        3. 同时统计每一轮的 audio 时长、text 的 token 数量和轮次计数，
        按照公式 curr_len = curr_audio_duration * 27 + curr_text_tokens_len + curr_turn_count * 10，
        一旦累计长度超过 self.max_len 就停止后续处理，返回截断后的 conversations。

        # 4. 对于每个 conversation，如果其中没有 vision input，则 v_token_rate = 0；
        """
        # 1. 合并连续相同role的对话
        if convs:
            merged_convs = []
            current_role = convs[0]['role']
            current_content = []
            current_start_times = []
            current_end_times = []

            for conversation in convs:
                role = conversation['role']
                if role == current_role:
                    current_content.extend(conversation['content'])
                    # 收集start和end时间
                    if 'start' in conversation:
                        current_start_times.append(conversation['start'])
                    if 'end' in conversation:
                        current_end_times.append(conversation['end'])
                else:
                    # 构建merged对话，保留start和end
                    merged_conv = {'role': current_role,
                                   'content': current_content}
                    if current_start_times:
                        merged_conv['start'] = min(current_start_times)
                    if current_end_times:
                        merged_conv['end'] = max(current_end_times)
                    merged_convs.append(merged_conv)

                    current_role = role
                    current_content = conversation['content'][:]
                    current_start_times = [
                        conversation['start']] if 'start' in conversation else []
                    current_end_times = [conversation['end']
                                         ] if 'end' in conversation else []

            # 添加最后一个对话
            if current_role == 'assistant' or current_role == 'user':
                merged_conv = {'role': current_role,
                               'content': current_content}
                if current_start_times:
                    merged_conv['start'] = min(current_start_times)
                if current_end_times:
                    merged_conv['end'] = max(current_end_times)
                merged_convs.append(merged_conv)

            convs = merged_convs

        curr_len = 0
        truncated_convs = []
        has_vision_input = False
        has_audio_input = False

        # import debugpy
        # debugpy.breakpoint()

        # print("len(convs)", len(convs))

        # bokai_visualize(conv)

        for conv in convs:
            curr_audio_duration = 0
            curr_vision_duration = 0
            curr_text_tokens_len = 0
            curr_turn_count = 0
            # 如果当前 conversation 的 role 为 "user"，则需要处理 audio 切分，否则保持原样

            # print(type(conv))
            # if type(conv) == list:
            #     print(conv)

            if conv.get('role') == 'user' or conv.get('role') == 'system':
                new_content = []
                for entry in conv['content']:
                    if entry['type'] == 'audio' and 'audio_buffer' in entry:
                        has_audio_input = True
                        audio_buffer = entry['audio_buffer']
                        buffer_duration = get_audio_duration(audio_buffer)
                        if buffer_duration > 30:
                            start_time = 0
                            while start_time < buffer_duration:
                                slice_duration = min(
                                    30, buffer_duration - start_time)
                                sliced_audio_buffer = slice_audio_bytes(
                                    audio_buffer, start_time, start_time+slice_duration)
                                if slice_duration < 0.1:
                                    break
                                if slice_duration < 0.2:
                                    padded_audio_buffer = pad_audio_to_1s(sliced_audio_buffer, target_duration= 0.2)
                                    slice_duration = get_audio_duration(padded_audio_buffer)
                                    assert slice_duration >=  0.2
                                    sliced_audio_buffer = padded_audio_buffer

                                if has_usage_mode(usage, "audio_aug"):
                                    sliced_audio_buffer = self.augmentor(
                                        sliced_audio_buffer, return_bytes=True)

                                new_content.append({
                                    "type": "audio",
                                    "audio_buffer": sliced_audio_buffer
                                })
                                start_time += slice_duration

                        elif buffer_duration < 0.2:  # hard fix
                            # 需要填充一些空白音频，避免音频时长过短
                            padded_audio_buffer = pad_audio_to_1s(
                                audio_buffer, target_duration=self.audio_chunk_lenth)
                            # print(f"Padding audio duration: {get_audio_duration(padded_audio_buffer)} in {ds_name} in {buffer_duration}")
                            assert get_audio_duration(
                                padded_audio_buffer) >= self.audio_chunk_lenth
                            if has_usage_mode(usage, "audio_aug"):
                                padded_audio_buffer = self.augmentor(
                                    padded_audio_buffer, return_bytes=True)
                            new_content.append({
                                "type": "audio",
                                "audio_buffer": padded_audio_buffer
                            })
                            conv["end"] = conv["start"] + \
                                self.audio_chunk_lenth
                        else:
                            if has_usage_mode(usage, "audio_aug"):
                                entry["audio_buffer"] = self.augmentor(
                                    entry["audio_buffer"], return_bytes=True)
                            new_content.append(entry)
                    elif entry['type'] == 'frame_list':
                        has_vision_input = True
                        new_content.append(entry)
                    else:
                        new_content.append(entry)
                conv['content'] = new_content

            elif conv.get('role') == 'assistant':
                # assert conv['content'][0].get('type') == 'text'

                # 根据usage类型处理音频
                if has_usage_mode(usage, "understand"):
                    # 如果是understand模式，跳过音频
                    if conv['content'][0].get('audio_buffer'):
                        conv['content'][0].pop('audio_buffer')
                        if random.random() < 0.001:
                            print(
                                f"Understand mode: removed audio buffer in {ds_name}")
                elif has_usage_mode(usage, "generate"):
                    # 如果是generate模式，断言音频存在
                    if not conv['content'][0].get('audio_buffer'):
                        raise AssertionError(
                            f"Generate mode: missing audio buffer in {ds_name}")
                    audio_buffer = conv['content'][0]['audio_buffer']
                    buffer_duration = get_audio_duration(audio_buffer)
                    if buffer_duration > 80:
                        logger.warning(
                            f"Generate mode: audio duration {buffer_duration}s is too long in {ds_name} {sample_idx} for current s3tokenizer")
                        return [], []
                        raise AssertionError(
                            f"Generate mode: audio duration {buffer_duration}s is too long in {ds_name} {sample_idx} for current s3tokenizer")
                    if buffer_duration <= 0.5:
                        raise AssertionError(
                            f"Generate mode: audio duration {buffer_duration}s is too short in {ds_name}")
                    if random.random() < 0.001:
                        print(
                            f"Generate mode: audio buffer with duration {buffer_duration}s in {ds_name}")
                else:
                    # 默认行为：音频时长过短则移除
                    if conv['content'][0].get('audio_buffer'):
                        audio_buffer = conv['content'][0]['audio_buffer']
                        buffer_duration = get_audio_duration(audio_buffer)
                        if buffer_duration > 80:
                            logger.warning(
                                f"Default mode: audio duration {buffer_duration}s is too long in {ds_name} {sample_idx} for current s3tokenizer")
                            return [], []
                            raise AssertionError(
                                f"Default mode: audio duration {buffer_duration}s is too long in {ds_name} {sample_idx} for current s3tokenizer")
                        buffer_duration = get_audio_duration(audio_buffer)
                        if buffer_duration <= 0.5:
                            conv['content'][0].pop('audio_buffer')
                            if random.random() < 0.001:
                                print(
                                    f"Default mode: removed audio buffer with duration {buffer_duration}s in {ds_name}")

                if 'text' not in conv['content'][0] or len(conv['content'][0]['text']) == 0:
                    print(
                        f"Default mode: missing text in {ds_name} {sample_idx}")
                    return [], []

            # 更新统计指标：音频时长、文本 token 数量和轮次计数
            curr_audio_duration += sum(
                get_audio_duration(i['audio_buffer']) for i in conv['content'] if (i['type'] == 'audio' and 'audio_buffer' in i)
            )
            curr_text_tokens_len += sum(
                len(self.llm_tokenizer(i['text'])['input_ids']) for i in conv['content'] if i['type'] == 'text'
            )
            if conv.get('role') in (['user', 'assistant'] if duplex else ['user']):
                curr_vision_duration += sum(
                    len(i['frame_list']) for i in conv['content'] if i['type'] == 'frame_list'
                )
            curr_turn_count += 1

            if not has_vision_input:
                v_token_rate = 0
            if not has_audio_input:
                a_token_rate = 0

            if duplex:
                curr_len += curr_audio_duration * a_token_rate*2 + curr_text_tokens_len + \
                    curr_turn_count * 10 + \
                    int(curr_vision_duration) * v_token_rate
            else:
                curr_len += curr_audio_duration * a_token_rate + curr_text_tokens_len + \
                    curr_turn_count * 10 + \
                    int(curr_vision_duration) * v_token_rate

            if curr_len > self.max_len:
                if random.random() < 0.001:
                    print(
                        f"Truncating conversation at turn {curr_turn_count}, current length: {curr_len} in {ds_name}")
                break

            truncated_convs.append(conv)

        for i in range(len(truncated_convs) - 1, -1, -1):
            if truncated_convs[i]['role'] == 'assistant':
                break
            else:
                truncated_convs = truncated_convs[:i]

        item = {
            "sample_idx": sample_idx,
            "curr_len": curr_len,
            "has_vision_input": has_vision_input,
            "has_audio_input": has_audio_input,
            "udd_trace_info": udd_trace_info,
        }
        return truncated_convs, item

    def recover_ctc_texts_simplex(self, input_text, align_result, start_time=0):
        '''
        将 ctc 和原始文本对齐（针对 skraw 数据集）

        align_result 的格式如下：[AudioToken(start=160, stop=241, text=If), AudioToken(start=401, stop=622, text=either), AudioToken(start=662, stop=983, text=party)]

        token直接拼接不一定能还原出text，因为可能缺少空格。所以需要参照text修改token，得到{'start':160, 'stop':241, 'text':'能完全和text匹配的形式'}
        '''
        # 检查align_result是否满足每个token的start和stop都不是None
        for token in align_result:
            if token['start'] is None or token['end'] is None:
                return []
        # 检查align_result是否满足每个token的start小于stop，且上一个token的stop小于下一个token的start
        # self.cnt['total'] += 1
        # if self.cnt['total'] % 100 == 0:
        #     print(f"总共：{self.cnt['total']}\nstart>end：{self.cnt['start>end']}\n上一个end>下一个start：{self.cnt['上一个end>下一个start']}\n有问题的百分比：{(self.cnt['start>end']+self.cnt['上一个end>下一个start'])/self.cnt['total']:.2%}")
        for i in range(len(align_result)):
            if align_result[i]['start'] >= align_result[i]['end']:
                # print(f"Error: token {i} has start >= end in align_result: {align_result[i]}")
                # self.cnt['start>end'] += 1
                return []
            if i > 0 and align_result[i-1]['end'] > align_result[i]['start']:
                # print(f"Error: token {i-1} has end > start of token {i} in align_result: {align_result[i-1]} -> {align_result[i]}")
                # self.cnt['上一个end>下一个start'] += 1
                return []
        first_token_start_time = align_result[0]['start'] if len(
            align_result) > 0 else 0
        recovered_texts = []
        ori_text = input_text
        for i, token in enumerate(align_result):
            text = token['text']
            if text == '':
                continue
            # 判断text是否是ori_text的前缀，如果不是，就给text加空格，再看是否是ori_text的前缀
            for j in range(3):
                if ori_text.startswith(text):
                    recovered_texts.append({'start': float(token['start']) + start_time - first_token_start_time, 'end': float(
                        token['end']) + start_time - first_token_start_time, 'text': text})
                    ori_text = ori_text[len(text):]
                    break
                text = ' '+text
        # import pdb; pdb.set_trace()
        if ''.join([t['text'] for t in recovered_texts]) != input_text:
            return []
        return recovered_texts, first_token_start_time

    def recover_ctc_texts_skraw(self, input_text, align_result, start_time=0):
        '''
        将 ctc 和原始文本对齐（针对 skraw 数据集）

        align_result 的格式如下：[AudioToken(start=160, stop=241, text=If), AudioToken(start=401, stop=622, text=either), AudioToken(start=662, stop=983, text=party)]

        token直接拼接不一定能还原出text，因为可能缺少空格。所以需要参照text修改token，得到{'start':160, 'stop':241, 'text':'能完全和text匹配的形式'}
        '''
        # 检查align_result是否满足每个token的start和stop都不是None
        for token in align_result:
            if token.start is None or token.end is None:
                return []
        # 检查align_result是否满足每个token的start小于stop，且上一个token的stop小于下一个token的start
        self.cnt['total'] += 1
        # if self.cnt['total'] % 100 == 0:
        #     print(f"总共：{self.cnt['total']}\nstart>end：{self.cnt['start>end']}\n上一个end>下一个start：{self.cnt['上一个end>下一个start']}\n有问题的百分比：{(self.cnt['start>end']+self.cnt['上一个end>下一个start'])/self.cnt['total']:.2%}")
        for i in range(len(align_result)):
            if align_result[i].start >= align_result[i].end:
                # print(f"Error: token {i} has start >= end in align_result: {align_result[i]}")
                # self.cnt['start>end'] += 1
                return []
            if i > 0 and align_result[i-1].end > align_result[i].start:
                # print(f"Error: token {i-1} has end > start of token {i} in align_result: {align_result[i-1]} -> {align_result[i]}")
                # self.cnt['上一个end>下一个start'] += 1
                return []
        first_token_start_time = align_result[0].start if len(
            align_result) > 0 else 0
        recovered_texts = []
        ori_text = input_text
        for i, token in enumerate(align_result):
            text = token.text
            if text == '':
                continue
            # 判断text是否是ori_text的前缀，如果不是，就给text加空格，再看是否是ori_text的前缀
            for j in range(3):
                if ori_text.startswith(text):
                    recovered_texts.append({'start': float(token.start) + start_time - first_token_start_time,
                                           'end': float(token.end) + start_time - first_token_start_time, 'text': text})
                    ori_text = ori_text[len(text):]
                    break
                text = ' '+text
        # import pdb; pdb.set_trace()
        if ''.join([t['text'] for t in recovered_texts]) != input_text:
            return []
        return recovered_texts

    def recover_ctc_texts_qa(self, input_text, align_result):
        '''
        将 ctc 和原始文本对齐 （针对 qa 数据集）

        因为 ctc 可能会省略空格，需要让 ctc 的结果拼起来等于原始文本
        '''
        recovered_texts = []
        ori_text = input_text
        # import pdb; pdb.set_trace()
        for i, token in enumerate(align_result):
            text = token['text']
            if text == '':
                continue
            # 判断text是否是ori_text的前缀，如果不是，就给text加空格，再看是否是ori_text的前缀
            for j in range(3):
                if ori_text.startswith(text):
                    recovered_texts.append({'start': float(
                        token['start'])/1000, 'end': float(token['end'])/1000, 'text': text})
                    ori_text = ori_text[len(text):]
                    break
                text = ' ' + text
        # import pdb; pdb.set_trace()
        if ''.join([t['text'] for t in recovered_texts]) != input_text:
            return []
        for i in recovered_texts:
            if i['start'] is None or i['end'] is None:
                return []
        return recovered_texts

    def iter_long_vc(self, train_unit, doc, sample_idx, max_duration=100):
        '''
        迭代长对话的语音克隆数据
        '''
        # import pdb; pdb.set_trace()
        if len(train_unit.audio_text_pairs) <= 1:
            # yield self.handle_convs([],ds_name=doc.dataset_info.path,sample_idx=sample_idx)
            return
        reference_audio_buffer = train_unit.audio_text_pairs[0].audio_bytes
        audio_buffer_list = []
        ai_text = ''
        ctc_results = []
        start_time = 0
        # import pdb; pdb.set_trace()
        for i in range(1, len(train_unit.audio_text_pairs)):
            audio = train_unit.audio_text_pairs[i].audio_bytes
            text = train_unit.audio_text_pairs[i].text
            duration = get_audio_duration(audio)
            if start_time + duration > max_duration:
                if len(audio_buffer_list) == 0:
                    continue
                conv = construct_vc(
                    audio_buffer_list, reference_audio_buffer, ai_text, ctc_results, delay=self.delay)
                # import pdb; pdb.set_trace()
                yield self.handle_convs(conv, ds_name=doc.dataset_info.path, sample_idx=sample_idx)
                audio_buffer_list = []
                ai_text = ''
                ctc_results = []
                start_time = 0

            aligned_result = train_unit.audio_text_pairs[i].text_with_time.text_with_time
            recovered_text = self.recover_ctc_texts_skraw(
                text, aligned_result, start_time)
            if duration < 0.5 or len(recovered_text) == 0:
                continue

            audio_buffer_list.append(audio)
            ai_text += text
            start_time += duration
            ctc_results.extend(recovered_text)
        if len(audio_buffer_list) > 0:
            conv = construct_vc(
                audio_buffer_list, reference_audio_buffer, ai_text, ctc_results, delay=self.delay)
            yield self.handle_convs(conv, ds_name=doc.dataset_info.path, sample_idx=sample_idx)
            return

    def iter_single_mimic(self, train_unit, doc, sample_idx):
        '''
        迭代单轮对话的 Mimic 数据
        '''
        for i in range(len(train_unit.audio_text_pairs)):
            audio = train_unit.audio_text_pairs[i].audio_bytes
            text = train_unit.audio_text_pairs[i].text
            aligned_result = train_unit.audio_text_pairs[i].text_with_time.text_with_time
            recovered_text = self.recover_ctc_texts_skraw(
                text, aligned_result, 0)

            if len(recovered_text) == 0:
                # print(f"recovered_text is empty in {doc.dataset_info.path} {sample_idx}")
                continue

            conv = [
                {
                    "role": "user",
                    "content": [{
                        "type": "audio",
                        "text": get_prompt('Mimic')
                    }, {
                        "type": "audio",
                        "audio_buffer": audio
                    }]
                },
                {
                    "role": "assistant",
                    "content": [{
                        "type": "audio",
                        "text": text,
                        "audio_buffer": audio,
                        "ctc": recovered_text
                    }]
                }
            ]
            yield self.handle_convs(conv, ds_name=doc.dataset_info.path, sample_idx=sample_idx)

    def iter_single_vc(self, train_unit, doc, sample_idx):
        '''
        迭代单轮对话的语音克隆数据
        '''
        if len(train_unit.audio_text_pairs) <= 1:
            return
        reference_audio_buffer = train_unit.audio_text_pairs[0].audio_bytes

        for i in range(1, len(train_unit.audio_text_pairs)):
            audio = train_unit.audio_text_pairs[i].audio_bytes
            text = train_unit.audio_text_pairs[i].text
            duration = get_audio_duration(audio)
            aligned_result = train_unit.audio_text_pairs[i].text_with_time.text_with_time
            recovered_text = self.recover_ctc_texts_skraw(
                text, aligned_result, 0)

            if duration < 0.5 or len(recovered_text) == 0:
                continue

            conv = [
                {
                    "role": "user",
                    "content": [{
                        "type": "text",
                        "text": get_prompt('VC')
                    }, {
                        "type": "audio",
                        "audio_buffer": reference_audio_buffer
                    }, {
                        "type": "text",
                        "text": get_prompt('TTS') + ' ' + text
                    }]
                },
                {
                    "role": "assistant",
                    "content": [{
                        "type": "audio",
                        "text": text,
                        "audio_buffer": audio,
                        "ctc": recovered_text
                    }]
                }
            ]
            yield self.handle_convs(conv, ds_name=doc.dataset_info.path, sample_idx=sample_idx)

    def iter_multiturn_vc(self, train_unit, doc, sample_idx):
        """
        迭代多轮对话的语音克隆数据
        """
        if len(train_unit.audio_text_pairs) <= 1:
            return
        reference_audio_buffer = train_unit.audio_text_pairs[0].audio_bytes

        is_first_turn = True

        for i in range(1, len(train_unit.audio_text_pairs)):
            audio = train_unit.audio_text_pairs[i].audio_bytes
            text = train_unit.audio_text_pairs[i].text
            aligned_result = train_unit.audio_text_pairs[i].text_with_time.text_with_time
            recovered_text = self.recover_ctc_texts_skraw(
                text, aligned_result, 0)

            if len(recovered_text) == 0:
                continue

            user_text = get_prompt('TTS') + ' ' + text

            if is_first_turn:
                conv = [
                    {
                        "role": "user",
                        "content": [{
                            "type": "text",
                            "text": get_prompt('VC')
                        }, {
                            "type": "audio",
                            "audio_buffer": reference_audio_buffer
                        }, {
                            "type": "text",
                            "text": user_text
                        }]
                    },
                    {
                        "role": "assistant",
                        "content": [{
                            "type": "audio",
                            "text": text,
                            "audio_buffer": audio,
                            "ctc": recovered_text
                        }]
                    }
                ]
                is_first_turn = False
            else:
                conv = [
                    {
                        "role": "user",
                        "content": [{
                            "type": "text",
                            "text": user_text
                        }]
                    },
                    {
                        "role": "assistant",
                        "content": [{
                            "type": "audio",
                            "text": text,
                            "audio_buffer": audio,
                            "ctc": recovered_text
                        }]
                    }
                ]
            self.multiturn_buffer.add_turn(conv)

            if len(self.multiturn_buffer) >= 3:
                yield self.handle_convs(self.multiturn_buffer.get_conversations(), ds_name=doc.dataset_info.path, sample_idx=sample_idx)
                self.multiturn_buffer.reset()
                is_first_turn = True

    def __call__(
            self,
            doc: Optional[DetailedDoc] = None) -> Generator[Any, None, None]:
        """
            这层暂时封装成直接 yield conversation， 不做更多处理了，更多处理留到MultiModal本身的 audio_dataloader中

            conversation
            [{"role":"","content":[{"type":"","text":"","audio":""}]}, ...]
        """
        convs = []
        if doc is None:
            return
        indexes = [(doc.dataset_idx, doc.indexes_dict)]
        last_sample = {doc.dataset_idx: doc.last_sample}
        sample_idx = {
            "indexes": indexes,
            "last_sample": last_sample,
            "dataset_info_name": doc.dataset_info.name
        }
        # logger.info(f"dataset_info_name: {doc.dataset_info.name}")
        udd = doc.udd
        if isinstance(doc.udd, UDDWrap):

            train_unit, trace_info = udd.train_unit, udd.trace_info
            if isinstance(train_unit, AudioASRTrainUnit):
                convs = train_unit.to_convs(doc.usage)
            elif isinstance(train_unit, TTSTrainUnit):

                # import debugpy
                # debugpy.breakpoint()

                try:
                    # 后处理一下出来的raw pairs，适配TTS训练

                    # 把长音频切分成多个短音频 （长音频指超过40s的长音频）
                    # 每次长度 random 20-30s。
                    # 如果比3s短，就扔掉。

                    processed_segments = []
                    for segment in train_unit.segments:
                        duration = segment.end - segment.start
                        ctc_results = [
                            {"text": t.text, "start": t.start_time, "end": t.end_time} for t in segment.ctc_units]
                        ctc_results, first_start_time = self.recover_ctc_texts_simplex(
                            segment.text, ctc_results)
                        if len(ctc_results) == 0:
                            continue
                        # print(f'first_start_time: {first_start_time}')
                        if duration > 40:
                            # 把长音频切分成多个短音频 每次长度 random 20-30s。
                            # CTC结果: List[TTSCTC(start_time_abs, end_time_abs, text token)]
                            split_ctc_results = tts_split_by_duration(
                                ctc_results, min_len=20, max_len=30)

                            # 加载audio_buffer到音频
                            for split_ctc_result in split_ctc_results:

                                # print(f"split {split_ctc_result[0].start_time}, {split_ctc_result[-1].end_time}")

                                split_audio_buffer = slice_audio_bytes(
                                    segment.audio_bytes, split_ctc_result[0]['start']-ctc_results[0]['start'], split_ctc_result[-1]['end']-ctc_results[0]['start'])  # use relative time
                                processed_segments.append({
                                    "text": ''.join([i['text'] for i in split_ctc_result]),
                                    "audio_buffer": split_audio_buffer,
                                    'ctc': split_ctc_result,
                                })

                        elif duration < 3:  # 如果比3s短，就扔掉。
                            continue
                        else:
                            processed_segments.append(
                                {
                                    "text": segment.text,
                                    "audio_buffer": segment.audio_bytes,
                                    'ctc': ctc_results,
                                }
                            )

                    # # save for debug 结果是正常的
                    # os.makedirs("/user/xubokai/debug/0526_tts_iter_xyz", exist_ok=True)
                    # for idx, segment in enumerate(processed_segments):

                    #     open(f"/user/xubokai/debug/0526_tts_iter_xyz/{idx}.wav", "wb").write(
                    #         segment["audio_buffer"]
                    #     )
                    #     open(f"/user/xubokai/debug/0526_tts_iter_xyz/{idx}.txt", "w").write(
                    #         segment["text"]
                    #     )

                    # sample一个reference audio
                    if len(processed_segments) == 0:
                        if random.random() < 0.1:
                            print("tts iter: empty data")
                        return

                    reference_index = random.choice(
                        range(len(processed_segments)))

                    for idx, segment in enumerate(processed_segments):
                        if idx == reference_index:
                            continue
                        recovered_text, first_start_time = self.recover_ctc_texts_simplex(
                            segment["text"], segment['ctc'])
                        if len(recovered_text) == 0:
                            continue
                        convs = [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": get_prompt("VC"),
                                    },
                                    {
                                        "type": "audio",
                                        "audio_buffer": processed_segments[reference_index]["audio_buffer"]
                                    },
                                    {
                                        "type": "audio",
                                        "text": "读出下列文本内容。 " + segment["text"]
                                    }
                                ]
                            },
                            {
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "audio",
                                        "audio_buffer": segment["audio_buffer"],
                                        "text": segment["text"],
                                        "ctc": recovered_text,
                                    }
                                ]
                            }
                        ]

                        convs = self.handle_convs(convs,
                                                  ds_name=doc.dataset_info.path, sample_idx=sample_idx, udd_trace_info=udd.trace_info, usage=doc.usage)
                        yield convs

                except Exception as e:
                    import traceback
                    print(f"Error in tts_iter: {e}")
                    traceback.print_exc()

                    try:
                        print(f"Dirty data in tts_iter: {udd.trace_info}")
                    except Exception as e_print_trace:
                        print(f"print udd.trace_info error: {e_print_trace}")

                    return

                return  # 这里一定要return，要不重复 yield 了

                # spk_id = train_unit.speaker_id
                # seg_list_with_CTC = train_unit.segments

                # raise ValueError(f"TTSTrainUnit not supported, tts_train_unit: {train_unit}")
            elif isinstance(train_unit, MultiTracksRawConv):
                # modelbest-audio-dataset/modelbest_audio_dataset/datasets/shared/train_units/mm_iter_type.py MultiTracksRawConv

                # 检查是否需要进行多轮拼接
                if self._should_merge_multiturn(doc.usage):
                    current_key = self._get_dataset_key_with_language(
                        doc, train_unit)
                    current_language = current_key.split('_')[-1]

                    # 处理Duplex_Multiturn模式（2-5个unit拼接）- 使用分离的语言缓存
                    if has_usage_mode(doc.usage, 'Duplex_Multiturn'):
                        # 获取当前unit的语言和数据源key
                        current_language = self._get_language_from_train_unit(
                            train_unit)
                        dataset_usage_key = f"{doc.dataset_info.name}_{doc.usage}"

                        # 初始化该语言的缓存
                        if current_language not in self._multiturn_caches:
                            self._multiturn_caches[current_language] = {
                                'list': [],
                                'target_count': 0,
                                'dataset_usage_key': None
                            }

                        cache_info = self._multiturn_caches[current_language]

                        # 检查是否是同一数据源
                        if cache_info['dataset_usage_key'] == dataset_usage_key or cache_info['dataset_usage_key'] is None:
                            # 同一数据源，添加到该语言的缓存
                            cache_info['list'].append(train_unit)
                            if cache_info['target_count'] == 0:
                                cache_info['target_count'] = self._get_multiturn_count(
                                    doc.usage)
                            cache_info['dataset_usage_key'] = dataset_usage_key

                            # 检查是否达到目标数量
                            if len(cache_info['list']) >= cache_info['target_count']:
                                # 达到目标数量，进行拼接（同语言必然一致）
                                try:
                                    # Duplex_Multiturn模式限制总时长不超过150s
                                    merged_train_unit = self._merge_multiple_multitrack_convs(
                                        cache_info['list'], max_total_duration=150, usage=doc.usage)
                                    # 清空该语言的缓存
                                    cache_info['list'] = []
                                    cache_info['target_count'] = 0
                                    cache_info['dataset_usage_key'] = None

                                    # 使用合并后的数据继续处理
                                    train_unit = merged_train_unit

                                    if random.random() < 0.01:
                                        print(
                                            f"Successfully merged {cache_info['target_count']} MultiTracksRawConv for language: {current_language}, total duration: {train_unit.duration}s (max 150s)")
                                except Exception as e:
                                    print(
                                        f"Error merging multiple MultiTracksRawConv: {e}")
                                    # 如果拼接失败，使用最后一个数据，清空该语言缓存
                                    train_unit = cache_info['list'][-1] if cache_info['list'] else train_unit
                                    cache_info['list'] = []
                                    cache_info['target_count'] = 0
                                    cache_info['dataset_usage_key'] = None
                            else:
                                return  # 继续等待更多unit
                        else:
                            # 来自不同数据源，先处理现有缓存的数据
                            if cache_info['list']:
                                # 处理该语言的缓存数据（语言已经天然一致）
                                try:
                                    # Duplex_Multiturn模式限制总时长不超过150s
                                    merged_train_unit = self._merge_multiple_multitrack_convs(
                                        cache_info['list'], max_total_duration=150, usage=doc.usage)
                                    # 清空该语言缓存
                                    cache_info['list'] = []
                                    cache_info['target_count'] = 0
                                    cache_info['dataset_usage_key'] = None

                                    # 使用合并后的数据继续处理
                                    train_unit = merged_train_unit
                                except Exception as e:
                                    print(
                                        f"Error merging cached MultiTracksRawConv: {e}")
                                    # 如果拼接失败，使用最后一个数据
                                    train_unit = cache_info['list'][-1] if cache_info['list'] else train_unit
                                    cache_info['list'] = []
                                    cache_info['target_count'] = 0
                                    cache_info['dataset_usage_key'] = None

                            # 重新开始该语言的缓存
                            cache_info['list'] = [train_unit]
                            cache_info['target_count'] = self._get_multiturn_count(
                                doc.usage)
                            cache_info['dataset_usage_key'] = dataset_usage_key
                            return

                    # 处理DUPLEX_Concat模式（2个unit拼接）
                    elif has_usage_mode(doc.usage, 'DUPLEX_Concat'):
                        if self._multitrack_cache is None:
                            # 第一个 MultiTracksRawConv，缓存它
                            self._multitrack_cache = train_unit
                            self._cache_dataset_key = current_key
                            return  # 不 yield，等待下一个
                        elif self._cache_dataset_key == current_key:
                            # 第二个 MultiTracksRawConv，来自同一数据源且语种相同，进行拼接
                            try:
                                merged_train_unit = merge_multitrack_convs(
                                    self._multitrack_cache, train_unit, max_single_duration=25)
                                self._multitrack_cache = None
                                self._cache_dataset_key = None

                                # 使用合并后的数据继续处理
                                train_unit = merged_train_unit

                                if random.random() < 0.01:
                                    language = current_key.split('_')[-1]
                            except Exception as e:
                                print(f"Error merging MultiTracksRawConv: {e}")
                                # 如果拼接失败，使用第二个数据，丢弃缓存
                                self._multitrack_cache = None
                                self._cache_dataset_key = None
                        else:
                            # 来自不同数据源或不同语种，先处理缓存的数据
                            cached_unit = self._multitrack_cache
                            self._multitrack_cache = train_unit
                            self._cache_dataset_key = current_key
                            train_unit = cached_unit

                # train_unit.save(save_dir, save_name)

                if has_usage_mode(doc.usage, "DUPLEX_Understand"):
                    data, item = train_unit.to_duplex_data(
                        usage=doc.usage, sample_idx=sample_idx)
                    yield data, item
                elif has_usage_mode(doc.usage, "SIMPLEX_Understand"):
                    convs = train_unit.to_conv_turn_unit(ai_speaker_id="AI")
                    if convs is None:
                        return
                    convs = convs.to_convs()
                elif has_usage_mode(doc.usage, "RAW_UNIT"):
                    # 这个分支是为了读取原始数据，不进行任何处理
                    item = {
                        "sample_idx": sample_idx,
                        "curr_len": 0,
                        "has_vision_input": False,
                        "has_audio_input": True
                    }
                    yield [train_unit], item
                    return

                elif doc.usage == "SIMPLEX_CONV":  # 单工纯语音对话
                    # 返回的结果应该是 conversation, chatml格式。
                    # print("debugging here for speech2speech")
                    # import debugpy
                    # debugpy.breakpoint()

                    # 此代码在 modelbest_audio_dataset commit id ebfe3cd2e433924dfba2e51ed0a896467343b0e5 附近应该是正常工作的
                    # 此代码在 multimodal commit id 421b8c2d06670acf0ce26d688d85004fb515a78a 附近正常工作
                    try:
                        # unit_timelines, _ = train_unit.get_unit_duplex_raw_msg_with_timeline(
                        #     unit_duration=1.0,  # 每个unit 1秒
                        #     audio_fps=10        # 每秒10个音频帧
                        # )

                        # # 整理成 user ai 交错的形式，不会 user ai 同时存在了
                        # processed_timelines = train_unit.postprocess_timelines_for_turn_base(
                        #     unit_timelines=unit_timelines,
                        #     audio_fps=10,
                        #     ai_audio_merge_threshold_seconds=2.0
                        # )

                        # # 转换成speech2speech对话
                        # convs = train_unit.to_convs(
                        #     processed_timelines=processed_timelines,
                        #     system_prompt=random.choice(CONV_ITER_SYSTEM_PROMPTS)
                        # )

                        # # bokai_visualize(convs)

                        # if convs is None:
                        #     print("conv_iter: prompt audio is None, dropped")
                        #     return

                        # item = {
                        #     "sample_idx": sample_idx,
                        #     "has_msg": True,
                        # }

                        # convs_ = self.handle_convs(convs,
                        #             ds_name=doc.dataset_info.path, sample_idx=sample_idx, udd_trace_info=udd.trace_info)

                        # convs[0]['raw'] = train_unit

                        item = {
                            "sample_idx": sample_idx,
                            "has_msg": True,
                        }

                        # 1. 如果 ai turn 和user turn有一部分重合了，那么把重合的char划给user（因为数据的pattern是这样，如果划给user会效果更好些）
                        ai_chars = _collect_chars(train_unit, "ai")
                        user_chars = _collect_chars(train_unit, "user")

                        user_turns0 = _merge_chars(user_chars, gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP,
                                                   speaker="user", max_dur=1e3)
                        ai_turns0 = _merge_chars(ai_chars,   gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP,
                                                 speaker="ai",   max_dur=random.uniform(50, 60))

                        # ai_chars, user_chars = _reassign_overlap(ai_chars, user_chars)

                        ai_chars1, user_chars1 = _reassign_overlap_by_turn(
                            ai_turns0, user_turns0)

                        # 2. 对于 user 和 ai track，把 prev.end 和 next.start 之间小于 SIMPLEX_CONV_MERGE_CHAR_GAP 的 char 合并成 turn
                        # user_turns = _merge_chars(user_chars, gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP, speaker="user", max_dur=1e3)
                        # user_turns = [t for t in user_turns if t["duration"] >= SIMPLEX_CONV_MIN_TURN]

                        # ai_turns = _merge_chars(ai_chars, gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP, speaker="ai", max_dur=random.uniform(30, 40) ) # 动态决定 AI 轮 merge的最大长度
                        # ai_turns = [t for t in ai_turns if t["duration"] >= SIMPLEX_CONV_MIN_TURN]
                        user_turns = _merge_chars(user_chars1, gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP,
                                                  speaker="user", max_dur=1e3)

                        # user_turns = [t for t in user_turns if t["duration"] >= SIMPLEX_CONV_MIN_TURN]
                        # 最后再去掉过短的 user turn，目前不能去掉，因为 _merge_adjacent_ai 会需要 user turns 参考

                        ai_turns = _merge_chars(ai_chars1,   gap_th=SIMPLEX_CONV_MERGE_CHAR_GAP,
                                                speaker="ai",   max_dur=random.uniform(50, 60))

                        # 3. 此时，user turn和ai turn一定不重合

                        # 4. 对于 ai turns，检测如果 ai turns 之间间隔小于 SIMPLEX_CONV_MERGE_AI_TURN_GAP 并且这段时间里没有 user turn，就进一步 merge ai turns
                        # (可能需要缩小 SIMPLEX_CONV_MERGE_AI_TURN_GAP 因为空白可能会影响tts学习... 造成音频质量崩溃)

                        ai_turns = _merge_adjacent_ai(
                            ai_turns, user_turns, ai_gap_th=SIMPLEX_CONV_MERGE_AI_TURN_GAP, max_dur=60)  # 这里最长可以merge出 40s 的ai音频

                        # 去掉过短的 ai turn
                        ai_turns = [
                            t for t in ai_turns if t["duration"] >= SIMPLEX_CONV_MIN_TURN]

                        # 现在去掉过短的 user turn
                        user_turns = [
                            t for t in user_turns if t["duration"] >= SIMPLEX_CONV_MIN_TURN]

                        # 5. 把 user ai turn 合并在一起，并按 start time 排序
                        user_ai_turns = user_turns + ai_turns
                        user_ai_turns.sort(key=lambda t: t['start'])

                        # 中间fix: 观察发现不少user和ai交界处的文本token在user和ai中都存在，也就是出现了两次。这种case需要比较user和ai turn中哪个发音时间长，把这个token分配给发音更长的turn
                        last_char_text = None
                        first_char = None
                        last_char_duration = 0
                        for turn_idx, turn in enumerate(user_ai_turns):

                            # print(f"turn: {turn}")

                            if len(turn['chars']) == 0:
                                last_char_text = None
                                continue

                            first_char = turn['chars'][0]
                            if last_char_text is not None:
                                if last_char_text == first_char.text:
                                    # 如果当前turn的第一个char和上一个turn的最后一个char相同，那么就把这个char分配给发音更长的turn
                                    first_char_duration = first_char.end - first_char.start
                                    if first_char_duration > last_char_duration:  # 分给AI
                                        # 删除上个user turn的last char
                                        del user_ai_turns[turn_idx -
                                                          1]['chars'][-1]
                                        # 标记ai
                                        turn['chars'][0].drop_reason = "conflict, moved to AI"
                                        print(
                                            f"char conflict, move to ai: {first_char.text}")
                                    else:  # 分给User
                                        # 删除当前turn的first char
                                        del turn['chars'][0]
                                        # 标记user
                                        user_ai_turns[turn_idx -
                                                      1]['chars'][-1].drop_reason = "conflict, moved to user"
                                        print(
                                            f"char conflict, move to user: {first_char.text}")
                            else:
                                pass

                            last_char_text = turn['chars'][-1].text
                            last_char_duration = turn['chars'][-1].end - \
                                turn['chars'][-1].start

                        # 6. 计算每一个ai turn的chars的平均asr loss和ctc prob
                        all_ai_asr_loss = []
                        all_ai_ctc_prob = []
                        for turn in ai_turns:
                            avg_asr_loss = sum(
                                c.asr_loss for c in turn['chars']) / len(turn['chars'])
                            avg_ctc_prob = sum(
                                c.ctc_prob for c in turn['chars']) / len(turn['chars'])
                            all_ai_asr_loss.append(avg_asr_loss)
                            all_ai_ctc_prob.append(avg_ctc_prob)

                            turn['avg_asr_loss'] = avg_asr_loss
                            turn['avg_ctc_prob'] = avg_ctc_prob

                            if avg_asr_loss > 0.15:
                                print(
                                    f"conv_iter: turn avg ai_asr_loss: {avg_asr_loss} dropped this data")
                                return

                            if avg_ctc_prob < 0.50:
                                print(
                                    f"conv_iter: turn avg ai_ctc_prob: {avg_ctc_prob} dropped this data")
                                return

                        # 统计ai占总turn时长比例，如果低于 20% 就扔掉
                        ai_turn_duration = sum(
                            turn['duration'] for turn in ai_turns)
                        total_turn_duration = sum(
                            turn['duration'] for turn in user_ai_turns)
                        ai_turn_duration_ratio = ai_turn_duration / total_turn_duration
                        if ai_turn_duration_ratio < 0.2:
                            print(
                                f"conv_iter: ai_turn_duration_ratio too low: {ai_turn_duration_ratio}, dropped this data")
                            return

                        # ----- 开始构造convs -----
                        # 输入的音频、人声分离的音频
                        raw_audio_segment = construct_audio_segment(
                            train_unit.raw_audio.audio_buffer)
                        vocal_audio_segment = construct_audio_segment(
                            train_unit.vocal_tracks_with_spk[0].audio_buffer)

                        convs = []

                        sys_prompt_audio = None
                        for ref_audio in train_unit.ref_audio_list:
                            if ref_audio.speaker_id == train_unit.ai_speaker_id:
                                sys_prompt_audio = ref_audio.audio_buffer

                        if sys_prompt_audio is None:
                            return  # 数据作废
                        else:
                            prompt = ''
                            if random.random() < 0.2:  # 80%的conv iter数据用自己的特殊prompt
                                prompt = random.choice(
                                    CONV_ITER_SYSTEM_PROMPTS_NORMAL)
                            else:
                                prompt = random.choice(
                                    CONV_ITER_SYSTEM_PROMPTS)

                            convs.append(
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text",
                                            "text": get_prompt("VC")},
                                        {"type": "audio",
                                            "audio_buffer": sys_prompt_audio},
                                        {"type": "text", "text": prompt}
                                    ]
                                },
                            )

                        # 表示是否已经控制长度
                        length_controlled_with_system_prompt = False
                        # 统计每一个最终 ai audio 的ctc长度
                        ctc_lengths = []
                        sliced_ratios = []

                        for turn_idx, turn in enumerate(user_ai_turns):
                            start = turn['start']
                            end = turn['end']
                            speaker = turn['speaker']

                            contents = []
                            if speaker == "user":  # user
                                if len(convs) == 1:  # 意味着这个conv是第一轮，在没有condition的情况下，AI不能做第一轮。
                                    if (end - start) < 3.0:
                                        print(
                                            f"conv_iter: user is first turn and is too short (<3s), dropped")
                                        continue

                                # 因为后面有统一handle_convs，这里不会把音频切分成30s的chunk
                                audio_segment = slice_audio_segment(
                                    raw_audio_segment, start, end)
                                contents.append(
                                    {"type": "audio", "audio_buffer": audio_segment,
                                        "chars": turn['chars']}
                                )
                                convs.append(
                                    {"role": "user", "content": contents,
                                        "start": start, "end": end}
                                )

                            elif speaker == "ai":  # ai
                                if len(convs) == 1:  # 意味着这个conv是第一轮，在没有condition的情况下，AI不能做第一轮。
                                    continue
                                # audio_segment = slice_audio_segment(vocal_audio_segment, start, end)
                                # 拼出这个turn的所有文本
                                # 这个不准，因为chars里可能有些char被删掉了
                                text = turn['text']
                                chars = turn['chars']
                                # import pdb; pdb.set_trace()
                                # 加上标点符号
                                final_text = ""
                                aligned_result = []
                                for c_idx, c in enumerate(chars):
                                    token = c.text
                                    if c_idx != 0:
                                        token = c.prefix_punc + token
                                    if c_idx != (len(chars) - 1):
                                        token = token + c.suffix_punc
                                    final_text += token
                                    aligned_result.append(
                                        {'text': token, 'start': c.start, 'end': c.end})

                                recovered_text, first_start_time = self.recover_ctc_texts_simplex(
                                    final_text, aligned_result, 0)

                                if len(recovered_text) == 0:
                                    # print(f"warning!!! conv_iter: recovered_text is empty, dropped")
                                    return

                                # if first_start_time-start 的绝对值> 0:
                                if abs(first_start_time - start) > 0.01:
                                    # 如果有偏移，说明CTC对齐有问题，直接丢弃
                                    # print(f"conv_iter: first_start_time != start, CTC alignment issue, dropped")
                                    return

                                def refine_ai_turn(audio_segment, recovered_text):
                                    # recovered_text  中多个textwithtime项，要求这里面至少有一个项的'str'中以 '，'或'。'或'.'之类的结尾
                                    # 找到这个，记录他的end time 'end' ， 然后截掉后面的项
                                    end_time = 0
                                    end_index = -1
                                    prev_end_time = recovered_text[-1]['end']
                                    for item in recovered_text:
                                        if item['text'].endswith(('。', '.', '?', '!', '？', '！')):
                                            # print("item",item)
                                            end_time = item['end']
                                            end_index = recovered_text.index(
                                                item)
                                    recovered_text = recovered_text[:end_index + 1]
                                    slice_time = prev_end_time - end_time
                                    # print("end index",end_index)
                                    # print("end time",end_time)

                                    sliced_drop_ratio = abs(
                                        slice_time) / abs(end - start + 1e-5)
                                    # 如果被裁剪过大，那么就加上让模型简略回答的system prompt

                                    success = (
                                        end_time != 0 and end_index != -1)
                                    return end_time, recovered_text, success, slice_time, sliced_drop_ratio
                                # audio_segment_seg = construct_audio_segment(audio_segment)
                                # before_duration = audio_segment_seg.duration_seconds

                                end_time, recovered_text_after, success, slice_time, sliced_drop_ratio = refine_ai_turn(
                                    vocal_audio_segment, recovered_text)

                                sliced_ratios.append(sliced_drop_ratio)

                                audio_segment = slice_audio_segment(
                                    vocal_audio_segment, start, end - slice_time)

                                # 如果被裁剪过大，那么就加上让模型简略回答的system prompt
                                if sliced_drop_ratio > 0.3:
                                    if random.random() < 0.8:  # 80%的裁剪数据用自己的特殊prompt
                                        if not length_controlled_with_system_prompt:
                                            convs[0]['content'][-1]['text'] += " " + random.choice(
                                                CONV_ITER_LENGTH_CONTROL_PROMPTS["short"])
                                            length_controlled_with_system_prompt = True

                                # 如果几乎没有被裁剪，并且回复长度的token比较长，有比较低的几率触发详细回复
                                if sliced_drop_ratio < 0.1 and len(final_text) > 200:
                                    if random.random() < 0.8:
                                        if not length_controlled_with_system_prompt:
                                            convs[0]['content'][-1]['text'] += " " + random.choice(
                                                CONV_ITER_LENGTH_CONTROL_PROMPTS["long"])
                                            length_controlled_with_system_prompt = True

                                if len(final_text) < 20:  # 如果回复长度太短，有比较低的几率触发简短回复
                                    if random.random() < 0.8:
                                        if not length_controlled_with_system_prompt:
                                            convs[0]['content'][-1]['text'] += " " + random.choice(
                                                CONV_ITER_LENGTH_CONTROL_PROMPTS["short"])
                                            length_controlled_with_system_prompt = True

                                # audio_segment_seg = construct_audio_segment(audio_segment)
                                # after_duration = audio_segment_seg.duration_seconds

                                # import time
                                # write_txt_path = f"/user/zhangluoyuan/minicpm-o/tmp_text_1/eval_{time.strftime('%Y%m%d_%H%M%S')}.txt"
                                # with open(write_txt_path, "w") as f:
                                #     f.write(f"Before Duration: {before_duration:.3f}s\n")
                                #     f.write(f"Recovered Text (Before): {recovered_text}\n")
                                #     f.write(f"After Duration: {after_duration:.3f}s\n")
                                #     f.write(f"Recovered Text (After): {recovered_text_after}\n")
                                #     f.write(f"Success: {success}\n")
                                #     f.write(f"Slice Time: {slice_time:.3f}s\n")
                                # print("success", success)

                                if not success:
                                    print(
                                        f"conv_iter: ends_with_stop failed, dropped")
                                    return
                                # 如果是AI audio，需要加上asr loss和ctc prob
                                final_text = []
                                for item in recovered_text_after:
                                    final_text.append(item['text'])

                                if len(final_text) < 6:
                                    print(
                                        f"conv_iter: final_text is too short, dropped")
                                    return

                                final_text = "".join(final_text)

                                # 如果是AI audio，需要加上asr loss和ctc prob
                                contents.append(
                                    {"type": "audio", "audio_buffer": audio_segment, "text": final_text, "ctc": recovered_text_after,
                                     "avg_asr_loss": turn['avg_asr_loss'], "avg_ctc_prob": turn['avg_ctc_prob'], "start": start, "end": end}
                                )

                                ctc_lengths.append(len(recovered_text_after))

                                convs.append(
                                    {
                                        "role": "assistant",
                                        "content": contents
                                    }
                                )
                            else:
                                raise ValueError(f"Unknown speaker: {speaker}")

                        if len(convs) <= 2:
                            print(
                                f"conv_iter: resulting convs is too short <=2 (system counts for 1 turn), dropped")
                            return

                        # 传给外界原始的train unit for debug

                        # 这里监测一下整体的回复长度，如果平均回复比较短，且没有被控制长度，就有概率加上短的system prompt
                        if not length_controlled_with_system_prompt:
                            mean_ctc_length = sum(
                                ctc_lengths) / len(ctc_lengths)
                            if mean_ctc_length < 10:
                                if random.random() < 0.1:
                                    convs[0]['content'][-1]['text'] += " " + \
                                        random.choice(
                                            CONV_ITER_LENGTH_CONTROL_PROMPTS["short"])
                                    length_controlled_with_system_prompt = True
                            elif mean_ctc_length > 200:
                                if random.random() < 0.1:
                                    convs[0]['content'][-1]['text'] += " " + \
                                        random.choice(
                                            CONV_ITER_LENGTH_CONTROL_PROMPTS["long"])
                                    length_controlled_with_system_prompt = True
                            else:
                                if random.random() < 0.1:
                                    convs[0]['content'][-1]['text'] += " " + \
                                        random.choice(
                                            CONV_ITER_LENGTH_CONTROL_PROMPTS["normal"])
                                    length_controlled_with_system_prompt = True

                        # 监测一下平均slice ratio
                        mean_sliced_ratio = sum(
                            sliced_ratios) / (len(sliced_ratios)+1e-5)
                        if mean_sliced_ratio > 0.3:  # 平均截断很大，说明数据有问题，直接丢弃
                            print(
                                f"Fuck!!! conv_iter: mean_sliced_ratio > 0.3, dropped")
                            return

                        convs_ = self.handle_convs(
                            convs,
                            ds_name=doc.dataset_info.path, sample_idx=sample_idx, udd_trace_info=udd.trace_info
                        )

                        convs_[1]['raw'] = train_unit
                        convs_[1]['turns_metadata'] = user_ai_turns

                        yield convs_

                        # 一定要记得return！否则数据会重
                        return

                    except Exception as e:
                        print(f"Error in simplex_conv_iter: {e}")
                        import traceback
                        traceback.print_exc()
                        return

                else:
                    sys_prompt_audio = None
                    unit_timelines, _ = train_unit.get_unit_duplex_raw_msg_with_timeline(
                        unit_duration=1.0,  # 每个unit 1秒
                        audio_fps=10        # 每秒10个音频帧
                    )
                    processed_timelines = train_unit.postprocess_timelines_for_turn_base(
                        unit_timelines=unit_timelines,
                        audio_fps=10,
                        ai_audio_merge_threshold_seconds=2.0
                    )
                    input_audio_ranges, input_frame_times = train_unit.extract_input_media_timeline_info(
                        processed_timelines=processed_timelines,
                        unit_duration=1.0,
                        audio_fps=10,
                        video_fps=1.0
                    )

                    msg = train_unit.timelines_to_string(processed_timelines)
                    input_audio_list = train_unit.get_input_audio_list(
                        input_audio_ranges)
                    input_frame_list = train_unit.get_input_frame_list(
                        input_frame_times)
                    ai_spk_id = train_unit.ai_speaker_id
                    for ref_audio in train_unit.ref_audio_list:
                        if ref_audio.speaker_id == ai_spk_id:
                            sys_prompt_audio = ref_audio.audio_buffer
                    if sys_prompt_audio is None or input_audio_list is None:
                        return
                    item = {
                        "sample_idx": sample_idx,
                        "has_msg": True,
                    }
                    data = {
                        'msg': msg,
                        'input_audio_list': input_audio_list,
                        'input_frame_list': input_frame_list,
                        'sys_prompt_audio': sys_prompt_audio
                    }
                    yield data, item
            elif isinstance(train_unit, MMConvTurnTrainUnit):
                if has_usage_mode(doc.usage, "interleaved"):
                    convs, ctc_missing = train_unit.to_convs_with_ctc()
                    if ctc_missing:
                        print(
                            f"warning: {doc.dataset_info.path} no ctc, dropped")
                        return
                else:
                    convs = train_unit.to_convs()

                # 0721 hard code fix 现场给一些指定数据加system prompt隔离。
                # print(f"mmconv {doc.dataset_info.path}")
                AUDIOQA_PROMPTS = [
                    "请准确、认真地回答用户的问题。",
                    "Please answer the user's question accurately and seriously.",
                ]

                VC_PROMPTS = [
                    "请模仿音频提示中的声音生成语音内容。",
                    "Please imitate the voice tone and speaking style of this audio."
                ]

                CASUAL_CHAT_PROMPTS = [
                    "请非常随意、简短地回答用户的问题。",
                    "Please answer the user's question very casually and briefly."
                ]

                if "Emiliaqa_scaled_filtered" in doc.dataset_info.path:
                    convs[0]['content'][0]['text'] = random.choice(VC_PROMPTS)
                    convs[0]['content'].append(
                        {"type": "text", "text": random.choice(
                            CASUAL_CHAT_PROMPTS)}
                    )
                    # bokai_visualize(convs)

                elif "Jinsaryko_filtered" in doc.dataset_info.path:
                    convs[0]['content'][0]['text'] = random.choice(VC_PROMPTS)
                    convs[0]['content'].append(
                        # 本是英文
                        {"type": "text", "text": CASUAL_CHAT_PROMPTS[0]}
                    )

                elif "AudioQA-1M_filter" in doc.dataset_info.path:
                    if random.random() < 0.7 and convs[0]['role'] == 'system':
                        convs[0]['content'].append(
                            {
                                "type": "text",
                                "text": random.choice(AUDIOQA_PROMPTS)
                            }
                        )

                elif "moss_en_train" in doc.dataset_info.path or "moss_zh_train" in doc.dataset_info.path:
                    if random.random() < 0.5 and convs[0]['role'] == 'system':
                        convs[0]['content'].append(
                            {
                                "type": "text",
                                "text": random.choice(AUDIOQA_PROMPTS)
                            }
                        )

                # bokai_visualize(convs)

            elif isinstance(train_unit, OmniChatMessages):
                train_unit = convert_omniChatMessages_to_mmConvTurnTrainUnit(
                    train_unit)
                convs = train_unit.to_convs()
                # bokai_visualize(convs)

            elif isinstance(train_unit, MMPairRawTrainUnit):

                if has_usage_mode(doc.usage, "DEFAULT_USAGE"):
                    # print(train_unit.asr_to_conv().dict()["conversations"])
                    convs = train_unit.asr_to_conv().dict()["conversations"]
                elif has_usage_mode(doc.usage, "DUPLEX"):
                    # TODO: @Bokai Xu 每次yield出一个固定时长的各种stream, 包括text_tokens, audio_tokens, and possibly video_tokens
                    train_unit_dict = train_unit.dict()
                    for data in iterate_duplex_multitrack_data(
                        batch=train_unit_dict,
                        window_length_seconds=50.0,
                        step_length_seconds=20.0,
                        ai_turn_split_threshold_seconds=2.0,
                        ai_turn_max_length_seconds=20.0,
                        ai_left_shift_seconds=1.0,
                    ):
                        item = {
                            "sample_idx": sample_idx,
                            "curr_len": data["metadata"]["num_tokens"],
                            "has_vision_input": False,
                            "has_audio_input": True
                        }
                        yield data, item
                else:
                    convs = train_unit.QA_to_conv(doc.usage).dict()[
                        "conversations"]
            elif isinstance(train_unit, SKRawTrainUnit):
                # import pdb; pdb.set_trace()

                # yield from self.iter_long_vc(train_unit, doc, sample_idx)

                # yield from self.iter_single_vc(train_unit, doc, sample_idx)

                # Special usage
                if doc.usage == "AR":  # 文本+音频 自回归

                    if len(train_unit.audio_text_pairs) <= 1:
                        print("Audio AR: audio num < 1, dropped")
                        return
                    else:
                        print(
                            f"Audio AR: audio num = {len(train_unit.audio_text_pairs)}, used.")

                    min_bs = 2
                    max_bs = 10

                    # 拿最后一条作 ref-audio，其余作为可分批的数据
                    ref_audio = train_unit.audio_text_pairs[-1]
                    remain = train_unit.audio_text_pairs[:-1]
                    idx = 0

                    while idx < len(remain):
                        # 保证最后一批不会比 min_bs 还少
                        upper = min(max_bs, len(remain) - idx)
                        lower = min(min_bs, upper)
                        bs = random.randint(lower, upper)

                        batch_pairs = remain[idx: idx + bs]
                        idx += bs

                        # 组装对话
                        conv = [
                            {   # system / user prompt
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": get_prompt("VC")},
                                    {"type": "audio",
                                        "audio_buffer": ref_audio.audio_bytes},
                                    {"type": "text", "text": random.choice(
                                        AR_PROMPTS)},
                                ],
                            }
                        ]

                        for p in batch_pairs:
                            aligned_result = p.text_with_time.text_with_time
                            recovered_text = self.recover_ctc_texts_skraw(
                                p.text, aligned_result, 0)
                            if len(recovered_text) == 0:
                                continue
                            conv.append(
                                {
                                    "role": "assistant",
                                    "content": [
                                        {
                                            "type": "audio",
                                            "audio_buffer": p.audio_bytes,
                                            "text": p.text,
                                            "ctc": recovered_text
                                        }
                                    ],
                                }
                            )
                        # 交给下游处理并 yield
                        yield self.handle_convs(conv, ds_name=doc.dataset_info.path, sample_idx=sample_idx, usage=doc.usage)

                    return

                elif doc.usage == "VC":  # 语音克隆
                    yield from self.iter_multiturn_vc(train_unit, doc, sample_idx)
                    return
                elif doc.usage == "Mimic":  # 模仿
                    # import pdb; pdb.set_trace()
                    yield from self.iter_single_mimic(train_unit, doc, sample_idx)
                    return
                # 如果 yield 需要在 yield 完成后 立即 return

            elif isinstance(train_unit, SKMimickTrainUnit):
                convs = train_unit.data
            elif isinstance(train_unit, SKVoiceCloneTrainUnit):
                convs = train_unit.data
            else:
                raise ValueError(
                    f"Unsupported train_unit type: {type(train_unit)}")
        else:
            raise ValueError(f"Unsupported udd type: {type(udd)}")

        convs_item = self.handle_convs(convs,
                                       ds_name=doc.dataset_info.path, sample_idx=sample_idx, usage=doc.usage)

        if len(convs_item[0]) > 0:
            yield convs_item

        # 处理Duplex_Multiturn缓存中剩余的数据（按语言分别处理）
        for language, cache_info in self._multiturn_caches.items():
            if cache_info['list']:
                try:
                    print(
                        f"Debug: Processing remaining {len(cache_info['list'])} units for language: {language}")
                    # 处理缓存的数据，即使没有达到目标数量也进行拼接
                    # Duplex_Multiturn模式限制总时长不超过150s
                    merged_train_unit = self._merge_multiple_multitrack_convs(
                        cache_info['list'], max_total_duration=150, usage=doc.usage)
                    # 清空该语言缓存
                    cache_info['list'] = []
                    cache_info['target_count'] = 0
                    cache_info['dataset_usage_key'] = None

                    # 根据不同的usage模式处理合并后的数据
                    if has_usage_mode(doc.usage, "DUPLEX_Understand"):
                        data, item = merged_train_unit.to_duplex_data(
                            usage=doc.usage, sample_idx=sample_idx)
                        yield data, item
                    elif has_usage_mode(doc.usage, "RAW_UNIT"):
                        item = {
                            "sample_idx": sample_idx,
                            "curr_len": 0,
                            "has_vision_input": False,
                            "has_audio_input": True
                        }
                        yield [merged_train_unit], item
                    else:
                        # 对于其他usage模式，可以添加相应的处理逻辑
                        pass

                except Exception as e:
                    print(
                        f"Error processing cached Duplex_Multiturn data for language {language}: {e}")

        # 清空所有语言缓存
        self._multiturn_caches = {}

        # 处理缓存中剩余的MultiTracksRawConv数据
        if self._multitrack_cache is not None:
            try:
                # 处理缓存的数据
                cached_train_unit = self._multitrack_cache
                self._multitrack_cache = None
                self._cache_dataset_key = None

                # 根据不同的usage模式处理缓存的数据
                if has_usage_mode(doc.usage, "DUPLEX_Understand"):
                    # 复制DUPLEX_Understand的处理逻辑
                    if random.random() <= 1:
                        drop_user_text = True
                    else:
                        drop_user_text = False

                    unit_timelines, _ = cached_train_unit.get_unit_duplex_raw_msg_with_timeline(
                        unit_duration=1.0,
                        audio_fps=10,
                        drop_user_text=drop_user_text,
                        right_closed=True
                    )
                    input_audio = None
                    if cached_train_unit.raw_audio is not None and cached_train_unit.has_audio:
                        input_audio = cached_train_unit.get_input_audio_wo_ai()
                    elif cached_train_unit.has_audio:
                        for track in cached_train_unit.vocal_tracks_with_spk:
                            if track.speaker_id == 'user':
                                input_audio = track
                                break
                    if has_usage_mode(doc.usage, 'no_audio_caption'):
                        input_audio = None
                        cached_train_unit.has_audio = False

                    if cached_train_unit.raw_frame is not None and cached_train_unit.has_video:
                        input_frame = cached_train_unit.get_input_frame(
                            target_fps=1)
                    else:
                        input_frame = None
                    sys_prompt_audio = None
                    if cached_train_unit.ref_audio_list is not None:
                        for ref_audio in cached_train_unit.ref_audio_list:
                            if ref_audio.speaker_id == cached_train_unit.ai_speaker_id:
                                sys_prompt_audio = ref_audio.audio_buffer
                                break
                    item = {
                        "sample_idx": sample_idx,
                        "has_msg": True,
                        "duplex": True,
                        "drop_user_text": drop_user_text,
                        "has_vision_input": cached_train_unit.has_video,
                        "has_audio_input": cached_train_unit.has_audio
                    }

                    data = {
                        'msg': cached_train_unit.timelines_to_string_duplex(unit_timelines),
                        'input_audio_list': input_audio,
                        'input_frame_list': input_frame,
                        'sys_prompt_audio': sys_prompt_audio,
                        'sys_prompt_text': cached_train_unit.get_sys_prompt_text(doc.usage),
                        'prefix_query': cached_train_unit.prefix_query
                    }
                    yield data, item
                else:
                    # 对于其他usage模式，可以添加相应的处理逻辑
                    # 这里暂时跳过，因为主要是针对livecc数据的multiturn模式
                    pass

            except Exception as e:
                print(f"Error processing cached MultiTracksRawConv: {e}")

        return

    @staticmethod
    def collate_fn(batch):
        return batch[0]


class SingleSource_MBAudioDataset_v2(torch_data.IterableDataset):

    # 这层其实啥也没做，只是把dataloader又包装成了一个iterable的dataset。。。方便短期适配
    def __init__(self,
                 ds_name: str,
                 data_config_str="",
                 llm_tokenizer=None,
                 max_len=4096,
                 filter_config=None,
                 context=DatasetContext(),
                 num_workers=16,
                 chunk_size=8,
                 prefetch_factor=4,
                 prefetch_chunk_cnt=2,
                 audio_chunk_lenth=0.2,
                 use_video=False,
                 mbdatasetcenter_path="./modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/thunlp/storage_setting.thunlp.yaml",
                 resume_dir=None,
                 dataloader_sampler_type='weighted_sampler'
                 ) -> None:
        MBDatasetCenter.load_storage_setting(mbdatasetcenter_path)
        self.ds_name = ds_name
        self.context = context
        self.epoch = 0
        registered_data_config_str = data_config_str.get("registered", "")
        logger.info(
            f"registered_data_config_str: {registered_data_config_str}")
        # batch_size (int, default=1): 透传到packer的init中, 在使用flash-attn时通常为1。
        # chunk_size (int, default=64): PrefetchChunkDataset中，从sstable预取的每个trunk的sample数。
        # prefetch_chunk_cnt (int, default=2): PrefetchChunkDataset中，从sstable预取的trunk数。
        # prefetch_factor (int, default=2): pytorch的DataLoader参数，每个worker的预取多少个batch, 若内存不够，可以适当减小。
        # num_workers (int, default=1): pytorch的DataLoader参数，多进程加载数据。
        if isinstance(filter_config, TrainUnitFilterConfig):
            audio_segment_filter_config = filter_config.audio_segment_filter_config
            tts_iter_config = filter_config.tts_iter_config
            ctc_filter_config = filter_config.raw_conv_filter_config
            segmented_conv_filter_config = filter_config.segmented_conv_filter_config
            omni_duplex_streaming_conv_filter_config = filter_config.omni_duplex_streaming_conv_filter_config
            audio_segment_config = filter_config.audio_segment_config
        else:
            audio_segment_filter_config = DEFAULT_TRAIN_UNIT_FILTER_CONFIG.audio_segment_filter_config
            tts_iter_config = DEFAULT_TRAIN_UNIT_FILTER_CONFIG.tts_iter_config
            ctc_filter_config = DEFAULT_TRAIN_UNIT_FILTER_CONFIG.raw_conv_filter_config
            segmented_conv_filter_config = DEFAULT_TRAIN_UNIT_FILTER_CONFIG.segmented_conv_filter_config
            omni_duplex_streaming_conv_filter_config = DEFAULT_TRAIN_UNIT_FILTER_CONFIG.omni_duplex_streaming_conv_filter_config
            audio_segment_config = DEFAULT_TRAIN_UNIT_FILTER_CONFIG.audio_segment_config
        if num_workers == 0:  # 0表示不使用多进程加载数据, debug时可以设置为0，这样就能用pdb或者IPython调试了
            prefetch_factor = None

        self.dataloader = construct_dataloader(
            packer_kclass=CustomAudioPacker,
            dataset_info_yaml_path=registered_data_config_str,
            dataset_context=context,
            max_len=max_len,  # 这里透传到packer中，以按自定义需求构建batch
            my_custom_param="my_custom_param",  # 这里透传到packer中，以按自定义需求构建batch,
            llm_tokenizer=llm_tokenizer,
            num_workers=num_workers,
            chunk_size=chunk_size,
            prefetch_factor=prefetch_factor,
            prefetch_chunk_cnt=prefetch_chunk_cnt,
            audio_chunk_lenth=audio_chunk_lenth,
            use_video=use_video,
            audio_segment_filter_config=audio_segment_filter_config,
            tts_iter_config=tts_iter_config,
            ctc_filter_config=ctc_filter_config,
            segmented_conv_filter_config=segmented_conv_filter_config,
            omni_duplex_streaming_conv_filter_config=omni_duplex_streaming_conv_filter_config,
            audio_segment_config=audio_segment_config,
            clear_sampler_state=True,  # hard fix
            sampler_type=dataloader_sampler_type
        )

        logger.info(
            f"Outside:dataloader chunk_size: {chunk_size}, prefetch_chunk_cnt: {prefetch_chunk_cnt}, prefetch_factor: {prefetch_factor}, num_workers: {num_workers}")

        self.dataset_len = len(self.dataloader.weighted_dataset)
        if hasattr(self.context, 'dataset_checkpoint_path') and self.context.dataset_checkpoint_path is not None:
            self.resume()
        logger.info(
            f"SingleSource_MBAudioDataset {self.ds_name} has {self.dataset_len} samples")

    def __len__(self):
        return self.dataset_len

    def __iter__(self):
        index = 0
        dataset_progress_dict = {}
        warned_msg_dict = {}
        dataset_name_dict = {}
        logger.info(
            f"{self.context} start in {self.ds_name} {self.dataloader.progress([self.dataloader.checkpoint()])}")
        for data in self.dataloader:
            # print(f"--------------------processing-------------------")
            if len(data[0]) == 0:
                if random.random() < 0.001:
                    logger.warning(
                        f"rank={self.context.rank} empty data: {data}")
                continue
            self.dataloader.update(
                data[1]['sample_idx']['indexes'], data[1]['sample_idx']['last_sample'])
            index_dict = list(data[1]['sample_idx']['indexes'][0][1].keys())[0]
            dataset_info_name = data[1]['sample_idx']['dataset_info_name']

            if dataset_info_name not in dataset_name_dict:
                # dataset_name_dict[dataset_info_name] = '_'.join(dataset_info_name.split('_')[-5:-2])
                dataset_name_dict[dataset_info_name] = dataset_info_name

            if dataset_info_name not in dataset_progress_dict:
                dataset_progress_dict[dataset_info_name] = index_dict.epoch
                logger.info(
                    f"rank={self.context.rank} 📊 ==== DATASET: {dataset_name_dict[dataset_info_name]} | EPOCH: {index_dict.epoch} has been initialized ====")
            elif dataset_progress_dict[dataset_info_name] < index_dict.epoch:
                logger.info(
                    f"rank={self.context.rank} 📊 ==== DATASET: {dataset_name_dict[dataset_info_name]} | EPOCH: {index_dict.epoch} has been updated ====")
                dataset_progress_dict[dataset_info_name] = index_dict.epoch
            elif dataset_progress_dict[dataset_info_name] > index_dict.epoch:
                msg = f"rank={self.context.rank} 📊 ===== DATASET: {dataset_name_dict[dataset_info_name]} | EPOCH: {index_dict.epoch} has been updated to {dataset_progress_dict[dataset_info_name]} ===="
                if msg not in warned_msg_dict:
                    logger.warning(msg)
                    warned_msg_dict[msg] = True

            cur_epoch = index_dict.epoch

            if random.random() < 0.000:
                print(f"--------------------processing-------------------")
                if random.random() < 0.1:
                    # global_ckpt_list = [_ for _ in range(self.context.world_size)]
                    ckpt = self.dataloader.checkpoint()
                    # dist.all_gather_object(global_ckpt_list, ckpt)
                    # if dist.get_rank() == 0:
                    for k, v in self.dataloader.progress([ckpt]).items():
                        v['samples_per_epoch'] = v['samples_per_epoch'] / \
                            self.context.world_size
                        v['progress'] = v['progress'] * self.context.world_size
                        print(f"🔄 {k}: {v}")
                        # dist.all_gather_object(global_ckpt_list, ckpt)
                        # if dist.get_rank() == 0:
                        #     print(self.dataloader.progress(global_ckpt_list))
                # print(f"==== DATASET: {dataset_info_name} | EPOCH: {index_dict.epoch} ====")

                try:
                    bokai_visualize(data[0])
                except Exception as e:
                    print("visualize error")

                # for conv in data[0]:

                #     # if 'role' not in conv:
                #     #     break

                #     print(f'role: {conv["role"]}')

                #     for content in conv['content']:
                #         for k, v in content.items():
                #             if k == 'audio_buffer':
                #                 print(f'\taudio_buffer(duration): {get_audio_duration(v)}s')
                #             elif k == 'type':
                #                 print(f'\ttype: {v}')
                #             else:
                #                 print(f'\t{k}: {v}')

                # print(f"--------------------processing-------------------")
                # for conv in data[0]:
                #     print(f"role: {conv['role']}")
                #     print(f"start: {conv['start']}, end: {conv['end']}")
                #     for content in conv['content']:
                #         if 'text' in content:
                #             print(f"text: {content['text']}")
                #         if 'audio_buffer' in content:
                #             print(f"audio_buffer: {get_audio_duration(content['audio_buffer'])}")
                #         if 'frame_list' in content:
                #             print(f"frame_list: {len(content['frame_list'])}")
                # print("--------------------processing-------------------")
            # print(f"--------------------processing-------------------")
            yield (f'{dataset_info_name}###{index_dict.epoch}###{index}', [data])
            index += 1
        self.epoch += 1
        logger.info(
            f"{self.context} has finished epoch {self.epoch} in {self.ds_name}")

    def save(self):
        self.dataloader.save(self.ds_name)
        logger.info(
            f'Save AudioDataset {self.ds_name} ckpt to checkpoint_dir/{self.ds_name}')

    def resume(self):
        self.dataloader.resume(os.path.join(
            self.context.dataset_checkpoint_path,
            self.ds_name,
        ))
        logger.info(
            f'Load AudioDataset {self.ds_name} ckpt from checkpoint_dir/{self.ds_name}')

    def get_checkpoint(self):
        return self.dataloader.checkpoint()


if __name__ == "__main__":
    from transformers import AutoTokenizer
    llm_tokenizer = AutoTokenizer.from_pretrained(
        '/datasets/zhihu-hdfs/user/tc_agi/xubokai/o2.8/Qwen2_5-7B-Instruct-omni-init-fix-Cosyvoice')
    print(
        f'mb_data_config_registry_v2.keys(): {mb_data_config_registry_v2.keys()}')
    dataset_list = [
        "Pretrain.dataset_info_template.thunlp_mm_sstable_common_voice_en",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_common_voice_zh",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_LAION-Audio-300M",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_multilingual_librispeech_english",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_Multitask-National-Speech-Corpus-v1_PQA",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_OpenASQA",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_Wenetspeech4TTSBasic",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_SIFT-50M",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_lofi",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_gigaspeech",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_wenetspeech",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_yodas",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_peoples_speech",
        "Pretrain.dataset_info_template.thunlp_mm_sstable_wavcaps",
        "Emilia_Basic.dataset_info_template.thunlp_sk_mimick",
        "Emilia_Basic.dataset_info_template.thunlp_sk_voiceclone",
        "Emilia_Basic.dataset_info_template.thunlp_sk_mimick_yodas",
        "Emilia_Basic.dataset_info_template.thunlp_sk_voiceclone_yodas",
    ]

    # dataset_list = [
    # "Emilia_Standard.dataset_info_template.thunlp_sk_raw",
    # "Duplex_Conv.dataset_info_template.thunlp_mm_sstable_demux_conv",
    # "Emilia_Basic.dataset_info_template.thunlp_sk_raw",
    # "Emilia_Standard.dataset_info_template.thunlp_sk_voiceclone",
    # "Emilia_Basic.dataset_info_template.thunlp_sk_voiceclone",
    # "ASR_PT_Ablation.1_giaspeech_msgs",
    # "ASR_PT_Ablation.2_wenetspeechL_normalover0.5_part5W_msgs",
    # "ASR_PT_Ablation.5_voice.supplier.xyz_2024"
    # ]
    # dataset_list = [
    #     # "SFT_Generate.reformed-1030_merge_SFT_shiyang_remind1",
    #     "Omni_Pretrain_Demucs.livecc_sstable_526k_organized_audio_query",
    #     "SFT_Generate.laions_got_talent_orpheus_new",
    #     "SFT_Understand.UnAV-100",
    # ]
    dataset_list = [
        # "SFT_Understand.livecc_sstable_526k_organized"
        "SFT_Understand.UnAV-100"
    ]

    # print(f'mb_data_config_registry_v2.keys(): {mb_data_config_registry_v2.keys()}')
    # print(f'mb_data_filter_config_registry_v2.keys(): {mb_data_filter_config_registry_v2.keys()}')
    for ds_name in dataset_list:
        dataset_config = mb_data_config_registry_v2[f"{ds_name}-mb_data_v2"]()
        dataset_filter_config = mb_data_filter_config_registry_v2[f"{ds_name}-mb_data_v2"](
        )
        # Create the dataset
        dataloader = SingleSource_MBAudioDataset_v2(
            ds_name=ds_name,
            data_config_str=dataset_config,
            llm_tokenizer=llm_tokenizer,
            max_len=4096,  # Adjust as needed
            filter_config=dataset_filter_config,
            mbdatasetcenter_path="/user/xuyingjing/code/minicpm-o/modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/thunlp/storage_setting.thunlp.yaml",
            num_workers=1,  # Adjust based on your system
            chunk_size=1,
            prefetch_factor=1,
            prefetch_chunk_cnt=1,
        )
        print(f"dataloader的类型: {type(dataloader)}")
        for i, (dataset_id, data_list) in enumerate(dataloader):
            print(f'\nDataset ID: {dataset_id}')
            data = data_list[0][0]
            if isinstance(data, list) and 'role' in data[0]:  # conv
                for conv in data:
                    print(f'role: {conv["role"]}')
                    for content in conv['content']:
                        for k, v in content.items():
                            if k == 'audio_buffer':
                                print(
                                    f'\taudio_buffer(duration): {get_audio_duration(v)}s')
                            elif k == 'type':
                                print(f'\ttype: {v}')
                            else:
                                print(f'\t{k}: {v}')

            if i > 8:
                break


'''
            elif isinstance(train_unit, AllStaticRawTrainUnit):
                # try:
                # @cjb: fix this in omni+audio mode
                try:
                    for convs in iterate_conversation(train_unit, dataset_name="dummy", min_duration=15, max_duration=120, target_fps=1, use_video=self.use_video):
                        yield self.handle_convs(convs,ds_name=doc.dataset_info.path,sample_idx=sample_idx, usage=doc.usage)
                except Exception as e:
                    try:
                        import traceback
                        print(f"Skipped dirty data in iterate_conversation: {e}")
                        traceback.print_exc()
                        print(f"Dirty data: {udd.trace_info}")
                    except Exception as e:
                        print(f"Error in traceback: {e}")
                    
                    return
                # except Exception as e:
'''
