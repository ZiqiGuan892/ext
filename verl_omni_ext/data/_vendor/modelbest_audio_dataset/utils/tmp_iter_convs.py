from __future__ import annotations
import io
import random

import os
import json
from decimal import Decimal
from pathlib import Path
from time import sleep
from typing import List, Dict, Any, Optional
import numpy as np
from tqdm import tqdm
import mimetypes
import math
import random

# Original TokenWithTimeStamp was in passage_level.shared.static_columns (removed for
# distribution). Provide a minimal pydantic stub so import works.
from pydantic import BaseModel as _BaseModel


class TokenWithTimeStamp(_BaseModel):
    """stub: original schema removed for distribution."""
    token: str = ""
    start: float = 0.0
    end: float = 0.0
from modelbest_audio_dataset.utils.audio import (
    construct_audio_segment,
    slice_audio_segment,
)
from modelbest_audio_dataset.utils.text_norm import detect_lang, LangType
from modelbest_audio_dataset.utils.video_clip_ext import (
    opencv_extract_frames_fps,
    downsample_frames,
    convert_timestamps_to_seconds,
    check_video,
)


def get_prompt(type="ASR", language="zh", dataset_name=""):
    if type == "ASR":
        return get_ASR_Prompt(dataset_name, language)
    elif type == "TTS":
        pass
    elif type == "Mimic":
        pass
    else:
        raise ValueError("Invalid type: {}".format(type))


def get_ASR_Prompt(dataset_name="", language=""):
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
        "Listen to the provided audio and transcribe it, ensuring no detail is missed.",
    ]
    audio_prompts = []

    # choice = random.choice([0, 1])
    choice = 0
    ret = None
    if choice == 0:
        if language == "zh":
            ret = random.choice(text_prompts[:6])
        else:
            ret = random.choice(text_prompts[6:])
    else:
        ret = random.choice(audio_prompts)

    return ret


def pairs_to_conversations(input_list=None, text_output=None, audio_output=None):
    # 这个先后顺序的随机化就先不做调整了，因为就是个预训练任务
    user_content = []
    for i in input_list:
        if i["type"] == "audio":
            content = {"type": "audio", "audio_buffer": i["value"]}
        elif i["type"] == "text":
            content = {"type": "text", "text": i["value"]}
        else:
            raise ValueError("Invalid type: {}".format(i["type"]))
        user_content.append(content)

    assistant_content = {"type": "text", "text": text_output}
    if audio_output:
        assistant_content["audio_buffer"] = audio_output

    conversations = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [assistant_content]},
    ]

    return conversations


def get_sensevoice_ctc(batch):
    data = (
        batch.all_static_data.text_align_sense_voice_from_asr_whisper_from_raw_and_vocal.content
    )
    all_timestamps: List[TokenWithTimeStamp] = []
    all_asr = ""
    for sentence in data.sentences:
        if (
            sentence.align_result.content
            and sentence.align_result.content.forced_align.status == "success"
            and sentence.align_result.content.forced_align.content
        ):
            # 获取相对时间戳
            relative_timestamps = (
                sentence.align_result.content.forced_align.content._get_timestamps(
                    sentence.align_result.content.metadata
                )
            )

            # 获取句子的开始时间（绝对时间）
            sentence_start = Decimal(str(sentence.asr_result.start))

            # 转换为绝对时间戳
            for ts in relative_timestamps:
                absolute_start = sentence_start + ts.start_time
                absolute_end = sentence_start + ts.end_time

                all_timestamps.append(
                    TokenWithTimeStamp(
                        token=ts.token,
                        start_time=absolute_start,
                        end_time=absolute_end,
                        frame_idx=0,
                        prob=0.0,
                    )
                )
            all_asr += sentence.asr_result.text

    processed_timestamps = []
    for i, ts in enumerate(all_timestamps):
        if i > 0:
            prev_ts = processed_timestamps[-1]
            # 如果当前token的开始时间小于等于前一个token的结束时间，调整开始时间
            if ts.start_time <= prev_ts.end_time:
                # 设置当前token的开始时间为前一个token的结束时间
                ts.start_time = prev_ts.end_time
                # 确保结束时间大于开始时间
                if ts.end_time <= ts.start_time:
                    # 如果结束时间小于等于开始时间，将结束时间设为开始时间加0.1秒
                    ts.end_time = ts.start_time + Decimal("0.1")
        processed_timestamps.append(ts)

    ctc_data = {
        "all_asr": all_asr,
        "language": data.asr_metadata.language,
        "content": {
            "tokens": [
                {
                    "token": ts.token,
                    "start": round(float(ts.start_time), 4),
                    "end": round(float(ts.end_time), 4),
                }
                for ts in processed_timestamps
            ]
        },
    }
    return ctc_data


def get_paraformer_ctc(batch):

    data = batch.all_static_data.asr_paraformer_from_vocal_align_whisper_from_raw.model_dump()[
        "data"
    ]
    sentences = data.get("sentences", [])

    all_asr = ""
    tokens = []  # 用于存放所有 token 的列表

    for sentence in sentences:
        if sentence.get("status") != "success":
            continue

        sentence_start = sentence["start"]  # 单位：秒
        sentence_text = sentence["text"]
        all_asr += sentence_text  # 拼接句子文本

        # 按空格拆分 token
        token_list = sentence_text.split()
        timestamp_list = sentence[
            "timestamp"
        ]  # 每个元素为 [相对开始(ms), 相对结束(ms)]

        # 如果 token 数量和时间戳数不一致，打印警告，但取二者中较少的数继续处理
        if len(token_list) != len(timestamp_list):
            print(
                f"Warning: Sentence starting at {sentence_start} token count ({len(token_list)}) does not match timestamp count ({len(timestamp_list)})"
            )

        count = min(len(token_list), len(timestamp_list))
        for token, ts_pair in zip(token_list[:count], timestamp_list[:count]):
            # 计算 token 的绝对时间（秒），先将毫秒转换为秒，再加上句子起始时间
            token_start_sec = sentence_start + ts_pair[0] / 1000.0
            token_end_sec = sentence_start + ts_pair[1] / 1000.0

            # 检查 token 时间是否合理，不合理时打印警告并进行调整
            if token_end_sec <= token_start_sec:
                # print(f"Warning: Token '{token}' end time {token_end_sec} is not greater than start time {token_start_sec}. Adjusting end time.")
                token_end_sec = token_start_sec + 0.01  # 增加 0.1 秒

            # 如果前一个 token 存在，则确保当前 token 的开始时间不小于前一个 token 的结束时间
            if tokens:
                prev_end = tokens[-1]["end"]
                if token_start_sec < prev_end:
                    # print(f"Warning: Token '{token}' start time {token_start_sec} is less than previous token end {prev_end}. Adjusting start time.")
                    token_start_sec = prev_end
                    if token_end_sec <= token_start_sec:
                        # print(f"Warning: After adjusting, token '{token}' end time {token_end_sec} is not greater than start time {token_start_sec}. Adjusting end time.")
                        token_end_sec = token_start_sec + 0.01

            tokens.append(
                {
                    "token": token,
                    "start": round(token_start_sec, 4),
                    "end": round(token_end_sec, 4),
                }
            )

    return {"all_asr": all_asr, "language": "zh-cn", "content": {"tokens": tokens}}


def create_conversation_with_overlap(batch, silence_threshold=2):
    total_time = batch.all_static_data.pyannote_sd.content.audio_duration
    segments = batch.all_static_data.pyannote_sd.model_dump()["content"]["segments"]
    segments.sort(key=lambda x: float(x["start"]))

    # 先按说话人对片段进行分组（与原代码类似）
    speaker_segments = {}
    for seg in segments:
        speaker = seg.get("speaker")
        if speaker not in speaker_segments:
            speaker_segments[speaker] = []
        speaker_segments[speaker].append(seg)

    # 对每个说话人的片段按照silence_threshold进行合并
    merged_segments = []
    for speaker, segs in speaker_segments.items():
        segs.sort(key=lambda x: float(x["start"]))
        current_start = None
        current_end = None
        for seg in segs:
            start = float(seg["start"])
            end = float(seg["end"])
            # 如果是第一个片段或与上一个片段间隔大于阈值，则认为不连续
            if current_start is None or (start - current_end) > silence_threshold:
                if current_start is not None:
                    merged_segments.append(
                        {"start": current_start, "end": current_end, "speaker": speaker}
                    )
                current_start = start
                current_end = end
            else:
                current_end = max(current_end, end)
        if current_start is not None:
            merged_segments.append(
                {"start": current_start, "end": current_end, "speaker": speaker}
            )

    # 构建时间轴事件：每个合并片段的开始与结束
    events = []
    for seg in merged_segments:
        events.append((float(seg["start"]), "start", seg["speaker"]))
        events.append((float(seg["end"]), "end", seg["speaker"]))
    # 为了确保时间轴覆盖整个音频，加上0和total_time边界事件
    events.append((0, "boundary", None))
    events.append((total_time, "boundary", None))

    # 排序时让start事件先于end事件，boundary事件最后处理
    events.sort(
        key=lambda x: (x[0], 0 if x[1] == "start" else (1 if x[1] == "end" else 2))
    )

    conversation = {
        "sequence": [],
        "num_speakers": batch.all_static_data.pyannote_sd.content.num_unique_speakers,
        "total_time": total_time,
    }

    active_speakers = set()
    prev_time = None
    # 遍历事件构造时间区间
    for event in events:
        time, etype, speaker = event
        if prev_time is not None and time > prev_time:
            # 根据active_speakers决定该区间是谁在说话
            if len(active_speakers) == 0:
                cell_speaker = None  # 没有人说话，环境噪声
            elif len(active_speakers) == 1:
                cell_speaker = list(active_speakers)[0]
            else:
                cell_speaker = list(active_speakers)  # 多个说话人，即重叠区域
            conversation["sequence"].append(
                {"start": prev_time, "end": time, "speaker": cell_speaker}
            )
        # 根据事件类型更新active_speakers
        if etype == "start":
            active_speakers.add(speaker)
        elif etype == "end":
            active_speakers.discard(speaker)
        # boundary事件不影响active_speakers
        prev_time = time

    return conversation


def fill_sd_with_ctc(sd_conversation, ctc_data):
    all_asr = ""
    for i, cell in enumerate(sd_conversation["sequence"]):
        if cell["speaker"] == None:
            continue
        start = cell["start"]
        end = cell["end"]
        text_ctc = []

        for token in ctc_data["content"]["tokens"]:
            token_start = token["start"]
            token_end = token["end"]

            # Token fully contained within the cell time range
            if token_start >= start and token_end <= end:
                text_ctc.append(token["token"])
            # Token partially overlaps with the cell
            elif token_start >= start and token_start < end:
                # print(f"Overlap: {token_start} {end} for token: {token['token']}")
                text_ctc.append(token["token"])
            elif token_start < end and token_end > start:
                # Calculate overlap percentage
                total_token_duration = token_end - token_start
                overlap_duration = min(end, token_end) - max(start, token_start)

                # If token overlaps significantly (>50%) with this cell, include it
                if overlap_duration / total_token_duration > 0.5:
                    # print(f"Overlap: {overlap_duration / total_token_duration} for token: {token['token']}")
                    text_ctc.append(token["token"])

        sd_conversation["sequence"][i]["text"] = "".join(text_ctc)
        all_asr += "".join(text_ctc)
    return sd_conversation, all_asr


import re


def remove_punctuation_with_mapping(text):
    """
    去除文本中的所有标点（包括中文和英文标点及空白字符），同时保存清洗后每个字符在原文本中的索引映射。
    返回：(cleaned_text, mapping)
      cleaned_text: 去除标点后的字符串
      mapping: 一个列表，mapping[i] 为 cleaned_text[i] 在原始 text 中的索引
    """
    # 定义标点及空白的正则（包括常见中文、英文标点和空白字符）
    pattern = r"[\s\.\,\!\?\:\;\"\'\(\)\[\]\{\}\，\。、\？\！\：\；\“\”\‘\’\《\》\（\）\【\】]"
    mapping = []
    cleaned_chars = []
    for i, char in enumerate(text):
        if re.match(pattern, char):
            continue
        else:
            mapping.append(i)
            cleaned_chars.append(char)
    cleaned_text = "".join(cleaned_chars)
    return cleaned_text, mapping


def min_window_subsequence(S, T):
    """
    在字符串 S 中查找 T 作为子序列的最小连续窗口（允许 S 中有其他字符跳过）。
    S: 原始长字符串（ASR 文本）
    T: 目标子序列（cell 中的 text，原样保留标点空白）
    返回 (start_index, end_index) 表示窗口在 S 中的起始和结束位置（包含），若找不到则返回 None。
    """
    n, m = len(S), len(T)
    best_length = float("inf")
    best_start, best_end = -1, -1

    for i in range(n):
        if S[i] != T[0]:
            continue  # 只有当 S[i] 与 T[0] 匹配时才有可能找到 T
        j = i
        k = 0
        # 正向扫描：在 S 中查找 T 的所有字符（允许跳过其他字符）
        while j < n and k < m:
            if S[j] == T[k]:
                k += 1
            j += 1
        if k == m:  # T 的所有字符都匹配上了
            # 反向收缩窗口，使得窗口尽可能短
            end = j - 1
            k = m - 1
            while i <= end:
                if S[end] == T[k]:
                    k -= 1
                    if k < 0:
                        break
                end -= 1
            window_length = j - i
            if window_length < best_length:
                best_length = window_length
                best_start = i
                best_end = j - 1
    if best_start != -1:
        return best_start, best_end
    else:
        return None


def get_candidate_asr_text(cell_start, cell_end, asr_sentences):
    """
    根据 cell 的起始和结束时间，从 ASR 结果中抽取文本。
    从第一个覆盖 cell_start 的 ASR 句子开始，拼接后续句子，
    直到最后一句的 end 时间大于等于 cell_end。
    如果没有找到，则返回空字符串。
    """
    candidate_text = ""
    collecting = False
    for sentence in asr_sentences:
        s = sentence.get("start", 0)
        e = sentence.get("end", 0)
        text = sentence.get("text", "")
        # 开始收集：找到第一个覆盖 cell_start 的句子
        if not collecting and cell_start < e:
            collecting = True
        if collecting:
            candidate_text += text
            if e >= cell_end:
                break
    return candidate_text


def change_ctc_to_asr(
    segment, batch, matching_method="min_window", asr_field="asr_whisper_from_raw"
):
    """
    对 segment 中每个包含 'text' 的 cell，根据 batch 中的 ASR 结果进行对齐替换。

    流程：
    1. 对于 cell，利用 cell 的 start 和 end 时间，从 ASR 结果（batch.all_static_data.asr_result）中
       按时间顺序拼接出足够长的文本 candidate_text（如果一条不够长则往后取）。
    2. 根据 matching_method 选择匹配方案：
         - "find"：先去除 candidate_text 与 cell 原 text 的标点空白，再用 .find 定位匹配位置。
         - "min_window"：直接在 candidate_text 中用最小窗口子序列匹配查找 cell 的 text。
    3. 如果匹配成功，则将 candidate_text 中对应的窗口作为完整文本写入 cell 的 "text_new" 字段；
       否则，保留原 cell["text"]。
    """
    # 从 ASR 结果中提取句子列表

    if asr_field == "asr_whisper_from_raw":
        asr_sentences = (
            batch.all_static_data.asr_whisper_from_raw.model_dump()
            .get("data", {})
            .get("sentences", [])
        )
    elif asr_field == "asr_paraformer_from_vocal_align_whisper_from_raw":
        asr_sentences = (
            batch.all_static_data.asr_paraformer_from_vocal_align_whisper_from_raw.model_dump()
            .get("data", {})
            .get("sentences", [])
        )

    cell_start = segment.get("sequence", [])[0].get("start", 0)
    cell_end = segment.get("sequence", [])[-1].get("end", 0)
    candidate_text = get_candidate_asr_text(cell_start, cell_end, asr_sentences)
    if asr_field == "asr_whisper_from_raw":
        pass
    elif asr_field == "asr_paraformer_from_vocal_align_whisper_from_raw":
        candidate_text = candidate_text.replace(" ", "")

    for cell in segment.get("sequence", []):
        if "text" not in cell:
            continue
        original_text = cell["text"]
        if not candidate_text:
            return None

        if original_text == "":
            cell["text_new"] = ""
            continue

        if matching_method == "find":
            # 方法一：去除标点后匹配
            cleaned_candidate, mapping_candidate = remove_punctuation_with_mapping(
                candidate_text
            )
            cleaned_text, _ = remove_punctuation_with_mapping(original_text)
            index = cleaned_candidate.find(cleaned_text)
            if index != -1:
                start_index_original = mapping_candidate[index]
                end_index_original = (
                    mapping_candidate[index + len(cleaned_text) - 1] + 1
                )
                cell["text_new"] = candidate_text[
                    start_index_original:end_index_original
                ]
            else:
                cell["text_new"] = original_text
        elif matching_method == "min_window":
            # 方法二：直接使用最小窗口子序列匹配
            # print(f"Original text: {original_text}")
            # print(f"Candidate text: {candidate_text}")
            res = min_window_subsequence(candidate_text, original_text)
            if res is not None:
                start_index, end_index = res
                cell["text_new"] = candidate_text[start_index : end_index + 1]
            else:
                cell["text_new"] = original_text
        else:
            cell["text_new"] = original_text

    return segment


def choose_normal_candidate(candidates):
    n = len(candidates)
    if n == 0:
        return None
    # 设定高斯分布的中心为候选列表的中间位置
    mean = (n - 1) / 2.0
    # sigma 控制分布的离散程度，数值越小，越集中于中心；可根据需要调整
    sigma = n / 4.0
    # 计算每个候选项的权重
    weights = [math.exp(-((i - mean) ** 2) / (2 * sigma**2)) for i in range(n)]
    # 带权采样 k=1 返回一个列表，取第一个值
    chosen = random.choices(candidates, weights=weights, k=1)[0]
    return chosen


def yield_conversation_segments(conversation, min_duration, max_duration):
    """
    从 conversation 中提取符合条件的 segment：
    - 该 segment 的时长在 [min_duration, max_duration] 之间
    - 包含至少两个有效的单说话人 turn，条件为：
    #TODO: 这个其实不一定好，只有一轮实际上可以构造成TTS数据的
         turn['speaker'] 必须是单个数字（int 类型）

    然后根据候选 segment 内有效 speaker 的种类判断：
    - 如果只有一种有效 speaker，则认为 role==1，
      yield 一次结果，其中 "ai_speaker" 为该唯一 speaker，
      同时调用辅助函数找出该 speaker 在 segment 区间外（时长 ≥ 5 秒）的 ref audio，
      并附加 "ref_audio" 与 "speakers" 列表。
    - 如果有两种或更多有效 speaker，则认为 role==2，
      yield 两次结果，分别选取出现频次最高和第二高的 speaker 作为 "ai_speaker"，
      并加载对应的 ref audio 信息。

    yield 的结果包含原始 conversation 的 key，如 "sequence"、"num_speakers"、"total_time"，确保后续处理不会因缺少这些键而出错。
    """
    sequence = conversation["sequence"]
    n = len(sequence)
    current_index = 0  # 从头开始遍历

    def find_ref_audio(ai_speaker, seg_start_idx, seg_end_idx):
        """
        在 conversation 的 sequence 中，搜索不在 [seg_start_idx, seg_end_idx] 区间内，
        且 speaker 为 ai_speaker 的 turn，其中该 turn 的时长 >= 5 秒。
        找到后返回 {"start": start_time, "end": end_time}，否则返回 None。
        """
        for i, turn in enumerate(sequence):
            if seg_start_idx <= i <= seg_end_idx:
                continue
            if turn.get("speaker") == ai_speaker:
                duration = turn["end"] - turn["start"]
                if duration >= 5:
                    return {"start": turn["start"], "end": turn["end"]}
        return None

    while current_index < n:
        seg_start_idx = current_index
        start_time = sequence[seg_start_idx]["start"]
        candidates = []  # 存储满足时长条件的候选 segment 的结束 turn 的 index

        # 从 current_index 向后遍历，找出所有时长在 [min_duration, max_duration] 范围内的 candidate segment
        for end_idx in range(current_index, n):
            end_time = sequence[end_idx]["end"]
            duration = end_time - start_time

            if duration < min_duration:
                continue
            if duration > max_duration:
                break

            segment = sequence[current_index : end_idx + 1]
            # 筛选出有效 turn：要求 turn['speaker'] 为 int 类型
            valid_turns = [
                turn for turn in segment if isinstance(turn.get("speaker"), int)
            ]
            if len(valid_turns) >= 1:
                candidates.append(end_idx)

        if candidates:
            if random.random() < 0.5:
                if len(candidates) == 1:  # 如果只有一个候选，直接选取
                    chosen_end_idx = candidates[0]
                else:  # 如果有多个候选，则不要候选列表的第一个（最小的）
                    chosen_end_idx = random.choice(candidates[1:])
            else:
                chosen_end_idx = candidates[-1]
            seg_end_idx = chosen_end_idx
            segment = sequence[seg_start_idx : seg_end_idx + 1]

            # 保留原始 conversation 的关键信息
            base_result = {
                "sequence": segment,
                "num_speakers": conversation.get("num_speakers"),
                "total_time": conversation.get("total_time"),
            }

            # 统计该 segment 内各有效 speaker 的出现频次
            freq = {}
            for turn in segment:
                spk = turn.get("speaker")
                if isinstance(spk, int):
                    freq[spk] = freq.get(spk, 0) + 1

            unique_valid_speakers = list(freq.keys())
            if len(unique_valid_speakers) == 1:
                # 只有一种有效 speaker：role==1，ai_speaker 为该 speaker，并加载 ref_audio
                single_speaker = unique_valid_speakers[0]
                ref_audio = find_ref_audio(single_speaker, seg_start_idx, seg_end_idx)
                if ref_audio is not None:
                    result = base_result.copy()
                    result.update(
                        {
                            "role": 1,
                            "ai_speaker": single_speaker,
                            "ref_audio": ref_audio,
                            "speakers": unique_valid_speakers,
                        }
                    )
                    yield result
                else:
                    if random.random() < 0.001:
                        print(
                            f"Skipping segment starting at {start_time},because ref_audio is None"
                        )
                    current_index += 1
                    continue
            elif len(unique_valid_speakers) >= 2:
                # 两种或更多有效 speaker：role==2
                # 按出现频次降序排列，选取出现次数最多和第二多的 speaker
                sorted_speakers = sorted(
                    freq.items(), key=lambda item: item[1], reverse=True
                )

                # 第一个结果：出现次数最多的 speaker
                ai_speaker1 = sorted_speakers[0][0]
                ref_audio1 = find_ref_audio(ai_speaker1, seg_start_idx, seg_end_idx)
                if ref_audio1 is not None:
                    result1 = base_result.copy()
                    result1.update(
                        {"role": 2, "ai_speaker": ai_speaker1, "ref_audio": ref_audio1}
                    )
                    yield result1
                else:
                    if random.random() < 0.001:
                        print(
                            f"Skipping segment starting at {start_time},because ref_audio1 is None"
                        )
                    current_index += 1
                    continue
                # 第二个结果：出现次数第二多的 speaker
                ai_speaker2 = sorted_speakers[1][0]
                ref_audio2 = find_ref_audio(ai_speaker2, seg_start_idx, seg_end_idx)
                if ref_audio2 is not None:
                    result2 = base_result.copy()
                    result2.update(
                        {"role": 2, "ai_speaker": ai_speaker2, "ref_audio": ref_audio2}
                    )
                    yield result2
                else:
                    if random.random() < 0.001:
                        print(
                            f"Skipping segment starting at {start_time},because ref_audio2 is None"
                        )
                    current_index += 1
                    continue

            # 为避免重复使用相同的 turn，将 current_index 移到当前 segment 之后
            current_index = seg_end_idx + 1
        else:
            if random.random() < 0.001:
                print(f"Skipping segment starting at {start_time}")
            current_index += 1


def yield_singlespeaker_segments(conversation, min_duration, max_duration):
    """
    从 conversation 中提取符合条件的 segment：
    - 该 segment 的时长在 [min_duration, max_duration] 之间。
    - 只包含一个有效的单说话人 turn，条件为：turn['speaker'] 必须是单个数字（int 类型）。

    如果一个 segment 包含多个说话人，则将每个说话人的有效片段单独提取出来并分别 yield。
    每个结果包含原始 conversation 的关键信息，如 "sequence"、"num_speakers"、"total_time"。
    """
    sequence = conversation["sequence"]
    n = len(sequence)
    current_index = 0  # 从头开始遍历

    def find_ref_audio(ai_speaker, seg_start_idx, seg_end_idx):
        """
        在 conversation 的 sequence 中，搜索不在 [seg_start_idx, seg_end_idx] 区间内，
        且 speaker 为 ai_speaker 的 turn，其中该 turn 的时长 >= 5 秒。
        找到后返回 {"start": start_time, "end": end_time}，否则返回 None。
        """
        for i, turn in enumerate(sequence):
            if seg_start_idx <= i <= seg_end_idx:
                continue
            if turn.get("speaker") == ai_speaker:
                duration = turn["end"] - turn["start"]
                if duration >= 5:
                    return {"start": turn["start"], "end": turn["end"]}
        return None

    while current_index < n:
        seg_start_idx = current_index
        start_time = sequence[seg_start_idx]["start"]
        candidates = []  # 存储满足时长条件的候选 segment 的结束 turn 的 index

        # 从 current_index 向后遍历，找出所有时长在 [min_duration, max_duration] 范围内的 candidate segment
        for end_idx in range(current_index, n):
            end_time = sequence[end_idx]["end"]
            duration = end_time - start_time

            if duration < min_duration:
                continue
            if duration > max_duration:
                break

            segment = sequence[current_index : end_idx + 1]
            # 筛选出有效 turn：要求 turn['speaker'] 为 int 类型
            valid_turns = [
                turn for turn in segment if isinstance(turn.get("speaker"), int)
            ]
            if len(valid_turns) >= 1:
                candidates.append(end_idx)

        if candidates:
            # 随机选择一个候选 segment
            chosen_end_idx = random.choice(candidates)
            seg_end_idx = chosen_end_idx
            segment = sequence[seg_start_idx : seg_end_idx + 1]

            # 统计该 segment 内各有效 speaker 的出现频次
            freq = {}
            for turn in segment:
                spk = turn.get("speaker")
                if isinstance(spk, int):
                    freq[spk] = freq.get(spk, 0) + 1

            unique_valid_speakers = list(freq.keys())

            # 对于每个有效 speaker，提取其对应的片段
            for speaker in unique_valid_speakers:
                # 提取当前 speaker 的有效片段
                single_speaker_segment = [
                    turn for turn in segment if turn.get("speaker") == speaker
                ]
                if not single_speaker_segment:
                    continue

                # 计算片段的总时长
                single_speaker_duration = sum(
                    turn["end"] - turn["start"] for turn in single_speaker_segment
                )
                if (
                    single_speaker_duration < min_duration
                    or single_speaker_duration > max_duration
                ):
                    continue

                # 加载 ref_audio
                ref_audio = find_ref_audio(speaker, seg_start_idx, seg_end_idx)
                if ref_audio is None:
                    if random.random() < 0.001:
                        print(
                            f"Skipping segment starting at {start_time}, because ref_audio is None for speaker {speaker}"
                        )
                    continue

                # 构造结果
                result = {
                    "sequence": single_speaker_segment,
                    "num_speakers": conversation.get("num_speakers"),
                    "total_time": conversation.get("total_time"),
                    "role": 1,
                    "ai_speaker": speaker,
                    "ref_audio": ref_audio,
                    "speakers": [speaker],
                }
                yield result

            # 为避免重复使用相同的 turn，将 current_index 移到当前 segment 之后
            current_index = seg_end_idx + 1
        else:
            if random.random() < 0.001:
                print(f"Skipping segment starting at {start_time}")
            current_index += 1


def to_real_conversation_no_audio(
    sd_conversation,
    language=None,
    use_text="text_new",
    use_audio_for_AI="vocals",
    sys_min_duration=5,
    sys_max_duration=15,
):
    """
    根据输入的 sd_conversation（不包含音频），生成对话数据，每个 turn 包含：
      - role: "system"、"user" 或 "assistant"
      - start: 当前 turn 的起始时间（取第一条 segment 的 start）
      - end: 当前 turn 的结束时间（取最后一条 segment 的 end）
      - content: 拼接后的文本内容
    #TODO: 现在不支持 对于 认为 即使有多个标签但是实际上 只有主SPK有用的数据 只做TTS任务
    """
    conversation = []

    # --- 构造系统轮 ---
    ref_audio = sd_conversation.get("ref_audio")
    multispk_prompt_text = "请使用以下声音进行对话。"
    # TODO: 现在不管有几个 speaker，都使用多说话人的提示文本，单个speaker的情况加就成纯TTS任务了
    # singlespk_prompt_text = "请模仿我讲话"

    if sd_conversation["role"] == 2:
        prompt_text = multispk_prompt_text
    elif sd_conversation["role"] == 1 and random.random() < 0.5:
        prompt_text = multispk_prompt_text
    else:
        prompt_text = multispk_prompt_text
    sys_start = ref_audio.get("start") if isinstance(ref_audio, dict) else 0
    sys_end = ref_audio.get("end") if isinstance(ref_audio, dict) else 0
    if isinstance(ref_audio, dict):
        if sys_end - sys_start > sys_min_duration:  # 最后一秒貌似质量不高
            sys_end -= 1
        sys_end = random.uniform(
            sys_start + sys_min_duration, min(sys_start + sys_max_duration, sys_end)
        )  # 在 +5 到 +15 秒之间选择
    system_turn = {
        "role": "system",
        "start": sys_start,
        "end": sys_end,
        "content": [{"type": "text", "text": prompt_text}],
    }
    conversation.append(system_turn)

    # --- 根据 sequence 构造后续轮次 ---
    seq = sd_conversation.get("sequence", [])
    rounds = []  # 每一项为 {"role": role, "segments": [segment, ...]}
    current_round = None
    ai_speaker = sd_conversation.get("ai_speaker")

    for seg in seq:
        # 判断 segment 归属的角色：如果 segment['speaker'] == ai_speaker 则归为 assistant，否则为 user
        seg_role = "assistant" if seg.get("speaker") == ai_speaker else "user"

        # 若当前轮为空或角色发生变化，则开启新一轮
        if current_round is None or current_round["role"] != seg_role:
            if current_round is not None:
                rounds.append(current_round)
            current_round = {"role": seg_role, "segments": []}
        current_round["segments"].append(seg)
    if current_round:
        rounds.append(current_round)

    # --- 生成 turn，每个 turn 包含 start、end 以及拼接后的文本 ---
    for round_item in rounds:
        role = round_item["role"]
        segments = round_item["segments"]
        turn_start = segments[0]["start"]
        turn_end = segments[-1]["end"]
        # 将所有 segment 的文本拼接
        combined_text = " ".join(
            seg.get(use_text, "").strip() for seg in segments if seg.get(use_text)
        )
        if role == "assistant":
            turn = {
                "role": role,
                "start": turn_start,
                "end": turn_end,
                "content": [{"type": "text", "text": combined_text}],
            }
        else:
            turn = {"role": role, "start": turn_start, "end": turn_end, "content": []}
        conversation.append(turn)

    return conversation


def fill_audio_to_conversation(conversation, vocals, raw, audio_chunk=0.1):
    """
    根据 conversation 中每个 turn 的 start 与 end 时间，
    利用 batch 中的音频数据填充音频信息：
      - 如果 turn 的 role 为 "assistant"，使用 vocals 音频；
      - 如果 turn 的 role 为 "user"（或 "system"），使用 raw 音频。

    在每个 turn 中添加新的键 "audio_buffer"，其值为切割后的音频段。
    """

    for turn in conversation:
        start = turn["start"]
        end = turn["end"]

        if turn["role"] == "assistant":
            audio_segment = slice_audio_segment(
                vocals, start_second=start, end_second=end
            )
            turn["content"][0]["audio_buffer"] = audio_segment
        else:
            new_start = math.floor(start / audio_chunk) * audio_chunk
            new_end = math.floor(end / audio_chunk) * audio_chunk
            turn["start"] = new_start
            turn["end"] = new_end
            # 对于 user 和 system轮使用 raw 音频
            audio_segment = slice_audio_segment(
                raw, start_second=new_start, end_second=new_end
            )
            turn["content"].append({"type": "audio", "audio_buffer": audio_segment})
    return conversation


def fill_frame_to_conversation(conversation, video_frames, fps=10):
    """
    根据 conversation 中每个 turn 的 start 与 end 时间，
    使用已知 fps 快速计算并插入对应的视频帧到每个 turn 中的 content 中的 frame_list。

    Args:
        conversation (list): 每个元素是一个 turn，包含 start、end、content。
        video_frames (list): 视频帧列表。
        fps (int): 视频帧率，每秒多少帧。

    Returns:
        conversation (list): 更新后的 conversation。
    """

    total_frames = len(video_frames)

    for turn in conversation:
        start_time, end_time = turn["start"], turn["end"]

        start_index = math.ceil(
            start_time * fps
        )  # 使用 ceil 计算起始帧索引，确保起始帧不早于 start_time 对应的帧
        end_index = math.floor(
            end_time * fps
        )  # 使用 floor 计算结束帧索引，确保结束帧不晚于 end_time 对应的帧

        start_index = max(
            0, min(start_index, total_frames - 1)
        )  # 边界检查，防止索引越界
        end_index = max(0, min(end_index, total_frames - 1))

        frame_list = video_frames[
            start_index : end_index + 1
        ]  # 注意切片时要包含 end_index 对应的帧，所以用 end_index + 1
        # print(
        # f"Adding {len(frame_list)} frames to turn [{start_time:.2f}, {end_time:.2f}]"
        # )
        turn["content"].append({"type": "frame_list", "frame_list": frame_list})

    return conversation


def fill_frame_to_conversation_from_vpath(conversation, vpath, fps=10):
    """
    根据 conversation 中每个 turn 的 start 与 end 时间，
    使用已知 fps 快速计算并插入对应的视频帧到每个 turn 中的 content 中的 frame_list。

    Args:
        conversation (list): 每个元素是一个 turn，包含 start、end、content。
        video_frames (list): 视频帧列表。
        fps (int): 视频帧率，每秒多少帧。

    Returns:
        conversation (list): 更新后的 conversation。
    """

    for turn in conversation:
        start_time, end_time = turn["start"], turn["end"]

        start_time = math.ceil(start_time * fps) / fps
        end_time = math.floor(end_time * fps) / fps

        frame_list = opencv_extract_frames_fps(
            vpath=vpath, fps=fps, start_sec=start_time, end_sec=end_time
        )[3]
        # print(
        # f"Adding {len(frame_list)} frames to turn [{start_time:.2f}, {end_time:.2f}]"
        # )
        turn["content"].append({"type": "frame_list", "frame_list": frame_list})

    return conversation


def iterate_conversation(
    batch,
    dataset_name="",
    min_duration=15,
    max_duration=120,
    target_fps=1,
    use_video=False,
    audio_chunk=0.2,
    debug=False,
):
    """
    迭代 batch 中的对话数据，生成每个对话片段的音频和视频信息。
    - batch: AllStaticData 对象，包含音频、视频和 ASR 结果。
    - min_duration: 最小对话片段时长（秒）。
    - max_duration: 最大对话片段时长（秒）。
    - target_fps: 视频帧率（FPS）。
    - use_video: 对于视频数据是否使用视频帧。
    - audio_chunk: 音频切片时长（秒），是一个细分力度，可选项是 40ms、100ms、200ms 等。（需要根据 audio pool step 和 audio chunk这两个训练参数来真正起作用）
    """
    lang_real = LangType.OTHER

    try:
        langdetect = batch.all_static_data.asr_whisper_from_raw.model_dump()["data"][
            "language"
        ]
    except Exception as e:
        if random.random() < 0.001 or debug:
            print(f"Error in getting language from whisper: {e}")
        return
    try:
        ctc_data_sensevoice = get_sensevoice_ctc(batch)
    except Exception as e:
        if random.random() < 0.001 or debug:
            print(f"Error in get_sensevoice_ctc: {e}")
        return
    try:
        ctc_data_paraformer = get_paraformer_ctc(batch)
    except Exception as e:
        if random.random() < 0.001 or debug:
            print(f"Error in get_paraformer_ctc: {e}")
        return
    try:
        sd_conversation = create_conversation_with_overlap(
            batch, silence_threshold=2
        )  # TODO: 这里的 silence_threshold 应该设计成两阶段的，这一个阶段可能是 0.4s，然后下一个阶段是2s
    except Exception as e:
        if random.random() < 0.001 or debug:
            print(f"Error in create_conversation_with_overlap: {e}")
        return
    try:
        vocals = construct_audio_segment(batch.all_static_data.audio_vocal.audio_bytes)
    except Exception as e:
        if random.random() < 0.001 or debug:
            print(f"Error in construct_audio_segment: {e}")
        return
    try:
        raw = construct_audio_segment(batch.all_static_data.audio_raw.audio_bytes)
    except Exception as e:
        if random.random() < 0.001 or debug:
            print(f"Error in construct_audio_segment: {e}")
        return

    if use_video:
        try:
            video_path = batch.all_static_data.video_path("bilibili")  # 视频路径
            mime, _ = mimetypes.guess_type(video_path)  # 视频的mime类型
            if "?part=" in video_path:
                print(
                    f"Video path contains '?part=', skipping video processing: {video_path}"
                )
                return
        except Exception as e:
            if random.random() < 0.001 or debug:
                print(f"Error in getting video path: {e}")
            return

    if langdetect == "zh":
        langdetect = LangType.ZH
    elif langdetect == "en":
        langdetect = LangType.EN
    else:
        langdetect = LangType.OTHER
    lang_whisper = detect_lang(ctc_data_sensevoice["all_asr"])
    lang_paraformer = detect_lang(ctc_data_paraformer["all_asr"])

    if lang_whisper == lang_paraformer == langdetect:
        lang_real = lang_whisper
    elif lang_whisper == lang_paraformer == LangType.ZH_EN:
        lang_real = LangType.ZH_EN
    elif lang_whisper == langdetect == LangType.EN:
        lang_real = LangType.EN
    else:
        # TODO: @SWY 这个貌似还挺多的，需要看看是不是真的都不能用
        if random.random() < 0.001 or debug:
            print(
                f"Different languages detected by ASR models in Langwhisper: {lang_whisper}, Langparaformer: {lang_paraformer}, Langdetect: {langdetect}"
            )
        return

    if lang_real == LangType.ZH:
        asr_field = "asr_paraformer_from_vocal_align_whisper_from_raw"
        ctc_data = ctc_data_paraformer
    elif lang_real == LangType.EN:
        asr_field = "asr_whisper_from_raw"
        ctc_data = ctc_data_sensevoice
    elif lang_real == LangType.ZH_EN:
        asr_field = "asr_whisper_from_raw"
        ctc_data = ctc_data_sensevoice
    else:
        return

    try:
        if use_video and mime and mime.startswith("video"):  # 如果是视频文件
            try:
                if (
                    batch.all_static_data.pyannote_sd.content.audio_duration > 600
                    or batch.all_static_data.pyannote_sd.content.audio_duration < 10
                ):
                    print(
                        f"Video duration is not valid: {batch.all_static_data.pyannote_sd.content.audio_duration}"
                    )
                    return
            except Exception as e:
                if random.random() < 0.001 or debug:
                    print(f"Error in getting audio duration: {e}")
                return
            if random.random() < 0.001 or debug:
                print(f"Processing video: {video_path}")
            has_video = check_video(vpath=video_path)
            # video_frames = opencv_extract_frames_fps(vpath=video_path, fps=10)[3]
            # video_frames = downsample_frames(video_frames,
            # original_fps=10,
            # target_fps=target_fps)
        else:
            if random.random() < 0.001 or debug:
                print(
                    f"Video path is not valid or mime type is not video: {video_path}"
                )
            has_video = False
    except Exception as e:
        if random.random() < 0.001 or debug:
            print(f"Processing video: {video_path},error: {e}")
        return

    # 评价真实有用的role有几个（方差小于一个阈值）
    # TODO: 现在是 真实的 一个 segment 里面有几个 role就是几个，应该是设计一个方差来看 是一个role 还是 多个role
    for segment in yield_conversation_segments(
        sd_conversation, min_duration, max_duration
    ):
        # TODO: 通过整段的 asr loss 来判断是否有效， 一个loss阈值，segment，给出其中AI轮内文本标注是否是脏数据

        segment, _ = fill_sd_with_ctc(
            segment, ctc_data
        )  # fill_sd_with_ctc， 可能同时需要当前片段的ASR结果，然后填充到segment中

        # TODO: if not analyze_large_deletion_errors(all_asr_whisper, all_asr_paraformer, deletion_threshold=0.2):
        # continue

        segment = change_ctc_to_asr(
            segment, batch, matching_method="min_window", asr_field=asr_field
        )
        if segment is None:
            if debug:
                print(f"Error in change_ctc_to_asr, segment is None: {segment}")
            continue

        conv_no_audio = to_real_conversation_no_audio(segment)
        # TODO: 其实 我可以只返回这个 segment，然后real conv都是自己来做

        conv_with_audio = fill_audio_to_conversation(
            conv_no_audio, vocals, raw, audio_chunk=audio_chunk
        )

        if has_video and use_video:
            if random.random() < 0.001 or debug:
                print(f"Filling video frames to conversation in {video_path}")
            conv_with_frames = fill_frame_to_conversation_from_vpath(
                conv_with_audio, vpath=video_path, fps=target_fps
            )
            yield conv_with_frames
        else:
            yield conv_with_audio


def iterate_singlespeaker(batch, min_duration=3, max_duration=120, audio_chunk=0.2):
    """
    迭代 batch 中的对话数据，生成每个对话片段的音频和视频信息。
    - batch: AllStaticData 对象，包含音频、视频和 ASR 结果。
    - min_duration: 最小对话片段时长（秒）。
    - max_duration: 最大对话片段时长（秒）。
    - target_fps: 视频帧率（FPS）。
    - use_video: 对于视频数据是否使用视频帧。
    - audio_chunk: 音频切片时长（秒），是一个细分力度，可选项是 40ms、100ms、200ms 等。（需要根据 audio pool step 和 audio chunk这两个训练参数来真正起作用）
    """
    lang_real = LangType.OTHER

    try:
        langdetect = batch.all_static_data.asr_whisper_from_raw.model_dump()["data"][
            "language"
        ]
    except Exception as e:
        if random.random() < 0.001:
            print(f"Error in getting language from whisper: {e}")
        return
    try:
        ctc_data_sensevoice = get_sensevoice_ctc(batch)
    except Exception as e:
        if random.random() < 0.001:
            print(f"Error in get_sensevoice_ctc: {e}")
        return
    try:
        ctc_data_paraformer = get_paraformer_ctc(batch)
    except Exception as e:
        if random.random() < 0.001:
            print(f"Error in get_paraformer_ctc: {e}")
        return
    try:
        sd_conversation = create_conversation_with_overlap(
            batch, silence_threshold=2
        )  # TODO: 这里的 silence_threshold 应该设计成两阶段的，这一个阶段可能是 0.4s，然后下一个阶段是2s
    except Exception as e:
        if random.random() < 0.001:
            print(f"Error in create_conversation_with_overlap: {e}")
        return
    try:
        vocals = construct_audio_segment(batch.all_static_data.audio_vocal.audio_bytes)
    except Exception as e:
        if random.random() < 0.001:
            print(f"Error in construct_audio_segment: {e}")
        return
    try:
        raw = construct_audio_segment(batch.all_static_data.audio_raw.audio_bytes)
    except Exception as e:
        if random.random() < 0.001:
            print(f"Error in construct_audio_segment: {e}")
        return

    if langdetect == "zh":
        langdetect = LangType.ZH
    elif langdetect == "en":
        langdetect = LangType.EN
    else:
        langdetect = LangType.OTHER
    lang_whisper = detect_lang(ctc_data_sensevoice["all_asr"])
    lang_paraformer = detect_lang(ctc_data_paraformer["all_asr"])

    if lang_whisper == lang_paraformer == langdetect:
        lang_real = lang_whisper
    elif lang_whisper == lang_paraformer == LangType.ZH_EN:
        lang_real = LangType.ZH_EN
    elif lang_whisper == langdetect == LangType.EN:
        lang_real = LangType.EN
    else:
        # TODO: @SWY 这个貌似还挺多的，需要看看是不是真的都不能用
        if random.random() < 0.001:
            print(
                f"Different languages detected by ASR models in Langwhisper: {lang_whisper}, Langparaformer: {lang_paraformer}, Langdetect: {langdetect}"
            )
        return

    if lang_real == LangType.ZH:
        asr_field = "asr_paraformer_from_vocal_align_whisper_from_raw"
        ctc_data = ctc_data_paraformer
    elif lang_real == LangType.EN:
        asr_field = "asr_whisper_from_raw"
        ctc_data = ctc_data_sensevoice
    elif lang_real == LangType.ZH_EN:
        asr_field = "asr_whisper_from_raw"
        ctc_data = ctc_data_sensevoice
    else:
        return

    # 评价真实有用的role有几个（方差小于一个阈值）
    # TODO: 现在是 真实的 一个 segment 里面有几个 role就是几个，应该是设计一个方差来看 是一个role 还是 多个role
    for segment in yield_singlespeaker_segments(
        sd_conversation, min_duration, max_duration
    ):
        # TODO: 通过整段的 asr loss 来判断是否有效， 一个loss阈值，segment，给出其中AI轮内文本标注是否是脏数据

        segment, _ = fill_sd_with_ctc(
            segment, ctc_data
        )  # fill_sd_with_ctc， 可能同时需要当前片段的ASR结果，然后填充到segment中

        # TODO: if not analyze_large_deletion_errors(all_asr_whisper, all_asr_paraformer, deletion_threshold=0.2):
        # continue

        segment = change_ctc_to_asr(
            segment, batch, matching_method="min_window", asr_field=asr_field
        )
        if segment is None:
            continue

        conv_no_audio = to_real_conversation_no_audio(segment)
        # TODO: 其实 我可以只返回这个 segment，然后real conv都是自己来做

        conv_with_audio = fill_audio_to_conversation(
            conv_no_audio, vocals, raw, audio_chunk=audio_chunk
        )

        yield conv_with_audio


import math
from typing import Iterator, Dict, List, Any


def iterate_reassemble_fv_activities_mm_data(
    batch,
    min_duration: float = 60,
    max_duration: float = 120,
    fps: float = 1.0,
    audio_chunk: float = 1.0,
    duplex=False,
) -> Iterator[Dict[str, Any]]:
    """
    从 MP4 字节数据和活动描述中生成对话片段。
    每次累积的片段时长超过 min_duration 时，生成一个结果并重新开始。

    参数：
    - mp4_bytes: MP4 文件的字节数据。
    - activities: 包含活动描述和时间戳的列表。
    - min_duration: 最小累积时长（秒），超过该值时生成结果。
    - fps: 每秒提取的帧数。
    - audio_chunk: 时间戳需要被整除的音频块大小。

    返回：
    - 一个迭代器，每次生成一个累积的对话片段。
    """
    assert duplex == False  # TODO: AI回复是一瞬间完成的
    assert fps == 1  # TODO: 大于1 这个代码 可能有问题

    activities = batch[0]["activities"]
    mp4_bytes = batch[0]["mp4_bytes"]

    frames = opencv_extract_frames_fps(mp4_bytes=mp4_bytes, fps=fps)[3]
    audio = (
        construct_audio_segment(audio_bytes=mp4_bytes, format="mp4")
        .set_channels(1)
        .set_frame_rate(16000)
    )

    total_frames = len(frames)
    try:
        activities = convert_timestamps_to_seconds(activities, audio_chunk)
    except Exception as e:
        if random.random() < 0.001:
            print(f"Error in convert_timestamps_to_seconds: {e}")
        return

    current_conversation = []
    accumulated_duration = 0.0
    for act in activities:
        start_time, end_time = (
            act["timestamp"]["start_timestamp"],
            act["timestamp"]["end_timestamp"],
        )

        duration = end_time - start_time
        start_index = math.ceil(start_time * fps)
        end_index = math.floor(end_time * fps)
        start_index = max(0, min(start_index, total_frames - 1))
        original_end_index = end_index

        end_index = max(0, min(end_index, total_frames - 1))
        if end_index != original_end_index:  # end_index 减一了, endtime 也要往里取
            end_time -= 1 / fps  # 减去一帧的时间长度

        if end_time % (1 / fps) == 0:  # 左闭右开
            end_index -= 1

        frame_list = frames[start_index : end_index + 1]

        if len(frame_list) == 1 and duration > 2:
            raise ValueError(
                f"Frame list has only one frame but duration is {duration} seconds."
            )

        audio_segment = slice_audio_segment(
            audio, start_second=start_time, end_second=end_time
        )
        conv = {
            "role": "user",
            "content": [
                {"type": "frame_list", "frame_list": frame_list},
                {"type": "audio", "audio_buffer": audio_segment},
            ],
            "end": end_time,
            "start": start_time,
        }
        current_conversation.append(conv)
        conv = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": act["description"]},
            ],
            "end": end_time,
            "start": end_time,
        }
        current_conversation.append(conv)

        accumulated_duration += duration

        if accumulated_duration >= min_duration and random.random() < 0.5:
            yield {
                "conversation": current_conversation,
                "total_duration": accumulated_duration,
            }
            current_conversation = []
            accumulated_duration = 0.0
        elif accumulated_duration >= max_duration:
            yield {
                "conversation": current_conversation,
                "total_duration": accumulated_duration,
            }
            current_conversation = []
            accumulated_duration = 0.0

    # if current_conversation:
    #     yield {
    #         "conversation": current_conversation,
    #         "total_duration": accumulated_duration
    #     }


"""
双工数据iterator modified by zly 从双工多轨数据中生成对话片段。

参数:
- batch: 包含双工多轨数据的批次。

batch 数据格式:
    dict(len=5)
    'unit_idx': int
    'text_list': list(len=2)
        0: dict(len=3)
            'type': str
            'text': str
            'text_with_time': list(len=8494)
                0: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                1: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                2: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                3: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                4: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                5: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                6: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                7: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                8: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                9: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                ... (+8484 more)
        1: dict(len=3)
            'type': str
            'text': str
            'text_with_time': list(len=9468)
                0: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                1: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                2: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                3: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                4: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                5: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                6: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                7: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                8: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                9: dict(len=3)
                    'text': str
                    'start': float
                    'end': float
                ... (+9458 more)
    'audio_list': list(len=2)
        0: dict(len=2)
            'type': str
            'audio_buffer': bytes
        1: dict(len=2)
            'type': str
            'audio_buffer': bytes
    'frame_list': NoneType
    'duration': list(len=2)
        0: float
        1: float
"""

from pydub import AudioSegment
from typing import List

PUNCTS = set("。！？；;!?.,，、:：")


def is_punct(ch):
    return len(ch) == 1 and ch in PUNCTS


# 分割CTC token 得到 turn 的函数
def split_turns(tokens, gap_s=2.0, max_s=20.0):
    # """把 token 列表按间隔/时长切成 turn（时间单位依旧是 ms）"""
    # gap_ms, max_ms = gap_s * 1000, max_s * 1000

    toks = sorted(tokens, key=lambda x: x.start)
    turns, cur = [], []

    def flush():
        if cur:
            turns.append(cur.copy())
            cur.clear()

    for tk in toks:
        # ---------- 情况 0：cur 为空 ----------
        if not cur:
            cur.append(tk)
            continue

        # ---------- 情况 1：间隔切 ----------
        if tk.start - cur[-1].end > gap_s:
            flush()

        # 若刚 flush 过，cur 为空 → 直接塞 token 继续下一循环
        if not cur:
            cur.append(tk)
            continue

        # ---------- 情况 2：长度超限 ----------
        if tk.end - cur[0].start >= max_s:
            cut_idx = next(
                (i for i in range(len(cur) - 1, -1, -1) if is_punct(cur[i].text)), -1
            )
            if cut_idx != -1:
                turns.append(cur[: cut_idx + 1])
                cur = cur[cut_idx + 1 :]
            else:
                flush()
            # flush 或切段后 cur 可能为空
            if not cur:
                cur.append(tk)
                continue

        # ---------- 正常累积 ----------
        cur.append(tk)

    flush()
    return turns


def _mix_audio_segments(audio_segments: List[AudioSegment]) -> AudioSegment:
    # 混合多个音频片段。

    # Args:
    #     audio_segments (List[bytes]): 要混合的音频片段列表。

    # Returns:
    #     bytes: 混合后的音频片段。

    # 首先转成AudioSegment
    # audio_segments = [construct_audio_segment(segment) for segment in audio_segments]

    # 然后混合
    # 使用overlay方法叠加音频，而不是简单相加（拼接）
    mixed_audio = audio_segments[0]
    for segment in audio_segments[1:]:
        mixed_audio = mixed_audio.overlay(segment)

    # # 然后转回bytes
    # mixed_audio_bytes = io.BytesIO()
    # mixed_audio.export(mixed_audio_bytes, format="wav")
    # mix_result = mixed_audio_bytes.getvalue()
    # mixed_audio_bytes.close()

    return mixed_audio  # return is audio_segment


def _slice_and_mix(audio_segments, start: float, end: float, ai_idx: int):
    # 切一段环境 user 音频：其它声道 + ai 声道再混合。
    other_idx = 1 - ai_idx
    user_seg = audio_segments[other_idx][start * 1000 : end * 1000]  # slice unit is ms
    ai_seg = audio_segments[ai_idx][start * 1000 : end * 1000]  # slice unit is ms
    # return user_seg.overlay(ai_seg)
    # return _mix_audio_segments([user_seg, ai_seg]) # 能听见自己说话
    return user_seg  # 听不见自己说话


def t_start(turn):  # s
    return float(turn[0].start)


def t_end(turn):  # s
    return float(turn[-1].end)


def build_windows(
    ai_turns,
    user_turns,
    total_s: float,
    win_len_s: float = 60.0,  # 每个窗口长度
    step_s: float = 20.0,  # 滑动步长
    guard_s: int = 1.0,
):  # 不允许 AI 在窗口起点0~guard_s 内说话

    ai_intervals = [(t_start(t), t_end(t)) for t in ai_turns]  # (s, s)

    def push_past_ai(t_s: float) -> float:
        # 若 t_s 落在 AI-turn 内或太靠近其起点，就推到该 turn 末尾

        for s_s, e_s in ai_intervals:
            if s_s - guard_s <= t_s < e_s:  # 包含 & 起点过近
                return e_s  # 末尾 + 1 ms
        return t_s

    windows = []
    start = 0.0

    while start < total_s:
        new_start = push_past_ai(start)  # 1) 推出 AI 区域
        if new_start != start:
            start = new_start  # 被推后重新判断
            continue

        next_u = next(
            (
                t_start(u)
                for u in user_turns  # 2) 对齐最近的 User-turn 开始
                if t_start(u) >= start
            ),
            None,
        )
        if next_u is None:
            break
        start = next_u

        start = push_past_ai(start)  # 3) 再次确保起点安全（User 与 AI 同时起的情况）
        if start >= total_s:
            break

        end = min(start + win_len_s, total_s)  # 4) 计算窗口结束，不截断最后一个 AI-turn

        if end > start:
            windows.append({"start": start, "end": end})

        start += step_s

    return windows


def build_windows_ver2(
    ai_turns,
    total_s: float,
    win_len_s: float = 60.0,  # 每个窗口长度
    step_s: float = 20.0,  # 滑动步长
    guard_s: int = 1.0,
):
    # 与ver1 不同，这里只有ai_turns
    # 我们按照 ai_turns 的开始时间来切窗口，然后首先我们要划分好ai_turns 的组，大概每window_length_seconds 一个组。通过这个组来切分窗口
    # 每个window 的start 将是 某个user turn 的开始时间，end将严格小于设定的窗口最大长度，防止后续model中出问题。

    ai_intervals = [(float(t_start(t)), float(t_end(t))) for t in ai_turns]  # (s, s)

    def push_past_ai(t_s: float) -> float:
        # 若 t_s 落在 AI-turn 内或太靠近其起点，就推到该 turn 末尾

        for s_s, e_s in ai_intervals:
            if s_s - guard_s <= t_s < e_s:  # 包含 & 起点过近
                return e_s  # 末尾 + 1 ms
        return t_s

    windows = []
    start = 0.0

    while start < total_s:
        new_start = push_past_ai(start)  # 1) 推出 AI 区域
        if new_start != start:
            start = new_start  # 被推后重新判断
            continue

        # 计算 user turns
        # user turn [start] = 上一个ai turn的end+0.1 【end] = 下一个ai turn的start - 0.1
        user_turns = []
        for i in range(len(ai_intervals)):
            if i == 0:
                if ai_intervals[i][0] > 3.0:  # 只有前面有user turn 才append
                    user_turns.append({"start": 0.0, "end": ai_intervals[i][0] - 0.1})
            else:
                user_turns.append(
                    {
                        "start": ai_intervals[i - 1][1] + 0.1,
                        "end": ai_intervals[i][0] - 0.1,
                    }
                )

        next_u = next(
            (
                u["start"]
                for u in user_turns  # 2) 对齐最近的 User-turn 开始
                if u["start"] > start
            ),
            None,
        )

        if next_u is None:
            break
        start = next_u

        start = push_past_ai(start)  # 3) 再次确保起点安全（User 与 AI 同时起的情况）
        if start >= total_s:
            break

        end = min(start + win_len_s, total_s)  # 4) 计算窗口结束，不截断最后一个 AI-turn

        if end > start:
            windows.append({"start": float(start), "end": float(end)})

        start += step_s

    return windows


def iterate_duplex_multitrack_data(
    batch,  # 输入整段数据
    window_length_seconds: float = 30.0,  # yield 出来的最大窗口长度 50 token/s
    step_length_seconds: float = 10.0,  # 每次滑动长度 10s
    ai_turn_split_threshold_seconds: float = 2.0,
    ai_turn_max_length_seconds: float = 20.0,
    ai_left_shift_seconds: float = 1.0,  # hyperparam
):

    # unit_idx = batch.get("unit_idx", -1) # 数据的ID 用来排查问题 update: 这个根本没用,全是0
    # print(f"unit_idx: {unit_idx}")
    print(batch.keys())
    print(batch["ensemble"].keys())

    # 步骤:
    # 1. 选择不同的speaker作为AI
    # 2. 剩余的speaker+选中speaker的音轨融合作为环境Audio input (选中speaker的音频，会对这个音频进行数据增广，加噪声等。handle ood的情况。)
    # 3. 遍历AI的token ctc序列，如果前后相差超过 ai_turn_split_threshold_seconds ，则认为是一个新的AI轮，把序列分成多个AI轮；
    # 同时，如果一个AI轮的总长度超过 ai_turn_max_length_seconds，则认为是一个新的AI轮，把序列分成多个AI轮。

    # 5. 内循环:
    #     5.1. 按照窗口长度为 window_length_seconds ，步长为 step_length_seconds ，把 所有stream 切分成多个 window ，但需要注意的是，确保切分不能破坏 AI 轮的完整性。允许一定程度的超长。｜把 AI 的 token ctc 序列前移 ai_left_shift_seconds 。如果发现shift后得到 负时间 需要在所有stream前补足 shift 的空白。 然后 yield 。
    #     并且一个窗口内可以没有 ai 说话。

    EPS = 1e-4  # 为了在每个AI turn的开始加入tts_bos, 导致每个后续正常token都延后

    # print(f"iterate_duplex_multitrack_data: raw dataduration: {batch['duration']}")
    # print(
    #     f"iterate_duplex_multitrack_data: raw data text_with_time sample: {batch['text_list'][0]['text_with_time'][:10]}"
    # )

    # text_with_time 的格式是ms ， 需要全部转换成秒
    for text_list in batch["text_list"]:
        for token in text_list["text_with_time"]:  # 使用s做为单位
            token["start"] = token["start"] / 1000
            token["end"] = token["end"] / 1000

    # 两个声道
    num_tracks = len(batch["audio_list"])
    assert num_tracks == 2, "目前仅支持 2 轨双工数据"
    total_duration = min(batch["duration"])  # 以最短的一轨为准，避免越界

    # 先把两条原始声道构造成 AudioSegment，后面切片用
    audio_segments = []
    for track in batch["audio_list"]:
        segment = construct_audio_segment(track["audio_buffer"])
        audio_segments.append(segment)

    # 遍历每个角色，每个都当一次AI
    for ai_idx in range(num_tracks):
        # 当前作为 AI 的 token time 列表
        ai_token_list = batch["text_list"][ai_idx]["text_with_time"]
        ai_turns = split_turns(
            ai_token_list,
            gap_s=ai_turn_split_threshold_seconds,
            max_s=ai_turn_max_length_seconds,
        )

        user_token_list = batch["text_list"][1 - ai_idx]["text_with_time"]

        user_turns = split_turns(
            user_token_list,
            gap_s=ai_turn_split_threshold_seconds,
            max_s=ai_turn_max_length_seconds,
        )

        # 滑动窗口
        # 我们按照 user  的开始时间来切窗口，然后首先我们要划分好user 的组，大概每window_length_seconds 一个组。通过这个组来切分窗口
        # 每个window 的start 将是 某个user turn 的开始时间，end将严格小于设定的窗口最大长度，防止后续model中出问题。

        # 按照规则构建windows
        windows = build_windows(
            ai_turns,
            user_turns,
            total_s=total_duration,
            win_len_s=window_length_seconds,
            step_s=step_length_seconds,
            guard_s=ai_left_shift_seconds,
        )

        # 随机选取一段音频，作为 ai 的 audio prompt
        ai_reference_audio = None
        AI_PROMPT_MIN_DURATION_SECONDS = 3.0
        AI_PROMPT_MAX_DURATION_SECONDS = 10.0

        # filter out >3.0s 的ai prompt audio
        filtered_ai_turns = []
        for turn in ai_turns:
            if t_end(turn) - t_start(turn) > AI_PROMPT_MIN_DURATION_SECONDS:
                filtered_ai_turns.append(turn)

        if len(filtered_ai_turns) == 0:
            # print("bad data: cannot find good ai reference audio, skip this data (return in iterator)")
            return
            # raise Exception("iterate_duplex_multitrack_data:bad data: cannot find good ai reference audio, skip this data (return in iterator)")

        prompt_ai_turns_idx = random.randint(0, len(filtered_ai_turns) - 1)
        start_ms = t_start(filtered_ai_turns[prompt_ai_turns_idx]) * 1000
        end_ms = min(
            (
                t_start(filtered_ai_turns[prompt_ai_turns_idx])
                + AI_PROMPT_MAX_DURATION_SECONDS
            )
            * 1000,
            t_end(filtered_ai_turns[prompt_ai_turns_idx]) * 1000,
        )  # ai prompt audio最多10s

        ai_reference_audio = audio_segments[ai_idx][start_ms:end_ms]

        if ai_reference_audio is None:
            # print("iterate_duplex_multitrack_data: bad data: cannot find good ai reference audio, skip this data (return in iterator)")
            return
            # do not raise here, it will break the iterator->break training loop
            # raise Exception("iterate_duplex_multitrack_data: bad data: cannot find good ai reference audio, skip this data (return in iterator)")

        # 构建window的数据
        for window_idx, window in enumerate(windows):
            ai_turns_audio_in_window = []
            ai_turns_token_in_window = []

            # 1) user 环境声：整段窗口都算 user
            environment_audio = _slice_and_mix(
                audio_segments, window["start"], window["end"], ai_idx
            )

            # 2) assistant 发声（按 turn）
            # 筛选出落在窗口内的ai turn
            ai_turns_in_window = []
            for turn in ai_turns:

                if (
                    t_end(turn) <= window["start"] or t_start(turn) >= window["end"]
                ):  # 完全落在窗口外
                    continue
                else:
                    # 有一部分在窗口内，或者全部在窗口内
                    # print("source turn: ", turn) # for debug
                    turn_filtered = []
                    for _token in turn:
                        if (
                            _token["start"] < window["start"]
                            or _token["end"] > window["end"]
                        ):
                            continue
                        else:
                            turn_filtered.append(_token)

                    if len(turn_filtered) > 0:
                        ai_turns_in_window.append(turn_filtered)
                    else:
                        print(
                            "iterate_duplex_multitrack_data: turn_filtered is [], skip this turn, raw turn:",
                            turn,
                            "window:",
                            window,
                        )
                        continue

            # 得到的 ai_turns_in_window 截取对应的语音输出
            for turn in ai_turns_in_window:
                # slice the audio segment from source audio track
                ai_audio_seg = audio_segments[ai_idx][
                    t_start(turn) * 1000 : t_end(turn) * 1000
                ]

                # need timestamp
                ai_audio_seg_item = {
                    "audio_seg": ai_audio_seg,
                }
                ai_turns_audio_in_window.append(ai_audio_seg_item)

                # left shift the `AI` tokens (for llm to think before talking)
                ai_turns_token_in_window.append(
                    {
                        "text": "<|tts_bos|>",  # "<|tts_bos|>" 插在第一个正式text token前
                        "start": t_start(turn)
                        - ai_left_shift_seconds
                        - window["start"],
                        "end": t_start(turn)
                        + EPS
                        - ai_left_shift_seconds
                        - window[
                            "start"
                        ],  # EPS 是因为引入了tts_bos，整体向后shift EPS，需要注意的是EPS<<ai_left_shift_seconds
                    }
                )

                for token_idx, token in enumerate(turn):
                    start = (
                        token["start"] - ai_left_shift_seconds + EPS
                    )  # EPS 是因为引入了tts_bos，整体向后shift EPS，需要注意的是EPS<<ai_left_shift_seconds
                    end = (
                        token["end"] - ai_left_shift_seconds + EPS
                    )  # EPS 是因为引入了tts_bos，整体向后shift EPS，需要注意的是EPS<<ai_left_shift_seconds
                    ai_turns_token_in_window.append(
                        {
                            "text": token["text"],
                            "start": start - window["start"],  # 相对于窗口的开始时间
                            "end": end - window["start"],  # 相对于窗口的结束时间
                        }
                    )

                ai_turns_token_in_window.append(
                    {
                        "text": "<|tts_eos|>",  # "<|tts_eos|>" 插在最后一个正式text token后
                        "start": t_end(turn)
                        + EPS
                        - ai_left_shift_seconds
                        - window["start"],
                        "end": t_end(turn)
                        + EPS
                        - ai_left_shift_seconds
                        - window["start"],
                    }
                )

            # 检查输出结果
            if (
                len(ai_turns_audio_in_window) < 1
            ):  # 不希望出现一个窗口内没有ai说话的情况
                print("iterate_duplex_multitrack_data: ai_turn<1, skip this window")
                continue

            if (window["end"] - window["start"]) < 10.0:  # <10s
                print(
                    "iterate_duplex_multitrack_data: window too short, skip this window"
                )
                continue

            print(
                f"iterate_duplex_multitrack_data: yield window, finished window {window}"
            )
            # break

            yield {
                "type": "duplex_conversation",
                "metadata": {
                    "window": {
                        "start": window["start"],
                        "end": window["end"],
                        "duration_s": window["end"] - window["start"],
                    },
                    # "unit_idx": unit_idx,
                    "window_idx": window_idx,
                    "num_tokens": int(
                        50 * (window["end"] - window["start"])
                        + 50 * AI_PROMPT_MAX_DURATION_SECONDS
                    ),  # 估计的token数量, duplex 50 token/s，非流式audio输入25 token/s (estimate)
                },
                "ai_reference_audio": ai_reference_audio,  # (one audio segment)
                "system_prompt": "You are a person who is talking with user. Use the above voice to response user's question.",
                "environment_audio": environment_audio,  # audio for LLM input (stream in one audio segment)
                "ai_turns_audio": ai_turns_audio_in_window,  # List[audio] for TTS learning (stream)
                "ai_turns_token": ai_turns_token_in_window,  # List[tokens] for LLM learning (stream)
            }


def convert_times_to_float(ai_turns):
    """
    将 ai_turns 中所有 token 的 start 和 end 时间转换为 float 类型

    Args:
        ai_turns: List[List[Dict]] 包含多个 turn，每个 turn 包含多个 token

    Returns:
        List[List[Dict]] 转换后的 ai_turns
    """
    for turn in ai_turns:
        for token in turn:
            token["start"] = float(token["start"])
            token["end"] = float(token["end"])
    return ai_turns


def iterate_duplex_multitrack_data_ver2(
    batch,  # 输入整段数据
    window_length_seconds: float = 30.0,  # yield 出来的最大窗口长度 50 token/s
    step_length_seconds: float = 10.0,  # 每次滑动长度 10s
    ai_turn_split_threshold_seconds: float = 2.0,
    ai_turn_max_length_seconds: float = 20.0,
    ai_left_shift_seconds: float = 1.0,  # hyperparam
):

    # unit_idx = batch.get("unit_idx", -1) # 数据的ID 用来排查问题 update: 这个根本没用,全是0
    # print(f"unit_idx: {unit_idx}")
    # print(batch.keys())
    # print(batch["ensemble"].keys())
    # dict_keys(['unit_idx', 'ensemble'])
    # dict_keys(['assistant_audio', 'user_audio', 'mix_ctc_whisper', 'mix_ctc_paraformer'])
    # import debugpy

    # 步骤:
    # 1. 选择不同的speaker作为AI
    # 2. 剩余的speaker+选中speaker的音轨融合作为环境Audio input (选中speaker的音频，会对这个音频进行数据增广，加噪声等。handle ood的情况。)
    # 3. 遍历AI的token ctc序列，如果前后相差超过 ai_turn_split_threshold_seconds ，则认为是一个新的AI轮，把序列分成多个AI轮；
    # 同时，如果一个AI轮的总长度超过 ai_turn_max_length_seconds，则认为是一个新的AI轮，把序列分成多个AI轮。

    # 5. 内循环:
    #     5.1. 按照窗口长度为 window_length_seconds ，步长为 step_length_seconds ，把 所有stream 切分成多个 window ，但需要注意的是，确保切分不能破坏 AI 轮的完整性。允许一定程度的超长。｜把 AI 的 token ctc 序列前移 ai_left_shift_seconds 。如果发现shift后得到 负时间 需要在所有stream前补足 shift 的空白。 然后 yield 。
    #     并且一个窗口内可以没有 ai 说话。

    EPS = 1e-4  # 为了在每个AI turn的开始加入tts_bos, 导致每个后续正常token都延后

    # 先把两条原始声道构造成 AudioSegment，后面切片用
    audio_segments = []
    total_duration = min(
        batch.ensemble.user_audio.intervals[0].end,
        batch.ensemble.assistant_audio.intervals[0].end,
    )

    user_segment = construct_audio_segment(
        batch.ensemble.user_audio.intervals[0].audio_bytes
    )
    audio_segments.append(user_segment)

    assistant_segment = construct_audio_segment(
        batch.ensemble.assistant_audio.intervals[0].audio_bytes
    )
    audio_segments.append(assistant_segment)

    # 遍历每个角色，每个都当一次AI
    # 当前作为 AI 的 token time 列表
    ai_token_list = batch.ensemble.mix_ctc_whisper.intervals
    ai_turns = split_turns(
        ai_token_list,
        gap_s=ai_turn_split_threshold_seconds,
        max_s=ai_turn_max_length_seconds,
    )

    # 按照规则构建windows
    windows = build_windows_ver2(
        ai_turns,
        total_s=total_duration,
        win_len_s=window_length_seconds,
        step_s=step_length_seconds,
        guard_s=ai_left_shift_seconds,
    )

    # 随机选取一段音频，作为 ai 的 audio prompt
    ai_reference_audio = None
    AI_PROMPT_MIN_DURATION_SECONDS = 3.0
    AI_PROMPT_MAX_DURATION_SECONDS = 10.0

    # filter out >3.0s 的ai prompt audio
    filtered_ai_turns = []
    for turn in ai_turns:
        if t_end(turn) - t_start(turn) > AI_PROMPT_MIN_DURATION_SECONDS:
            filtered_ai_turns.append(turn)

    if len(filtered_ai_turns) == 0:
        # print("bad data: cannot find good ai reference audio, skip this data (return in iterator)")
        return
        # raise Exception("iterate_duplex_multitrack_data:bad data: cannot find good ai reference audio, skip this data (return in iterator)")

    prompt_ai_turns_idx = random.randint(0, len(filtered_ai_turns) - 1)
    start_ms = t_start(filtered_ai_turns[prompt_ai_turns_idx]) * 1000
    end_ms = min(
        (
            t_start(filtered_ai_turns[prompt_ai_turns_idx])
            + AI_PROMPT_MAX_DURATION_SECONDS
        )
        * 1000,
        t_end(filtered_ai_turns[prompt_ai_turns_idx]) * 1000,
    )  # ai prompt audio最多10s

    ai_reference_audio = audio_segments[1][start_ms:end_ms]

    if ai_reference_audio is None:
        # print("iterate_duplex_multitrack_data: bad data: cannot find good ai reference audio, skip this data (return in iterator)")
        return
        # do not raise here, it will break the iterator->break training loop
        # raise Exception("iterate_duplex_multitrack_data: bad data: cannot find good ai reference audio, skip this data (return in iterator)")

    # 构建window的数据
    for window_idx, window in enumerate(windows):
        ai_turns_audio_in_window = []
        ai_turns_token_in_window = []

        # 1) user 环境声：整段窗口都算 user
        environment_audio = _slice_and_mix(
            audio_segments, window["start"], window["end"], 1
        )

        # 2) assistant 发声（按 turn）
        # 筛选出落在窗口内的ai turn
        ai_turns_in_window = []
        for turn in ai_turns:

            if (
                t_end(turn) <= window["start"] or t_start(turn) >= window["end"]
            ):  # 完全落在窗口外
                continue
            else:
                # 有一部分在窗口内，或者全部在窗口内
                # print("source turn: ", turn) # for debug
                turn_filtered = []
                for _token in turn:
                    if _token.start < window["start"] or _token.end > window["end"]:
                        continue
                    else:
                        turn_filtered.append(_token)

                if len(turn_filtered) > 0:
                    ai_turns_in_window.append(turn_filtered)
                else:
                    print(
                        "iterate_duplex_multitrack_data: turn_filtered is [], skip this turn, raw turn:",
                        turn,
                        "window:",
                        window,
                    )
                    continue

        # 得到的 ai_turns_in_window 截取对应的语音输出
        for turn in ai_turns_in_window:
            # slice the audio segment from source audio track
            ai_audio_seg = audio_segments[1][t_start(turn) * 1000 : t_end(turn) * 1000]

            # need timestamp
            ai_audio_seg_item = {
                "audio_seg": ai_audio_seg,
            }
            ai_turns_audio_in_window.append(ai_audio_seg_item)

            # left shift the `AI` tokens (for llm to think before talking)
            ai_turns_token_in_window.append(
                {
                    "text": "<|tts_bos|>",  # "<|tts_bos|>" 插在第一个正式text token前
                    "start": t_start(turn) - ai_left_shift_seconds - window["start"],
                    "end": t_start(turn)
                    + EPS
                    - ai_left_shift_seconds
                    - window[
                        "start"
                    ],  # EPS 是因为引入了tts_bos，整体向后shift EPS，需要注意的是EPS<<ai_left_shift_seconds
                }
            )

            for token_idx, token in enumerate(turn):
                start = float(
                    float(token.start) - ai_left_shift_seconds + EPS
                )  # EPS 是因为引入了tts_bos，整体向后shift EPS，需要注意的是EPS<<ai_left_shift_seconds
                end = float(
                    float(token.end) - ai_left_shift_seconds + EPS
                )  # EPS 是因为引入了tts_bos，整体向后shift EPS，需要注意的是EPS<<ai_left_shift_seconds
                ai_turns_token_in_window.append(
                    {
                        "text": token.text,
                        "start": start - window["start"],  # 相对于窗口的开始时间
                        "end": end - window["start"],  # 相对于窗口的结束时间
                    }
                )

            ai_turns_token_in_window.append(
                {
                    "text": "<|tts_eos|>",  # "<|tts_eos|>" 插在最后一个正式text token后
                    "start": t_end(turn)
                    + EPS
                    - ai_left_shift_seconds
                    - window["start"],
                    "end": t_end(turn) + EPS - ai_left_shift_seconds - window["start"],
                }
            )

        # 检查输出结果
        if len(ai_turns_audio_in_window) < 1:  # 不希望出现一个窗口内没有ai说话的情况
            print("iterate_duplex_multitrack_data: ai_turn<1, skip this window")
            continue

        if (window["end"] - window["start"]) < 10.0:  # <10s
            print("iterate_duplex_multitrack_data: window too short, skip this window")
            continue

        print(f"iterate_duplex_multitrack_data: yield window, finished window {window}")
        # break
        # import debugpy

        # debugpy.breakpoint()
        yield {
            "type": "duplex_conversation",
            "metadata": {
                "window": {
                    "start": window["start"],
                    "end": window["end"],
                    "duration_s": window["end"] - window["start"],
                },
                # "unit_idx": unit_idx,
                "window_idx": window_idx,
                "num_tokens": int(
                    50 * (window["end"] - window["start"])
                    + 50 * AI_PROMPT_MAX_DURATION_SECONDS
                ),  # 估计的token数量, duplex 50 token/s，非流式audio输入25 token/s (estimate)
            },
            "ai_reference_audio": ai_reference_audio,  # (one audio segment)
            "system_prompt": "You are a person who is talking with user. Use the above voice to response user's question.",
            "environment_audio": environment_audio,  # audio for LLM input (stream in one audio segment)
            "ai_turns_audio": ai_turns_audio_in_window,  # List[audio] for TTS learning (stream)
            "ai_turns_token": ai_turns_token_in_window,  # List[tokens] for LLM learning (stream)
        }


def iterate_duplex_multitrack_data_2s(
    batch,  # 输入整段数据
    window_length_seconds: float = 30.0,  # yield 出来的最大窗口长度 50 token/s
    step_length_seconds: float = 10.0,  # 每次滑动长度 10s
    ai_turn_split_threshold_seconds: float = 2.0,
    ai_turn_max_length_seconds: float = 20.0,
    ai_left_shift_seconds: float = 1.0,  # hyperparam
):

    # unit_idx = batch.get("unit_idx", -1) # 数据的ID 用来排查问题 update: 这个根本没用,全是0
    # print(f"unit_idx: {unit_idx}")

    # print("debugpy breakpoint")
    # import debugpy
    # debugpy.breakpoint()               # IDE 会在这里停住

    # 步骤:
    # 1. 选择不同的speaker作为AI
    # 2. 剩余的speaker+选中speaker的音轨融合作为环境Audio input (选中speaker的音频，会对这个音频进行数据增广，加噪声等。handle ood的情况。)
    # 3. 遍历AI的token ctc序列，如果前后相差超过 ai_turn_split_threshold_seconds ，则认为是一个新的AI轮，把序列分成多个AI轮；
    # 同时，如果一个AI轮的总长度超过 ai_turn_max_length_seconds，则认为是一个新的AI轮，把序列分成多个AI轮。

    # 5. 内循环:
    #     5.1. 按照窗口长度为 window_length_seconds ，步长为 step_length_seconds ，把 所有stream 切分成多个 window ，但需要注意的是，确保切分不能破坏 AI 轮的完整性。允许一定程度的超长。｜把 AI 的 token ctc 序列前移 ai_left_shift_seconds 。如果发现shift后得到 负时间 需要在所有stream前补足 shift 的空白。 然后 yield 。
    #     并且一个窗口内可以没有 ai 说话。

    EPS = 1e-4  # 为了在每个AI turn的开始加入tts_bos, 导致每个后续正常token都延后

    print(f"iterate_duplex_multitrack_data: raw dataduration: {batch['duration']}")
    print(
        f"iterate_duplex_multitrack_data: raw data text_with_time sample: {batch['text_list'][0]['text_with_time'][:10]}"
    )

    # text_with_time 的格式是ms ， 需要全部转换成秒
    for text_list in batch["text_list"]:
        for token in text_list["text_with_time"]:  # 使用s做为单位
            token["start"] = token["start"] / 1000
            token["end"] = token["end"] / 1000

    # 两个声道
    num_tracks = len(batch["audio_list"])
    assert num_tracks == 2, "目前仅支持 2 轨双工数据"
    total_duration = min(batch["duration"])  # 以最短的一轨为准，避免越界

    # 先把两条原始声道构造成 AudioSegment，后面切片用
    audio_segments = []
    for track in batch["audio_list"]:
        segment = construct_audio_segment(track["audio_buffer"])
        audio_segments.append(segment)

    # 遍历每个角色，每个都当一次AI
    for ai_idx in range(num_tracks):
        # 当前作为 AI 的 token time 列表
        ai_token_list = batch["text_list"][ai_idx]["text_with_time"]
        ai_turns = split_turns(
            ai_token_list,
            gap_s=ai_turn_split_threshold_seconds,
            max_s=ai_turn_max_length_seconds,
        )

        user_token_list = batch["text_list"][1 - ai_idx]["text_with_time"]

        user_turns = split_turns(
            user_token_list,
            gap_s=ai_turn_split_threshold_seconds,
            max_s=ai_turn_max_length_seconds,
        )

        # 滑动窗口
        # 我们按照 user  的开始时间来切窗口，然后首先我们要划分好user 的组，大概每window_length_seconds 一个组。通过这个组来切分窗口
        # 每个window 的start 将是 某个user turn 的开始时间，end将严格小于设定的窗口最大长度，防止后续model中出问题。

        # 按照规则构建windows
        windows = build_windows(
            ai_turns,
            user_turns,
            total_s=total_duration,
            win_len_s=window_length_seconds,
            step_s=step_length_seconds,
            guard_s=ai_left_shift_seconds,
        )

        # 随机选取一段音频，作为 ai 的 audio prompt
        ai_reference_audio = None
        AI_PROMPT_MIN_DURATION_SECONDS = 3.0
        AI_PROMPT_MAX_DURATION_SECONDS = 10.0

        # filter out >3.0s 的ai prompt audio
        filtered_ai_turns = []
        for turn in ai_turns:
            if t_end(turn) - t_start(turn) > AI_PROMPT_MIN_DURATION_SECONDS:
                filtered_ai_turns.append(turn)

        if len(filtered_ai_turns) == 0:
            # print("bad data: cannot find good ai reference audio, skip this data (return in iterator)")
            return
            # raise Exception("iterate_duplex_multitrack_data:bad data: cannot find good ai reference audio, skip this data (return in iterator)")

        prompt_ai_turns_idx = random.randint(0, len(filtered_ai_turns) - 1)
        start_ms = t_start(filtered_ai_turns[prompt_ai_turns_idx]) * 1000
        end_ms = min(
            (
                t_start(filtered_ai_turns[prompt_ai_turns_idx])
                + AI_PROMPT_MAX_DURATION_SECONDS
            )
            * 1000,
            t_end(filtered_ai_turns[prompt_ai_turns_idx]) * 1000,
        )  # ai prompt audio最多10s

        ai_reference_audio = audio_segments[ai_idx][start_ms:end_ms]

        if ai_reference_audio is None:
            # print("iterate_duplex_multitrack_data: bad data: cannot find good ai reference audio, skip this data (return in iterator)")
            return
            # do not raise here, it will break the iterator->break training loop
            # raise Exception("iterate_duplex_multitrack_data: bad data: cannot find good ai reference audio, skip this data (return in iterator)")

        # 构建window的数据
        for window_idx, window in enumerate(windows):

            # 这里改成单工的conv形式
            # 最终形式如
            if True:

                pass
                # root: list len=5
                #     [0]: dict len=4
                #         'role': str 'system'
                #         'start': float 107.60000000000001
                #         'end': float 121.80000000000001
                #         'content': list len=2
                #             [0]: dict len=2
                #                 'type': str 'text'
                #                 'text': str '请使用以下声音进行对话。'
                #             [1]: dict len=2
                #                 'type': str 'audio'
                #                 'audio_buffer': bytes (no attributes)
                #     [1]: dict len=4
                #         'role': str 'user'
                #         'start': float 0.0
                #         'end': float 1.0
                #         'content': list len=1
                #             [0]: dict len=2
                #                 'type': <recursion str ...>
                #                 'audio_buffer': bytes (no attributes)
                #     [2]: dict len=4
                #         'role': str 'assistant'
                #         'start': float 0.1273344651952462
                #         'end': float 104.98302207130729
                #         'content': list len=1
                #             [0]: dict len=3
                #                 'type': <recursion str ...>
                #                 'text': str '各位听众朋友们大家早上好啊今天是五月二十三号周一了我们做的测评嗯看了一下周末的相关事件嗯本周无大事吧相对来说比较呃比较太…'
                #                 'audio_buffer': bytes (no attributes)
                #     [3]: dict len=4
                #         'role': <recursion str ...>
                #         'start': float 104.80000000000001
                #         'end': float 105.2
                #         'content': list len=1
                #             [0]: dict len=2
                #                 'type': <recursion str ...>
                #                 'audio_buffer': bytes (no attributes)
                #     [4]: dict len=4
                #         'role': <recursion str ...>
                #         'start': float 105.2546689303905
                #         'end': float 107.66553480475383
                #         'content': list len=1
                #             [0]: dict len=3
                #                 'type': <recursion str ...>
                #                 'text': str '所以这个的话呢我估计也是一样啊炒个两天'
                #                 'audio_buffer': bytes (no attributes)

            conv = []
            conv_contexts = []
            # 1) system turn
            system_prompt = "You are a person who is talking with user. Use the above voice to response user's question."
            system_reference_audio = ai_reference_audio

            audio_bytes = io.BytesIO()
            system_reference_audio.export(audio_bytes, format="wav")
            system_reference_audio = audio_bytes.getvalue()
            audio_bytes.close()
            # 转成 bytes
            # system_reference_audio = system_reference_audio.export("audio.wav", format="wav")

            #
            system_turn = {
                "role": "system",
                "start": window["start"],
                "end": window["end"],
                "content": [
                    {"type": "text", "text": system_prompt},
                    {"type": "audio", "audio_buffer": system_reference_audio},
                ],
            }
            system_conv_context = {
                "role": "system",
                "content": [
                    {"type": "text", "text": system_prompt},
                    {"type": "audio", "audio_buffer": "audio(... for context)"},
                ],
            }
            conv_contexts.append(system_conv_context)
            conv.append(system_turn)
            # 接下来，对于窗口内的每一个ai turn ， 取turn[start]之前和上一个ai turn[end]之后的音频作为user turn audio
            # 所以 ， 按时间顺序遍历ai turn ， 然后取audio
            # 筛选出落在窗口内的ai turn
            ai_turns_in_window = []
            for turn in ai_turns:

                if (
                    t_end(turn) <= window["start"] or t_start(turn) >= window["end"]
                ):  # 完全落在窗口外
                    continue
                else:
                    # 有一部分在窗口内，或者全部在窗口内
                    # print("source turn: ", turn) # for debug
                    turn_filtered = []
                    for _token in turn:
                        if (
                            _token["start"] < window["start"]
                            or _token["end"] > window["end"]
                        ):
                            continue
                        else:
                            turn_filtered.append(_token)

                    if len(turn_filtered) > 0:
                        ai_turns_in_window.append(turn_filtered)
                    else:
                        print(
                            "iterate_duplex_multitrack_data: turn_filtered is [], skip this turn, raw turn:",
                            turn,
                            "window:",
                            window,
                        )
                        continue

            last_turn_end = window["start"]
            for ai_turn in ai_turns_in_window:
                # 取turn[start]之前和上一个ai turn[end]之后的音频作为user turn audio
                user_turn_audio = _slice_and_mix(
                    audio_segments, last_turn_end, t_start(ai_turn), ai_idx
                )
                last_turn_end = t_end(ai_turn)

                # 转成bytes
                audio_bytes = io.BytesIO()
                user_turn_audio.export(audio_bytes, format="wav")
                user_turn_audio = audio_bytes.getvalue()
                audio_bytes.close()

                # 计算audio时长， 转成numpy
                user_turn_audio_np = np.frombuffer(user_turn_audio, dtype=np.int16)
                user_turn_audio_time = len(user_turn_audio_np) / 2 / 24000

                if user_turn_audio_time < 1.0 or user_turn_audio_time > 15.0:
                    continue
                # print(f"user_turn_audio_time: {user_turn_audio_time} , sr 48000")

                ai_turn_audio = _slice_and_mix(
                    audio_segments, t_start(ai_turn), t_end(ai_turn), 1 - ai_idx
                )
                # 转成bytes
                audio_bytes = io.BytesIO()
                ai_turn_audio.export(audio_bytes, format="wav")
                ai_turn_audio = audio_bytes.getvalue()
                audio_bytes.close()

                ai_turn_text = "".join([_token["text"] for _token in ai_turn])
                # ai_turn_text = "<|tts_bos|>" + ai_turn_text + "<|tts_eos|>"
                user_turn = {
                    "role": "user",
                    "start": last_turn_end,
                    "end": t_start(ai_turn),
                    "content": [{"type": "audio", "audio_buffer": user_turn_audio}],
                }
                user_turn_context = {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio_buffer": "audio(... for context)"}
                    ],
                }
                conv_contexts.append(user_turn_context)

                ai_turn = {
                    "role": "assistant",
                    "start": t_start(ai_turn),
                    "end": t_end(ai_turn),
                    "content": [
                        {
                            "type": "audio",
                            "audio_buffer": ai_turn_audio,
                            "text": ai_turn_text,
                        }
                    ],
                }
                ai_turn_context = {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "audio",
                            "audio_buffer": "audio(... for context)",
                            "text": ai_turn_text,
                        }
                    ],
                }
                conv_contexts.append(ai_turn_context)
                conv.append(user_turn)
                conv.append(ai_turn)

            yield conv


def iterate_duplex_multitrack_data_2single_ver2(
    batch,  # 输入整段数据
    window_length_seconds: float = 30.0,  # yield 出来的最大窗口长度 50 token/s
    step_length_seconds: float = 10.0,  # 每次滑动长度 10s
    ai_turn_split_threshold_seconds: float = 2.0,
    ai_turn_max_length_seconds: float = 20.0,
    ai_left_shift_seconds: float = 1.0,  # hyperparam
):

    EPS = 1e-4  # 为了在每个AI turn的开始加入tts_bos, 导致每个后续正常token都延后

    # 先把两条原始声道构造成 AudioSegment，后面切片用
    audio_segments = []
    total_duration = min(
        batch.ensemble.user_audio.intervals[0].end,
        batch.ensemble.assistant_audio.intervals[0].end,
    )
    user_segment = construct_audio_segment(
        batch.ensemble.user_audio.intervals[0].audio_bytes
    )
    audio_segments.append(user_segment)

    assistant_segment = construct_audio_segment(
        batch.ensemble.assistant_audio.intervals[0].audio_bytes
    )
    audio_segments.append(assistant_segment)

    # 遍历每个角色，每个都当一次AI
    # 当前作为 AI 的 token time 列表
    ai_token_list = batch.ensemble.mix_ctc_whisper.intervals

    ai_turns = split_turns(
        ai_token_list,
        gap_s=ai_turn_split_threshold_seconds,
        max_s=ai_turn_max_length_seconds,
    )

    # 滑动窗口
    # 我们按照 user  的开始时间来切窗口，然后首先我们要划分好user 的组，大概每window_length_seconds 一个组。通过这个组来切分窗口
    # 每个window 的start 将是 某个user turn 的开始时间，end将严格小于设定的窗口最大长度，防止后续model中出问题。

    # 按照规则构建windows
    windows = build_windows_ver2(
        ai_turns,
        total_s=total_duration,
        win_len_s=window_length_seconds,
        step_s=step_length_seconds,
        guard_s=ai_left_shift_seconds,
    )

    # 随机选取一段音频，作为 ai 的 audio prompt
    ai_reference_audio = None
    AI_PROMPT_MIN_DURATION_SECONDS = 3.0
    AI_PROMPT_MAX_DURATION_SECONDS = 10.0

    # filter out >3.0s 的ai prompt audio
    filtered_ai_turns = []
    for turn in ai_turns:
        if t_end(turn) - t_start(turn) > AI_PROMPT_MIN_DURATION_SECONDS:
            filtered_ai_turns.append(turn)

    if len(filtered_ai_turns) == 0:
        # print("bad data: cannot find good ai reference audio, skip this data (return in iterator)")
        return
        # raise Exception("iterate_duplex_multitrack_data:bad data: cannot find good ai reference audio, skip this data (return in iterator)")

    prompt_ai_turns_idx = random.randint(0, len(filtered_ai_turns) - 1)
    start_ms = t_start(filtered_ai_turns[prompt_ai_turns_idx]) * 1000
    end_ms = min(
        (
            t_start(filtered_ai_turns[prompt_ai_turns_idx])
            + AI_PROMPT_MAX_DURATION_SECONDS
        )
        * 1000,
        t_end(filtered_ai_turns[prompt_ai_turns_idx]) * 1000,
    )  # ai prompt audio最多10s

    ai_reference_audio = audio_segments[1][start_ms:end_ms]

    if ai_reference_audio is None:
        # print("iterate_duplex_multitrack_data: bad data: cannot find good ai reference audio, skip this data (return in iterator)")
        return
        # do not raise here, it will break the iterator->break training loop
        # raise Exception("iterate_duplex_multitrack_data: bad data: cannot find good ai reference audio, skip this data (return in iterator)")

    # 构建window的数据
    for window_idx, window in enumerate(windows):

        # 这里改成单工的conv形式
        # 最终形式如
        conv = []
        conv_contexts = []
        # 1) system turn
        system_prompt = "You are a person who is talking with user. Use the above voice to response user's question."
        system_reference_audio = ai_reference_audio
        # convert audiosegment to bytes
        system_reference_audio_bytes = io.BytesIO()
        system_reference_audio.export(system_reference_audio_bytes, format="wav")
        system_reference_audio_bytes = system_reference_audio_bytes.getvalue()
        # convert audiosegment to numpy
        system_reference_audio_np = np.array(
            system_reference_audio.get_array_of_samples()
        )
        #
        system_turn = {
            "role": "system",
            "start": window["start"],
            "end": window["end"],
            "content": [
                {"type": "text", "text": system_prompt},
                {"type": "audio", "audio_buffer": system_reference_audio_bytes},
            ],
        }
        system_conv_context = {
            "role": "system",
            "content": [
                {"type": "text", "text": system_prompt},
                {"type": "audio", "audio_buffer": "audio(... for context)"},
            ],
        }
        conv_contexts.append(system_conv_context)
        conv.append(system_turn)
        # 接下来，对于窗口内的每一个ai turn ， 取turn[start]之前和上一个ai turn[end]之后的音频作为user turn audio
        # 所以 ， 按时间顺序遍历ai turn ， 然后取audio
        # 筛选出落在窗口内的ai turn
        ai_turns_in_window = []
        for turn in ai_turns:

            if (
                t_end(turn) <= window["start"] or t_start(turn) >= window["end"]
            ):  # 完全落在窗口外
                continue
            else:
                # 有一部分在窗口内，或者全部在窗口内
                # print("source turn: ", turn) # for debug
                turn_filtered = []
                for _token in turn:
                    if _token.start < window["start"] or _token.end > window["end"]:
                        continue
                    else:
                        turn_filtered.append(_token)

                if len(turn_filtered) > 0:
                    ai_turns_in_window.append(turn_filtered)
                else:
                    print(
                        "iterate_duplex_multitrack_data: turn_filtered is [], skip this turn, raw turn:",
                        turn,
                        "window:",
                        window,
                    )
                    continue

        last_turn_end = window["start"]
        for ai_turn in ai_turns_in_window:
            # 取turn[start]之前和上一个ai turn[end]之后的音频作为user turn audio
            user_turn_audio = _slice_and_mix(
                audio_segments, last_turn_end, t_start(ai_turn), 1
            )
            last_turn_end = t_end(ai_turn)

            # 计算audio时长， 从audiosegment转成numpy

            user_turn_audio_time = user_turn_audio.duration_seconds

            if user_turn_audio_time < 1.0 or user_turn_audio_time > 15.0:
                continue

            # convert audiosegment to bytes
            user_turn_audio_bytes = io.BytesIO()
            user_turn_audio.export(user_turn_audio_bytes, format="wav")
            user_turn_audio_bytes = user_turn_audio_bytes.getvalue()

            ai_turn_audio = _slice_and_mix(
                audio_segments, t_start(ai_turn), t_end(ai_turn), 0
            )
            # convert audiosegment to buffer
            ai_turn_audio_buffer = io.BytesIO()
            ai_turn_audio.export(ai_turn_audio_buffer, format="wav")
            ai_turn_audio_buffer = ai_turn_audio_buffer.getvalue()

            ai_turn_text = "".join([_token.text for _token in ai_turn])
            # ai_turn_text = "<|tts_bos|>" + ai_turn_text + "<|tts_eos|>"
            user_turn = {
                "role": "user",
                "start": last_turn_end,
                "end": t_start(ai_turn),
                "content": [{"type": "audio", "audio_buffer": user_turn_audio_bytes}],
            }
            user_turn_context = {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_buffer": "audio(... for context)"}
                ],
            }
            conv_contexts.append(user_turn_context)

            ai_turn = {
                "role": "assistant",
                "start": t_start(ai_turn),
                "end": t_end(ai_turn),
                "content": [
                    {
                        "type": "audio",
                        "audio_buffer": ai_turn_audio_buffer,
                        "text": ai_turn_text,
                    }
                ],
            }
            ai_turn_context = {
                "role": "assistant",
                "content": [
                    {
                        "type": "audio",
                        "audio_buffer": "audio(... for context)",
                        "text": ai_turn_text,
                    }
                ],
            }
            conv_contexts.append(ai_turn_context)
            conv.append(user_turn)
            conv.append(ai_turn)

        yield conv
