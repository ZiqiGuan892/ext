"""Shared audio-message and metadata contract for duplex rollout datasets."""
import base64
import hashlib
import json
import logging

import numpy as np
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def _system_prompt(messages):
    """取第一条 system message 的文本（dataset 只放一条）。"""
    for message in messages or []:
        if isinstance(message, dict) and message.get("role") == "system":
            content = message.get("content")
            return content if isinstance(content, str) else None
    return None


def _encode_frame(frame):
    """把一帧编码成引擎接受的 base64 JPEG 字符串。"""
    if isinstance(frame, str):
        return frame
    if isinstance(frame, (bytes, bytearray)):
        return base64.b64encode(bytes(frame)).decode("ascii")
    try:
        from io import BytesIO

        from PIL import Image
    except ImportError as exc:  # pragma: no cover - reader 已依赖 PIL
        raise RuntimeError("video frame encoding needs PIL") from exc
    if not isinstance(frame, Image.Image):
        raise TypeError(f"unsupported video frame type: {type(frame).__name__}")
    buffer = BytesIO()
    frame.convert("RGB").save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _collect_video_frames(context_msgs, timeline):
    """把 context/timeline 的逐 chunk 帧摊平成 (t, base64) 列表。"""
    frames = []
    for item in [*(context_msgs or []), *(timeline or [])]:
        start_t = item.get("start_t", item.get("t", 0.0))
        for frame in item.get("video_frames") or []:
            frames.append({"t": float(start_t), "b64": _encode_frame(frame)})
    frames.sort(key=lambda row: row["t"])
    return frames


_DUPLEX_SAMPLE_RATE_HZ = 16000


def prior_turns(spans, full, stop_sample):
    """Pair each completed assistant span with the preceding user audio, if any."""
    turns = []
    pending = None
    for span in spans:
        role = span["role"]
        if role not in ("user", "assistant"):
            raise ValueError(f"unsupported prior role {role!r}")
        start = round(span["start_time"] * _DUPLEX_SAMPLE_RATE_HZ)
        end = round(span["end_time"] * _DUPLEX_SAMPLE_RATE_HZ)
        if not 0 <= start < end <= len(full):
            raise ValueError(f"invalid prior span [{start}, {end})")
        if start >= stop_sample:
            continue
        if role == "user":
            if pending is not None:
                turns.append({"role": "user", "audio": pending})
            pending = full[start:min(end, stop_sample)]
        elif end <= stop_sample:
            # A crossing reply may contain future words. Only include completed text.
            turn = {"role": "assistant", "text": span["text"]}
            if pending is not None:
                turn["audio"], pending = pending, None
            turns.append(turn)
    if pending is not None:
        turns.append({"role": "user", "audio": pending})
    return turns


def _waveform_fingerprint(waveform, index, sample_rate=_DUPLEX_SAMPLE_RATE_HZ):
    """完整波形的确定性指纹，供 rollout 侧逐样本比对。

    rollout 与数据集不在同一进程，无法直接比对象；用「采样数 + RMS +
    float32 字节 sha256」判断音频是否完整、是否被静默改写。
    """
    array = np.ascontiguousarray(waveform, dtype=np.float32).reshape(-1)
    if array.size:
        rms = float(np.sqrt(np.mean(np.square(array, dtype=np.float64))))
    else:
        rms = 0.0
    return {
        "index": int(index),
        "samples": int(array.size),
        "seconds": round(float(array.size) / sample_rate, 6),
        "rms": round(rms, 6),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
    }


def _build_duplex_meta(row, waveform, index):
    """rollout 侧逐样本 sidecar：系统提示词 / 参考音色 / 视频帧 / 音频指纹。

    走 ``mm_processor_kwargs["duplex_meta"]`` 到 DuplexStrategy；没有帧或 ref
    时对应键省略，链路保持旧行为。``audio_fingerprint`` 让 strategy 能校验拿到的
    就是数据集的完整波形。
    """
    meta = {}
    instructions = _system_prompt(row.get("raw_prompt"))
    if instructions:
        meta["instructions"] = instructions
    # reader 只有 assistant turns，没有用户文本；保留键位供后续数据源接入。
    meta["initial_user_text"] = None
    if row.get("ref_audio") is not None:
        meta["ref_audio"] = row["ref_audio"]
    frames = _collect_video_frames(row.get("context_msgs"), row.get("timeline"))
    if frames:
        meta["video_frames"] = frames
    fingerprint = _waveform_fingerprint(waveform, index)
    logger.debug("duplex dataset audio sample %s: %s", index, fingerprint)
    meta["audio_fingerprint"] = fingerprint
    return meta


def _qa_ground_truth(qa):
    """把逐轮 GT 压成 reward_model.ground_truth 需要的字符串。"""
    payload = [
        {
            "answer": item.get("answer", ""),
            "start_t": (item.get("span") or {}).get("start_t"),
            "end_t": (item.get("span") or {}).get("end_t"),
        }
        for item in qa
    ]
    return json.dumps(payload, ensure_ascii=False)


class DuplexRolloutDataset(Dataset):
    """Project a continuous waveform into the legacy agent loop's audio message."""

    @staticmethod
    def _to_rollout_row(row, idx):
        """把 NQNA row 投影成 verl rollout 能消费的 row。

        NQNA 音视频字段在构造 sidecar 后释放，避免重复载荷进入 TransferQueue；
        rollout 需要的连续波形以 audio message 的形式放进 ``raw_prompt``，
        因为内置 agent loop 只从 messages 提取多模态输入。
        """
        waveform = row.pop("raw_audio_waveform", None)
        if waveform is None:
            raise ValueError(
                f"sample {idx}: 记录没有 raw_audio waveform；双工 rollout 必须有用户音频流"
            )
        # agent_name 会覆盖 rollout.agent.default_agent_loop，而本仓没有注册
        # tool_agent；这里去掉，走 recipe 里的 default_agent_loop。
        row.pop("agent_name", None)
        row["raw_prompt"] = [
            *row.get("raw_prompt", []),
            {"role": "user", "content": [{"type": "audio", "audio": waveform}]},
        ]

        # NaiveRewardManager 硬读 reward_model.ground_truth；逐轮 GT 仍完整保留在
        # reward_model.qa 里，这里只是补一个可序列化的扁平摘要。
        reward_model = dict(row.get("reward_model") or {})
        if "ground_truth" not in reward_model:
            reward_model["ground_truth"] = _qa_ground_truth(row.get("qa") or [])
        row["reward_model"] = reward_model

        # 逐样本 sidecar：agent loop patch 会把它塞进 mm_processor_kwargs，
        # 最终由 DuplexStrategy 消费（系统提示词 / ref_audio / 视频帧 / 音频指纹）。
        row["duplex_meta"] = _build_duplex_meta(row, waveform, idx)
        for key in ("context_msgs", "timeline", "ref_audio"):
            row.pop(key, None)
        return row

    @classmethod
    async def process_multi_modal_info(cls, messages, image_patch_size=None, config=None):
        """从 raw_prompt 提取音频，供内置 agent loop 转成 ``audio_data``。

        与 ``RLHFDataset._extract_audio_info`` 同构：只认 ``type == "audio"`` 的
        content item。双工路径没有视觉输入，images/videos 固定为 None。
        """
        audios = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict) or item.get("type") != "audio":
                    continue
                if "audio" in item:
                    audios.append(item["audio"])
                elif "audio_url" in item:
                    audios.append(item["audio_url"])
                else:
                    audios.append({k: v for k, v in item.items() if k != "type"})
        return None, None, audios or None
