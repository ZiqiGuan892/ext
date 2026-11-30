"""把 TurnAwareDuplexTrainUnit raw 数据转成 NQNA 格式（context/timeline/qa）。

输出格式供 verl-streaming-omni-submit 的 ToolAgentLoop._run_streaming 消费。

chunk context prefill 字段（``prior_turns`` / ``prior_text_chunks`` /
``prior_unit_state_wrap``）在 raw 记录上存在时**原样透传**进 NQNA row，
由 ``DuplexNQNADataset._build_duplex_meta`` 校验后放进逐样本 sidecar
``duplex_meta`` 再交给 ``DuplexStrategy``。本层只转发不校验。
"""
from __future__ import annotations

import numpy as np
from typing import Any

# 数据记录可携带的 chunk context prefill 字段（透传白名单）。语义见
# ``features/fullduplex/rollout/prior_units.py``：
# - ``prior_turns``：穿插历史 turns（每 turn ``{role, audio?, text?, ...}``，
#   音频给**整段**即可——1s unit 切分由引擎单源 ``prior_turns_chunked_plan``
#   负责，verl 侧只做 16k 归一化 + base64 + 锁预算）；
# - ``prior_text_chunks``：上一轮模型输出文本 ``list[list[str]]``；
# - ``prior_unit_state_wrap``：v18.7 自闭合模板开关（bool）。
_PRIOR_SIDECAR_KEYS: tuple[str, ...] = (
    "prior_turns",
    "prior_text_chunks",
    "prior_unit_state_wrap",
)


class DuplexNQNAAdapter:
    """TurnAwareDuplexTrainUnit raw → NQNA (context_msgs + timeline + qa)。

    用法：
        adapter = DuplexNQNAAdapter(context_ratio=0.4, chunk_sec=1.0, fps=1.0)
        row_dict = adapter.convert(raw, index=0)
    """

    def __init__(self, context_ratio=0.4, chunk_sec=1.0, fps=1.0, sample_rate=16000):
        self.context_ratio = context_ratio
        self.chunk_sec = chunk_sec
        self.fps = fps
        self.sample_rate = sample_rate

    def convert(self, raw: dict, index: int = 0) -> dict:
        duration = raw["duration"]
        context_end_t = duration * self.context_ratio
        sys_prompt = raw["sys_prompt"]
        ref_audio = raw.get("ref_audio")
        dialogue = raw["dialogue"]
        video_frames = raw.get("video_frames", [])
        video_fps = raw.get("video_fps", 1.0)
        raw_audio = raw.get("raw_audio_waveform")
        is_truncated = raw.get("is_truncated", False)

        # 1. context 段 → context_msgs
        context_msgs = self._build_context(
            raw_audio, dialogue, video_frames, video_fps, context_end_t
        )

        # 2. qa 段 → timeline + qa
        timeline, qa = self._build_timeline_and_qa(
            raw_audio, dialogue, video_frames, video_fps, context_end_t, duration
        )

        return {
            "raw_prompt": [{"role": "system", "content": sys_prompt}],
            "context_msgs": context_msgs,
            "timeline": timeline,
            "qa": qa,
            "ref_audio": ref_audio,
            # 连续波形原样透出：rollout 侧要把它作为一条 audio message 交给
            # DuplexStrategy，不能从 context/timeline 的 1 s unit 重新拼（尾部补零
            # 会在非整秒边界插入假静音）。
            "raw_audio_waveform": raw_audio,
            "data_source": "duplex_omni",
            "reward_model": {"style": "model", "qa": qa},
            "agent_name": "tool_agent",
            "index": index,
            "tools_kwargs": {},
            "interaction_kwargs": {},
            "extra_info": {
                "index": index,
                "duration": duration,
                "context_end_t": context_end_t,
                "chunk_sec": self.chunk_sec,
                "fps": self.fps,
                "is_truncated": is_truncated,
            },
            "dummy_tensor": _make_dummy_tensor(),
            **{key: raw[key] for key in _PRIOR_SIDECAR_KEYS if raw.get(key) is not None},
        }

    def _build_context(self, raw_audio, dialogue, video_frames, video_fps, context_end_t):
        """构建 context 段。按 chunk_sec 粒度切 audio chunk，附带视频帧。"""
        msgs = []
        t = 0.0
        while t < context_end_t:
            end_t = min(t + self.chunk_sec, context_end_t)
            audio_units = self._slice_audio(raw_audio, t, end_t)
            frames = self._slice_frames(video_frames, video_fps, t, end_t)

            # 查找此时间区间内或之前的 AI 回复（用区间重叠匹配）
            # AI turn [start_t, end_t] 与 chunk [t, end_t] 有重叠就算
            reply = None
            # 找最近一个与当前 chunk 时间区间有重叠的 AI turn
            for turn in dialogue:
                turn_start = turn["start_t"]
                turn_end = turn["end_t"]
                # 区间重叠：turn_start < end_t and turn_end > t
                if turn_start < end_t and turn_end > t:
                    reply = turn["text"]
                    break

            msgs.append({
                "kind": "audio",
                "audio": audio_units,
                "sample_rate": self.sample_rate,
                "start_t": t,
                "end_t": end_t,
                "video_frames": frames,
                "fps": self.fps,
                "reply": reply,
            })
            t = end_t
        return msgs

    def _build_timeline_and_qa(self, raw_audio, dialogue, video_frames, video_fps,
                                context_end_t, duration):
        """构建 qa 段的 timeline 事件和 ground truth。"""
        timeline = []
        qa = []

        # 按 chunk_sec 粒度切 timeline
        t = context_end_t
        while t < duration:
            end_t = min(t + self.chunk_sec, duration)
            audio_units = self._slice_audio(raw_audio, t, end_t)
            frames = self._slice_frames(video_frames, video_fps, t, end_t)

            timeline.append({
                "t": t,
                "kind": "audio",
                "data": audio_units,
                "sample_rate": self.sample_rate,
                "start_t": t,
                "end_t": end_t,
                "video_frames": frames,
            })
            t = end_t

        # 从 dialogue 提取 ground truth qa
        for turn in dialogue:
            if turn["start_t"] < context_end_t:
                continue
            qa.append({
                "question_id": f"q_{turn['start_t']:.1f}",
                "answer": turn["text"],
                "span": {
                    "start_t": turn["start_t"],
                    "end_t": min(turn["end_t"], duration),
                },
                "ask_t": max(context_end_t, turn["start_t"] - 1.0),
            })

        return timeline, qa

    def _slice_audio(self, waveform, start_t, end_t):
        """从完整 waveform 中切片 [start_t, end_t]，按 1s 切 unit，尾部补零。"""
        if waveform is None:
            return []
        sr = self.sample_rate
        start_sample = int(start_t * sr)
        end_sample = int(end_t * sr)
        chunk = waveform[start_sample:end_sample]
        if len(chunk) == 0:
            return []

        unit_samples = sr  # 16000
        units = []
        for s in range(0, len(chunk), unit_samples):
            unit = chunk[s:s + unit_samples]
            if len(unit) < unit_samples:
                unit = np.pad(unit, (0, unit_samples - len(unit)))
            units.append(np.ascontiguousarray(unit, dtype=np.float32))
        return units

    def _slice_frames(self, video_frames, video_fps, start_t, end_t):
        """从视频帧列表中按 fps 切片。"""
        if not video_frames:
            return []
        n_frames = max(1, int(round((end_t - start_t) * self.fps)))
        indices = []
        for i in range(n_frames):
            t = start_t + i / self.fps
            idx = int(round(t * video_fps))
            idx = min(idx, len(video_frames) - 1)
            indices.append(idx)
        return [video_frames[i] for i in indices]


def _make_dummy_tensor():
    try:
        import torch
        return torch.tensor([0], dtype=torch.uint8)
    except ImportError:
        return None
