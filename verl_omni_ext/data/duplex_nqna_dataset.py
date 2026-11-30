"""双工 NQNA Dataset：用 XY-Train SDK 读 SSTable，输出 NQNA 格式。

配置方式（config.yaml）：
    data:
      custom_cls:
        path: verl_omni_ext/data/duplex_nqna_dataset.py
        name: DuplexNQNADataset
      train_files: /opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/duplex_data_sample
      val_files: /opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/duplex_data_sample
      nqna_fps: 1
      nqna_chunk_sec: 1.0
      nqna_context_ratio: 0.4
"""
import base64
import hashlib
import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
import logging

logger = logging.getLogger(__name__)

from .duplex_sstable_reader import DuplexSSTableReader
from .duplex_nqna_adapter import DuplexNQNAAdapter, _PRIOR_SIDECAR_KEYS


def _rss_mb() -> float:
    """当前进程 RSS，MB。只读探针，Linux。"""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0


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
    """rollout 侧逐样本 sidecar：系统提示词 / 参考音色 / 视频帧 / 音频指纹 /
    chunk context prefill（prior turns）。

    走 ``mm_processor_kwargs["duplex_meta"]`` 到 DuplexStrategy；没有帧或 ref
    时对应键省略，链路保持旧行为。``audio_fingerprint`` 让 strategy 能校验拿到的
    就是数据集的完整波形。

    chunk context prefill：数据记录若携带 ``prior_turns`` / ``prior_text_chunks``
    / ``prior_unit_state_wrap``（经 reader/adapter 三层透传），**原样放进
    sidecar**——音频给整段即可，1s unit 切分与文本均分由引擎单源
    ``MiniCPMO50DuplexPolicy.prior_turns_chunked_plan`` 负责，verl 侧
    ``DuplexStrategy`` 只做 16k 归一化 + base64 并锁预算。结构性错误在此
    fail-fast；内容语义（role/text/时间戳）由 rollout 侧 prior_units 归一化层
    继续把关。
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
    for key in _PRIOR_SIDECAR_KEYS:
        value = row.get(key)
        if value is None:
            continue
        if key == "prior_turns":
            if not isinstance(value, list) or any(not isinstance(t, dict) for t in value):
                raise ValueError(
                    f"prior_turns 必须是 list[dict]（每 turn {{role, audio?, text?, ...}}，"
                    f"空 list 视为未启用），got {type(value).__name__}"
                )
        elif key == "prior_text_chunks":
            if not isinstance(value, list):
                raise ValueError(f"prior_text_chunks 必须是 list（list[list[str]]），got {type(value).__name__}")
        elif not isinstance(value, bool):
            raise ValueError(f"prior_unit_state_wrap 必须是 bool，got {type(value).__name__}")
        meta[key] = value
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


class DuplexNQNADataset(TorchDataset):
    """双工 Omni RL Dataset。

    用 XY-Train 的 modelbest_audio_dataset SDK 读 SSTable，
    用 DuplexNQNAAdapter 转成 NQNA 格式（context/timeline/qa）。
    """

    def __init__(self, data_files, tokenizer=None, config=None, processor=None, max_samples=-1, **kwargs):
        """verl custom dataset interface.

        verl calls: __init__(data_files, tokenizer, config, processor, max_samples)
        data_files: SSTable data root dir (str or list)
        config: verl DictConfig with train_files, nqna_fps, nqna_chunk_sec, etc.
        """
        # 兼容文档里的单参数用法：DuplexNQNADataset({"train_files": ...})。
        if isinstance(data_files, dict) and config is None:
            config, data_files = data_files, None

        self.tokenizer = tokenizer
        self.processor = processor
        self.max_samples = max_samples
        if config is None:
            config = {}
        self.config = config

        # data dir: 必须优先用 data_files——verl 给 train/val 传的是同一份 data
        # config（都含 train_files），若回退到 config.train_files，验证集会被
        # 静默替换成训练集。
        if isinstance(data_files, (list, tuple)):
            data_dir = data_files[0] if data_files else None
        else:
            data_dir = data_files
        _cfg_get = getattr(config, "get", None) or (lambda *a, **k: None)
        if not data_dir:
            data_dir = _cfg_get("train_files")
        if data_dir is None:
            raise ValueError("DuplexNQNADataset needs data_files or config.train_files")

        # adapter config
        self.adapter = DuplexNQNAAdapter(
            context_ratio=_cfg_get("nqna_context_ratio", 0.4),
            chunk_sec=_cfg_get("nqna_chunk_sec", 1.0),
            fps=_cfg_get("nqna_fps", 1.0),
        )

        self.readers = []
        self._offsets = []
        self._init_readers(data_dir)

    def _init_readers(self, data_dir):
        """为每个数据集子目录建一个 SSTable reader。"""
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")

        _SHARED_READERS: dict = {}
        skipped: list[str] = []
        for name in sorted(os.listdir(data_dir)):
            dataset_dir = os.path.join(data_dir, name, "final")
            # 预检对齐 DuplexSSTableReader 的实际约定：reader 从 metadata.json
            # 的 file_name_list 发现分片文件（part-s00000-r...-c... 等 Spark 命名），
            # 不硬编码 part-00000——后者只是其中一种命名，硬编码会把
            # metadata 完好、仅命名不同的数据集整个静默跳过。
            metadata_path = os.path.join(dataset_dir, "metadata.json")
            if not os.path.isfile(metadata_path):
                skipped.append(f"{name}: 无 {metadata_path}")
                continue

            try:
                reader = _SHARED_READERS.get(dataset_dir)
                if reader is not None:
                    print(f"复用共享 reader: {name} ({len(reader)} 条记录)")
                else:
                    reader = DuplexSSTableReader(sstable_dir=dataset_dir, dataset_name=name)
                    _SHARED_READERS[dataset_dir] = reader
                n = len(reader)
                if n > 0:
                    prev = self._offsets[-1] if self._offsets else 0
                    self._offsets.append(prev + n)
                    self.readers.append((name, reader))
                    print(f"加载 {name}: {n} 条记录, dir={dataset_dir}")
                else:
                    print(f"跳过 {name}: 0 条记录")
                    skipped.append(f"{name}: reader 登记 0 条记录")
            except Exception as e:
                print(f"加载 {name} 失败: {e}")
                skipped.append(f"{name}: 加载失败 {e}")
                continue

        if not self.readers:
            raise RuntimeError(
                f"没有成功加载任何数据集，请检查 {data_dir} 目录结构。跳过明细：\n"
                + "\n".join(skipped)
            )
        logger.debug("[mem-probe] dataset init done: rss=%.1fMB, readers=%d, total=%d", _rss_mb(), len(self.readers), len(self))

    def __len__(self):
        return self._offsets[-1] if self._offsets else 0

    def __getitem__(self, idx):
        """读第 idx 条记录，返回 NQNA row + rollout 所需的 audio message。"""
        if idx < 0 or idx >= len(self):
            raise IndexError(f"index {idx} out of range [0, {len(self)})")

        reader, local_idx = self._locate(idx)
        before = _rss_mb()
        raw = reader[local_idx]
        if raw.get("raw_audio_waveform") is None:
            # 无音频流记录过滤：不 raise（一条空音频记录会打挂整个训练）。
            # 打 warning 后在同数据集内（先向后、再从头）找第一条有音频的
            # 记录顶替——len() 语义不变，代价是被过滤位置由有效样本重采样。
            print(
                f"[warn] duplex sample {idx}: 无音频流记录已过滤 "
                f"({reader.dataset_name} 行 {local_idx})",
                flush=True,
            )
            from itertools import chain
            for probe in chain(range(local_idx + 1, len(reader)), range(local_idx)):
                raw = reader[probe]
                if raw.get("raw_audio_waveform") is not None:
                    print(
                        f"[warn] duplex sample {idx}: 已由同数据集第 {probe} 条记录顶替",
                        flush=True,
                    )
                    break
            else:
                raise ValueError(
                    f"sample {idx}: 数据集 {reader.dataset_name} 全部记录均无音频流"
                )
        row = self.adapter.convert(raw, index=idx)
        out = self._to_rollout_row(row, idx)
        logger.debug("getitem idx=%d: rss %s→%sMB", idx, before, _rss_mb())
        return out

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
                f"sample {idx}: SSTable 记录没有 raw_audio waveform；双工 rollout 必须有用户音频流"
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
        reward_model.setdefault("ground_truth", _qa_ground_truth(row.get("qa") or []))
        row["reward_model"] = reward_model

        # 逐样本 sidecar：agent loop patch 会把它塞进 mm_processor_kwargs，
        # 最终由 DuplexStrategy 消费（系统提示词 / ref_audio / 视频帧 / 音频指纹
        # / chunk context prefill 的 prior turns）。
        row["duplex_meta"] = _build_duplex_meta(row, waveform, idx)
        # prior 三键已复制进 sidecar，从 row 移除（与 ref_audio 同理：音频载荷
        # 不再随 rollout.n 复制进 TransferQueue）。
        for key in ("context_msgs", "timeline", "ref_audio", *_PRIOR_SIDECAR_KEYS):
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

    def _locate(self, idx):
        """全局 idx → (reader, local_idx)。"""
        for i, (name, reader) in enumerate(self.readers):
            upper = self._offsets[i]
            lower = upper - len(reader)
            if lower <= idx < upper:
                return reader, idx - lower
        raise IndexError(idx)
