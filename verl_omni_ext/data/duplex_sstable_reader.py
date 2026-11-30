"""直接用 zlib + pickle 读 SSTable，不经 MbTableIterator 和 dataloader 管线。

manifest 懒加载版：init 只建 manifest（文件路径 + 期望计数），记录本体
在 getitem 时现场解压单文件、取目标记录、立即释放——稳态内存 O(manifest)，
单次访问瞬时 O(单文件)。计数真相以实际解析为准，metadata 虚标时警告并自愈。

不需要 torchdata / mindspore / mindspeed_mm / MbTableIterator。
只需要 _vendor/ 下的 modelbest_audio_dataset（供 pickle 反序列化用）。
"""
import io
import os
import sys
import json
import time
import zlib
import pickle
import logging
import base64
from typing import Any, Optional

import numpy as np

# 确保 _vendor 在 sys.path 上（必须在其他 vendor import 之前）
from . import vendor_bootstrap  # noqa: F401

from .duplex_nqna_adapter import _PRIOR_SIDECAR_KEYS  # noqa: E402 单源字段白名单

logger = logging.getLogger(__name__)


def _rss_mb() -> float:
    """当前进程 RSS，MB。只读探针，Linux。"""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0

def encode_frame_b64(frame):
    """把一帧编码成引擎接受的 base64 JPEG 字符串。"""
    if isinstance(frame, str):
        return frame                    # str 直通：流式产出的字符串原样透传
    if isinstance(frame, (bytes, bytearray)):
        return base64.b64encode(bytes(frame)).decode("ascii")
    from PIL import Image
    if not isinstance(frame, Image.Image):
        raise TypeError(f"unsupported video frame type: {type(frame).__name__}")
    buffer = io.BytesIO()
    frame.convert("RGB").save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")

def _unpickle_row(data: bytes, marker: bytes):
    """反序列化单行：跳过 DATABLK* header → pickle.loads。"""
    idx = data.find(marker, 0)
    if idx == -1:
        raise ValueError(f"行内没有 pickle marker")
    return pickle.loads(data[idx:])

def _iter_zlib_blocks(raw):
    """逐个解压数据 block，遇到未压缩的索引尾部停止；损坏数据显式报错。"""
    remaining = raw
    blocks = 0
    while remaining:
        # RFC 1950 header: deflate, supported window, and CMF/FLG checksum.
        is_zlib = (len(remaining) >= 2 and remaining[0] & 15 == 8
                   and remaining[0] >> 4 <= 7
                   and int.from_bytes(remaining[:2], "big") % 31 == 0)
        if not is_zlib:
            if not blocks:
                raise ValueError("SSTable does not start with a zlib data block")
            break  # SSTable index/metadata footer is not compressed.
        decoder = zlib.decompressobj()
        try:
            block = decoder.decompress(remaining)
        except zlib.error as exc:
            raise ValueError(f"Invalid SSTable compressed block {blocks}") from exc
        if not decoder.eof:
            raise ValueError(f"Truncated SSTable compressed block {blocks}")
        yield block
        blocks += 1
        remaining = decoder.unused_data


class DuplexSSTableReader:
    """manifest 懒加载读 SSTable：init 建 manifest，getitem 现场解压取单条。

    SSTable 格式：zlib 压缩的数据，解压后包含 DATABLK* header + pickle 记录。
    不走 MbTableIterator（可能 segfault），不走 build_audio_dataloader（需要 torchdata）。

    用法：
        reader = DuplexSSTableReader(
            sstable_dir="/opt/.../duplex_data_sample/20260625_9K_V1_3_casual_chat_zh/final",
            dataset_name="20260625_9K_V1_3_casual_chat_zh",
        )
        raw = reader[0]
    """

    def __init__(self, sstable_dir: str, dataset_name: str):
        self.sstable_dir = sstable_dir
        self.dataset_name = dataset_name
        self._manifest = []       # [(sstable_path, local_idx)]，init 期建立，不解压
        self._count = 0
        self._cached_path = None  # 单槽缓存：最后访问文件的记录列表
        self._cached_records = []
        self._init_reader(sstable_dir)

    def _init_reader(self, sstable_dir: str):
        """读 metadata.json → 建 manifest（文件路径 + 期望计数），不解压不反序列化。"""
        from .vendor_bootstrap import ensure_vendor_on_path
        ensure_vendor_on_path()

        metadata_path = os.path.join(sstable_dir, "metadata.json")
        if not os.path.isfile(metadata_path):
            raise FileNotFoundError(f"metadata.json 不存在: {metadata_path}")

        with open(metadata_path) as f:
            metadata = json.load(f)

        file_names = metadata.get("file_name_list", [])
        expected_counts = metadata.get("file_row_counts", [])

        if not file_names:
            raise ValueError(f"metadata.json 中没有 file_name_list: {metadata}")

        self._manifest = []
        for i, fname in enumerate(file_names):
            sstable_path = os.path.join(sstable_dir, fname)
            if not os.path.isfile(sstable_path):
                print(f"SSTable 文件不存在: {sstable_path}")
                continue

            expected = expected_counts[i] if i < len(expected_counts) else 0
            if expected <= 0:
                print(f"跳过 {fname}: 期望 0 条记录")
                continue

            # 方案 1（懒加载）：init 只登记 manifest，不读分片内容——读盘
            # 推迟到 getitem 首访。分片内容可达 GB 级，init 全读是训练启动
            # 阻塞的主因（229 文件 × ~3.3GB 顺序读）。
            self._manifest.append((sstable_path, expected))
            # print(f"登记 {fname}: 期望 {expected} 条记录")

        self._count = sum(expected for _, expected in self._manifest)
        # 前缀和：行→文件定位用（_locate 二分），prefix[i] = 前 i 个文件的行数和
        self._prefix = []
        acc = 0
        for _, expected in self._manifest:
            acc += expected
            self._prefix.append(acc)
        print(f"总共登记 {self._count} 条记录 from {sstable_dir}")
        logger.debug("[mem-probe] reader=%s done: rss=%.1fMB, records=%d", sstable_dir, _rss_mb(), self._count)

    def _read_sstable(self, sstable_path: str, max_rows: Optional[int] = None):
        """读单个 SSTable 文件：多成员 zlib 流，逐行解压 + 反序列化。

        SSTable 文件布局（yiguan_gy/part_1 实测）：
        - 磁盘文件 = N 个独立 zlib 成员顺序拼接，N = metadata.json file_row_counts[i]
        - 每个成员解压后 = DATABLK* header（~70B）+ 1 条 pickle FRAME（1 行记录）
        - zlib.decompress 只解第一个成员就停——这就是「期望 1000、实际 1」
          的根因：成员 2..N 从未被解压。修复：decompressobj 行循环，
          pos 推进过每行，吃干整个文件。

        pickle.load 后 bio.tell() 包含 pickle 自身的数据，但 SSTable 中 pickle 引用的
        外部 bytes 可能紧跟在 pickle 后面。所以读完后需要跳到下一个 pickle marker。
        """
        with open(sstable_path, "rb") as f:
            _t0 = time.perf_counter()
            raw = f.read()
            _t_read = time.perf_counter() - _t0

        marker = b"\x80\x05\x95"  # pickle protocol 5 FRAME opcode
        _t1 = time.perf_counter()
        records = self._read_rows_parallel(raw, marker, max_rows) if len(raw) >= 4 * 1024 * 1024 else self._read_rows_sequential(raw, marker, max_rows)
        _t_rows = time.perf_counter() - _t1

        del raw
        logger.debug(
            "read_sstable %s: rss=%sMB, f.read=%.2fs, rows=%.2fs, total=%.2fs",
            sstable_path, _rss_mb(), _t_read, _t_rows, time.perf_counter() - _t0,
        )
        return records

    def _read_rows_sequential(self, raw: bytes, marker: bytes, max_rows: Optional[int] = None) -> list:
        """顺序解析所有压缩 block，一个 block 也可包含多条 pickle 记录。"""
        records = []
        for block in _iter_zlib_blocks(raw):
            records.extend(self._read_pickle_block(block))
            if max_rows is not None and len(records) >= max_rows:
                return records[:max_rows]
        return records

    def _read_rows_parallel(self, raw: bytes, marker: bytes, max_rows: Optional[int] = None) -> list:
        """保留目标的 16 线程解码，按 block 顺序收集并展开所有记录。"""
        from concurrent.futures import ThreadPoolExecutor
        blocks = list(_iter_zlib_blocks(raw))
        records = []
        with ThreadPoolExecutor(max_workers=min(16, len(blocks) or 1)) as pool:
            for rows in pool.map(self._read_pickle_block, blocks):
                records.extend(rows)
        return records if max_rows is None else records[:max_rows]

    @staticmethod
    def _read_pickle_block(decompressed):
        """Decode one data block without retaining other decompressed blocks."""
        records = []
        marker = b"\x80\x05\x95"  # pickle protocol 5 FRAME opcode
        offset = 0

        while offset < len(decompressed):
            # 找下一个 pickle marker
            idx = decompressed.find(marker, offset)
            if idx == -1:
                break

            # 尝试 pickle.load
            bio = io.BytesIO(decompressed[idx:])
            try:
                obj = pickle.load(bio)
                consumed = bio.tell()

                if isinstance(obj, list):
                    records.extend([r for r in obj if r is not None])
                elif obj is not None:
                    records.append(obj)

                logger.debug("pickle.load offset=%d consumed=%d type=%s", idx, consumed, type(obj).__name__)
                # 移动到 pickle 消费完的位置
                offset = idx + consumed

            except Exception as e:
                # 可能不是真正的 pickle 起始位置（marker 碰巧出现在数据中）
                logger.debug("pickle.load candidate offset=%d failed: %s", idx, e)
                offset = idx + 3
                continue

        if not records:
            # fallback: 尝试直接 pickle.loads 整个解压数据（去掉 header）
            header_end = decompressed.find(marker)
            if header_end >= 0:
                try:
                    obj = pickle.loads(decompressed[header_end:])
                    if isinstance(obj, list):
                        records = [r for r in obj if r is not None]
                    elif obj is not None:
                        records = [obj]
                    logger.debug("fallback pickle.loads type=%s", type(obj).__name__)
                except Exception as e:
                    logger.debug("fallback pickle.loads failed: %s", e)

        return records

    def __len__(self):
        return self._count

    def __getitem__(self, idx: int) -> dict:
        """按前缀和定位分片；首次访问才解码，并校验 metadata 记录数。"""
        if not 0 <= idx < self._count:
            raise IndexError(f"index {idx} out of range [0, {self._count})")
        file_i, local_idx = self._locate(idx)
        sstable_path, expected = self._manifest[file_i]
        if sstable_path != self._cached_path:
            records = self._read_sstable(sstable_path)
            if len(records) != expected:
                raise ValueError(
                    f"SSTable row count mismatch: {sstable_path}: "
                    f"expected {expected}, read {len(records)}"
                )
            self._cached_records = records
            self._cached_path = sstable_path
        return self._extract_raw(self._cached_records[local_idx])

    def _locate(self, idx: int) -> tuple:
        """全局行号 idx → (文件下标 file_i, 行内下标 local_idx)，prefix-sum 二分。"""
        import bisect
        i = bisect.bisect_right(self._prefix, idx)
        i = max(0, min(i, len(self._manifest) - 1))
        local_idx = idx - (self._prefix[i - 1] if i > 0 else 0)
        return i, local_idx

    def _extract_raw(self, train_unit) -> dict:
        """从 TurnAwareDuplexTrainUnit 提取 raw 数据。

        行 schema 分支：
        - MMConvTurnTrainUnit（yiguan_gy/part_1 大数据集实测）：conversations 列表
          结构，走 _extract_raw_mmconv 专项映射；
        - TurnAwareDuplexTrainUnit（duplex_data_sample 样例）：raw_audio/ai_turns
          平铺字段。
        """
        if getattr(train_unit, "conversations", None) is not None:
            return self._extract_raw_mmconv(train_unit)

        # 1. 用户侧音频
        raw_audio_waveform = self._audio_to_waveform(
            getattr(train_unit, "raw_audio", None)
        )

        # 2. AI turns → dialogue 结构
        dialogue = []
        ai_turns = getattr(train_unit, "ai_turns", None) or []
        for turn in ai_turns:
            turn_audio = getattr(turn, "audio", None)
            dialogue.append({
                "role": "assistant",
                "text": getattr(turn, "text", "") or "",
                "audio": self._audio_to_waveform(turn_audio) if turn_audio is not None else None,
                "start_t": float(getattr(turn, "start", 0.0)),
                "end_t": float(getattr(turn, "end", 0.0)),
            })

        # 3. 视频帧（如果有）：流式逐帧，解码→编码→即弃；列表里只留 b64 字符串
        video_frames = []
        raw_frame = getattr(train_unit, "raw_frame", None)
        if raw_frame is not None:
            frames = getattr(raw_frame, "frame_list", raw_frame)
            if isinstance(frames, (list, tuple)):
                for f in frames:
                    if f is None:
                        continue
                    img = self._to_pil(f)
                    video_frames.append(encode_frame_b64(img))

        # 4. 参考音色
        ref_audio = self._audio_to_waveform(
            getattr(train_unit, "ref_audio", None)
        ) if getattr(train_unit, "ref_audio", None) is not None else None

        # 5. 元数据
        duration = float(getattr(train_unit, "duration", 0.0) or 0.0)
        sys_prompt = getattr(train_unit, "sys_prompt_text", "") or ""

        logger.debug(
            "extract: video_frames=%d (has_video=%s), duration=%s, ai_turns=%d, "
            "raw_audio=%s, ref_audio=%s, has_video=%s, is_truncated=%s",
            len(video_frames), getattr(train_unit, "has_video", False),
            duration, len(dialogue),
            "有" if raw_audio_waveform is not None else "无",
            "有" if ref_audio is not None else "无",
            getattr(train_unit, "has_video", False),
            getattr(train_unit, "is_truncated", False),
        )

        result = {
            "raw_audio_waveform": raw_audio_waveform,
            "dialogue": dialogue,
            "video_frames": video_frames,
            "video_fps": float(getattr(train_unit, "raw_video_fps", 1.0) or 1.0),
            "sys_prompt": sys_prompt,
            "ref_audio": ref_audio,
            "duration": duration,
            "start_time": float(getattr(train_unit, "start_time", 0.0) or 0.0),
            "end_time": float(getattr(train_unit, "end_time", 0.0) or 0.0),
            "has_video": bool(getattr(train_unit, "has_video", False)),
            "has_audio": bool(getattr(train_unit, "has_audio", False)),
            "video_path": getattr(train_unit, "video_path", "") or "",
            "is_truncated": bool(getattr(train_unit, "is_truncated", False)),
        }
        self._forward_prior_fields(train_unit, result)
        return result

    @staticmethod
    def _forward_prior_fields(train_unit, result: dict) -> None:
        """把记录上的 chunk context prefill 字段原样透传（有才加）。

        ``prior_turns``（穿插历史，音频整段）/ ``prior_text_chunks``（上一轮
        输出文本）/ ``prior_unit_state_wrap``（bool）——由
        ``DuplexNQNADataset._build_duplex_meta`` 校验后塞进 ``duplex_meta``
        sidecar，最终由 ``DuplexStrategy.preprocess_input`` 归一化并锁
        prior-unit 预算。本层是三层透传的第一层（train unit → raw dict），
        只转发不校验。
        """
        for key in _PRIOR_SIDECAR_KEYS:
            value = getattr(train_unit, key, None)
            if value is not None:
                result[key] = value

    def _extract_raw_mmconv(self, train_unit) -> dict:
        """从 MMConvTurnTrainUnit 提取 raw 数据（输出 schema 与 _extract_raw 对齐）。

        yiguan_gy/part_1 大数据集的行是 MMConvTurnTrainUnit：
            conversations: List[MMConvChatItem(role, start, end, content)]
            duration: float
        MMConvChatItem.content 项是混合类型：pydantic 对象（TextContent /
        FrameContent）与裸 dict（{"type": "audio", "audio_buffer": bytes}）并存，
        统一按 isinstance(item, dict) 分支判断。

        角色映射：
        - system → sys_prompt 文本
        - user   → 指令文本并入 sys_prompt；音频解码为 raw_audio_waveform
        - assistant → dialogue 轮（text / audio / start_t / end_t）
        FrameContent → video_frames (b64) + video_fps
        """
        conversations = getattr(train_unit, "conversations", None) or []
        duration = float(getattr(train_unit, "duration", 0.0) or 0.0)

        dialogue = []
        user_audio_parts = []
        sys_prompt_parts = []
        video_frames = []
        video_fps = 1.0

        for conv in conversations:
            role = getattr(conv, "role", None)
            start = float(getattr(conv, "start", 0.0) or 0.0)
            end = float(getattr(conv, "end", 0.0) or 0.0)
            content = getattr(conv, "content", None) or []

            text_parts = []
            turn_audio = None

            for item in content:
                is_dict = isinstance(item, dict)
                itype = item.get("type") if is_dict else getattr(item, "type", None)

                if itype in ("text", "text_with_time"):
                    t = item.get("text") if is_dict else getattr(item, "text", "")
                    text_parts.append(t or "")

                elif itype == "audio":
                    buf = item.get("audio_buffer") if is_dict else getattr(item, "audio_buffer", None)
                    w = self._audio_to_waveform_raw(buf)
                    if w is None:
                        continue
                    if role == "user":
                        user_audio_parts.append(w)
                    else:
                        turn_audio = w

                elif itype == "frame_list":
                    frames = item.get("frame_list") if is_dict else getattr(item, "frame_list", None)
                    fps = item.get("fps", 1.0) if is_dict else getattr(item, "fps", 1.0)
                    if fps:
                        video_fps = float(fps)
                    for f in (frames or []):
                        if f is None:
                            continue
                        img = self._to_pil(f)
                        video_frames.append(encode_frame_b64(img))

            if role == "assistant":
                dialogue.append({
                    "role": "assistant",
                    "text": "".join(text_parts),
                    "audio": turn_audio,
                    "start_t": start,
                    "end_t": end,
                })
            elif role == "system":
                sys_prompt_parts.append("".join(text_parts))
            elif role == "user" and text_parts:
                # MMConv 数据用户指令文本无独立 system 轮承载，并入 sys_prompt
                sys_prompt_parts.append("".join(text_parts))

        raw_audio_waveform = (
            np.concatenate(user_audio_parts) if user_audio_parts else None
        )
        has_video = len(video_frames) > 0
        sys_prompt = " ".join(sys_prompt_parts)

        logger.debug(
            "extract mmconv: video_frames=%d (has_video=%s), duration=%s, ai_turns=%d, "
            "raw_audio=%s, ref_audio=无, has_video=%s, is_truncated=False",
            len(video_frames), has_video,
            duration, len(dialogue),
            "有" if raw_audio_waveform is not None else "无",
            has_video,
        )

        result = {
            "raw_audio_waveform": raw_audio_waveform,
            "dialogue": dialogue,
            "video_frames": video_frames,
            "video_fps": video_fps,
            "sys_prompt": sys_prompt,
            "ref_audio": None,
            "duration": duration,
            "start_time": 0.0,
            "end_time": duration,
            "has_video": has_video,
            "has_audio": raw_audio_waveform is not None,
            "video_path": "",
            "is_truncated": False,
        }
        # MMConv 记录同样可能携带 chunk context prefill 字段，与 _extract_raw
        # 同口径透传（见 _forward_prior_fields）。
        self._forward_prior_fields(train_unit, result)
        return result

    @staticmethod
    def _audio_to_waveform_raw(buffer) -> Optional[np.ndarray]:
        """把裸 audio buffer (bytes / AudioSegment) 解码成 float32 16kHz waveform。

        MMConvTurnTrainUnit 的 audio content 是裸 dict（audio_buffer 键），
        与 AudioContent 对象不同——这里直接接 buffer。
        """
        if buffer is None:
            return None

        try:
            from pydub import AudioSegment
        except ImportError:
            raise ImportError("需要 pydub 来解码音频: pip install pydub")

        if isinstance(buffer, bytes):
            segment = AudioSegment.from_file(io.BytesIO(buffer))
        elif isinstance(buffer, AudioSegment):
            segment = buffer
        else:
            raise ValueError(f"Unsupported audio buffer type: {type(buffer)}")

        segment = segment.set_frame_rate(16000).set_channels(1)
        samples = np.array(segment.get_array_of_samples(), dtype=np.float32)
        if len(samples) == 0:
            return None
        samples /= 32768.0
        return np.ascontiguousarray(samples, dtype=np.float32)

    @staticmethod
    def _audio_to_waveform(audio_content) -> Optional[np.ndarray]:
        """把 AudioContent (bytes/pydub.AudioSegment) 转 float32 16kHz waveform。"""
        if audio_content is None:
            return None

        buffer = getattr(audio_content, "audio_buffer", None)
        if buffer is None:
            return None

        try:
            from pydub import AudioSegment
        except ImportError:
            print("需要 pydub 来解码音频: pip install pydub")
            raise

        if isinstance(buffer, bytes):
            segment = AudioSegment.from_file(io.BytesIO(buffer))
        elif isinstance(buffer, AudioSegment):
            segment = buffer
        else:
            raise ValueError(f"Unsupported audio buffer type: {type(buffer)}")

        segment = segment.set_frame_rate(16000).set_channels(1)
        samples = np.array(segment.get_array_of_samples(), dtype=np.float32)
        if len(samples) == 0:
            return None
        samples /= 32768.0
        return np.ascontiguousarray(samples, dtype=np.float32)

    @staticmethod
    def _to_pil(frame):
        """把一帧转成 PIL.Image.RGB。

        帧可能是裸 PIL/ndarray，也可能是 v3 packer 的帧字典
        ``{"frame": <base64|bytes|PIL>, "real_timestamps": ..., ...}``；解包语义与
        vendor ``visualization_utils._decode_frame`` 保持一致。
        """
        from PIL import Image
        if isinstance(frame, dict):
            for key in ("frame", "image", "image_bytes"):
                if frame.get(key) is not None:
                    frame = frame[key]
                    break
            else:
                raise ValueError(f"frame dict has no image payload: keys={list(frame)}")
        if isinstance(frame, Image.Image):
            return frame.convert("RGB")
        if isinstance(frame, np.ndarray):
            return Image.fromarray(frame).convert("RGB")
        if isinstance(frame, (bytes, bytearray)):
            return Image.open(io.BytesIO(bytes(frame))).convert("RGB")
        if isinstance(frame, str):
            payload = frame.split(",", 1)[1] if frame.startswith("data:") else frame
            return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
        raise ValueError(f"Unsupported frame type: {type(frame)}")
