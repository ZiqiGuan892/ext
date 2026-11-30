"""检查 DuplexNQNADataset 的输出格式是否正确。

运行方式：
    python -m verl_omni_ext.data.check_duplex_nqna \\
        --data-dir /opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/duplex_data_sample \\
        --index 0

或本地测试（不读 SSTable，只检查 adapter 格式）：
    python -m verl_omni_ext.data.check_duplex_nqna --self-test
"""
import argparse
import os
import sys
import logging

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def check_data(data_dir: str, index: int = 0):
    """读一条数据并检查格式。"""
    from verl_omni_ext.data.duplex_sstable_reader import DuplexSSTableReader
    from verl_omni_ext.data.duplex_nqna_adapter import DuplexNQNAAdapter
    from verl_omni_ext.data.duplex_nqna_dataset import DuplexNQNADataset

    logger.info(f"=== 数据目录: {data_dir} ===")

    # 构造 config
    config = {
        "train_files": data_dir,
        "nqna_fps": 1,
        "nqna_chunk_sec": 1.0,
        "nqna_context_ratio": 0.4,
    }

    try:
        dataset = DuplexNQNADataset(config)
    except Exception as e:
        logger.error(f"❌ 创建 DuplexNQNADataset 失败: {e}")
        import traceback
        traceback.print_exc()
        return None

    logger.info(f"总记录数: {len(dataset)}")
    if len(dataset) == 0:
        logger.error("❌ 数据集为空")
        return None

    if index >= len(dataset):
        index = 0
        logger.warning(f"index {index} 超出范围，使用 0")

    logger.info(f"\n--- 读取第 {index} 条记录 ---")
    try:
        row_dict = dataset[index]
    except Exception as e:
        logger.error(f"❌ 读取第 {index} 条记录失败: {e}")
        import traceback
        traceback.print_exc()
        return None

    # 打印 raw 数据摘要
    _print_row_dict_summary(row_dict)

    # 格式校验
    errors = _validate_format(row_dict)

    if errors:
        logger.info(f"\n❌ {len(errors)} 个格式错误:")
        for e in errors:
            logger.info(f"   - {e}")
    else:
        logger.info(f"\n✅ 所有格式校验通过")

    # vllm-omni 对接检查
    _check_vllm_omni_compat(row_dict)

    return row_dict


def _print_row_dict_summary(row_dict):
    """打印 row_dict 的摘要信息。"""
    logger.info(f"\n--- row_dict 摘要 ---")
    logger.info(f"  raw_prompt: {len(row_dict['raw_prompt'])} messages")
    if row_dict["raw_prompt"]:
        role = row_dict["raw_prompt"][0].get("role", "?")
        content = row_dict["raw_prompt"][0].get("content", "")
        logger.info(f"    [0] role={role}, content={content[:80]}...")

    logger.info(f"  context_msgs: {len(row_dict['context_msgs'])} chunks")
    for i, msg in enumerate(row_dict["context_msgs"][:3]):
        kind = msg.get("kind", "?")
        start_t = msg.get("start_t", "?")
        end_t = msg.get("end_t", "?")
        logger.info(f"    [{i}] kind={kind}, start_t={start_t}, end_t={end_t}")
        if kind == "audio":
            audio = msg.get("audio", [])
            if audio:
                unit = audio[0]
                logger.info(f"        audio units: {len(audio)}, shape={unit.shape}, dtype={unit.dtype}")
                logger.info(f"        range=[{unit.min():.4f}, {unit.max():.4f}]")
            video_frames = msg.get("video_frames", [])
            logger.info(f"        video_frames: {len(video_frames)}")
            reply = msg.get("reply", None)
            logger.info(f"        reply: {reply[:40] if reply else 'None'}")

    logger.info(f"  timeline: {len(row_dict['timeline'])} events")
    for i, event in enumerate(row_dict["timeline"][:5]):
        t = event.get("t", "?")
        kind = event.get("kind", "?")
        line = f"    [{i}] t={t:.2f}, kind={kind}"
        if kind == "audio":
            data = event.get("data", [])
            if data:
                line += f", units={len(data)}, shape={data[0].shape}, dtype={data[0].dtype}"
            else:
                line += ", data=[]"
        logger.info(line)

    logger.info(f"  qa: {len(row_dict['qa'])} ground truth items")
    for i, q in enumerate(row_dict["qa"][:3]):
        qid = q.get("question_id", "?")
        answer = q.get("answer", "")
        span = q.get("span", {})
        logger.info(f"    [{i}] question_id={qid}, answer={answer[:40]}")
        logger.info(f"        span={span}")

    ref_audio = row_dict.get("ref_audio")
    if ref_audio is not None:
        logger.info(f"  ref_audio: shape={ref_audio.shape}, dtype={ref_audio.dtype}")
        logger.info(f"    range=[{ref_audio.min():.4f}, {ref_audio.max():.4f}]")
    else:
        logger.info(f"  ref_audio: None")

    extra = row_dict.get("extra_info", {})
    logger.info(f"  extra_info: duration={extra.get('duration')}, "
                f"context_end_t={extra.get('context_end_t')}, "
                f"is_truncated={extra.get('is_truncated')}")

    prior_turns = row_dict.get("prior_turns")
    if prior_turns is not None:
        logger.info(f"  prior_turns: {len(prior_turns)} turns（chunk context prefill）")
    prior_text_chunks = row_dict.get("prior_text_chunks")
    if prior_text_chunks is not None:
        logger.info(f"  prior_text_chunks: {len(prior_text_chunks)} chunks（chunk context prefill）")
    prior_unit_state_wrap = row_dict.get("prior_unit_state_wrap")
    if prior_unit_state_wrap is not None:
        logger.info(f"  prior_unit_state_wrap: {prior_unit_state_wrap}")


def _validate_format(row_dict):
    """校验 row_dict 的格式，返回错误列表。"""
    errors = []

    # 1. raw_prompt
    if not row_dict.get("raw_prompt"):
        errors.append("raw_prompt 为空")
    elif row_dict["raw_prompt"][0].get("role") != "system":
        errors.append(f"raw_prompt[0].role 应为 'system'，实际为 '{row_dict['raw_prompt'][0].get('role')}'")

    # 2. context_msgs 的 audio 格式
    for i, msg in enumerate(row_dict.get("context_msgs", [])):
        if msg.get("kind") == "audio":
            audio = msg.get("audio")
            if not isinstance(audio, list) or not audio:
                errors.append(f"context_msgs[{i}] audio 不是 list 或为空")
                continue
            unit = audio[0]
            if not isinstance(unit, np.ndarray):
                errors.append(f"context_msgs[{i}] audio[0] 不是 np.ndarray (实际 {type(unit).__name__})")
            elif unit.dtype != np.float32:
                errors.append(f"context_msgs[{i}] audio[0] dtype={unit.dtype}，应为 float32")
            elif unit.ndim != 1:
                errors.append(f"context_msgs[{i}] audio[0] ndim={unit.ndim}，应为 1")
            elif unit.shape[0] != 16000:
                errors.append(f"context_msgs[{i}] audio[0] shape={unit.shape}，应为 (16000,)")

    # 3. timeline 事件
    for i, event in enumerate(row_dict.get("timeline", [])):
        if "t" not in event:
            errors.append(f"timeline[{i}] 缺少 't' 字段")
        if "kind" not in event:
            errors.append(f"timeline[{i}] 缺少 'kind' 字段")
            continue
        if event["kind"] == "audio":
            data = event.get("data")
            if not isinstance(data, list) or not data:
                errors.append(f"timeline[{i}] audio data 不是 list 或为空")
            else:
                unit = data[0]
                if not isinstance(unit, np.ndarray) or unit.dtype != np.float32:
                    errors.append(f"timeline[{i}] audio data[0] 不是 float32 np.ndarray")
                elif unit.shape[0] != 16000:
                    errors.append(f"timeline[{i}] audio data[0] shape={unit.shape}，应为 (16000,)")

    # 4. qa
    for i, q in enumerate(row_dict.get("qa", [])):
        for key in ("question_id", "answer", "span"):
            if key not in q:
                errors.append(f"qa[{i}] 缺少 '{key}'")

    # 5. chunk context prefill 字段（可选，透传进 duplex_meta；内容语义由
    #    rollout prior_units 归一化层把关，这里只查容器结构）
    prior_turns = row_dict.get("prior_turns")
    if prior_turns is not None and (
        not isinstance(prior_turns, list) or any(not isinstance(t, dict) for t in prior_turns)
    ):
        errors.append("prior_turns 必须是 list[dict]（每 turn {role, audio?, text?, ...}）")
    prior_text_chunks = row_dict.get("prior_text_chunks")
    if prior_text_chunks is not None and not isinstance(prior_text_chunks, list):
        errors.append("prior_text_chunks 必须是 list（list[list[str]]）")
    prior_unit_state_wrap = row_dict.get("prior_unit_state_wrap")
    if prior_unit_state_wrap is not None and not isinstance(prior_unit_state_wrap, bool):
        errors.append("prior_unit_state_wrap 必须是 bool")

    return errors


def _check_vllm_omni_compat(row_dict):
    """检查与 vllm-omni 的 _normalize_utterance / _unitize_waveform 的对接。"""
    logger.info(f"\n--- vllm-omni 对接检查 ---")

    timeline = row_dict.get("timeline", [])
    if not timeline:
        logger.info("  ⚠ timeline 为空，跳过")
        return

    # 找第一个 audio 事件
    audio_event = None
    for event in timeline:
        if event.get("kind") == "audio" and event.get("data"):
            audio_event = event
            break

    if audio_event is None:
        logger.info("  ⚠ 没找到 audio 事件")
        return

    audio_unit = audio_event["data"][0]

    # 模拟 _normalize_utterance 的 dict 分支
    logger.info(f"  audio_unit: dtype={audio_unit.dtype}, shape={audio_unit.shape}")
    logger.info(f"  range=[{audio_unit.min():.4f}, {audio_unit.max():.4f}]")

    item = {"array": audio_unit, "sample_rate": 16000}

    # _normalize_utterance 检查
    checks = []
    checks.append(("dtype=float32", audio_unit.dtype == np.float32))
    checks.append(("ndim=1 (mono)", audio_unit.ndim == 1))
    checks.append(("sample_rate=16000", item["sample_rate"] == 16000))
    checks.append(("值域在[-1,1]", -1.0 <= audio_unit.min() and audio_unit.max() <= 1.0))

    # _unitize_waveform 检查
    sr = 16000
    unit_samples = sr  # 16000
    checks.append(("shape=(16000,) 即 1s unit", audio_unit.shape[0] == unit_samples))
    # 检查是否整除（不需要补零）
    n_units = len(audio_event["data"])
    for j, unit in enumerate(audio_event["data"]):
        if unit.shape[0] != unit_samples:
            checks.append((f"unit[{j}] shape={unit.shape}，应为 (16000,)", False))

    all_pass = True
    for name, ok in checks:
        status = "✓" if ok else "✗"
        if not ok:
            all_pass = False
        logger.info(f"  {status} {name}")

    if all_pass:
        logger.info(f"  ✅ vllm-omni 对接检查通过（_normalize_utterance + _unitize_waveform）")
    else:
        logger.info(f"  ❌ vllm-omni 对接检查失败")


def self_test():
    """不读 SSTable，只测试 adapter 格式。"""
    from verl_omni_ext.data.duplex_nqna_adapter import DuplexNQNAAdapter

    logger.info("=== Self Test: DuplexNQNAAdapter ===")

    # 构造模拟 raw 数据
    sr = 16000
    duration = 10.0  # 10 秒
    raw = {
        "raw_audio_waveform": np.random.uniform(-0.5, 0.5, int(duration * sr)).astype(np.float32),
        "dialogue": [
            {"role": "assistant", "text": "你好，有什么可以帮你的吗？", "audio": None,
             "start_t": 2.0, "end_t": 5.0},
            {"role": "assistant", "text": "桌子上有3个杯子。", "audio": None,
             "start_t": 7.0, "end_t": 9.0},
        ],
        "video_frames": [],
        "video_fps": 1.0,
        "sys_prompt": "你是一个智能助手。",
        "ref_audio": np.random.uniform(-0.3, 0.3, sr).astype(np.float32),  # 1 秒参考音色
        "duration": duration,
        "start_time": 0.0,
        "end_time": duration,
        "has_video": False,
        "has_audio": True,
        "video_path": "",
        "is_truncated": False,
    }

    adapter = DuplexNQNAAdapter(context_ratio=0.4, chunk_sec=1.0, fps=1.0, sample_rate=sr)
    row_dict = adapter.convert(raw, index=0)

    _print_row_dict_summary(row_dict)
    errors = _validate_format(row_dict)

    if errors:
        logger.info(f"\n❌ {len(errors)} 个格式错误:")
        for e in errors:
            logger.info(f"   - {e}")
    else:
        logger.info(f"\n✅ Self Test 所有格式校验通过")

    _check_vllm_omni_compat(row_dict)
    return row_dict


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="检查 DuplexNQNADataset 输出格式")
    ap.add_argument("--data-dir", default=None,
                    help="SSTable 数据目录（如 /opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/duplex_data_sample）")
    ap.add_argument("--index", type=int, default=0, help="读取第几条记录")
    ap.add_argument("--self-test", action="store_true", help="不读 SSTable，只用模拟数据测试 adapter 格式")
    args = ap.parse_args()

    if args.self_test:
        self_test()
    elif args.data_dir:
        check_data(args.data_dir, args.index)
    else:
        ap.print_help()
