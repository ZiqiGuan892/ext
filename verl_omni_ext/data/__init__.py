"""双工 Omni RL Dataloader 模块。

模块结构：
  _vendor/                          — XY-Train 移植的 SDK（modelbest_audio_dataset 等）
  vendor_bootstrap.py               — 把 _vendor 插入 sys.path + ks3 stub
  duplex_sstable_reader.py           — 读 SSTable → TurnAwareDuplexTrainUnit raw 数据
  duplex_nqna_adapter.py             — raw → NQNA 格式转换（context/timeline/qa）
  duplex_nqna_dataset.py             — Dataset 类，整合 reader + adapter
  check_duplex_nqna.py               — 格式检查脚本

使用方式：
    from verl_omni_ext.data.duplex_nqna_dataset import DuplexNQNADataset

    dataset = DuplexNQNADataset({
        "train_files": "/opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/duplex_data_sample",
        "nqna_fps": 1,
        "nqna_chunk_sec": 1.0,
        "nqna_context_ratio": 0.4,
    })
    row_dict = dataset[0]

检查方式：
    python -m verl_omni_ext.data.check_duplex_nqna --self-test
    python -m verl_omni_ext.data.check_duplex_nqna \\
        --data-dir /opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/duplex_data_sample \\
        --index 0
"""
