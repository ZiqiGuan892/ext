# 双工训练启动说明

`run_duplex_audio_train.sh` 从已有 Ray 集群的主节点提交训练。先进入脚本所在目录，确认训练环境能导入 `vllm_omni`，各节点能读取模型和数据。默认使用单节点 16 张 NPU，训练 1 步，关闭数据打乱。

## 选择入口

以下三条命令任选一条执行。

| 启动命令 | 默认训练集 / 验证集 | 奖励 |
|---|---|---|
| `bash run_duplex_audio_train.sh --mode=b800` | `train.jsonl` / `valid.jsonl` | b02 HTTP 评分 |
| `bash run_duplex_audio_train.sh --mode=prefill` | `train_prefill.jsonl` / `valid_prefill.jsonl` | b02 HTTP 评分 |
| `bash run_duplex_audio_train.sh --mode=stream_forward` | 训练和验证默认都读 `/opt/huawei/dataset/ccb_data/data/omni/duplex_aqa` | `stream_reward`，默认规则评分 `verifier` |

省略 `--mode` 时默认使用 `b800`。前两个入口共用 `Scheme01B800Dataset`，默认数据目录为 `/opt/huawei/dataset/workspace_lyj_guiyang/0328/huanyu_rl_share_20261117`。Dataset 根据每条样本的 `case.prior_turn_spans` 判断是否使用历史预填。可用 `SCHEME01_TRAIN_FILE` 和 `SCHEME01_VAL_FILE` 替换两份 JSONL。流式入口用 `DUPLEX_DATA_DIR` 和 `DUPLEX_VAL_DIR` 指定数据目录；若设 `STREAMING_REWARD_SCORER=llm`，默认额外需要 1 个奖励模型节点。

## 常用参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `NNODES` / `NPUS_PER_NODE` | `1` / `16` | Actor 与 rollout 使用的节点数 / 每节点 NPU 数 |
| `TRAIN_BATCH_SIZE` / `PPO_MINI_BATCH_SIZE` | `8` / 跟随前者 | 每个训练批次 / 每个 PPO 小批次的 prompt 数 |
| `ROLLOUT_N` / `ROLLOUT_TP` / `ROLLOUT_MAX_NUM_SEQS` | `8` / `4` / `8` | 每个 prompt 的采样条数 / rollout 张量并行度 / 每个引擎的并发序列上限 |
| `TOTAL_TRAINING_STEPS` / `TOTAL_EPOCHS` | `1` / `3` | 总更新步数上限 / 训练轮数。步数设为 `-1` 时按轮数运行 |
| `VAL_BEFORE_TRAIN` / `TEST_FREQ` / `SAVE_FREQ` | `false` / `5` / `25` | 训练前是否验证 / 验证间隔步数 / 保存间隔步数 |
| `MODEL_PATH` | `/opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/omni/sft_1021_stage1/2000` | 初始模型权重目录 |

环境变量写在 `bash` 前，Hydra 覆盖项写在命令末尾，例如 `data.shuffle=true`。指定 Ray 地址用 `--ray-address=<主节点IP>:<端口>`，默认自动连接。

## 示例与输出

```bash
# 只打印最终配置，检查数据路径和参数
bash run_duplex_audio_train.sh --mode=prefill --dry-run

# 4 节点 × 16 卡，GBS 32，训练 75 步；先验证一次，之后每 5 步验证
NNODES=4 TRAIN_BATCH_SIZE=32 TOTAL_TRAINING_STEPS=75 VAL_BEFORE_TRAIN=true \
  bash run_duplex_audio_train.sh --mode=prefill
```

训练日志默认在 `$PROJECT_ROOT/runs/huanyu_<时间>_<PID>/console.log`，同目录的 `rollout_dump/` 和 `validation_dump/` 保存训练和验证生成结果。Checkpoint 默认保存在 `$PROJECT_ROOT/checkpoints/$EXPERIMENT_NAME`，可用 `DEFAULT_LOCAL_DIR` 覆盖。
