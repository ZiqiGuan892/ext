# Checklist Dataset 输入约定

适用于 `checklist_views_210.jsonl` 和 `ChecklistOmniDataset`。七种视图共用原始录音时钟，末格截止于时间线终点。音频切片和多模态合并的粒度由 Dataset 的 `unit_ms` 控制，默认 960 ms，也支持 320 ms。视频窗口在这两种模式下都是 960 ms。

```python
from verl_omni_ext.data.checklist_dataset import ChecklistOmniDataset, make_checklist_dataloader

ds = ChecklistOmniDataset("checklist_views_210.jsonl", view="video_audio_text", unit_ms=320)
sample = next(iter(make_checklist_dataloader(ds)))[0]
```

210 行原始视图 JSONL 可以直接切换粒度。已存好 unit 的旧清单按原来的时钟和文本分配读取。设置 `decode_media=True, media_root=...` 后，Dataset 才读取 WAV 和视频文件。

## 文本

用户侧消息由 `from=user` 标识，段内的 `speaker=user` 表示目标用户，`speaker=peer` 表示旁人。当前含文本视图把两者都作为可见转写，并在每个片段保留 `speaker`。prefill 确定目标话语开始位置时，只用覆盖目标时间的 `speaker=user` 段。复现只读目标用户的基线时，过滤每个 unit 的 `text` 片段，也要覆盖 `prior_units` 和 `live_units`。评分字段 `cut.user_text` 属于标签。

每段完整转写只出现在与它重叠的最后一个 unit，下标为 `(end_ms - 1) // unit_ms`。例如 [120, 960) ms 的一句话在 320 ms 模式下全部出现在 unit 2，在 960 ms 模式下全部出现在 unit 0。两个 segment 同在一格结束时，`unit["text"]` 保留两个独立条目。片段的时间戳仍覆盖原段，起点可以早于所在 unit。

显式设置 text availability 时，只保留完整落在可见区间内的字符。权重沿用汉字 0.22、ASCII 字母和数字 0.33、其余字符 0.10，仅用于可见性判断。可见文本仍在原段结束的 unit 提交。历史助手回复单独写入 `prior_units[].out_text`，只取切点前已说完的内容，放在该内容覆盖的最后一格。

## 音频与验证 2

当前交付默认按原始 WAV 的录音时钟读取整格；标注间隙中可能有旁人或环境声。原始视图支持 Dataset 参数 `availability={hashid: {"audio": [[start_ms, end_ms], ...]}}`；新版转换器不提供 `--availability`。参数里的区间使用原始录音的毫秒。传空列表会屏蔽该录音的所有音频。

参考实验使用 user 段掩膜时，取原始 `from=user` 消息中 `speaker=user` 段的时间并集，和每格求交。按 960 ms 统计，30 条原始录音中有 944/1362 格与任何 user 段都没有正长度交集。区间掩膜只能隔离时间，用户与旁人同时说话的混音仍来自原轨。

Dataset 返回带 `first_sample`、`sample_rate` 的 PCM 片段。若引擎要求每格呈现完整静音网格，适配层要建整格零数组，按原采样位置放回各片段。源采样率为 R 时，[a,b) ms 对应样本区间 [ceil(aR/1000), ceil(bR/1000))；片段在格内的起点是 `first_sample - ceil(unit.start_ms * R / 1000)`。多个片段之间保留零值间隙，完全没有交集的音频格为全零。与参考脚本做逐样本比较时还须核对两端的取整、尾格补齐和重采样顺序。清单只含原始消息与段时间；未来如果固化区间，可只存每条录音的原始时间并集，仍在 Dataset 中构造 unit。

## 空 unit 与 rollout

Dataset 使用完整时间线，观测是稀疏的。即使三种输入都缺失，unit 也保留原 `index/start_ms/end_ms`。历史格还可能有 `out_text`。空观测表示没有这格的输入载荷，模型的 listen/speak 决策不能由此推断。

接入时按下列约定处理：

- 无音频视图（例如 text 或 video_text）采用稀疏输入。没有观测的时间点可以跳过本次媒体提交，同时保留原始时钟、历史输出及评分位置。仅有 video 的格是有效观测。
- 需要逐格 listen/speak 决策的引擎必须能推进没有新观测的时钟，或者提供等价协议。简单跳过模型步骤会改变动作机会和时延。没有相应能力时应将该对比标为不支持。
- 包含音频且要复现段外真静音的参考实验时，采用上一节的音频网格语义。将同样的零音频注入 text-only 或 video-only 格会改变视图。
- 当前仓库的普通双工 rollout 以 waveform 驱动；以上是 Checklist 消费端的约定。Dataset/DataLoader 可读取某个视图，并不能证明引擎能执行该视图。

## 视频与采样率

有视频输入时，每个 960 ms 窗口在允许区间内按 PTS 取最后一帧，输出源分辨率 RGB24 数组 (H, W, 3)。窗口内没有帧则视频字段为空缺。320 ms 模式下，前三格的音频分别覆盖 [0, 320)、[320, 640)、[640, 960) ms，整个 [0, 960) ms 的视频结果放在 unit 2。后续完整视频窗口放在 unit 5、8 等格。录音若止于 1500 ms，第二个视频窗口 [960, 1500) 的尾帧放在最后的 unit 4。该格即使只覆盖 [1280, 1500)，也可以携带这个窗口中更早出现的帧。

320 ms 格按 `audio`、`video`、`text` 的顺序返回有观测的字段。Dataset 提供媒体片段、帧和文本，实际占用多少模型 token 由编码器决定。

对齐 demo 时，应在同一边界使用同一取帧时刻和 `max_side=640` 规则，并在引擎侧按实际提交帧的尺寸和实际视觉网格核对 embedding 行数。448×252 帧在仅限长边 640 且不放大的规则下可直接提交。勿把单例的视觉 token 数当作固定预算。

WAV 解码为单声道 float32 PCM，保留文件采样率，具体值见每个片段的 `sample_rate`。Dataset 不保证 16 kHz。如果引擎只收 16 kHz，调用方在提交前验证或显式重采样。仓库的媒体用例使用 11025 Hz WAV 来验证样本偏移和取值。
