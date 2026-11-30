"""DumpTrainUnitPackerV3：跑完真 CustomAudioPackerV3 → 拿到 conversations 后，
把 train_unit + conversations 一起 yield 给 export 主循环。

设计：
- 继承 CustomAudioPackerV3，重用其 `_process_and_yield`（内部 dispatch 到
  TRAIN_UNIT_PROCESSORS[type(tu)]）。所有 audio train_unit 类型（MMConvTurnTrainUnit /
  TurnAwareDuplexTrainUnit / SK*TrainUnit / …）在这里统一变成 conversations。
- yield 一个 payload list 给上层，含两个核心字段：
    * `train_unit`           — 上层负责序列化到 sstable
    * `packed`               — packer 输出 `(convs, sample_idx)` tuple，可直接喂
                               `itembuilder.build_item(packed, ds_name)` 拿
                               真实 input_ids 长度
  以及 trace info（usage / dataset_name / iterator_name / sample_idx 等）。
"""

from __future__ import annotations

from typing import Any, Generator, Iterator, Optional

from modelbest_audio_dataset.core.dataloader import UDDWrap
from modelbest_audio_dataset.modelbest_sdk_toolkits import DetailedDoc

# 真 packer：复用其所有 _process_and_yield / handle_convs / merger 等逻辑
from multimodal_common.dataset.audio.mb_audio_dataset_v3.packer import (
    CustomAudioPackerV3,
)


class DumpTrainUnitPackerV3(CustomAudioPackerV3):
    """跑真 packer 拿 conversations + 把 train_unit 一起透传给上层。

    上层 export 拿到 payload 后：
      - 用 `payload["packed"]` 喂 itembuilder.build_item → 算真实 input_ids 长度
      - 用 `payload["train_unit"]` 序列化到 sstable
    """

    @staticmethod
    def collate_fn(batch):
        return batch[0]

    def _process_and_yield(self, train_unit, doc):
        """继承父类的 _process_and_yield，但 yield 时多带 train_unit + doc 给上层。"""
        # 父类 yield 出来的就是 (convs, sample_idx) tuple，正是 itembuilder 期望的输入
        for packed in super()._process_and_yield(train_unit, doc):
            trace_info = doc.udd.trace_info if hasattr(doc, "udd") and doc.udd else None
            dataset_info_name = doc.dataset_info.name if doc.dataset_info else "unknown"
            sample_idx_meta = {
                "indexes": [(doc.dataset_idx, doc.indexes_dict)],
                "last_sample": {doc.dataset_idx: doc.last_sample},
                "dataset_info_name": dataset_info_name,
            }
            yield [
                {
                    "train_unit": train_unit,
                    "packed": packed,                  # (convs, sample_idx) 直接给 itembuilder
                    "trace_info": trace_info,
                    "dataset_info_name": dataset_info_name,
                    "dataset_group": getattr(trace_info, "dataset_group", None),
                    "dataset_name": getattr(trace_info, "dataset_name", None),
                    "iterator_type": getattr(trace_info, "iterator_type", None),
                    "iterator_name": getattr(trace_info, "iterator_name", None),
                    "usage": getattr(trace_info, "usage", None) or getattr(doc, "usage", None),
                    "sample_idx": getattr(trace_info, "sample_idx", None),
                    "unit_idx": getattr(trace_info, "unit_idx", None),
                }
            ], sample_idx_meta


def iter_payloads(dataloader) -> Iterator[dict[str, Any]]:
    """从 dataloader 里把 packed_items unpack 出来；同时调 dataloader.update 推进 sample_idx 状态。"""
    for packed_items, sample_idx in dataloader:
        if len(packed_items) == 0:
            continue
        try:
            dataloader.update(sample_idx["indexes"], sample_idx["last_sample"])
        except Exception:
            import traceback
            traceback.print_exc()
        if isinstance(packed_items, dict):
            yield packed_items
            continue
        for payload in packed_items:
            yield payload
