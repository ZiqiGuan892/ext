"""ExportedTrainUnit 数据集组定义。

按 SDK 规范注册到 `MBDatasetCenter`，使其能从 `storage_setting.yaml`
自动发现并加载 `exported_train_unit/<dataset_name>` 目录。

组名: `exported_train_unit`
"""
from __future__ import annotations

from modelbest_audio_dataset.core.shared import (
    BaseMBDatasetGroup,
    MBDatasetCenter,
)


class _ExportedTrainUnitGroup(BaseMBDatasetGroup):
    """单 column 数据集组：一列 = `exported_train_unit_blob`，存放所有原始 train_unit 的序列化结果。"""

    @property
    def group_name(self) -> str:
        return "exported_train_unit"


ExportedTrainUnitGroup = _ExportedTrainUnitGroup()
MBDatasetCenter.register_dataset_group(ExportedTrainUnitGroup)
