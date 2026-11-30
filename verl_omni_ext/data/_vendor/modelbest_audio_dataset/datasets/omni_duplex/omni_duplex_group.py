from __future__ import annotations
from modelbest_audio_dataset.core.shared import BaseMBDatasetGroup, MBDatasetCenter


class _OmniDuplexGroup(BaseMBDatasetGroup):
    """
    全双工数据集组
    """
    @property
    def group_name(self) -> str:
        return "omni_duplex"


OmniDuplexGroup = _OmniDuplexGroup()
MBDatasetCenter.register_dataset_group(OmniDuplexGroup)
