from __future__ import annotations
from modelbest_audio_dataset.core.shared import BaseMBDatasetGroup, MBDatasetCenter


class _PassageLevelGroup(BaseMBDatasetGroup):
    """
    段落级数据集组
    """
    @property
    def group_name(self) -> str:
        return "passage_level"


PassageLevelGroup = _PassageLevelGroup()
MBDatasetCenter.register_dataset_group(PassageLevelGroup)