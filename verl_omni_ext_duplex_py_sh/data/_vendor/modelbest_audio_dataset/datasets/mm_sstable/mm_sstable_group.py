from __future__ import annotations
from modelbest_audio_dataset.core.shared import BaseMBDatasetGroup, MBDatasetCenter


class _MMSstableGroup(BaseMBDatasetGroup):
    """
    段落级数据集组
    """
    @property
    def group_name(self) -> str:
        return "mm_sstable"


MMSstableGroup = _MMSstableGroup()
MBDatasetCenter.register_dataset_group(MMSstableGroup)