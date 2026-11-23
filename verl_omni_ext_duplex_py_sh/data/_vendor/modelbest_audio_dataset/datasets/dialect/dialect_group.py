from __future__ import annotations
from modelbest_audio_dataset.core.shared import BaseMBDatasetGroup, MBDatasetCenter


class _DialectGroup(BaseMBDatasetGroup):
    """
    方言数据集组
    """
    @property
    def group_name(self) -> str:
        return "dialect"


DialectGroup = _DialectGroup()
MBDatasetCenter.register_dataset_group(DialectGroup) 
