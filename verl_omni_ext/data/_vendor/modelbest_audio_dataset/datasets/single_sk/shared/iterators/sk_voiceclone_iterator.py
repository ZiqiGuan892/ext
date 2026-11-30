"""stripped: only `SKVoiceCloneTrainUnit` (the pickled train_unit schema) remains.

The original iterator implementation has been removed for distribution.
"""
from __future__ import annotations
from typing import List, Dict, Any
from modelbest_audio_dataset.core.shared import BaseTrainUnit


class SKVoiceCloneTrainUnit(BaseTrainUnit):
    """single-speaker voice clone training unit."""
    data: List[Dict[str, Any]]
