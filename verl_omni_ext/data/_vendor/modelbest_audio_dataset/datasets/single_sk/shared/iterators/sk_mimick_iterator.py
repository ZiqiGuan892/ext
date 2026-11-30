"""stripped: only `SKMimickTrainUnit` (the pickled train_unit schema) remains.

The original iterator implementation (raw_row -> train_unit conversion logic,
quality filters, audio segmentation) has been removed for distribution.
"""
from __future__ import annotations
from typing import List, Dict, Any
from modelbest_audio_dataset.core.shared import BaseTrainUnit


class SKMimickTrainUnit(BaseTrainUnit):
    """single-speaker mimick training unit.

    The `data` field stores a List[Dict] of (audio_buffer, text) pairs ready
    for downstream itembuilder consumption. Field contents originally produced
    by the (removed) SK mimick iterator.
    """
    data: List[Dict[str, Any]]
