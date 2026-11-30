from __future__ import annotations
# stripped: only re-exports train_unit class definitions; iterator/column implementations removed.

from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import (
    MultiTracksRawConv,
    MMPairRawTrainUnit,
)

# Stub train_unit types that originally lived under passage_level/shared/iterators/
# Our exported pickled data does NOT contain these; we keep them as empty pydantic stubs so that
# `from ... import AudioASRTrainUnit` etc continue to resolve (used as dispatch keys in processors.py).
from modelbest_audio_dataset.core.shared import BaseTrainUnit


class AudioASRTrainUnit(BaseTrainUnit):
    """stub: original definition (and iterator) removed for distribution."""
    pass


class TTSTrainUnit(BaseTrainUnit):
    """stub: original definition (and iterator) removed for distribution."""
    pass


class AudioTrainUnit(BaseTrainUnit):
    """stub: original definition removed."""
    pass


class ASRTrainUnit(BaseTrainUnit):
    """stub: original definition removed."""
    pass


class AllStaticRawTrainUnit(BaseTrainUnit):
    """stub: original definition removed."""
    pass


__all__ = [
    "MultiTracksRawConv", "MMPairRawTrainUnit",
    "AudioASRTrainUnit", "TTSTrainUnit", "AudioTrainUnit", "ASRTrainUnit", "AllStaticRawTrainUnit",
]
