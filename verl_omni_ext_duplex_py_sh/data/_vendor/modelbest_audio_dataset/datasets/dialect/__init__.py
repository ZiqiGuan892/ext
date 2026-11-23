from __future__ import annotations
# stripped: re-export train_unit classes only; iterator/column implementations removed.
from pydantic import ConfigDict
from modelbest_audio_dataset.core.shared import BaseTrainUnit
from modelbest_audio_dataset.datasets.dialect.shared.iterators.dialect_tts_iterator import (
    DialectTTSUnit,
)


class DialectAudioASRTrainUnit(BaseTrainUnit):
    """stub: original train_unit removed (kept as inert pydantic class)."""
    model_config = ConfigDict(extra="allow")


__all__ = ["DialectAudioASRTrainUnit", "DialectTTSUnit"]
