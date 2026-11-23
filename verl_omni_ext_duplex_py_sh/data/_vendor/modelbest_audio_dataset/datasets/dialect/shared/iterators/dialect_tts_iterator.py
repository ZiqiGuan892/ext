from __future__ import annotations
# stub: original dialect TTS iterator removed for distribution
from typing import Optional
from pydantic import BaseModel, ConfigDict
from modelbest_audio_dataset.core.shared import BaseTrainUnit


class DialectTTSIterConfig(BaseModel):
    """stub: original config removed."""
    model_config = ConfigDict(extra="allow")


class DialectTTSTrainUnit(BaseTrainUnit):
    """stub: original train_unit removed (not in exported pickled data)."""
    model_config = ConfigDict(extra="allow")


# Mirrors the original `DialectTTSUnit` fields so pickle.loads can rehydrate exported
# samples that contain this train_unit. Downstream processors (registered in processors.py)
# can read `audio_bytes`, `text`, etc. as needed.
class DialectTTSUnit(BaseTrainUnit):
    """Minimal field-compatible stub of the original DialectTTSUnit class."""
    model_config = ConfigDict(extra="allow")
    text: str = ""
    audio_bytes: bytes = b""
    refaudio_bytes: bytes = b""
    start: float = 0.0
    end: float = 0.0
    loss: float = 0.0
    language: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start
