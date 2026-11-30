"""stripped: only `SKRawTrainUnit` (the pickled train_unit schema) remains.

The original iterator implementation has been removed for distribution.
"""
from __future__ import annotations
from typing import List
from pydantic import BaseModel
from modelbest_audio_dataset.core.shared import BaseTrainUnit
from modelbest_audio_dataset.datasets.shared.train_units.mm_iter_type import TextWithTimeContent


class AudioTextPair(BaseModel):
    audio_bytes: bytes
    text: str
    text_with_time: TextWithTimeContent


class SKRawTrainUnit(BaseTrainUnit):
    """single-speaker raw training unit.

    Used by processors.py to dispatch SK raw training; its `to_convs()` method
    constructs supervised mimick-style conversation messages.
    """
    audio_text_pairs: List[AudioTextPair]

    def to_convs(self):
        result = []
        for pair in self.audio_text_pairs:
            result.append([
                {"role": "user", "content": [
                    {"type": "audio", "text": "(prompt)"},
                    {"type": "audio", "audio_buffer": pair.audio_bytes},
                ]},
                {"role": "assistant", "content": [
                    {"type": "audio", "audio_buffer": pair.audio_bytes, "text": pair.text},
                ]},
            ])
        return result
