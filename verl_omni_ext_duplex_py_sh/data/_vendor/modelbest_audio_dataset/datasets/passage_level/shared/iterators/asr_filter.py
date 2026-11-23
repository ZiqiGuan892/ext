from __future__ import annotations
# stub
from pydantic import BaseModel


class AudioSegmentFilterConfig(BaseModel):
    pass


DEFAULT_FILTER_CONFIG = AudioSegmentFilterConfig()


def filter_asr_sentence_with_transcription(*args, **kwargs):
    raise NotImplementedError("iterator removed for distribution")
