from __future__ import annotations
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from pathlib import Path
from typing import ClassVar, Dict, Optional, Type, TypeVar, cast

from pydub import AudioSegment

from modelbest_audio_dataset.utils.audio.internal.datatypes.base import BaseCarrier
from modelbest_audio_dataset.utils.audio.schema import AudioMetaData, AudioNpArray, AudioTensor


class TensorCarrier(BaseCarrier[AudioTensor]):
    def get_metadata(self) -> AudioMetaData:
        return AudioMetaData(
            sample_rate=self.data.sr,
            channels=self.data.n_channels,
            duration=self.data.duration,
            path=None,
        )


class NpArrayCarrier(BaseCarrier[AudioNpArray]):
    def get_metadata(self) -> AudioMetaData:
        return AudioMetaData(
            sample_rate=self.data.sr,
            channels=self.data.n_channels,
            duration=self.data.duration,
            path=None,
        )


class WavBytesCarrier(BaseCarrier[bytes]):
    def get_metadata(self) -> AudioMetaData:
        raise NotImplementedError(
            "Cannot get metadata directly from raw bytes. "
            "Convert to a richer carrier type like TensorCarrier first."
        )


class AnyAudioBytesCarrier(BaseCarrier[bytes]):
    def get_metadata(self) -> AudioMetaData:
        raise NotImplementedError(
            "Cannot get metadata directly from raw bytes. "
            "Convert to a richer carrier type like TensorCarrier first."
        )


class PydubSegmentCarrier(BaseCarrier[AudioSegment]):
    def get_metadata(self) -> AudioMetaData:
        return AudioMetaData(
            sample_rate=self.data.frame_rate,
            channels=self.data.channels,
            duration=self.data.duration_seconds,
            path=None,
        )


class FilePathCarrier(BaseCarrier[Path]):
    def get_metadata(self) -> AudioMetaData:
        raise NotImplementedError(
            "Cannot get metadata directly from a file path. "
            "Load it into a richer carrier type like TensorCarrier first."
        )
