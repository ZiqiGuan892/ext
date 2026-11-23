"""Reduced datasets package — most dataset groups have been removed for distribution.

Only `shared/train_units/` (the pickled train_unit pydantic schemas) and minimal
stubs of `passage_level/`, `single_sk/`, `dialect/`, `omni_duplex/`, `mm_sstable/`
are kept. The original iterators / columns / quality filters have been removed.

External code that previously did `from modelbest_audio_dataset.datasets.X import Y`
should still work if Y is one of the surviving train_unit class symbols.
"""
from __future__ import annotations
from modelbest_audio_dataset.datasets.passage_level import *
from modelbest_audio_dataset.datasets.single_sk import *
from modelbest_audio_dataset.datasets.omni_duplex import *
from modelbest_audio_dataset.datasets.dialect import *
from modelbest_audio_dataset.core.shared import MBDatasetCenter
