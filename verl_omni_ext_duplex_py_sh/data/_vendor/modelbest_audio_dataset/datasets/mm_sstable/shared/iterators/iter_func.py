from __future__ import annotations
# stub: original utility removed
from typing import Any


def merge_multitrack_convs(a: Any, b: Any) -> Any:
    """stub: original implementation removed for distribution.

    Our exported pickled data does not need this function at training time —
    it is only used by the legacy multi-turn merger inside CustomAudioPackerV3.
    If your data triggers this code path, replace with your own merger.
    """
    raise NotImplementedError("multi-track conv merger removed for distribution")


def get_text_with_time_content(*args, **kwargs):
    raise NotImplementedError("removed for distribution")
