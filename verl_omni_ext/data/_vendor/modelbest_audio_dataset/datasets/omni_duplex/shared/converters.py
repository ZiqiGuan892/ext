from __future__ import annotations
# stub: real converter logic removed for distribution; pickled exported data does not need this path.
from typing import List, Any
from pydantic import BaseModel


class OmniChatMessages(BaseModel):
    """stub stand-in; original schema removed for distribution."""
    messages: List[Any] = []


def convert_omniChatMessages_to_mmConvTurnTrainUnit(*args, **kwargs):
    raise NotImplementedError(
        "converter removed for distribution; pickled data did not need this path"
    )
