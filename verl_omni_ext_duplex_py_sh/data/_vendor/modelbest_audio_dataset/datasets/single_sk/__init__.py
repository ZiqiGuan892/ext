from __future__ import annotations
# stripped: re-export train_unit classes; iterator/column code removed.
from modelbest_audio_dataset.datasets.single_sk.shared.iterators.sk_mimick_iterator import SKMimickTrainUnit
from modelbest_audio_dataset.datasets.single_sk.shared.iterators.sk_voiceclone_iterator import SKVoiceCloneTrainUnit
from modelbest_audio_dataset.datasets.single_sk.shared.iterators.sk_raw_iterator import SKRawTrainUnit


# Stub group object so legacy code that imports SingleSkGroup doesn't crash on import time.
class _SingleSkGroupStub:
    @property
    def group_name(self):
        return "single_sk"


SingleSkGroup = _SingleSkGroupStub()


__all__ = ["SKMimickTrainUnit", "SKVoiceCloneTrainUnit", "SKRawTrainUnit", "SingleSkGroup"]
