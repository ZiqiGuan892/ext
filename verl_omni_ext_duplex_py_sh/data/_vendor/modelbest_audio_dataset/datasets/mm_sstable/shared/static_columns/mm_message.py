from __future__ import annotations
import pydantic
from pydantic import BaseModel, ConfigDict
from typing import List, Type, Optional, Dict, Any
from modelbest_audio_dataset.modelbest_sdk_toolkits import IdxTrace, Messages, Metadata, Content, DocType, Audio, Msg


from modelbest_audio_dataset.core.shared import BaseStaticColumn, BaseStaticColumnData, FileConfig
from modelbest_audio_dataset.utils.audio import get_metadata_of_wav_bytes

from modelbest_audio_dataset.datasets.mm_sstable import MMSstableGroup



class MMMessageColumnData(BaseStaticColumnData):
    messages: Messages
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def to_messages(self) -> Messages:
        messages = self.messages
        return messages

    @classmethod
    def from_messages(cls, messages: Messages) -> 'MMMessageColumnData':
        return cls(messages=messages)

@MMSstableGroup.register_static_column
class MMMessageColumn(BaseStaticColumn[MMMessageColumnData]):    
    @classmethod
    def data_kclass(cls) -> Type[MMMessageColumnData]:
        return MMMessageColumnData

    @classmethod
    def column_name(cls) -> str:
        return "MMMessage"

    def default_save_func(self, file_config: FileConfig, idx_trace: IdxTrace, data: MMMessageColumnData) -> None:
        self._default_save_func_json(file_config, idx_trace, data)

class MMMessageColumnBase(BaseStaticColumn[MMMessageColumnData]):    
    @classmethod
    def data_kclass(cls) -> Type[MMMessageColumnData]:
        return MMMessageColumnData

    @classmethod
    def column_name(cls) -> str:
        raise NotImplementedError("column_name must be implemented")

    def default_save_func(self, file_config: FileConfig, idx_trace: IdxTrace, data: MMMessageColumnData) -> None:
        self._default_save_func_json(file_config, idx_trace, data)

@MMSstableGroup.register_static_column
class MMMessageColumnTextAlign(MMMessageColumnBase):    
    @classmethod
    def column_name(cls) -> str:
        return "MMMessageTextAlign"

@MMSstableGroup.register_static_column
class MMMessageColumnDnsmos(MMMessageColumnBase):    
    @classmethod
    def column_name(cls) -> str:
        return "MMMessageDnsMos"

@MMSstableGroup.register_static_column
class MMMessageColumnWhisper(MMMessageColumnBase):    
    @classmethod
    def column_name(cls) -> str:
        return "MMMessageWhisper"

def test_self_consistency() -> None:
    """测试数据自一致性"""
    data = MMMessageColumnData(messages=Messages([
        Msg(role="user", content=[Content(dtype=DocType.AUDIO, value=Audio(wav=b""))]),
        Msg(role="assistant", content=[Content(dtype=DocType.AUDIO, value=Audio(wav=b""))])
    ]))
    messages = data.to_messages()
    data_from_messages = MMMessageColumnData.from_messages(messages)
    assert data == data_from_messages
    print("test_self_consistency passed")

if __name__ == "__main__":
    test_self_consistency()
    column = MMMessageColumn('/user/cuijunbo/dataset/omnia')
    column.parse_all_samples()