from __future__ import annotations
from typing import Dict, Type, Any
from modelbest_audio_dataset.core.shared.base_static_column import BaseStaticColumn, TBaseStaticColumnData


class ColumnsDictData:
    """用于存储和访问多列数据的容器"""

    def __init__(self) -> None:
        self._data: Dict[Type[BaseStaticColumn], Any] = {}

    def get(self, column_type: Type[BaseStaticColumn[TBaseStaticColumnData]]) -> TBaseStaticColumnData:
        """通过列类型获取数据"""
        if column_type not in self._data:
            raise KeyError(f"Column {column_type.column_name()} not found")
        return self._data[column_type]

    def __getitem__(self, column_type: Type[BaseStaticColumn[TBaseStaticColumnData]]) -> TBaseStaticColumnData:
        """通过列类型获取数据"""
        return self.get(column_type)

    def set(self, column_type: Type[BaseStaticColumn[TBaseStaticColumnData]], value: TBaseStaticColumnData) -> None:
        """设置列数据"""
        if not isinstance(value, column_type.data_kclass()):
            raise TypeError(
                f"Invalid type for column {column_type.column_name()}, expected {column_type.data_kclass()}, got {type(value)}")
        self._data[column_type] = value

    def __setitem__(self, column_type: Type[BaseStaticColumn[TBaseStaticColumnData]], value: TBaseStaticColumnData) -> None:
        """通过列类型设置数据"""
        self.set(column_type, value)

    def has_column(self, column_type: Type[BaseStaticColumn]) -> bool:
        """检查是否包含某列"""
        return column_type in self._data

    def __contains__(self, column_type: Type[BaseStaticColumn]) -> bool:
        """支持in操作符检查是否包含某列"""
        return self.has_column(column_type)

    @classmethod
    def from_dict(cls, data: Dict[Type[BaseStaticColumn], Any]) -> 'ColumnsDictData':
        """从字典创建ColumnsDictData对象"""
        columns = cls()
        for column_type, value in data.items():
            columns.set(column_type, value)
        return columns

    def to_dict(self) -> Dict[Type[BaseStaticColumn], Any]:
        """转换为字典"""
        return self._data.copy()

    def __repr__(self) -> str:
        return f"ColumnsDictData({', '.join(f'{col.column_name()}' for col in self._data.keys())})"
