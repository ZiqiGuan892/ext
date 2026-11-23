from __future__ import annotations
import os
from typing import Optional, List, Literal
from enum import Enum, auto
from modelbest_audio_dataset.modelbest_sdk_toolkits import IdxTrace
from pydantic import BaseModel, Field, field_validator, model_validator


class FileConfig(BaseModel):
    column_name: str
    dataset_name: str


class ValidationData(BaseModel):
    idx_trace: IdxTrace
    duration: float | None
    wav_file_path: str
    status: str
    message: Optional[str] = None


class ColumnValidationStatus(Enum):
    """
    列验证状态
    """
    READY = auto()
    DATASET_UNREGISTERED = auto()
    METADATA_NOT_EXIST = auto()
    FOLDER_NOT_EXIST = auto()
    EMPTY_FOLDER = auto()
    FILE_UNMATCH = auto()
    METADATA_UNMATCH_PARTITION = auto()
    PARSE_ERROR = auto()
    OTHER_ERROR = auto()


class MBDatasetStaticColumnStorageSetting(BaseModel):
    """
    MBDatasetStaticColumn 的存储设置
    """
    column_name: str
    column_dirs: List[str]

    @field_validator("column_dirs")
    def validate_column_dirs(cls, v: List[str]) -> List[str]:
        # 转化为绝对路径
        return [os.path.abspath(dir) for dir in v]


class MBDatasetMetadataApiStorageSetting(BaseModel):
    """
    Metadata API backend 配置
    """

    base_url: str
    group_name: Optional[str] = None
    timeout_sec: float = 10.0
    token_env: Optional[str] = None

    @field_validator("base_url")
    def validate_base_url(cls, v: str) -> str:
        normalized = v.rstrip("/")
        if not normalized:
            raise ValueError("metadata api base_url 不能为空")
        return normalized


class MBDatasetMetadataStorageSetting(BaseModel):
    """
    MBDatasetMetadata 的存储设置
    """
    backend: Literal["directory", "api"] = "directory"
    metadata_dir: Optional[str] = None
    api: Optional[MBDatasetMetadataApiStorageSetting] = None
    derived_from_column: str

    @field_validator("metadata_dir")
    def validate_metadata_dir(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        # 转化为绝对路径
        return os.path.abspath(v)

    @model_validator(mode="after")
    def validate_backend_config(self) -> "MBDatasetMetadataStorageSetting":
        if self.backend == "directory":
            if self.metadata_dir is None:
                raise ValueError("metadata.backend=directory 时必须配置 metadata_dir")
        elif self.backend == "api":
            if self.api is None:
                raise ValueError("metadata.backend=api 时必须配置 api")
        else:
            raise ValueError(f"不支持的 metadata backend: {self.backend}")
        return self


class MBDatasetGroupStorageSetting(BaseModel):
    """
    MBDatasetGroup 的存储设置
    """
    group_name: str
    metadata: MBDatasetMetadataStorageSetting
    static_columns: List[MBDatasetStaticColumnStorageSetting]

    def find_setting_by_unique_column_name(self, unique_column_name: str) -> MBDatasetStaticColumnStorageSetting:
        """
        根据列名查找设置
        找不到或者多个设置都会抛出异常
        """
        settings = [
            setting for setting in self.static_columns if setting.column_name == unique_column_name]
        if len(settings) == 0:
            raise ValueError(
                f"找不到设置: {unique_column_name}, 请检查是否正确配置了storage YAML文件")
        elif len(settings) > 1:
            raise ValueError(
                f"找到多个设置: {unique_column_name}, 请检查是否正确配置了storage YAML文件")
        return settings[0]


class MBDatasetCenterStorageSetting(BaseModel):
    """
    MBDatasetCenter 的存储设置
    """
    dataset_groups: List[MBDatasetGroupStorageSetting]


class MBDataloaderDatasetLevelOverview(BaseModel):
    """
    MBDataloaderDatasetLevelConfig 的配置项
    """
    dataset_name: str = Field(..., description="数据集名称")
    available_static_columns: List[str] = Field(..., description="可用静态列")


class MBDataloaderGroupLevelOverview(BaseModel):
    """
    MBDataloaderGroupLevelConfig 的配置
    """
    group_name: str
    available_datasets: List[MBDataloaderDatasetLevelOverview]


class MBDataloaderCenterLevelOverview(BaseModel):
    """
    MBDataloaderCenterLevelConfig 的配置
    """
    available_groups: List[MBDataloaderGroupLevelOverview]
