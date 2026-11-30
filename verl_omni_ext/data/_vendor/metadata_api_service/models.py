from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class MetadataUpsertRequest(BaseModel):
    metadata: dict[str, Any]
    updated_by: Optional[str] = None
    update_source: Optional[str] = None
    note: Optional[str] = None


class MetadataRevisionSummary(BaseModel):
    revision_id: int
    group_name: str
    dataset_name: str
    partition_path: str
    file_count: int
    total_rows: int
    file_name_list_hash: str
    metadata_sha256: str
    updated_at: str
    updated_by: Optional[str] = None
    update_source: Optional[str] = None
    note: Optional[str] = None
    storage_ref: str


class MetadataSnapshotResponse(BaseModel):
    revision: MetadataRevisionSummary
    metadata: dict[str, Any]


class MetadataUpsertResponse(BaseModel):
    changed: bool
    revision: MetadataRevisionSummary


class MetadataHistoryResponse(BaseModel):
    total: int
    items: list[MetadataRevisionSummary]


class MetadataQueryResponse(BaseModel):
    total: int
    items: list[MetadataRevisionSummary]


class MetadataGroupSummary(BaseModel):
    group_name: str
    dataset_count: int
    revision_count: int
    latest_updated_at: Optional[str] = None


class MetadataGroupsResponse(BaseModel):
    total: int
    items: list[MetadataGroupSummary]


class MetadataDatasetNamesResponse(BaseModel):
    total: int
    items: list[str]
