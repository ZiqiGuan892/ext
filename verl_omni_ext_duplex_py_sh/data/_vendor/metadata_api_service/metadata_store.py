from __future__ import annotations

import getpass
import hashlib
import json
import os
import socket
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Optional

import requests
from pydantic import BaseModel

from modelbest_audio_dataset.core.shared.metadata import PathMetadataColumn
from modelbest_audio_dataset.core.shared.schema import (
    MBDatasetMetadataStorageSetting,
)
from modelbest_audio_dataset.modelbest_sdk_toolkits import MbTablePartitionBroadcastData


def _sha256_json(data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _summarize_metadata(
    *,
    group_name: str,
    dataset_name: str,
    metadata: MbTablePartitionBroadcastData,
    revision_id: int,
    updated_at: str,
    updated_by: Optional[str],
    update_source: Optional[str],
    note: Optional[str],
    storage_ref: str,
) -> "MetadataRevisionSummary":
    total_rows = 0
    if metadata.cumulative_row_counts:
        total_rows = int(metadata.cumulative_row_counts[-1])
    elif metadata.file_row_counts:
        total_rows = int(sum(metadata.file_row_counts))

    metadata_dump = metadata.model_dump()
    return MetadataRevisionSummary(
        revision_id=revision_id,
        group_name=group_name,
        dataset_name=dataset_name,
        partition_path=metadata.partition_path,
        file_count=len(metadata.file_name_list),
        total_rows=total_rows,
        file_name_list_hash=_sha256_json(metadata.file_name_list),
        metadata_sha256=_sha256_json(metadata_dump),
        updated_at=updated_at,
        updated_by=updated_by,
        update_source=update_source,
        note=note,
        storage_ref=storage_ref,
    )


class MetadataUpdateContext(BaseModel):
    updated_by: Optional[str] = None
    update_source: Optional[str] = None
    note: Optional[str] = None

    @classmethod
    def default(cls) -> "MetadataUpdateContext":
        return cls(
            updated_by=getpass.getuser(),
            update_source=f"{socket.gethostname()}:modelbest_audio_dataset",
            note=None,
        )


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


class MetadataSnapshot(BaseModel):
    revision: MetadataRevisionSummary
    metadata: dict[str, Any]


class MetadataQueryResponse(BaseModel):
    total: int
    items: list[MetadataRevisionSummary]


class BaseMetadataStore(ABC):
    def __init__(self, *, group_name: str, metadata_setting: MBDatasetMetadataStorageSetting):
        self.group_name = group_name
        self.metadata_setting = metadata_setting

    @property
    @abstractmethod
    def backend_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def ref(self, dataset_name: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def exists(self, dataset_name: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def load(self, dataset_name: str) -> MbTablePartitionBroadcastData:
        raise NotImplementedError

    @abstractmethod
    def save(
        self,
        dataset_name: str,
        metadata: MbTablePartitionBroadcastData,
        context: Optional[MetadataUpdateContext] = None,
    ) -> MetadataRevisionSummary:
        raise NotImplementedError

    @abstractmethod
    def history(self, dataset_name: str, limit: int = 20, offset: int = 0) -> list[MetadataRevisionSummary]:
        raise NotImplementedError

    @abstractmethod
    def query(
        self,
        *,
        dataset_name: Optional[str] = None,
        dataset_name_contains: Optional[str] = None,
        partition_path_contains: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> MetadataQueryResponse:
        raise NotImplementedError


class LocalDirectoryMetadataStore(BaseMetadataStore):
    def __init__(self, *, group_name: str, metadata_setting: MBDatasetMetadataStorageSetting):
        super().__init__(group_name=group_name, metadata_setting=metadata_setting)
        if metadata_setting.metadata_dir is None:
            raise ValueError("directory metadata backend 需要 metadata_dir")
        self.metadata_dir = metadata_setting.metadata_dir

    @property
    def backend_name(self) -> str:
        return "directory"

    def _metadata_file_path(self, dataset_name: str) -> str:
        return PathMetadataColumn(self.metadata_dir).dataset(dataset_name).metadata_file()

    def ref(self, dataset_name: str) -> str:
        return self._metadata_file_path(dataset_name)

    def exists(self, dataset_name: str) -> bool:
        return os.path.exists(self._metadata_file_path(dataset_name))

    def load(self, dataset_name: str) -> MbTablePartitionBroadcastData:
        return MbTablePartitionBroadcastData.load(self._metadata_file_path(dataset_name))

    def save(
        self,
        dataset_name: str,
        metadata: MbTablePartitionBroadcastData,
        context: Optional[MetadataUpdateContext] = None,
    ) -> MetadataRevisionSummary:
        context = context or MetadataUpdateContext.default()
        metadata_path = self._metadata_file_path(dataset_name)
        metadata.dump(metadata_path)
        updated_at = datetime.fromtimestamp(
            os.path.getmtime(metadata_path), tz=timezone.utc
        ).isoformat()
        return _summarize_metadata(
            group_name=self.group_name,
            dataset_name=dataset_name,
            metadata=metadata,
            revision_id=0,
            updated_at=updated_at,
            updated_by=context.updated_by,
            update_source=context.update_source,
            note=context.note,
            storage_ref=metadata_path,
        )

    def history(self, dataset_name: str, limit: int = 20, offset: int = 0) -> list[MetadataRevisionSummary]:
        if offset > 0 or limit <= 0 or not self.exists(dataset_name):
            return []
        metadata_path = self._metadata_file_path(dataset_name)
        metadata = self.load(dataset_name)
        updated_at = datetime.fromtimestamp(
            os.path.getmtime(metadata_path), tz=timezone.utc
        ).isoformat()
        return [
            _summarize_metadata(
                group_name=self.group_name,
                dataset_name=dataset_name,
                metadata=metadata,
                revision_id=0,
                updated_at=updated_at,
                updated_by=None,
                update_source="directory",
                note="directory backend does not retain revision history",
                storage_ref=metadata_path,
            )
        ]

    def query(
        self,
        *,
        dataset_name: Optional[str] = None,
        dataset_name_contains: Optional[str] = None,
        partition_path_contains: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> MetadataQueryResponse:
        items: list[MetadataRevisionSummary] = []
        if not os.path.exists(self.metadata_dir):
            return MetadataQueryResponse(total=0, items=[])

        dataset_dirs = sorted(os.listdir(self.metadata_dir))
        for candidate in dataset_dirs:
            if candidate.startswith("."):
                continue
            if dataset_name is not None and candidate != dataset_name:
                continue
            if dataset_name_contains is not None and dataset_name_contains not in candidate:
                continue
            if not self.exists(candidate):
                continue
            metadata = self.load(candidate)
            if partition_path_contains is not None and partition_path_contains not in metadata.partition_path:
                continue
            updated_at = datetime.fromtimestamp(
                os.path.getmtime(self._metadata_file_path(candidate)),
                tz=timezone.utc,
            ).isoformat()
            items.append(
                _summarize_metadata(
                    group_name=self.group_name,
                    dataset_name=candidate,
                    metadata=metadata,
                    revision_id=0,
                    updated_at=updated_at,
                    updated_by=None,
                    update_source="directory",
                    note="directory backend does not retain revision history",
                    storage_ref=self._metadata_file_path(candidate),
                )
            )

        items.sort(key=lambda item: item.updated_at, reverse=True)
        total = len(items)
        return MetadataQueryResponse(total=total, items=items[offset: offset + limit])


class HttpMetadataStore(BaseMetadataStore):
    def __init__(self, *, group_name: str, metadata_setting: MBDatasetMetadataStorageSetting):
        super().__init__(group_name=group_name, metadata_setting=metadata_setting)
        if metadata_setting.api is None:
            raise ValueError("api metadata backend 需要 api 配置")
        self.base_url = metadata_setting.api.base_url
        self.remote_group_name = metadata_setting.api.group_name or group_name
        self.timeout_sec = metadata_setting.api.timeout_sec
        self.token_env = metadata_setting.api.token_env

    @property
    def backend_name(self) -> str:
        return "api"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token_env:
            token = os.environ.get(self.token_env)
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def _dataset_url(self, dataset_name: str) -> str:
        return f"{self.base_url}/metadata/{self.remote_group_name}/{dataset_name}"

    def _request(
        self,
        method: str,
        url: str,
        *,
        json_data: Optional[dict[str, Any]] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> requests.Response:
        response = requests.request(
            method=method,
            url=url,
            headers=self._headers(),
            json=json_data,
            params=params,
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        return response

    def ref(self, dataset_name: str) -> str:
        return self._dataset_url(dataset_name)

    def exists(self, dataset_name: str) -> bool:
        response = requests.head(
            self._dataset_url(dataset_name),
            headers=self._headers(),
            timeout=self.timeout_sec,
        )
        if response.status_code == 404:
            return False
        response.raise_for_status()
        return True

    def load(self, dataset_name: str) -> MbTablePartitionBroadcastData:
        response = self._request("GET", self._dataset_url(dataset_name))
        payload = response.json()
        return MbTablePartitionBroadcastData.model_validate(payload["metadata"])

    def save(
        self,
        dataset_name: str,
        metadata: MbTablePartitionBroadcastData,
        context: Optional[MetadataUpdateContext] = None,
    ) -> MetadataRevisionSummary:
        context = context or MetadataUpdateContext.default()
        response = self._request(
            "PUT",
            self._dataset_url(dataset_name),
            json_data={
                "metadata": metadata.model_dump(),
                "updated_by": context.updated_by,
                "update_source": context.update_source,
                "note": context.note,
            },
        )
        payload = response.json()
        return MetadataRevisionSummary.model_validate(payload["revision"])

    def history(self, dataset_name: str, limit: int = 20, offset: int = 0) -> list[MetadataRevisionSummary]:
        response = self._request(
            "GET",
            f"{self._dataset_url(dataset_name)}/history",
            params={"limit": limit, "offset": offset},
        )
        payload = response.json()
        return [MetadataRevisionSummary.model_validate(item) for item in payload["items"]]

    def query(
        self,
        *,
        dataset_name: Optional[str] = None,
        dataset_name_contains: Optional[str] = None,
        partition_path_contains: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> MetadataQueryResponse:
        params: dict[str, Any] = {
            "group_name": self.remote_group_name,
            "limit": limit,
            "offset": offset,
        }
        if dataset_name is not None:
            params["dataset_name"] = dataset_name
        if dataset_name_contains is not None:
            params["dataset_name_contains"] = dataset_name_contains
        if partition_path_contains is not None:
            params["partition_path_contains"] = partition_path_contains
        response = self._request("GET", f"{self.base_url}/metadata/query", params=params)
        payload = response.json()
        return MetadataQueryResponse(
            total=int(payload["total"]),
            items=[MetadataRevisionSummary.model_validate(item) for item in payload["items"]],
        )

    def get_revision(self, dataset_name: str, revision_id: int) -> MetadataSnapshot:
        response = self._request(
            "GET",
            f"{self._dataset_url(dataset_name)}/revisions/{revision_id}",
        )
        payload = response.json()
        return MetadataSnapshot(
            revision=MetadataRevisionSummary.model_validate(payload["revision"]),
            metadata=payload["metadata"],
        )


def build_metadata_store(
    *,
    group_name: str,
    metadata_setting: MBDatasetMetadataStorageSetting,
) -> BaseMetadataStore:
    if metadata_setting.backend == "directory":
        return LocalDirectoryMetadataStore(
            group_name=group_name,
            metadata_setting=metadata_setting,
        )
    if metadata_setting.backend == "api":
        return HttpMetadataStore(
            group_name=group_name,
            metadata_setting=metadata_setting,
        )
    raise ValueError(f"不支持的 metadata backend: {metadata_setting.backend}")
