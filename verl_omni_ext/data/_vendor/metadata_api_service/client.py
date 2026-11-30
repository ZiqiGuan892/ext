from __future__ import annotations

from typing import Any

import requests

from metadata_api_service.models import (
    MetadataDatasetNamesResponse,
    MetadataGroupsResponse,
    MetadataHistoryResponse,
    MetadataQueryResponse,
    MetadataSnapshotResponse,
)


class MetadataApiClient:
    def __init__(self, base_url: str, timeout_sec: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        response = requests.request(
            method=method,
            url=f"{self.base_url}{path}",
            timeout=self.timeout_sec,
            **kwargs,
        )
        response.raise_for_status()
        return response

    def healthz(self) -> dict:
        return self._request("GET", "/healthz").json()

    def list_groups(self) -> MetadataGroupsResponse:
        return MetadataGroupsResponse.model_validate(
            self._request("GET", "/v1/groups").json()
        )

    def list_dataset_names(
        self,
        group_name: str,
        *,
        dataset_name_contains: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> MetadataDatasetNamesResponse:
        params = {
            "dataset_name_contains": dataset_name_contains,
            "limit": limit,
            "offset": offset,
        }
        params = {k: v for k, v in params.items() if v is not None}
        return MetadataDatasetNamesResponse.model_validate(
            self._request(
                "GET",
                f"/v1/groups/{group_name}/datasets",
                params=params,
            ).json()
        )

    def get_metadata(self, group_name: str, dataset_name: str) -> MetadataSnapshotResponse:
        return MetadataSnapshotResponse.model_validate(
            self._request("GET", f"/v1/metadata/{group_name}/{dataset_name}").json()
        )

    def get_raw_metadata(self, group_name: str, dataset_name: str) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/v1/metadata/{group_name}/{dataset_name}/raw",
        ).json()

    def history(
        self,
        group_name: str,
        dataset_name: str,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> MetadataHistoryResponse:
        return MetadataHistoryResponse.model_validate(
            self._request(
                "GET",
                f"/v1/metadata/{group_name}/{dataset_name}/history",
                params={"limit": limit, "offset": offset},
            ).json()
        )

    def get_revision(
        self,
        group_name: str,
        dataset_name: str,
        revision_id: int,
    ) -> MetadataSnapshotResponse:
        return MetadataSnapshotResponse.model_validate(
            self._request(
                "GET",
                f"/v1/metadata/{group_name}/{dataset_name}/revisions/{revision_id}",
            ).json()
        )

    def get_raw_revision(
        self,
        group_name: str,
        dataset_name: str,
        revision_id: int,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/v1/metadata/{group_name}/{dataset_name}/revisions/{revision_id}/raw",
        ).json()

    def query(
        self,
        *,
        group_name: str | None = None,
        dataset_name: str | None = None,
        dataset_name_contains: str | None = None,
        partition_path_contains: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> MetadataQueryResponse:
        params = {
            "group_name": group_name,
            "dataset_name": dataset_name,
            "dataset_name_contains": dataset_name_contains,
            "partition_path_contains": partition_path_contains,
            "limit": limit,
            "offset": offset,
        }
        params = {k: v for k, v in params.items() if v is not None}
        return MetadataQueryResponse.model_validate(
            self._request("GET", "/v1/metadata/query", params=params).json()
        )
