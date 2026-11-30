from __future__ import annotations

import os
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Response

from metadata_api_service.models import (
    MetadataDatasetNamesResponse,
    MetadataGroupsResponse,
    MetadataHistoryResponse,
    MetadataQueryResponse,
    MetadataSnapshotResponse,
    MetadataUpsertRequest,
    MetadataUpsertResponse,
)
from metadata_api_service.repository import MetadataRepository


DEFAULT_DB_PATH = ".tmp/metadata_api/metadata.sqlite3"


def create_app() -> FastAPI:
    db_path = os.environ.get("METADATA_API_DB_PATH", DEFAULT_DB_PATH)
    repository = MetadataRepository(db_path)

    app = FastAPI(
        title="Metadata API Service",
        version="1.0.0",
        description="Metadata history/query service for modelbest_audio_dataset",
    )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "db_path": repository.db_path}

    @app.get("/v1/groups", response_model=MetadataGroupsResponse)
    def list_groups() -> MetadataGroupsResponse:
        items = repository.list_groups()
        return MetadataGroupsResponse(total=len(items), items=items)

    @app.get("/v1/groups/{group_name}/datasets", response_model=MetadataDatasetNamesResponse)
    def list_group_datasets(
        group_name: str,
        dataset_name_contains: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=10000),
        offset: int = Query(default=0, ge=0),
    ) -> MetadataDatasetNamesResponse:
        return repository.list_dataset_names(
            group_name,
            dataset_name_contains=dataset_name_contains,
            limit=limit,
            offset=offset,
        )

    @app.head("/v1/metadata/{group_name}/{dataset_name}", status_code=200)
    def head_metadata(group_name: str, dataset_name: str) -> Response:
        snapshot = repository.latest_snapshot(group_name, dataset_name)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="metadata not found")
        return Response(status_code=200)

    @app.get("/v1/metadata/{group_name}/{dataset_name}", response_model=MetadataSnapshotResponse)
    def get_metadata(group_name: str, dataset_name: str) -> MetadataSnapshotResponse:
        snapshot = repository.latest_snapshot(group_name, dataset_name)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="metadata not found")
        return snapshot

    @app.get("/v1/metadata/{group_name}/{dataset_name}/raw")
    def get_raw_metadata(group_name: str, dataset_name: str) -> dict[str, Any]:
        snapshot = repository.latest_snapshot(group_name, dataset_name)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="metadata not found")
        return snapshot.metadata

    @app.put("/v1/metadata/{group_name}/{dataset_name}", response_model=MetadataUpsertResponse)
    def put_metadata(
        group_name: str,
        dataset_name: str,
        request: MetadataUpsertRequest,
    ) -> MetadataUpsertResponse:
        try:
            return repository.upsert(
                group_name=group_name,
                dataset_name=dataset_name,
                metadata=request.metadata,
                updated_by=request.updated_by,
                update_source=request.update_source,
                note=request.note,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.get("/v1/metadata/{group_name}/{dataset_name}/history", response_model=MetadataHistoryResponse)
    def get_metadata_history(
        group_name: str,
        dataset_name: str,
        limit: int = Query(default=20, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> MetadataHistoryResponse:
        return repository.history(
            group_name,
            dataset_name,
            limit=limit,
            offset=offset,
        )

    @app.get("/v1/metadata/{group_name}/{dataset_name}/revisions/{revision_id}", response_model=MetadataSnapshotResponse)
    def get_metadata_revision(
        group_name: str,
        dataset_name: str,
        revision_id: int,
    ) -> MetadataSnapshotResponse:
        revision = repository.get_revision(group_name, dataset_name, revision_id)
        if revision is None:
            raise HTTPException(status_code=404, detail="revision not found")
        return MetadataSnapshotResponse(
            revision=revision.to_summary(),
            metadata=revision.metadata,
        )

    @app.get("/v1/metadata/{group_name}/{dataset_name}/revisions/{revision_id}/raw")
    def get_raw_metadata_revision(
        group_name: str,
        dataset_name: str,
        revision_id: int,
    ) -> dict[str, Any]:
        revision = repository.get_revision(group_name, dataset_name, revision_id)
        if revision is None:
            raise HTTPException(status_code=404, detail="revision not found")
        return revision.metadata

    @app.get("/v1/metadata/query", response_model=MetadataQueryResponse)
    def query_metadata(
        group_name: Optional[str] = Query(default=None),
        dataset_name: Optional[str] = Query(default=None),
        dataset_name_contains: Optional[str] = Query(default=None),
        partition_path_contains: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> MetadataQueryResponse:
        return repository.query_latest(
            group_name=group_name,
            dataset_name=dataset_name,
            dataset_name_contains=dataset_name_contains,
            partition_path_contains=partition_path_contains,
            limit=limit,
            offset=offset,
        )

    return app
