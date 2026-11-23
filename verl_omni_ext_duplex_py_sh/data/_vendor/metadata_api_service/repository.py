from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from metadata_api_service.models import (
    MetadataDatasetNamesResponse,
    MetadataGroupSummary,
    MetadataHistoryResponse,
    MetadataQueryResponse,
    MetadataRevisionSummary,
    MetadataSnapshotResponse,
    MetadataUpsertResponse,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_json(data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_total_rows(metadata: dict[str, Any]) -> int:
    cumulative = metadata.get("cumulative_row_counts") or []
    if cumulative:
        return int(cumulative[-1])
    row_counts = metadata.get("file_row_counts") or []
    return int(sum(int(v) for v in row_counts))


@dataclass
class MetadataRevisionRecord:
    revision_id: int
    group_name: str
    dataset_name: str
    partition_path: str
    file_count: int
    total_rows: int
    file_name_list_hash: str
    metadata_sha256: str
    updated_at: str
    updated_by: Optional[str]
    update_source: Optional[str]
    note: Optional[str]
    metadata: dict[str, Any]

    def to_summary(self) -> MetadataRevisionSummary:
        return MetadataRevisionSummary(
            revision_id=self.revision_id,
            group_name=self.group_name,
            dataset_name=self.dataset_name,
            partition_path=self.partition_path,
            file_count=self.file_count,
            total_rows=self.total_rows,
            file_name_list_hash=self.file_name_list_hash,
            metadata_sha256=self.metadata_sha256,
            updated_at=self.updated_at,
            updated_by=self.updated_by,
            update_source=self.update_source,
            note=self.note,
            storage_ref=f"api://metadata/{self.group_name}/{self.dataset_name}/revisions/{self.revision_id}",
        )


class MetadataRepository:
    def __init__(self, db_path: str):
        self.db_path = str(Path(db_path).expanduser().resolve())
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    group_name TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    partition_path TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    file_count INTEGER NOT NULL,
                    total_rows INTEGER NOT NULL,
                    file_name_list_hash TEXT NOT NULL,
                    metadata_sha256 TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    updated_by TEXT,
                    update_source TEXT,
                    note TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_metadata_group_dataset_id
                    ON metadata_revisions(group_name, dataset_name, id DESC);
                CREATE INDEX IF NOT EXISTS idx_metadata_group_dataset_sha
                    ON metadata_revisions(group_name, dataset_name, metadata_sha256);
                """
            )

    def _row_to_record(self, row: sqlite3.Row) -> MetadataRevisionRecord:
        return MetadataRevisionRecord(
            revision_id=int(row["id"]),
            group_name=str(row["group_name"]),
            dataset_name=str(row["dataset_name"]),
            partition_path=str(row["partition_path"]),
            file_count=int(row["file_count"]),
            total_rows=int(row["total_rows"]),
            file_name_list_hash=str(row["file_name_list_hash"]),
            metadata_sha256=str(row["metadata_sha256"]),
            updated_at=str(row["updated_at"]),
            updated_by=row["updated_by"],
            update_source=row["update_source"],
            note=row["note"],
            metadata=json.loads(row["metadata_json"]),
        )

    def get_latest(self, group_name: str, dataset_name: str) -> Optional[MetadataRevisionRecord]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM metadata_revisions
                WHERE group_name = ? AND dataset_name = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (group_name, dataset_name),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def get_revision(
        self,
        group_name: str,
        dataset_name: str,
        revision_id: int,
    ) -> Optional[MetadataRevisionRecord]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM metadata_revisions
                WHERE group_name = ? AND dataset_name = ? AND id = ?
                """,
                (group_name, dataset_name, revision_id),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def upsert(
        self,
        *,
        group_name: str,
        dataset_name: str,
        metadata: dict[str, Any],
        updated_by: Optional[str],
        update_source: Optional[str],
        note: Optional[str],
    ) -> MetadataUpsertResponse:
        metadata_sha256 = _sha256_json(metadata)
        file_name_list = metadata.get("file_name_list") or []
        file_name_list_hash = _sha256_json(file_name_list)
        file_count = len(file_name_list)
        total_rows = _extract_total_rows(metadata)
        partition_path = str(metadata.get("partition_path", ""))
        if not partition_path:
            raise ValueError("metadata.partition_path 不能为空")

        latest = self.get_latest(group_name, dataset_name)
        if latest is not None and latest.metadata_sha256 == metadata_sha256:
            return MetadataUpsertResponse(changed=False, revision=latest.to_summary())

        updated_at = _utc_now_iso()
        metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO metadata_revisions (
                    group_name,
                    dataset_name,
                    partition_path,
                    metadata_json,
                    file_count,
                    total_rows,
                    file_name_list_hash,
                    metadata_sha256,
                    updated_at,
                    updated_by,
                    update_source,
                    note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    group_name,
                    dataset_name,
                    partition_path,
                    metadata_json,
                    file_count,
                    total_rows,
                    file_name_list_hash,
                    metadata_sha256,
                    updated_at,
                    updated_by,
                    update_source,
                    note,
                ),
            )
            revision_id = int(cursor.lastrowid)

        revision = MetadataRevisionRecord(
            revision_id=revision_id,
            group_name=group_name,
            dataset_name=dataset_name,
            partition_path=partition_path,
            file_count=file_count,
            total_rows=total_rows,
            file_name_list_hash=file_name_list_hash,
            metadata_sha256=metadata_sha256,
            updated_at=updated_at,
            updated_by=updated_by,
            update_source=update_source,
            note=note,
            metadata=metadata,
        )
        return MetadataUpsertResponse(changed=True, revision=revision.to_summary())

    def history(
        self,
        group_name: str,
        dataset_name: str,
        *,
        limit: int,
        offset: int,
    ) -> MetadataHistoryResponse:
        with self._connect() as conn:
            total = int(
                conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM metadata_revisions
                    WHERE group_name = ? AND dataset_name = ?
                    """,
                    (group_name, dataset_name),
                ).fetchone()[0]
            )
            rows = conn.execute(
                """
                SELECT *
                FROM metadata_revisions
                WHERE group_name = ? AND dataset_name = ?
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (group_name, dataset_name, limit, offset),
            ).fetchall()
        items = [self._row_to_record(row).to_summary() for row in rows]
        return MetadataHistoryResponse(total=total, items=items)

    def query_latest(
        self,
        *,
        group_name: Optional[str],
        dataset_name: Optional[str],
        dataset_name_contains: Optional[str],
        partition_path_contains: Optional[str],
        limit: int,
        offset: int,
    ) -> MetadataQueryResponse:
        where_clauses: list[str] = []
        params: list[Any] = []
        if group_name is not None:
            where_clauses.append("mr.group_name = ?")
            params.append(group_name)
        if dataset_name is not None:
            where_clauses.append("mr.dataset_name = ?")
            params.append(dataset_name)
        if dataset_name_contains is not None:
            where_clauses.append("mr.dataset_name LIKE ?")
            params.append(f"%{dataset_name_contains}%")
        if partition_path_contains is not None:
            where_clauses.append("mr.partition_path LIKE ?")
            params.append(f"%{partition_path_contains}%")

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        base_sql = f"""
            FROM metadata_revisions AS mr
            INNER JOIN (
                SELECT group_name, dataset_name, MAX(id) AS max_id
                FROM metadata_revisions
                GROUP BY group_name, dataset_name
            ) AS latest
            ON mr.group_name = latest.group_name
            AND mr.dataset_name = latest.dataset_name
            AND mr.id = latest.max_id
            {where_sql}
        """

        with self._connect() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) {base_sql}", params).fetchone()[0])
            rows = conn.execute(
                f"""
                SELECT mr.*
                {base_sql}
                ORDER BY mr.updated_at DESC, mr.id DESC
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset),
            ).fetchall()

        items = [self._row_to_record(row).to_summary() for row in rows]
        return MetadataQueryResponse(total=total, items=items)

    def list_groups(self) -> list[MetadataGroupSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    group_name,
                    COUNT(DISTINCT dataset_name) AS dataset_count,
                    COUNT(*) AS revision_count,
                    MAX(updated_at) AS latest_updated_at
                FROM metadata_revisions
                GROUP BY group_name
                ORDER BY group_name ASC
                """
            ).fetchall()
        return [
            MetadataGroupSummary(
                group_name=str(row["group_name"]),
                dataset_count=int(row["dataset_count"]),
                revision_count=int(row["revision_count"]),
                latest_updated_at=row["latest_updated_at"],
            )
            for row in rows
        ]

    def list_dataset_names(
        self,
        group_name: str,
        *,
        dataset_name_contains: Optional[str],
        limit: int,
        offset: int,
    ) -> MetadataDatasetNamesResponse:
        where_clauses = ["group_name = ?"]
        params: list[Any] = [group_name]
        if dataset_name_contains is not None:
            where_clauses.append("dataset_name LIKE ?")
            params.append(f"%{dataset_name_contains}%")

        where_sql = "WHERE " + " AND ".join(where_clauses)
        subquery = f"""
            SELECT DISTINCT dataset_name
            FROM metadata_revisions
            {where_sql}
        """

        with self._connect() as conn:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM ({subquery})",
                    params,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT dataset_name
                FROM ({subquery})
                ORDER BY dataset_name ASC
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset),
            ).fetchall()

        return MetadataDatasetNamesResponse(
            total=total,
            items=[str(row["dataset_name"]) for row in rows],
        )

    def latest_snapshot(self, group_name: str, dataset_name: str) -> Optional[MetadataSnapshotResponse]:
        latest = self.get_latest(group_name, dataset_name)
        if latest is None:
            return None
        return MetadataSnapshotResponse(
            revision=latest.to_summary(),
            metadata=latest.metadata,
        )
