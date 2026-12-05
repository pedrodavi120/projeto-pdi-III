# Catálogo SQLite das imagens da coleção

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from app.core.interfaces.extractor import ApproachType


@dataclass(frozen=True)
class ImageRecord:
    id: str
    stored_filename: str
    original_filename: str
    label: str | None
    category: str | None
    mime_type: str
    file_size_bytes: int
    width: int
    height: int
    sha256: str
    created_at: str
    indexed_traditional: bool
    indexed_deep: bool


class ImageCatalog:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS images (
                    id TEXT PRIMARY KEY,
                    stored_filename TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    label TEXT,
                    category TEXT,
                    mime_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    indexed_traditional INTEGER NOT NULL DEFAULT 0,
                    indexed_deep INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_images_created_at ON images(created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_images_category ON images(category)"
            )
            conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ImageRecord:
        return ImageRecord(
            id=str(row["id"]),
            stored_filename=str(row["stored_filename"]),
            original_filename=str(row["original_filename"]),
            label=row["label"],
            category=row["category"],
            mime_type=str(row["mime_type"]),
            file_size_bytes=int(row["file_size_bytes"]),
            width=int(row["width"]),
            height=int(row["height"]),
            sha256=str(row["sha256"]),
            created_at=str(row["created_at"]),
            indexed_traditional=bool(row["indexed_traditional"]),
            indexed_deep=bool(row["indexed_deep"]),
        )

    def insert(self, record: ImageRecord) -> ImageRecord:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO images (
                    id, stored_filename, original_filename, label, category,
                    mime_type, file_size_bytes, width, height, sha256,
                    created_at, indexed_traditional, indexed_deep
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.stored_filename,
                    record.original_filename,
                    record.label,
                    record.category,
                    record.mime_type,
                    record.file_size_bytes,
                    record.width,
                    record.height,
                    record.sha256,
                    record.created_at,
                    int(record.indexed_traditional),
                    int(record.indexed_deep),
                ),
            )
            conn.commit()
        return record

    def get(self, image_id: str) -> ImageRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM images WHERE id = ?",
                (image_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_many(self, image_ids: list[str]) -> dict[str, ImageRecord]:
        if not image_ids:
            return {}
        placeholders = ",".join("?" for _ in image_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM images WHERE id IN ({placeholders})",
                tuple(image_ids),
            ).fetchall()
        return {str(row["id"]): self._row_to_record(row) for row in rows}

    def list_paginated(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        label: str | None = None,
        category: str | None = None,
    ) -> tuple[list[ImageRecord], int]:
        clauses: list[str] = []
        params: list[object] = []

        if label:
            clauses.append("label LIKE ?")
            params.append(f"%{label.strip()}%")
        if category:
            clauses.append("category = ?")
            params.append(category.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._connect() as conn:
            count_row = conn.execute(
                f"SELECT COUNT(*) AS total FROM images {where_sql}",
                tuple(params),
            ).fetchone()
            total = int(count_row["total"]) if count_row is not None else 0

            rows = conn.execute(
                f"""
                SELECT * FROM images
                {where_sql}
                ORDER BY created_at DESC, id ASC
                LIMIT ? OFFSET ?
                """,
                tuple(params) + (limit, offset),
            ).fetchall()

        return [self._row_to_record(row) for row in rows], total

    def list_all(self) -> list[ImageRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM images ORDER BY created_at ASC, id ASC"
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def delete(self, image_id: str) -> ImageRecord | None:
        existing = self.get(image_id)
        if existing is None:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
            conn.commit()
        return existing

    def mark_indexed(self, approach: ApproachType, image_ids: list[str]) -> None:
        column = (
            "indexed_traditional"
            if approach == ApproachType.TRADITIONAL
            else "indexed_deep"
        )
        with self._connect() as conn:
            conn.execute(f"UPDATE images SET {column} = 0")
            if image_ids:
                placeholders = ",".join("?" for _ in image_ids)
                conn.execute(
                    f"UPDATE images SET {column} = 1 WHERE id IN ({placeholders})",
                    tuple(image_ids),
                )
            conn.commit()

    def clear_indexed_flags(self, image_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE images SET indexed_traditional = 0, indexed_deep = 0 WHERE id = ?",
                (image_id,),
            )
            conn.commit()

    def counts(self) -> dict[str, int]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_images,
                    COALESCE(SUM(indexed_traditional), 0) AS indexed_traditional,
                    COALESCE(SUM(indexed_deep), 0) AS indexed_deep
                FROM images
                """
            ).fetchone()
        if row is None:
            return {"total_images": 0, "indexed_traditional": 0, "indexed_deep": 0}
        return {
            "total_images": int(row["total_images"]),
            "indexed_traditional": int(row["indexed_traditional"]),
            "indexed_deep": int(row["indexed_deep"]),
        }
