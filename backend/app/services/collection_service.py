# Gestão da coleção de imagens (RF01, RF07)

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.core.exceptions import ImageNotFoundError
from app.storage.catalog import ImageCatalog, ImageRecord
from app.storage.file_store import ImageFileStore


class CollectionService:
    def __init__(self, catalog: ImageCatalog, file_store: ImageFileStore) -> None:
        self._catalog = catalog
        self._file_store = file_store

    def add_image(
        self,
        raw_bytes: bytes,
        original_filename: str,
        *,
        label: str | None = None,
        category: str | None = None,
    ) -> ImageRecord:
        clean_original = Path(original_filename or "imagem").name
        validated = self._file_store.validate_bytes(raw_bytes, clean_original)

        image_id = str(uuid.uuid4())
        stored_filename = self._file_store.save(
            image_id, raw_bytes, validated.extension
        )

        record = ImageRecord(
            id=image_id,
            stored_filename=stored_filename,
            original_filename=clean_original,
            label=label.strip() if label and label.strip() else None,
            category=category.strip() if category and category.strip() else None,
            mime_type=validated.mime_type,
            file_size_bytes=validated.file_size_bytes,
            width=validated.width,
            height=validated.height,
            sha256=validated.sha256,
            created_at=datetime.now(timezone.utc).isoformat(),
            indexed_traditional=False,
            indexed_deep=False,
        )
        try:
            return self._catalog.insert(record)
        except Exception:
            self._file_store.delete(stored_filename)
            raise

    def list_images(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        label: str | None = None,
        category: str | None = None,
    ) -> tuple[list[ImageRecord], int]:
        return self._catalog.list_paginated(
            limit=limit,
            offset=offset,
            label=label,
            category=category,
        )

    def get_image(self, image_id: str) -> ImageRecord:
        record = self._catalog.get(image_id)
        if record is None:
            raise ImageNotFoundError(
                f"Imagem '{image_id}' não encontrada na coleção.",
                details={"image_id": image_id},
            )
        return record

    def get_image_file(self, image_id: str) -> tuple[ImageRecord, bytes]:
        record = self.get_image(image_id)
        data = self._file_store.read_bytes(record.stored_filename)
        return record, data

    def delete_image(self, image_id: str) -> ImageRecord:
        removed = self._catalog.delete(image_id)
        if removed is None:
            raise ImageNotFoundError(
                f"Imagem '{image_id}' não encontrada na coleção.",
                details={"image_id": image_id},
            )
        self._file_store.delete(removed.stored_filename)
        return removed
