# Extrai arquivo_folhas.zip para data/images/ e registra no catálogo SQLite

from __future__ import annotations

import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.storage.catalog import ImageCatalog, ImageRecord
from app.storage.file_store import ImageFileStore


def ingest_zip(zip_path: Path, data_dir: Path | None = None, limit: int | None = None) -> int:
    settings = Settings.from_env(data_dir_override=data_dir)
    settings.ensure_directories()

    catalog = ImageCatalog(settings.db_path)
    file_store = ImageFileStore(
        settings.images_dir,
        max_size_bytes=settings.max_upload_size_bytes,
        allowed_formats=settings.allowed_image_formats,
    )

    existing = catalog.counts()["total_images"]
    if existing > 0:
        print(f"Coleção já possui {existing} imagens em {settings.db_path}.")
        return existing

    inserted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = sorted(n for n in zf.namelist() if not n.endswith("/"))
        if limit is not None:
            entries = entries[:limit]

        for entry_name in entries:
            raw_bytes = zf.read(entry_name)
            validated = file_store.validate_bytes(raw_bytes, entry_name)
            image_id = Path(entry_name).stem
            stored_filename = file_store.save(image_id, raw_bytes, validated.extension)
            record = ImageRecord(
                id=image_id,
                stored_filename=stored_filename,
                original_filename=Path(entry_name).name,
                label=None,
                category="swedish_leaf",
                mime_type=validated.mime_type,
                file_size_bytes=validated.file_size_bytes,
                width=validated.width,
                height=validated.height,
                sha256=validated.sha256,
                created_at=datetime.now(timezone.utc).isoformat(),
                indexed_traditional=False,
                indexed_deep=False,
            )
            catalog.insert(record)
            inserted += 1

    print(f"Extraídas e catalogadas {inserted} imagens em {settings.images_dir}.")
    return inserted


if __name__ == "__main__":
    zip_file = REPO_ROOT / "arquivo_folhas.zip"
    if not zip_file.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {zip_file}")
    ingest_zip(zip_file)
