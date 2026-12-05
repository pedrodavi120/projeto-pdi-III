# Configurações carregadas do ambiente

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Parâmetros de servidor e diretórios de dados."""

    app_name: str
    app_version: str
    host: str
    port: int
    data_dir: Path
    images_dir: Path
    indices_dir: Path
    db_path: Path
    max_upload_size_bytes: int
    cors_origins: list[str]
    allowed_image_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")

    @classmethod
    def from_env(cls, data_dir_override: Path | None = None) -> "Settings":
        raw_data_dir = os.getenv("DATA_DIR", "").strip()
        if data_dir_override is not None:
            data_dir = data_dir_override.resolve()
        elif raw_data_dir:
            candidate = Path(raw_data_dir)
            data_dir = candidate if candidate.is_absolute() else (REPO_ROOT / candidate).resolve()
        else:
            data_dir = (REPO_ROOT / "data").resolve()

        max_mb_raw = os.getenv("MAX_UPLOAD_SIZE_MB", "20").strip()
        try:
            max_mb = max(1, int(max_mb_raw))
        except ValueError:
            max_mb = 20

        port_raw = os.getenv("APP_PORT", "8000").strip()
        try:
            port = int(port_raw)
        except ValueError:
            port = 8000

        cors_raw = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        )

        return cls(
            app_name="CBIR — Sistema de Recuperação de Informação por Imagem",
            app_version="1.0.0",
            host=os.getenv("APP_HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=port,
            data_dir=data_dir,
            images_dir=data_dir / "images",
            indices_dir=data_dir / "indices",
            db_path=data_dir / "catalog.db",
            max_upload_size_bytes=max_mb * 1024 * 1024,
            cors_origins=_parse_csv(cors_raw),
        )

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.indices_dir.mkdir(parents=True, exist_ok=True)
