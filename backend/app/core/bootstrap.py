# Bootstrap automático do diretório data/ na primeira execução

from __future__ import annotations

import logging
import os
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_DATA_URL = (
    "https://huggingface.co/datasets/pedrodavi120/data-images/resolve/main/data.zip"
)

logger = logging.getLogger(__name__)


def ensure_data_ready(project_root: Path | None = None) -> None:
    """Baixa e extrai data.zip caso data/catalog.db ainda não exista."""
    root = project_root or Path(__file__).resolve().parents[3]
    data_dir = root / "data"
    catalog_path = data_dir / "catalog.db"

    if catalog_path.exists():
        return

    data_url = os.getenv("DATA_URL", DEFAULT_DATA_URL).strip()
    if not data_url:
        return

    zip_path = root / "data.zip"
    logger.info("Diretório data/ ausente. Baixando dataset de %s ...", data_url)
    print(f"[bootstrap] Baixando data.zip de {data_url} ...")

    urllib.request.urlretrieve(data_url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)

    if zip_path.exists():
        zip_path.unlink()

    print("[bootstrap] Dataset extraído com sucesso em data/.")
