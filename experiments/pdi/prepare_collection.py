# Script reproduzível para padronizar e carregar a coleção Swedish Leaf no catálogo (data/images + catalog.db)

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.services.collection_service import CollectionService
from app.storage.catalog import ImageCatalog
from app.storage.file_store import ImageFileStore


def _collect_excluded_names(queries_dir: Path) -> set[str]:
    if not queries_dir.exists():
        return set()
    return {p.name.lower() for p in queries_dir.rglob("*") if p.is_file()}


def _resize_to_jpeg_bytes(image_path: Path, max_side: int = 512, quality: int = 85) -> bytes:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        longest = max(width, height)
        if longest > max_side:
            scale = max_side / float(longest)
            new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Carrega subconjunto padronizado do Swedish Leaf na coleção.")
    parser.add_argument("--source-dir", type=Path, default=Path(r"C:\swedish-leaf"))
    parser.add_argument("--queries-dir", type=Path, default=Path(r"C:\swedish-leaf-queries"))
    parser.add_argument("--per-class", type=int, default=30)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--quality", type=int, default=85)
    args = parser.parse_args()

    if not args.source_dir.exists():
        raise FileNotFoundError(f"Diretório de origem não encontrado: {args.source_dir}")

    settings = Settings.from_env()
    settings.ensure_directories()

    catalog = ImageCatalog(settings.db_path)
    file_store = ImageFileStore(
        settings.images_dir,
        max_size_bytes=settings.max_upload_size_bytes,
        allowed_formats=settings.allowed_image_formats,
    )
    service = CollectionService(catalog, file_store)

    _, existing_total = service.list_images(limit=1, offset=0)
    if existing_total > 0:
        print(f"A coleção já possui {existing_total} imagens cadastradas. Nenhuma imagem duplicada foi inserida.")
        return

    excluded = _collect_excluded_names(args.queries_dir)
    class_dirs = sorted(
        [d for d in args.source_dir.iterdir() if d.is_dir()],
        key=lambda d: (len(d.name), d.name),
    )

    inserted = 0
    for class_dir in class_dirs:
        candidates = sorted(
            [
                f for f in class_dir.iterdir()
                if f.is_file() and f.name.lower() not in excluded
            ],
            key=lambda p: p.name,
        )
        selected = candidates[: args.per_class]
        for img_path in selected:
            jpeg_bytes = _resize_to_jpeg_bytes(
                img_path,
                max_side=args.max_side,
                quality=args.quality,
            )
            service.add_image(
                jpeg_bytes,
                f"{img_path.stem}.jpg",
                label=img_path.stem,
                category=class_dir.name,
            )
            inserted += 1
        print(f"[{class_dir.name}] {len(selected)} imagens adicionadas")

    total_bytes = sum(p.stat().st_size for p in settings.images_dir.glob("*") if p.is_file() and p.name != ".gitkeep")
    total_mb = total_bytes / (1024 * 1024)
    print(f"\nConcluído: {inserted} imagens cadastradas em {len(class_dirs)} classes.")
    print(f"Tamanho total em data/images/: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
