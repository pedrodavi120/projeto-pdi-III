# Validação e armazenamento das imagens em disco

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from app.core.exceptions import ImageNotFoundError, InvalidImageError

_FORMAT_TO_EXT_MIME: dict[str, tuple[str, str]] = {
    "JPEG": (".jpg", "image/jpeg"),
    "PNG": (".png", "image/png"),
    "WEBP": (".webp", "image/webp"),
    "BMP": (".bmp", "image/bmp"),
    "TIFF": (".tif", "image/tiff"),
}


@dataclass(frozen=True)
class ValidatedImage:
    width: int
    height: int
    image_format: str
    extension: str
    mime_type: str
    file_size_bytes: int
    sha256: str


class ImageFileStore:
    def __init__(
        self,
        images_dir: Path,
        *,
        max_size_bytes: int,
        allowed_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP", "BMP", "TIFF"),
    ) -> None:
        self._images_dir = images_dir.resolve()
        self._images_dir.mkdir(parents=True, exist_ok=True)
        self._max_size_bytes = max_size_bytes
        self._allowed_formats = set(allowed_formats)

    def validate_bytes(self, raw_bytes: bytes, filename: str = "upload") -> ValidatedImage:
        # Confere tamanho, integridade via Pillow e formato permitido
        if not raw_bytes:
            raise InvalidImageError(
                f"O arquivo '{filename}' está vazio.",
                details={"filename": filename},
            )

        if len(raw_bytes) > self._max_size_bytes:
            raise InvalidImageError(
                f"O arquivo '{filename}' excede o limite de {self._max_size_bytes} bytes.",
                details={"filename": filename, "size_bytes": len(raw_bytes)},
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(raw_bytes)) as img_meta:
                width, height = img_meta.size
                fmt = (img_meta.format or "").upper()
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise InvalidImageError(
                f"O arquivo '{filename}' não é uma imagem válida ou está corrompido.",
                details={"filename": filename},
            ) from exc

        if fmt not in self._allowed_formats or fmt not in _FORMAT_TO_EXT_MIME:
            raise InvalidImageError(
                f"Formato de imagem não suportado: '{fmt or 'desconhecido'}'. "
                f"Permitidos: {', '.join(sorted(self._allowed_formats))}.",
                details={"filename": filename, "format": fmt},
            )

        if width <= 0 or height <= 0:
            raise InvalidImageError(
                f"Dimensões inválidas para a imagem '{filename}': {width}x{height}.",
                details={"filename": filename},
            )

        ext, mime = _FORMAT_TO_EXT_MIME[fmt]
        digest = hashlib.sha256(raw_bytes).hexdigest()

        return ValidatedImage(
            width=width,
            height=height,
            image_format=fmt,
            extension=ext,
            mime_type=mime,
            file_size_bytes=len(raw_bytes),
            sha256=digest,
        )

    def _safe_path(self, stored_filename: str) -> Path:
        clean_name = Path(stored_filename).name
        if clean_name != stored_filename:
            raise InvalidImageError("Nome de arquivo armazenado inválido.")
        target = (self._images_dir / clean_name).resolve()
        if target.parent != self._images_dir:
            raise InvalidImageError("Caminho de arquivo fora do diretório de imagens.")
        return target

    def save(self, image_id: str, raw_bytes: bytes, extension: str) -> str:
        # Salva sempre usando UUID pra evitar colisão e path traversal
        stored_filename = f"{image_id}{extension}"
        target = self._safe_path(stored_filename)
        target.write_bytes(raw_bytes)
        return stored_filename

    def read_bytes(self, stored_filename: str) -> bytes:
        target = self._safe_path(stored_filename)
        if not target.is_file():
            raise ImageNotFoundError(
                f"Arquivo de imagem '{stored_filename}' não encontrado no disco."
            )
        return target.read_bytes()

    def delete(self, stored_filename: str) -> None:
        target = self._safe_path(stored_filename)
        if target.is_file():
            target.unlink()
