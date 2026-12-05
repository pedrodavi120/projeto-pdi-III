# Erros de domínio mapeados direto pra status HTTP

from __future__ import annotations

from typing import Any


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        self.details = details or {}


class ComponentNotImplementedError(AppError):
    """Módulo plugável (PDI ou FAISS) ainda não implementado."""

    status_code = 501
    code = "component_not_implemented"


class InvalidImageError(AppError):
    status_code = 400
    code = "invalid_image"


class ImageNotFoundError(AppError):
    status_code = 404
    code = "image_not_found"


class CollectionEmptyError(AppError):
    status_code = 409
    code = "collection_empty"


class IndexNotReadyError(AppError):
    status_code = 409
    code = "index_not_ready"


class ContractViolationError(AppError):
    """Vetor ou payload fora do contrato esperado entre módulos."""

    status_code = 500
    code = "contract_violation"
