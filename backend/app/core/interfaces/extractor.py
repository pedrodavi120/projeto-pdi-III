# Contrato dos extratores visuais (Tradicional e DINOv2)

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class ApproachType(str, Enum):
    TRADITIONAL = "traditional"
    DEEP = "deep"


@dataclass(frozen=True)
class ExtractionResult:
    """Saída padrão da extração: vetor 1D float32, finito e não vazio."""

    vector: np.ndarray
    extraction_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.vector)
        if arr.ndim != 1:
            raise ValueError(
                f"O vetor de características deve ser 1D; recebido shape={arr.shape}."
            )
        if arr.size == 0:
            raise ValueError("O vetor de características não pode ser vazio.")
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                "O vetor de características contém valores inválidos (NaN ou Inf)."
            )
        object.__setattr__(self, "vector", np.ascontiguousarray(arr, dtype=np.float32))


class BaseFeatureExtractor(ABC):
    """Interface base que os extratores de PDI e DINOv2 precisam implementar."""

    @property
    @abstractmethod
    def approach(self) -> ApproachType: ...

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @property
    @abstractmethod
    def is_implemented(self) -> bool: ...

    @abstractmethod
    def extract(self, image_bytes: bytes) -> ExtractionResult:
        """Extrai vetor 1D float32. Chamado igual na indexação e na busca (RN07)."""
