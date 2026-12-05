# Contrato do índice vetorial (FAISS)

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.interfaces.extractor import ApproachType


@dataclass(frozen=True)
class IndexMatch:
    image_id: str
    score: float
    distance: float
    rank: int


class BaseVectorIndex(ABC):
    """Interface base para o índice vetorial de cada abordagem."""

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
    def add(self, image_ids: list[str], vectors: np.ndarray) -> None:
        """Insere lote float32 (N, D) ligado aos image_ids."""

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int) -> list[IndexMatch]:
        """Retorna os top_k mais similares, do maior score pro menor."""

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @abstractmethod
    def load(self, path: Path) -> bool: ...

    @abstractmethod
    def size(self) -> int: ...

    @abstractmethod
    def reset(self, dimension: int | None = None) -> None: ...
