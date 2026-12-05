# Índice vetorial FAISS — parte do Cleiton Mizael

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.core.exceptions import ComponentNotImplementedError
from app.core.interfaces.extractor import ApproachType
from app.core.interfaces.vector_index import BaseVectorIndex, IndexMatch


class FaissVectorIndex(BaseVectorIndex):
    """Cleiton: indexação/busca FAISS com mapa posicional <-> image_id e save/load (mudar is_implemented=True)."""

    def __init__(self, approach: ApproachType) -> None:
        self._approach = approach

    @property
    def approach(self) -> ApproachType:
        return self._approach

    @property
    def name(self) -> str:
        return f"FAISS-{self._approach.value} (Aguardando Cleiton Mizael)"

    @property
    def dimension(self) -> int:
        return 0

    @property
    def is_implemented(self) -> bool:
        return False

    def _raise_not_implemented(self) -> None:
        raise ComponentNotImplementedError(
            "O módulo de indexação vetorial FAISS ainda não foi implementado por Cleiton Mizael.",
            details={
                "component": f"index_{self._approach.value}",
                "owner": "Cleiton Mizael (Engenheiro de Recuperação de Informação)",
                "file": "backend/app/modules/retrieval/faiss_index.py",
                "requirements": ["RF05", "RF06", "RN02", "RN06"],
            },
        )

    def add(self, image_ids: list[str], vectors: np.ndarray) -> None:
        self._raise_not_implemented()

    def search(self, query_vector: np.ndarray, top_k: int) -> list[IndexMatch]:
        self._raise_not_implemented()
        return []

    def save(self, path: Path) -> None:
        self._raise_not_implemented()

    def load(self, path: Path) -> bool:
        return False

    def size(self) -> int:
        return 0

    def reset(self, dimension: int | None = None) -> None:
        self._raise_not_implemented()
