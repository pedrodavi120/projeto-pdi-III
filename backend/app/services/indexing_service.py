# Indexação em lote por abordagem (RN02, RN06, RN07)

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.exceptions import (
    CollectionEmptyError,
    ComponentNotImplementedError,
    ContractViolationError,
)
from app.core.interfaces.extractor import ApproachType, BaseFeatureExtractor
from app.core.interfaces.vector_index import BaseVectorIndex
from app.storage.catalog import ImageCatalog
from app.storage.file_store import ImageFileStore


@dataclass(frozen=True)
class IndexingReport:
    approach: ApproachType
    processed_count: int
    vector_dimension: int
    extraction_total_ms: float
    indexing_ms: float
    total_ms: float
    index_path: str


class IndexingService:
    def __init__(
        self,
        catalog: ImageCatalog,
        file_store: ImageFileStore,
        extractors: dict[ApproachType, BaseFeatureExtractor],
        indices: dict[ApproachType, BaseVectorIndex],
        indices_dir: Path,
    ) -> None:
        self._catalog = catalog
        self._file_store = file_store
        self._extractors = extractors
        self._indices = indices
        self._indices_dir = indices_dir.resolve()
        self._indices_dir.mkdir(parents=True, exist_ok=True)

    def index_path_for(self, approach: ApproachType) -> Path:
        return self._indices_dir / f"{approach.value}.faiss"

    def load_persisted_indices(self) -> None:
        # Recarrega índices salvos ao subir o servidor
        for approach, index in self._indices.items():
            if index.is_implemented:
                path = self.index_path_for(approach)
                index.load(path)

    def _validate_components(
        self, approach: ApproachType
    ) -> tuple[BaseFeatureExtractor, BaseVectorIndex]:
        extractor = self._extractors[approach]
        index = self._indices[approach]

        if not extractor.is_implemented:
            raise ComponentNotImplementedError(
                f"O extrator '{extractor.name}' ainda não está implementado.",
                details={"approach": approach.value, "component": f"extractor_{approach.value}"},
            )
        if not index.is_implemented:
            raise ComponentNotImplementedError(
                f"O índice vetorial '{index.name}' ainda não está implementado.",
                details={"approach": approach.value, "component": f"index_{approach.value}"},
            )
        return extractor, index

    def build_index(self, approach: ApproachType) -> IndexingReport:
        # Extrai todas as imagens com o mesmo extrator da consulta (RN07)
        extractor, index = self._validate_components(approach)

        records = self._catalog.list_all()
        if not records:
            raise CollectionEmptyError(
                "A coleção está vazia. Adicione imagens antes de executar a indexação.",
                details={"approach": approach.value},
            )

        t_start = time.perf_counter()
        vectors: list[np.ndarray] = []
        image_ids: list[str] = []
        expected_dim: int | None = extractor.dimension if extractor.dimension > 0 else None

        t_extract_start = time.perf_counter()
        for record in records:
            image_bytes = self._file_store.read_bytes(record.stored_filename)
            result = extractor.extract(image_bytes)
            vec = result.vector
            if expected_dim is None:
                expected_dim = int(vec.shape[0])
            elif int(vec.shape[0]) != expected_dim:
                raise ContractViolationError(
                    f"Inconsistência dimensional no extrator '{extractor.name}': "
                    f"esperado {expected_dim}, obtido {vec.shape[0]} para imagem '{record.id}'.",
                    details={
                        "image_id": record.id,
                        "expected_dim": expected_dim,
                        "actual_dim": int(vec.shape[0]),
                    },
                )
            vectors.append(vec)
            image_ids.append(record.id)
        extraction_total_ms = (time.perf_counter() - t_extract_start) * 1000.0

        assert expected_dim is not None
        matrix = np.vstack(vectors).astype(np.float32, copy=False)

        t_index_start = time.perf_counter()
        index.reset(expected_dim)
        index.add(image_ids, matrix)
        index_path = self.index_path_for(approach)
        index.save(index_path)
        indexing_ms = (time.perf_counter() - t_index_start) * 1000.0

        self._catalog.mark_indexed(approach, image_ids)
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return IndexingReport(
            approach=approach,
            processed_count=len(image_ids),
            vector_dimension=expected_dim,
            extraction_total_ms=round(extraction_total_ms, 3),
            indexing_ms=round(indexing_ms, 3),
            total_ms=round(total_ms, 3),
            index_path=str(index_path),
        )
