# Busca por similaridade com imagem externa (RF02–RF08, RN07)

from __future__ import annotations

import time
from dataclasses import dataclass

from app.core.exceptions import (
    ComponentNotImplementedError,
    ContractViolationError,
    IndexNotReadyError,
)
from app.core.interfaces.extractor import ApproachType, BaseFeatureExtractor
from app.core.interfaces.vector_index import BaseVectorIndex
from app.storage.catalog import ImageCatalog, ImageRecord
from app.storage.file_store import ImageFileStore


@dataclass(frozen=True)
class RankedSearchResult:
    rank: int
    score: float
    distance: float
    image: ImageRecord


@dataclass(frozen=True)
class SearchTelemetry:
    decode_ms: float
    extraction_ms: float
    search_ms: float
    total_ms: float


@dataclass(frozen=True)
class SearchResponseData:
    approach: ApproachType
    extractor_name: str
    index_name: str
    vector_dimension: int
    top_k_requested: int
    collection_size: int
    indexed_count: int
    telemetry: SearchTelemetry
    results: list[RankedSearchResult]


class SearchService:
    # Consulta processada em memória, sem gravar imagem externa na coleção (RF08)

    def __init__(
        self,
        catalog: ImageCatalog,
        file_store: ImageFileStore,
        extractors: dict[ApproachType, BaseFeatureExtractor],
        indices: dict[ApproachType, BaseVectorIndex],
    ) -> None:
        self._catalog = catalog
        self._file_store = file_store
        self._extractors = extractors
        self._indices = indices

    def search_by_image(
        self,
        query_bytes: bytes,
        filename: str,
        *,
        approach: ApproachType,
        top_k: int,
    ) -> SearchResponseData:
        t_total_start = time.perf_counter()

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

        t_decode_start = time.perf_counter()
        self._file_store.validate_bytes(query_bytes, filename)
        decode_ms = (time.perf_counter() - t_decode_start) * 1000.0

        indexed_count = index.size()
        if indexed_count <= 0:
            raise IndexNotReadyError(
                f"O índice da abordagem '{approach.value}' está vazio. "
                "Indexe a coleção antes de realizar consultas.",
                details={"approach": approach.value},
            )

        t_extract_start = time.perf_counter()
        extraction = extractor.extract(query_bytes)
        extraction_ms = (time.perf_counter() - t_extract_start) * 1000.0

        if index.dimension > 0 and int(extraction.vector.shape[0]) != index.dimension:
            raise ContractViolationError(
                f"Dimensão do vetor de consulta ({extraction.vector.shape[0]}) difere "
                f"da dimensão do índice ({index.dimension}).",
                details={
                    "query_dim": int(extraction.vector.shape[0]),
                    "index_dim": index.dimension,
                },
            )

        effective_k = min(top_k, indexed_count)
        t_search_start = time.perf_counter()
        matches = index.search(extraction.vector, effective_k)
        search_ms = (time.perf_counter() - t_search_start) * 1000.0

        # Garante ordenação por similaridade decrescente (RF05)
        ordered_matches = sorted(
            matches, key=lambda m: (-float(m.score), float(m.distance), int(m.rank))
        )
        matched_ids = [m.image_id for m in ordered_matches]
        records_by_id = self._catalog.get_many(matched_ids)

        ranked_results: list[RankedSearchResult] = []
        for pos, match in enumerate(ordered_matches, start=1):
            record = records_by_id.get(match.image_id)
            if record is None:
                continue
            ranked_results.append(
                RankedSearchResult(
                    rank=pos,
                    score=float(match.score),
                    distance=float(match.distance),
                    image=record,
                )
            )

        counts = self._catalog.counts()
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        return SearchResponseData(
            approach=approach,
            extractor_name=extractor.name,
            index_name=index.name,
            vector_dimension=int(extraction.vector.shape[0]),
            top_k_requested=top_k,
            collection_size=counts["total_images"],
            indexed_count=indexed_count,
            telemetry=SearchTelemetry(
                decode_ms=round(decode_ms, 3),
                extraction_ms=round(extraction_ms, 3),
                search_ms=round(search_ms, 3),
                total_ms=round(total_ms, 3),
            ),
            results=ranked_results,
        )
