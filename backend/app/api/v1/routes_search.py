# Rota de consulta por similaridade (RF02–RF08)

from __future__ import annotations

from fastapi import APIRouter, File, Form, Request, UploadFile

from app.api.v1.schemas import (
    ImageMetadataResponse,
    SearchResponse,
    SearchResultItem,
    SearchTelemetryResponse,
)
from app.core.container import AppContainer
from app.core.interfaces.extractor import ApproachType

router = APIRouter(tags=["Consulta"])


def _get_container(request: Request) -> AppContainer:
    return request.app.state.container


@router.post("/search", response_model=SearchResponse)
async def search_similar_images(
    request: Request,
    file: UploadFile = File(..., description="Imagem de consulta externa à coleção (RF08)"),
    approach: ApproachType = Form(..., description="Abordagem: traditional ou deep (RF03)"),
    top_k: int = Form(default=5, ge=1, le=100, description="Quantidade de resultados (RF06)"),
) -> SearchResponse:
    container = _get_container(request)
    query_bytes = await file.read()

    result = container.search_service.search_by_image(
        query_bytes,
        file.filename or "consulta",
        approach=approach,
        top_k=top_k,
    )

    return SearchResponse(
        approach=result.approach,
        extractor_name=result.extractor_name,
        index_name=result.index_name,
        vector_dimension=result.vector_dimension,
        top_k_requested=result.top_k_requested,
        collection_size=result.collection_size,
        indexed_count=result.indexed_count,
        telemetry=SearchTelemetryResponse(
            decode_ms=result.telemetry.decode_ms,
            extraction_ms=result.telemetry.extraction_ms,
            search_ms=result.telemetry.search_ms,
            total_ms=result.telemetry.total_ms,
        ),
        results=[
            SearchResultItem(
                rank=item.rank,
                score=item.score,
                distance=item.distance,
                image=ImageMetadataResponse.from_record(item.image),
            )
            for item in result.results
        ],
    )
