# Rotas da coleção e indexação (RF01, RF07, RN02, RN07)

from __future__ import annotations

from fastapi import APIRouter, File, Form, Query, Request, Response, UploadFile, status

from app.api.v1.schemas import (
    CollectionListResponse,
    DeleteImageResponse,
    ImageMetadataResponse,
    IndexApproachResult,
    IndexBuildRequest,
    IndexBuildResponse,
    IndexScope,
    UploadImagesResponse,
)
from app.core.container import AppContainer
from app.core.exceptions import InvalidImageError
from app.core.interfaces.extractor import ApproachType

router = APIRouter(prefix="/collection", tags=["Coleção"])


def _get_container(request: Request) -> AppContainer:
    return request.app.state.container


@router.post(
    "/images",
    response_model=UploadImagesResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_collection_images(
    request: Request,
    files: list[UploadFile] = File(..., description="Uma ou mais imagens para adicionar à coleção"),
    label: str | None = Form(default=None),
    category: str | None = Form(default=None),
) -> UploadImagesResponse:
    if not files:
        raise InvalidImageError("Nenhum arquivo enviado no upload.")

    container = _get_container(request)
    created: list[ImageMetadataResponse] = []

    for upload in files:
        raw_bytes = await upload.read()
        record = container.collection_service.add_image(
            raw_bytes,
            upload.filename or "imagem",
            label=label,
            category=category,
        )
        created.append(ImageMetadataResponse.from_record(record))

    return UploadImagesResponse(uploaded_count=len(created), images=created)


@router.get("/images", response_model=CollectionListResponse)
def list_collection_images(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    label: str | None = Query(default=None),
    category: str | None = Query(default=None),
) -> CollectionListResponse:
    container = _get_container(request)
    records, total = container.collection_service.list_images(
        limit=limit,
        offset=offset,
        label=label,
        category=category,
    )
    return CollectionListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[ImageMetadataResponse.from_record(r) for r in records],
    )


@router.get("/images/{image_id}", response_model=ImageMetadataResponse)
def get_collection_image(request: Request, image_id: str) -> ImageMetadataResponse:
    container = _get_container(request)
    record = container.collection_service.get_image(image_id)
    return ImageMetadataResponse.from_record(record)


@router.get("/images/{image_id}/file")
def get_collection_image_file(request: Request, image_id: str) -> Response:
    container = _get_container(request)
    record, data = container.collection_service.get_image_file(image_id)
    return Response(
        content=data,
        media_type=record.mime_type,
        headers={
            "Cache-Control": "public, max-age=3600",
            "Content-Disposition": f'inline; filename="{record.original_filename}"',
        },
    )


@router.delete("/images/{image_id}", response_model=DeleteImageResponse)
def delete_collection_image(request: Request, image_id: str) -> DeleteImageResponse:
    container = _get_container(request)
    container.collection_service.delete_image(image_id)
    return DeleteImageResponse(deleted=True, image_id=image_id)


@router.post("/index", response_model=IndexBuildResponse)
def build_collection_index(
    request: Request,
    payload: IndexBuildRequest,
) -> IndexBuildResponse:
    container = _get_container(request)

    if payload.approach == IndexScope.BOTH:
        targets = [ApproachType.TRADITIONAL, ApproachType.DEEP]
    elif payload.approach == IndexScope.TRADITIONAL:
        targets = [ApproachType.TRADITIONAL]
    else:
        targets = [ApproachType.DEEP]

    reports: list[IndexApproachResult] = []
    for approach in targets:
        report = container.indexing_service.build_index(approach)
        reports.append(
            IndexApproachResult(
                approach=report.approach,
                processed_count=report.processed_count,
                vector_dimension=report.vector_dimension,
                extraction_total_ms=report.extraction_total_ms,
                indexing_ms=report.indexing_ms,
                total_ms=report.total_ms,
                index_path=report.index_path,
            )
        )

    return IndexBuildResponse(reports=reports)
