# Schemas Pydantic da API v1

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from app.core.interfaces.extractor import ApproachType
from app.storage.catalog import ImageRecord


class IndexScope(str, Enum):
    TRADITIONAL = "traditional"
    DEEP = "deep"
    BOTH = "both"


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str


class ComponentStatus(BaseModel):
    key: str
    name: str
    owner: str
    status: str  # "ready" | "not_implemented"
    dimension: int | None = None
    indexed_vectors: int | None = None
    details: str | None = None


class EnvironmentInfo(BaseModel):
    python_version: str
    platform: str
    cpu_count: int
    memory_total_mb: float
    process_rss_mb: float


class CollectionStats(BaseModel):
    total_images: int
    indexed_traditional: int
    indexed_deep: int


class SystemStatusResponse(BaseModel):
    status: str
    collection: CollectionStats
    components: list[ComponentStatus]
    environment: EnvironmentInfo


class ImageMetadataResponse(BaseModel):
    id: str
    original_filename: str
    label: str | None
    category: str | None
    mime_type: str
    file_size_bytes: int
    width: int
    height: int
    sha256: str
    created_at: str
    indexed_traditional: bool
    indexed_deep: bool
    image_url: str

    @classmethod
    def from_record(cls, record: ImageRecord) -> "ImageMetadataResponse":
        return cls(
            id=record.id,
            original_filename=record.original_filename,
            label=record.label,
            category=record.category,
            mime_type=record.mime_type,
            file_size_bytes=record.file_size_bytes,
            width=record.width,
            height=record.height,
            sha256=record.sha256,
            created_at=record.created_at,
            indexed_traditional=record.indexed_traditional,
            indexed_deep=record.indexed_deep,
            image_url=f"/api/v1/collection/images/{record.id}/file",
        )


class UploadImagesResponse(BaseModel):
    uploaded_count: int
    images: list[ImageMetadataResponse]


class CollectionListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[ImageMetadataResponse]


class DeleteImageResponse(BaseModel):
    deleted: bool
    image_id: str


class IndexBuildRequest(BaseModel):
    approach: IndexScope = IndexScope.BOTH


class IndexApproachResult(BaseModel):
    approach: ApproachType
    processed_count: int
    vector_dimension: int
    extraction_total_ms: float
    indexing_ms: float
    total_ms: float
    index_path: str


class IndexBuildResponse(BaseModel):
    reports: list[IndexApproachResult]


class SearchTelemetryResponse(BaseModel):
    decode_ms: float
    extraction_ms: float
    search_ms: float
    total_ms: float


class SearchResultItem(BaseModel):
    rank: int
    score: float
    distance: float
    image: ImageMetadataResponse


class SearchResponse(BaseModel):
    approach: ApproachType
    extractor_name: str
    index_name: str
    vector_dimension: int
    top_k_requested: int
    collection_size: int
    indexed_count: int
    telemetry: SearchTelemetryResponse
    results: list[SearchResultItem]
