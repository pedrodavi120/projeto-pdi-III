# Composição das dependências da aplicação

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings
from app.core.interfaces.extractor import ApproachType, BaseFeatureExtractor
from app.core.interfaces.vector_index import BaseVectorIndex
from app.modules.extraction.deep_dinov2 import DinoV2FeatureExtractor
from app.modules.extraction.traditional import TraditionalFeatureExtractor
from app.modules.retrieval.faiss_index import FaissVectorIndex
from app.services.collection_service import CollectionService
from app.services.indexing_service import IndexingService
from app.services.search_service import SearchService
from app.storage.catalog import ImageCatalog
from app.storage.file_store import ImageFileStore


@dataclass
class AppContainer:
    settings: Settings
    catalog: ImageCatalog
    file_store: ImageFileStore
    extractors: dict[ApproachType, BaseFeatureExtractor]
    indices: dict[ApproachType, BaseVectorIndex]
    collection_service: CollectionService
    indexing_service: IndexingService
    search_service: SearchService

    @classmethod
    def build(
        cls,
        settings: Settings | None = None,
        *,
        extractors: dict[ApproachType, BaseFeatureExtractor] | None = None,
        indices: dict[ApproachType, BaseVectorIndex] | None = None,
    ) -> "AppContainer":
        cfg = settings or Settings.from_env()
        cfg.ensure_directories()

        catalog = ImageCatalog(cfg.db_path)
        file_store = ImageFileStore(
            cfg.images_dir,
            max_size_bytes=cfg.max_upload_size_bytes,
            allowed_formats=cfg.allowed_image_formats,
        )

        active_extractors = extractors or {
            ApproachType.TRADITIONAL: TraditionalFeatureExtractor(),
            ApproachType.DEEP: DinoV2FeatureExtractor(),
        }
        active_indices = indices or {
            ApproachType.TRADITIONAL: FaissVectorIndex(ApproachType.TRADITIONAL),
            ApproachType.DEEP: FaissVectorIndex(ApproachType.DEEP),
        }

        collection_service = CollectionService(catalog, file_store)
        indexing_service = IndexingService(
            catalog=catalog,
            file_store=file_store,
            extractors=active_extractors,
            indices=active_indices,
            indices_dir=cfg.indices_dir,
        )
        indexing_service.load_persisted_indices()

        search_service = SearchService(
            catalog=catalog,
            file_store=file_store,
            extractors=active_extractors,
            indices=active_indices,
        )

        return cls(
            settings=cfg,
            catalog=catalog,
            file_store=file_store,
            extractors=active_extractors,
            indices=active_indices,
            collection_service=collection_service,
            indexing_service=indexing_service,
            search_service=search_service,
        )
