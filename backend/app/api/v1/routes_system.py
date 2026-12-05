# Rotas de saúde e status real do sistema

from __future__ import annotations

import os
import platform
import sys

import psutil
from fastapi import APIRouter, Request

from app.api.v1.schemas import (
    CollectionStats,
    ComponentStatus,
    EnvironmentInfo,
    HealthResponse,
    SystemStatusResponse,
)
from app.core.container import AppContainer
from app.core.interfaces.extractor import ApproachType

router = APIRouter(tags=["Sistema"])


def _get_container(request: Request) -> AppContainer:
    return request.app.state.container


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    container = _get_container(request)
    return HealthResponse(
        status="ok",
        app_name=container.settings.app_name,
        version=container.settings.app_version,
    )


@router.get("/system/status", response_model=SystemStatusResponse)
def system_status(request: Request) -> SystemStatusResponse:
    container = _get_container(request)
    counts = container.catalog.counts()

    ext_trad = container.extractors[ApproachType.TRADITIONAL]
    ext_deep = container.extractors[ApproachType.DEEP]
    idx_trad = container.indices[ApproachType.TRADITIONAL]
    idx_deep = container.indices[ApproachType.DEEP]

    components = [
        ComponentStatus(
            key="storage",
            name="Catálogo SQLite + Armazenamento de Imagens",
            owner="Pedro Davi (Arquiteto de Software)",
            status="ready",
            details=f"{counts['total_images']} imagens armazenadas em disco.",
        ),
        ComponentStatus(
            key="extractor_traditional",
            name=ext_trad.name,
            owner="Thiago de Lima (Engenheiro de PDI)",
            status="ready" if ext_trad.is_implemented else "not_implemented",
            dimension=ext_trad.dimension if ext_trad.is_implemented else None,
            details=(
                "Extração tradicional operacional."
                if ext_trad.is_implemented
                else "Aguardando implementação em backend/app/modules/extraction/traditional.py"
            ),
        ),
        ComponentStatus(
            key="extractor_deep",
            name=ext_deep.name,
            owner="Thiago de Lima (Engenheiro de PDI)",
            status="ready" if ext_deep.is_implemented else "not_implemented",
            dimension=ext_deep.dimension if ext_deep.is_implemented else None,
            details=(
                "Extração DINOv2 operacional."
                if ext_deep.is_implemented
                else "Aguardando implementação em backend/app/modules/extraction/deep_dinov2.py"
            ),
        ),
        ComponentStatus(
            key="index_traditional",
            name=idx_trad.name,
            owner="Cleiton Mizael (Engenheiro de Recuperação de Informação)",
            status="ready" if idx_trad.is_implemented else "not_implemented",
            dimension=idx_trad.dimension if idx_trad.is_implemented and idx_trad.dimension > 0 else None,
            indexed_vectors=idx_trad.size() if idx_trad.is_implemented else 0,
            details=(
                f"{idx_trad.size()} vetores indexados."
                if idx_trad.is_implemented
                else "Aguardando implementação em backend/app/modules/retrieval/faiss_index.py"
            ),
        ),
        ComponentStatus(
            key="index_deep",
            name=idx_deep.name,
            owner="Cleiton Mizael (Engenheiro de Recuperação de Informação)",
            status="ready" if idx_deep.is_implemented else "not_implemented",
            dimension=idx_deep.dimension if idx_deep.is_implemented and idx_deep.dimension > 0 else None,
            indexed_vectors=idx_deep.size() if idx_deep.is_implemented else 0,
            details=(
                f"{idx_deep.size()} vetores indexados."
                if idx_deep.is_implemented
                else "Aguardando implementação em backend/app/modules/retrieval/faiss_index.py"
            ),
        ),
    ]

    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    env = EnvironmentInfo(
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        cpu_count=os.cpu_count() or 1,
        memory_total_mb=round(vm.total / (1024 * 1024), 2),
        process_rss_mb=round(proc.memory_info().rss / (1024 * 1024), 2),
    )

    all_ready = all(c.status == "ready" for c in components)
    return SystemStatusResponse(
        status="ready" if all_ready else "partial",
        collection=CollectionStats(**counts),
        components=components,
        environment=env,
    )
