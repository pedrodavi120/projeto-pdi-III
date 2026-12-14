# Ponto de entrada da API FastAPI

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.routes_collection import router as collection_router
from app.api.v1.routes_search import router as search_router
from app.api.v1.routes_system import router as system_router
from app.api.v1.schemas import ErrorResponse
from app.core.bootstrap import ensure_data_ready
from app.core.container import AppContainer
from app.core.exceptions import AppError


def create_app(container: AppContainer | None = None) -> FastAPI:
    # Aceita container injetado nos testes
    if container is None:
        ensure_data_ready()
    active_container = container or AppContainer.build()
    settings = active_container.settings

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Servidor REST da arquitetura cliente-servidor para Recuperação de "
            "Informação por Imagem (TAD0018 — EAJ/UFRN)."
        ),
    )
    app.state.container = active_container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        payload = ErrorResponse(
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    app.include_router(system_router, prefix="/api/v1")
    app.include_router(collection_router, prefix="/api/v1")
    app.include_router(search_router, prefix="/api/v1")

    return app


app = create_app()
