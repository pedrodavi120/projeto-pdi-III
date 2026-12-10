# Garante HTTP 501 quando algum módulo plugável ainda não estiver implementado
# e confirma que o container padrão atual reporta todos os módulos como prontos.

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.container import AppContainer
from app.core.exceptions import ComponentNotImplementedError
from app.core.interfaces.extractor import ApproachType, BaseFeatureExtractor, ExtractionResult
from app.core.interfaces.vector_index import BaseVectorIndex, IndexMatch
from app.main import create_app
from tests.conftest import make_test_image_bytes


class _StubUnimplementedExtractor(BaseFeatureExtractor):
    def __init__(self, approach: ApproachType) -> None:
        self._approach = approach

    @property
    def approach(self) -> ApproachType:
        return self._approach

    @property
    def name(self) -> str:
        return f"Stub-Extractor-{self._approach.value}"

    @property
    def dimension(self) -> int:
        return 0

    @property
    def is_implemented(self) -> bool:
        return False

    def extract(self, image_bytes: bytes) -> ExtractionResult:
        raise ComponentNotImplementedError("Extrator não implementado.")


class _StubUnimplementedIndex(BaseVectorIndex):
    def __init__(self, approach: ApproachType) -> None:
        self._approach = approach

    @property
    def approach(self) -> ApproachType:
        return self._approach

    @property
    def name(self) -> str:
        return f"Stub-Index-{self._approach.value}"

    @property
    def dimension(self) -> int:
        return 0

    @property
    def is_implemented(self) -> bool:
        return False

    def add(self, image_ids: list[str], vectors: np.ndarray) -> None:
        raise ComponentNotImplementedError("Índice não implementado.")

    def search(self, query_vector: np.ndarray, top_k: int) -> list[IndexMatch]:
        raise ComponentNotImplementedError("Índice não implementado.")

    def save(self, path: Path) -> None:
        raise ComponentNotImplementedError("Índice não implementado.")

    def load(self, path: Path) -> bool:
        return False

    def size(self) -> int:
        return 0

    def reset(self, dimension: int | None = None) -> None:
        raise ComponentNotImplementedError("Índice não implementado.")


def _build_unimplemented_client(temp_settings: Settings) -> TestClient:
    container = AppContainer.build(
        temp_settings,
        extractors={
            ApproachType.TRADITIONAL: _StubUnimplementedExtractor(ApproachType.TRADITIONAL),
            ApproachType.DEEP: _StubUnimplementedExtractor(ApproachType.DEEP),
        },
        indices={
            ApproachType.TRADITIONAL: _StubUnimplementedIndex(ApproachType.TRADITIONAL),
            ApproachType.DEEP: _StubUnimplementedIndex(ApproachType.DEEP),
        },
    )
    return TestClient(create_app(container))


def test_system_status_reports_unimplemented_modules(temp_settings: Settings) -> None:
    client = _build_unimplemented_client(temp_settings)
    resp = client.get("/api/v1/system/status")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "partial"

    by_key = {comp["key"]: comp for comp in payload["components"]}
    assert by_key["storage"]["status"] == "ready"
    assert by_key["extractor_traditional"]["status"] == "not_implemented"
    assert by_key["extractor_deep"]["status"] == "not_implemented"
    assert by_key["index_traditional"]["status"] == "not_implemented"
    assert by_key["index_deep"]["status"] == "not_implemented"


def test_index_and_search_return_501_when_modules_not_implemented(
    temp_settings: Settings,
) -> None:
    client = _build_unimplemented_client(temp_settings)
    img_bytes = make_test_image_bytes((10, 120, 200))
    client.post(
        "/api/v1/collection/images",
        files=[("files", ("azul.png", img_bytes, "image/png"))],
    )

    idx_resp = client.post(
        "/api/v1/collection/index",
        json={"approach": "traditional"},
    )
    assert idx_resp.status_code == 501
    assert idx_resp.json()["code"] == "component_not_implemented"

    search_resp = client.post(
        "/api/v1/search",
        files={"file": ("query.png", img_bytes, "image/png")},
        data={"approach": "deep", "top_k": "3"},
    )
    assert search_resp.status_code == 501
    assert search_resp.json()["code"] == "component_not_implemented"


def test_default_container_reports_all_modules_ready(default_client: TestClient) -> None:
    resp = default_client.get("/api/v1/system/status")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ready"
    assert all(comp["status"] == "ready" for comp in payload["components"])
