# Fixtures e implementações fake exclusivas de testes

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.core.container import AppContainer
from app.core.interfaces.extractor import ApproachType, BaseFeatureExtractor, ExtractionResult
from app.core.interfaces.vector_index import BaseVectorIndex, IndexMatch
from app.main import create_app


def make_test_image_bytes(
    color: tuple[int, int, int],
    *,
    size: tuple[int, int] = (64, 64),
    fmt: str = "PNG",
) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class FakeRgbMeanExtractor(BaseFeatureExtractor):
    # Extrator fake determinístico só para testes E2E

    def __init__(self, approach: ApproachType) -> None:
        self._approach = approach

    @property
    def approach(self) -> ApproachType:
        return self._approach

    @property
    def name(self) -> str:
        return f"Test-RGBMean-{self._approach.value}"

    @property
    def dimension(self) -> int:
        return 3

    @property
    def is_implemented(self) -> bool:
        return True

    def extract(self, image_bytes: bytes) -> ExtractionResult:
        with Image.open(io.BytesIO(image_bytes)) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        mean_vec = arr.mean(axis=(0, 1)).astype(np.float32)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 0:
            mean_vec = (mean_vec / norm).astype(np.float32)
        return ExtractionResult(vector=mean_vec, extraction_time_ms=0.5)


class InMemoryTestVectorIndex(BaseVectorIndex):
    # Índice em memória só para testar o fluxo completo sem FAISS

    def __init__(self, approach: ApproachType) -> None:
        self._approach = approach
        self._dim = 0
        self._ids: list[str] = []
        self._vectors: np.ndarray | None = None

    @property
    def approach(self) -> ApproachType:
        return self._approach

    @property
    def name(self) -> str:
        return f"Test-InMemoryIndex-{self._approach.value}"

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def is_implemented(self) -> bool:
        return True

    def add(self, image_ids: list[str], vectors: np.ndarray) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        self._ids.extend(image_ids)
        self._vectors = arr if self._vectors is None else np.vstack([self._vectors, arr])

    def search(self, query_vector: np.ndarray, top_k: int) -> list[IndexMatch]:
        if self._vectors is None or not self._ids:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        dists = np.linalg.norm(self._vectors - q[None, :], axis=1)
        order = np.argsort(dists)[:top_k]
        matches: list[IndexMatch] = []
        for rank, idx in enumerate(order, start=1):
            dist = float(dists[idx])
            score = float(1.0 / (1.0 + dist))
            matches.append(
                IndexMatch(
                    image_id=self._ids[int(idx)],
                    score=score,
                    distance=dist,
                    rank=rank,
                )
            )
        return matches

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test-index-marker", encoding="utf-8")

    def load(self, path: Path) -> bool:
        return path.exists()

    def size(self) -> int:
        return len(self._ids)

    def reset(self, dimension: int | None = None) -> None:
        self._ids = []
        self._vectors = None
        if dimension is not None:
            self._dim = dimension


@pytest.fixture()
def temp_settings(tmp_path: Path) -> Settings:
    return Settings.from_env(data_dir_override=tmp_path / "data")


@pytest.fixture()
def default_client(temp_settings: Settings) -> TestClient:
    container = AppContainer.build(temp_settings)
    app = create_app(container)
    return TestClient(app)


@pytest.fixture()
def integrated_client(temp_settings: Settings) -> TestClient:
    container = AppContainer.build(
        temp_settings,
        extractors={
            ApproachType.TRADITIONAL: FakeRgbMeanExtractor(ApproachType.TRADITIONAL),
            ApproachType.DEEP: FakeRgbMeanExtractor(ApproachType.DEEP),
        },
        indices={
            ApproachType.TRADITIONAL: InMemoryTestVectorIndex(ApproachType.TRADITIONAL),
            ApproachType.DEEP: InMemoryTestVectorIndex(ApproachType.DEEP),
        },
    )
    app = create_app(container)
    return TestClient(app)
