# Testes unitários e de integração do índice vetorial FAISS (Cleiton Mizael)

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.core.config import Settings
from app.core.container import AppContainer
from app.core.interfaces.extractor import ApproachType
from app.main import create_app
from app.modules.retrieval.faiss_index import FaissVectorIndex


def _make_shape_png(
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    shape: str = "ellipse",
) -> bytes:
    img = Image.new("RGB", (180, 180), bg)
    draw = ImageDraw.Draw(img)
    if shape == "ellipse":
        draw.ellipse((45, 25, 135, 155), fill=fg)
    elif shape == "rect":
        draw.rectangle((35, 55, 145, 125), fill=fg)
    else:
        draw.polygon([(90, 20), (155, 150), (25, 150)], fill=fg)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_faiss_cosine_ranking_and_contract() -> None:
    index = FaissVectorIndex(ApproachType.TRADITIONAL, metric="cosine", index_type="flat")
    assert index.approach == ApproachType.TRADITIONAL
    assert index.is_implemented is True
    assert index.size() == 0
    assert index.dimension == 0

    index.reset(4)
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    index.add(["img-a", "img-b", "img-c", "img-d"], vectors)
    assert index.size() == 4
    assert index.dimension == 4

    matches = index.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3)
    assert len(matches) == 3
    assert [m.image_id for m in matches] == ["img-a", "img-b", "img-c"]
    assert [m.rank for m in matches] == [1, 2, 3]
    assert np.isclose(matches[0].score, 1.0, atol=1e-5)
    assert np.isclose(matches[0].distance, 0.0, atol=1e-5)
    assert matches[0].score >= matches[1].score >= matches[2].score


def test_faiss_l2_metric_ranking() -> None:
    index = FaissVectorIndex(ApproachType.DEEP, metric="l2", index_type="flat")
    index.reset(3)
    vectors = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [3.0, 4.0, 0.0],
        ],
        dtype=np.float32,
    )
    index.add(["origin", "unit", "far"], vectors)

    matches = index.search(np.array([0.1, 0.0, 0.0], dtype=np.float32), top_k=5)
    assert len(matches) == 3  # top_k limitado ao total indexado
    assert [m.image_id for m in matches] == ["origin", "unit", "far"]
    assert matches[0].distance < matches[1].distance < matches[2].distance
    assert matches[0].score > matches[1].score > matches[2].score


@pytest.mark.parametrize("index_type", ["ivf_flat", "hnsw"])
@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_faiss_approximate_index_types(index_type: str, metric: str) -> None:
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(40, 16)).astype(np.float32)
    ids = [f"img-{i}" for i in range(40)]

    index = FaissVectorIndex(
        ApproachType.DEEP,
        metric=metric,  # type: ignore[arg-type]
        index_type=index_type,  # type: ignore[arg-type]
        nlist=4,
        nprobe=4,
        hnsw_m=8,
        ef_construction=40,
        ef_search=32,
    )
    index.reset(16)
    index.add(ids, vectors)
    assert index.size() == 40

    matches = index.search(vectors[7], top_k=5)
    assert len(matches) == 5
    assert matches[0].image_id == "img-7"
    assert [m.rank for m in matches] == [1, 2, 3, 4, 5]


def test_faiss_persistence_save_and_load(tmp_path: Path) -> None:
    index_path = tmp_path / "índices_ação" / "traditional.faiss"
    index = FaissVectorIndex(ApproachType.TRADITIONAL, metric="cosine", index_type="flat")
    index.reset(4)
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    index.add(["id-1", "id-2", "id-3"], vectors)
    index.save(index_path)

    assert index_path.exists()
    assert index_path.with_suffix(".meta.json").exists()

    reloaded = FaissVectorIndex(ApproachType.TRADITIONAL)
    assert reloaded.load(index_path) is True
    assert reloaded.size() == 3
    assert reloaded.dimension == 4

    matches = reloaded.search(np.array([0.0, 0.9, 0.1, 0.0], dtype=np.float32), top_k=2)
    assert [m.image_id for m in matches] == ["id-2", "id-3"]

    missing = FaissVectorIndex(ApproachType.DEEP)
    assert missing.load(tmp_path / "indices" / "inexistente.faiss") is False


def test_faiss_validations_and_reset() -> None:
    index = FaissVectorIndex(ApproachType.TRADITIONAL)
    assert index.search(np.zeros(4, dtype=np.float32), top_k=3) == []

    index.reset(4)
    with pytest.raises(ValueError, match="image_ids"):
        index.add(["only-one"], np.zeros((2, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="não finitos"):
        index.add(["bad"], np.array([[1.0, np.nan, 0.0, 0.0]], dtype=np.float32))

    index.add(["ok"], np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="Dimensão"):
        index.search(np.zeros(8, dtype=np.float32), top_k=1)

    index.reset(4)
    assert index.size() == 0


def test_end_to_end_real_traditional_and_faiss_api(tmp_path: Path) -> None:
    settings = Settings.from_env(data_dir_override=tmp_path / "data")
    container = AppContainer.build(settings)
    client = TestClient(create_app(container))

    # Todos os componentes agora devem reportar status "ready"
    status_resp = client.get("/api/v1/system/status")
    assert status_resp.status_code == 200
    status_payload = status_resp.json()
    assert status_payload["status"] == "ready"
    by_key = {comp["key"]: comp for comp in status_payload["components"]}
    assert by_key["index_traditional"]["status"] == "ready"
    assert by_key["index_deep"]["status"] == "ready"

    # Cadastra coleção com formas/cores distintas
    green_leaf = _make_shape_png((240, 240, 240), (35, 145, 45), "ellipse")
    blue_rect = _make_shape_png((240, 240, 240), (35, 65, 195), "rect")
    red_tri = _make_shape_png((240, 240, 240), (195, 40, 40), "triangle")

    for fname, raw, label, cat in [
        ("folha_verde.png", green_leaf, "folha-verde", "folha"),
        ("retangulo_azul.png", blue_rect, "retangulo-azul", "retangulo"),
        ("triangulo_vermelho.png", red_tri, "triangulo-vermelho", "triangulo"),
    ]:
        up = client.post(
            "/api/v1/collection/images",
            files=[("files", (fname, raw, "image/png"))],
            data={"label": label, "category": cat},
        )
        assert up.status_code == 201

    # Indexa com abordagem tradicional real + FAISS real
    idx_resp = client.post("/api/v1/collection/index", json={"approach": "traditional"})
    assert idx_resp.status_code == 200
    report = idx_resp.json()["reports"][0]
    assert report["processed_count"] == 3
    assert report["vector_dimension"] == 35

    # Consulta externa (RF08)
    query_leaf = _make_shape_png((238, 238, 238), (40, 140, 50), "ellipse")
    search_resp = client.post(
        "/api/v1/search",
        files={"file": ("query.png", query_leaf, "image/png")},
        data={"approach": "traditional", "top_k": "2"},
    )
    assert search_resp.status_code == 200
    body = search_resp.json()
    assert body["collection_size"] == 3
    assert body["indexed_count"] == 3
    assert len(body["results"]) == 2
    assert body["results"][0]["image"]["category"] == "folha"
    assert body["results"][0]["rank"] == 1
    assert body["results"][0]["score"] >= body["results"][1]["score"]

    # Recria container do zero para confirmar recarga automática do índice .faiss persistido
    reloaded_container = AppContainer.build(settings)
    assert reloaded_container.indices[ApproachType.TRADITIONAL].size() == 3
