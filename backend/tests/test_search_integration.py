# Teste E2E de indexação e consulta externa (RF02–RF08, RN06, RN07)

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import make_test_image_bytes


def test_end_to_end_indexing_and_external_query_ranking(
    integrated_client: TestClient,
) -> None:
    red_bytes = make_test_image_bytes((240, 20, 20))
    green_bytes = make_test_image_bytes((20, 240, 20))
    blue_bytes = make_test_image_bytes((20, 20, 240))

    for fname, data, label in [
        ("red.png", red_bytes, "vermelho"),
        ("green.png", green_bytes, "verde"),
        ("blue.png", blue_bytes, "azul"),
    ]:
        resp = integrated_client.post(
            "/api/v1/collection/images",
            files=[("files", (fname, data, "image/png"))],
            data={"label": label, "category": "cores"},
        )
        assert resp.status_code == 201

    idx_resp = integrated_client.post(
        "/api/v1/collection/index",
        json={"approach": "both"},
    )
    assert idx_resp.status_code == 200
    reports = idx_resp.json()["reports"]
    assert len(reports) == 2
    assert all(r["processed_count"] == 3 and r["vector_dimension"] == 3 for r in reports)

    # Consulta externa não deve entrar na coleção (RF08)
    external_query = make_test_image_bytes((235, 30, 25))
    search_resp = integrated_client.post(
        "/api/v1/search",
        files={"file": ("externa.png", external_query, "image/png")},
        data={"approach": "traditional", "top_k": "2"},
    )
    assert search_resp.status_code == 200
    body = search_resp.json()

    assert body["approach"] == "traditional"
    assert body["collection_size"] == 3
    assert body["indexed_count"] == 3
    assert body["top_k_requested"] == 2
    assert len(body["results"]) == 2
    assert body["results"][0]["rank"] == 1
    assert body["results"][0]["image"]["label"] == "vermelho"
    assert body["results"][0]["score"] >= body["results"][1]["score"]
    assert body["telemetry"]["total_ms"] >= 0.0
