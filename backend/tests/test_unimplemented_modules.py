# Garante HTTP 501 enquanto os módulos de PDI e FAISS não estiverem prontos

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import make_test_image_bytes


def test_system_status_reports_unimplemented_modules(default_client: TestClient) -> None:
    resp = default_client.get("/api/v1/system/status")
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
    default_client: TestClient,
) -> None:
    img_bytes = make_test_image_bytes((10, 120, 200))
    default_client.post(
        "/api/v1/collection/images",
        files=[("files", ("azul.png", img_bytes, "image/png"))],
    )

    idx_resp = default_client.post(
        "/api/v1/collection/index",
        json={"approach": "traditional"},
    )
    assert idx_resp.status_code == 501
    assert idx_resp.json()["code"] == "component_not_implemented"

    search_resp = default_client.post(
        "/api/v1/search",
        files={"file": ("query.png", img_bytes, "image/png")},
        data={"approach": "deep", "top_k": "3"},
    )
    assert search_resp.status_code == 501
    assert search_resp.json()["code"] == "component_not_implemented"
