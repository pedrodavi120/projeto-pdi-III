# Testes da coleção de imagens (RF01, RF07)

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import make_test_image_bytes


def test_collection_crud_lifecycle(default_client: TestClient) -> None:
    img_bytes = make_test_image_bytes((220, 40, 40), size=(48, 32), fmt="PNG")

    upload_resp = default_client.post(
        "/api/v1/collection/images",
        files=[("files", ("vermelho.png", img_bytes, "image/png"))],
        data={"label": "cor_vermelha", "category": "teste"},
    )
    assert upload_resp.status_code == 201
    uploaded = upload_resp.json()
    assert uploaded["uploaded_count"] == 1
    item = uploaded["images"][0]
    image_id = item["id"]
    assert item["original_filename"] == "vermelho.png"
    assert item["label"] == "cor_vermelha"
    assert item["category"] == "teste"
    assert item["width"] == 48
    assert item["height"] == 32
    assert item["indexed_traditional"] is False
    assert item["indexed_deep"] is False

    list_resp = default_client.get("/api/v1/collection/images")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1

    file_resp = default_client.get(item["image_url"])
    assert file_resp.status_code == 200
    assert file_resp.headers["content-type"] == "image/png"
    assert file_resp.content == img_bytes

    del_resp = default_client.delete(f"/api/v1/collection/images/{image_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    not_found_resp = default_client.get(f"/api/v1/collection/images/{image_id}")
    assert not_found_resp.status_code == 404


def test_rejects_corrupted_upload(default_client: TestClient) -> None:
    resp = default_client.post(
        "/api/v1/collection/images",
        files=[("files", ("fake.png", b"nao-e-uma-imagem", "image/png"))],
    )
    assert resp.status_code == 400
    assert resp.json()["code"] == "invalid_image"
