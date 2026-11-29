from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_similar_returns_all_scores():
    r = client.post("/similar", json={"a": "reset password", "b": "password reset"}).json()
    assert set(r) == {"cosine", "jaccard", "edit_ratio", "hybrid"}
    assert r["cosine"] > 0.9


def test_empty_text_rejected():
    assert client.post("/similar", json={"a": "", "b": "x"}).status_code == 422


def test_add_search_delete_flow():
    app_module.index._docs.clear()
    app_module.index._rebuild()
    assert client.post("/documents", json={"id": "d1", "text": "how to reset your password"}).status_code == 200
    assert client.post("/documents", json={"id": "d2", "text": "refund policy details"}).status_code == 200
    hits = client.post("/search", json={"q": "password reset", "k": 1}).json()["hits"]
    assert hits[0]["doc_id"] == "d1"
    assert client.delete("/documents/d1").status_code == 200
    assert client.delete("/documents/nope").status_code == 404
