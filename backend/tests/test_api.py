from fastapi.testclient import TestClient

from app import main
from app.config import Settings


def test_document_lifecycle(tmp_path, monkeypatch):
    settings = Settings(embedding_provider="fake", data_dir=str(tmp_path))
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    with TestClient(main.app) as client:
        assert client.get("/api/health").json()["documents"] == 0

        r = client.post("/api/documents", files={"file": ("policy.md", b"# Leave\n\n24 days of leave.", "text/markdown")})
        assert r.status_code == 201, r.text
        doc = r.json()
        assert doc["chunks"] >= 1 and doc["source"] == "upload"

        r = client.post("/api/documents/text", json={"title": "Receipt scan", "text": "Total 42 USD", "language": "en"})
        assert r.status_code == 201 and r.json()["filename"] == "Receipt scan.txt"

        assert len(client.get("/api/documents").json()) == 2
        assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
        assert len(client.get("/api/documents").json()) == 1


def test_rejects_unsupported_file(tmp_path, monkeypatch):
    settings = Settings(embedding_provider="fake", data_dir=str(tmp_path))
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    with TestClient(main.app) as client:
        r = client.post("/api/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
        assert r.status_code == 422


def test_starts_without_api_keys_and_explains(tmp_path, monkeypatch):
    settings = Settings(embedding_provider="openai", openai_api_key=None, data_dir=str(tmp_path))
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    with TestClient(main.app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "needs_config" and "OPENAI_API_KEY" in health["config_error"]
        r = client.post("/api/documents/text", json={"title": "t", "text": "x"})
        assert r.status_code == 503
