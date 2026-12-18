"""Tests for MediPulse AI FastAPI skeleton endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import create_app


def _make_test_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setenv("RUNTIME_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("SKIP_MODEL_LOAD", "true")
    monkeypatch.setenv("PINECONE_API_KEY", "")
    get_settings.cache_clear()
    app = create_app()
    return TestClient(app)


def test_health_endpoint_returns_structured_status(tmp_path: Path, monkeypatch) -> None:
    with _make_test_client(tmp_path, monkeypatch) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["version"] == "2.0.0"
    assert body["status"] in {"healthy", "degraded"}
    assert set(body["services"].keys()) == {"ollama", "pinecone", "redis"}
    assert body["services"]["pinecone"]["status"] == "not_configured"


def test_chat_stream_validation_and_sse(tmp_path: Path, monkeypatch) -> None:
    with _make_test_client(tmp_path, monkeypatch) as client:
        bad = client.post("/api/chat/stream", json={"query": "   "})
        assert bad.status_code == 422
        assert bad.json()["error"] == "http_error"

        res = client.post(
            "/api/chat/stream",
            json={"query": "What is metformin?", "session_id": "t1"},
        )
        assert res.status_code == 200
        assert "event: meta" in res.text
        assert "event: token" in res.text
        assert "event: done" in res.text


def test_feedback_endpoint_records_entry(tmp_path: Path, monkeypatch) -> None:
    with _make_test_client(tmp_path, monkeypatch) as client:
        res = client.post(
            "/api/feedback",
            json={
                "session_id": "t1",
                "query": "What is aspirin?",
                "answer": "Aspirin is an NSAID.",
                "route": "GENERAL_RAG",
                "rating": "up",
            },
        )
    assert res.status_code == 201
    assert res.json()["status"] == "recorded"
    assert res.json()["id"] >= 1
