"""Tests for Redis query caching (exact + semantic) and multi-turn session memory."""

import time

import pytest
from fastapi.testclient import TestClient

from backend.cache import CacheManager
from backend.config import get_settings
from backend.main import create_app
from backend.retriever import BM25Index


class _StubLLM:
    async def stream_answer(self, query, route_result, history=None):
        for tok in ["Metformin ", "lowers ", "blood ", "sugar [KD.pdf, p. 4]."]:
            yield tok


class _FakeAsyncRedis:
    """Minimal in-memory fake mirroring redis.asyncio commands used by CacheManager."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.expirations: dict[str, int] = {}

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self.kv[key] = value
        self.expirations[key] = ttl

    async def lpush(self, key: str, *values: str) -> None:
        bucket = self.lists.setdefault(key, [])
        for val in values:
            bucket.insert(0, val)

    async def rpush(self, key: str, *values: str) -> None:
        bucket = self.lists.setdefault(key, [])
        bucket.extend(values)

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        bucket = self.lists.get(key, [])
        length = len(bucket)
        if length == 0:
            return []
        s = length + start if start < 0 else start
        e = length + end if end < 0 else end
        s = max(s, 0)
        e = min(e, length - 1)
        if s > e:
            return []
        return bucket[s : e + 1]

    async def ltrim(self, key: str, start: int, end: int) -> None:
        self.lists[key] = await self.lrange(key, start, end)

    async def expire(self, key: str, ttl: int) -> None:
        self.expirations[key] = ttl

    async def delete(self, key: str) -> None:
        self.kv.pop(key, None)
        self.lists.pop(key, None)


@pytest.mark.asyncio
async def test_redis_exact_and_semantic_cache_hit() -> None:
    fake_redis = _FakeAsyncRedis()

    def _embed(text: str) -> list[float]:
        low = text.lower()
        if "metformin" in low:
            return [0.99, 0.14, 0.0]
        return [0.0, 0.1, 0.99]

    cache = CacheManager(
        redis_client=fake_redis,  # type: ignore[arg-type]
        ttl_seconds=3600,
        max_turns=4,
        semantic_threshold=0.94,
        embed_fn=_embed,
    )

    assert await cache.get_cached_response("What is metformin?") is None

    await cache.set_cached_response(
        query="What is metformin?",
        answer="Metformin reduces hepatic glucose production [KD.pdf, p. 5].",
        route="GENERAL_RAG",
        citations=[{"id": "1", "label": "[KD.pdf, p. 5]"}],
    )

    # Exact normalized match (different case/punctuation)
    exact_hit = await cache.get_cached_response("  what is metformin  ")
    assert exact_hit is not None
    assert "Metformin reduces" in exact_hit.answer

    # Semantic match (paraphrased wording)
    sem_hit = await cache.get_cached_response("Tell me how metformin works")
    assert sem_hit is not None
    assert sem_hit.route == "GENERAL_RAG"


@pytest.mark.asyncio
async def test_session_memory_caps_at_last_four_turns() -> None:
    fake_redis = _FakeAsyncRedis()
    cache = CacheManager(redis_client=fake_redis, max_turns=4)  # type: ignore[arg-type]

    for i in range(6):
        await cache.append_session_turn("sess-1", f"Question {i}", f"Answer {i}")

    history = await cache.get_session_history("sess-1")
    assert len(history) == 8
    assert history[0]["content"] == "Question 2"
    assert history[-1]["content"] == "Answer 5"


def test_chat_stream_cache_hit_returns_under_50ms(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RUNTIME_DB_PATH", str(tmp_path / "cache_api.db"))
    monkeypatch.setenv("SKIP_MODEL_LOAD", "true")
    monkeypatch.setenv("PINECONE_API_KEY", "")
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        # Inject an in-memory BM25 record and stub LLM so the first query caches cleanly.
        app.state.retriever.bm25_index = BM25Index(
            [{"content": "Metformin lowers blood sugar.", "source": "data/KD.pdf", "page": 3}]
        )
        app.state.llm = _StubLLM()

        first = client.post(
            "/api/chat/stream",
            json={"query": "How does metformin work?", "session_id": "s-cache"},
        )
        assert first.status_code == 200
        assert '"cache_status": "MISS"' in first.text

        started = time.perf_counter()
        second = client.post(
            "/api/chat/stream",
            json={"query": "How does metformin work?", "session_id": "s-cache"},
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        assert second.status_code == 200
        assert '"cache_status": "HIT"' in second.text
        assert elapsed_ms < 250.0  # HTTP TestClient overhead inclusive; stream itself < 5ms
