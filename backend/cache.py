"""Redis-backed query caching (exact + semantic) and multi-turn session memory."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import redis.asyncio as aioredis
import structlog
from redis.exceptions import RedisError

from backend.schemas import RouteType

logger = structlog.get_logger(__name__)

_PUNCT_STRIP_RE = re.compile(r"[^\w\s-]+")


def normalize_query(query: str) -> str:
    """Normalize query text for deterministic hash lookup."""
    lowered = query.lower().strip()
    cleaned = _PUNCT_STRIP_RE.sub(" ", lowered)
    return " ".join(cleaned.split())


def query_cache_key(query: str, scope: str = "global") -> str:
    """Build Redis key for exact normalized query cache."""
    digest = hashlib.sha256(f"{scope}:{normalize_query(query)}".encode()).hexdigest()[:24]
    return f"medipulse:cache:q:{scope}:{digest}"


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class CachedChatEntry:
    """Serialized response entry stored in Redis cache."""

    query: str
    answer: str
    route: RouteType
    citations: list[dict[str, Any]]
    created_at: float


class CacheManager:
    """Manages Redis query caching and sliding-window multi-turn conversation memory."""

    def __init__(
        self,
        redis_client: aioredis.Redis | None = None,
        ttl_seconds: int = 3600,
        max_turns: int = 4,
        semantic_threshold: float = 0.94,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._redis = redis_client
        self._ttl = ttl_seconds
        self._max_messages = max(1, max_turns) * 2
        self._semantic_threshold = semantic_threshold
        self._embed_fn = embed_fn

        # Local in-memory fallback used only when Redis is unavailable.
        self._local_cache: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._local_semantic: dict[str, list[dict[str, Any]]] = {}
        self._local_history: dict[str, list[dict[str, str]]] = {}

    async def _embed(self, text: str) -> list[float] | None:
        if self._embed_fn is None:
            return None
        try:
            vec = await asyncio.to_thread(self._embed_fn, text)
            return [float(x) for x in vec]
        except (ValueError, TypeError, RuntimeError) as exc:
            logger.warning("cache_embedding_failed", error=str(exc))
            return None

    async def get_cached_response(
        self,
        query: str,
        scope: str = "global",
    ) -> CachedChatEntry | None:
        """Look up a cached response by exact normalized hash, then semantic similarity."""
        key = query_cache_key(query, scope=scope)
        raw_payload: str | None = None

        if self._redis is not None:
            try:
                raw_payload = await self._redis.get(key)
            except RedisError as exc:
                logger.warning("redis_cache_get_failed", error=str(exc))
        else:
            entry = self._local_cache.get(key)
            if entry is not None:
                expires_at, val = entry
                if time.time() < expires_at:
                    raw_payload = val
                else:
                    self._local_cache.pop(key, None)

        if raw_payload:
            data = json.loads(raw_payload)
            return CachedChatEntry(**data)

        # Optional semantic match when embedder is available.
        query_vec = await self._embed(query)
        if query_vec is None:
            return None

        sem_key = f"medipulse:cache:semantic:{scope}"
        candidates_raw: list[str] = []
        if self._redis is not None:
            try:
                candidates_raw = await self._redis.lrange(sem_key, 0, 99)
            except RedisError as exc:
                logger.warning("redis_semantic_get_failed", error=str(exc))
        else:
            candidates_raw = [json.dumps(item) for item in self._local_semantic.get(scope, [])]

        best_score = 0.0
        best_entry: CachedChatEntry | None = None
        for item_str in candidates_raw:
            item = json.loads(item_str)
            sim = _cosine_similarity(query_vec, item.get("embedding", []))
            if sim >= self._semantic_threshold and sim > best_score:
                best_score = sim
                best_entry = CachedChatEntry(**item["payload"])

        return best_entry

    async def set_cached_response(
        self,
        query: str,
        answer: str,
        route: RouteType,
        citations: list[dict[str, Any]],
        scope: str = "global",
    ) -> None:
        """Store response in exact hash cache and optional semantic index with TTL."""
        entry = CachedChatEntry(
            query=query,
            answer=answer,
            route=route,
            citations=citations,
            created_at=time.time(),
        )
        payload_dict = {
            "query": entry.query,
            "answer": entry.answer,
            "route": entry.route,
            "citations": entry.citations,
            "created_at": entry.created_at,
        }
        serialized = json.dumps(payload_dict)
        key = query_cache_key(query, scope=scope)

        if self._redis is not None:
            try:
                await self._redis.setex(key, self._ttl, serialized)
            except RedisError as exc:
                logger.warning("redis_cache_set_failed", error=str(exc))
        else:
            self._local_cache[key] = (time.time() + self._ttl, serialized)
            if len(self._local_cache) > 256:
                self._local_cache.popitem(last=False)

        query_vec = await self._embed(query)
        if query_vec is not None:
            sem_record = {"embedding": query_vec, "payload": payload_dict}
            if self._redis is not None:
                sem_key = f"medipulse:cache:semantic:{scope}"
                try:
                    await self._redis.lpush(sem_key, json.dumps(sem_record))
                    await self._redis.ltrim(sem_key, 0, 99)
                    await self._redis.expire(sem_key, self._ttl)
                except RedisError as exc:
                    logger.warning("redis_semantic_set_failed", error=str(exc))
            else:
                bucket = self._local_semantic.setdefault(scope, [])
                bucket.insert(0, sem_record)
                del bucket[100:]

    async def get_session_history(self, session_id: str) -> list[dict[str, str]]:
        """Return up to the last `max_turns` turns (2 * max_turns messages) for a session."""
        hist_key = f"medipulse:session:{session_id}:history"
        if self._redis is not None:
            try:
                raw_items = await self._redis.lrange(hist_key, -self._max_messages, -1)
                return [json.loads(item) for item in raw_items]
            except RedisError as exc:
                logger.warning("redis_history_get_failed", error=str(exc))

        return list(self._local_history.get(session_id, [])[-self._max_messages :])

    async def append_session_turn(
        self,
        session_id: str,
        user_query: str,
        assistant_answer: str,
    ) -> None:
        """Append user + assistant messages and trim session memory to last 4 turns."""
        hist_key = f"medipulse:session:{session_id}:history"
        user_msg = {"role": "user", "content": user_query}
        assistant_msg = {"role": "assistant", "content": assistant_answer}

        if self._redis is not None:
            try:
                await self._redis.rpush(hist_key, json.dumps(user_msg), json.dumps(assistant_msg))
                await self._redis.ltrim(hist_key, -self._max_messages, -1)
                await self._redis.expire(hist_key, self._ttl * 4)
                return
            except RedisError as exc:
                logger.warning("redis_history_set_failed", error=str(exc))

        turns = self._local_history.setdefault(session_id, [])
        turns.extend([user_msg, assistant_msg])
        if len(turns) > self._max_messages:
            del turns[: len(turns) - self._max_messages]

    async def clear_session(self, session_id: str) -> None:
        """Clear stored conversation history for a session."""
        hist_key = f"medipulse:session:{session_id}:history"
        if self._redis is not None:
            try:
                await self._redis.delete(hist_key)
            except RedisError as exc:
                logger.warning("redis_history_clear_failed", error=str(exc))
        self._local_history.pop(session_id, None)
