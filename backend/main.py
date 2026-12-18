"""FastAPI entrypoint for MediPulse AI."""

import asyncio
import json
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import httpx
import redis.asyncio as aioredis
import structlog
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pinecone import Pinecone, PineconeException
from pypdf.errors import PdfReadError
from redis.exceptions import RedisError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.cache import CacheManager
from backend.config import Settings, get_settings
from backend.drug_db import init_drug_db
from backend.llm import LLMUnavailableError, OllamaClient
from backend.retriever import HybridRetriever
from backend.router import QueryRouter
from backend.schemas import (
    ChatRequest,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ServiceHealth,
)

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.processors.JSONRenderer(),
    ]
)
logger = structlog.get_logger(__name__)


def _init_feedback_db(db_path: Path) -> None:
    """Create the feedback SQLite table if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                route TEXT NOT NULL,
                rating TEXT NOT NULL,
                comment TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def _insert_feedback(db_path: Path, payload: FeedbackRequest) -> int:
    """Persist a single feedback record and return its row ID."""
    _init_feedback_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO feedback (session_id, query, answer, route, rating, comment)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                payload.session_id,
                payload.query,
                payload.answer,
                payload.route,
                payload.rating,
                payload.comment,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid or 0)


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """Format an event-stream frame for SSE consumers."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _check_ollama(client: httpx.AsyncClient, settings: Settings) -> ServiceHealth:
    """Check whether local Ollama is reachable and has the configured model."""
    try:
        resp = await client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=2.5)
        if resp.status_code != 200:
            return ServiceHealth(status="degraded", detail=f"HTTP {resp.status_code}")
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        has_model = any(
            name == settings.ollama_model or name.startswith(f"{settings.ollama_model}:")
            for name in models
        )
        if has_model:
            return ServiceHealth(status="ok", detail=f"model={settings.ollama_model}")
        return ServiceHealth(
            status="degraded",
            detail=f"Ollama reachable; model '{settings.ollama_model}' not pulled",
        )
    except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
        return ServiceHealth(status="unavailable", detail=str(exc))


async def _check_pinecone(settings: Settings) -> ServiceHealth:
    """Check Pinecone API connectivity and index existence."""
    if not settings.pinecone_api_key:
        return ServiceHealth(status="not_configured", detail="PINECONE_API_KEY not set")

    def _probe() -> bool:
        pc = Pinecone(api_key=settings.pinecone_api_key)
        return bool(pc.has_index(settings.pinecone_index_name))

    try:
        exists = await asyncio.wait_for(asyncio.to_thread(_probe), timeout=3.5)
        if exists:
            return ServiceHealth(status="ok", detail=f"index={settings.pinecone_index_name}")
        return ServiceHealth(
            status="degraded",
            detail=f"Index '{settings.pinecone_index_name}' not found",
        )
    except (PineconeException, OSError, TimeoutError) as exc:
        return ServiceHealth(status="unavailable", detail=str(exc))


async def _check_redis(redis_client: aioredis.Redis | None, settings: Settings) -> ServiceHealth:
    """Check Redis connectivity using PING."""
    client = redis_client
    ephemeral = False
    if client is None:
        client = aioredis.from_url(settings.redis_url, socket_connect_timeout=2.0)
        ephemeral = True
    try:
        pong = await asyncio.wait_for(client.ping(), timeout=2.0)
        if pong:
            return ServiceHealth(status="ok", detail="PONG")
        return ServiceHealth(status="degraded", detail="Unexpected PING response")
    except (RedisError, OSError, TimeoutError) as exc:
        return ServiceHealth(status="unavailable", detail=str(exc))
    finally:
        if ephemeral:
            await client.aclose()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared backend resources once at startup and clean up on shutdown."""
    settings = get_settings()
    app.state.settings = settings
    app.state.http_client = httpx.AsyncClient(timeout=httpx.Timeout(15.0))
    app.state.redis_client = None
    app.state.retriever = await asyncio.to_thread(HybridRetriever.from_settings, settings)

    await asyncio.to_thread(_init_feedback_db, settings.runtime_db_path)
    await asyncio.to_thread(init_drug_db, settings.runtime_db_path)
    app.state.router = QueryRouter(
        settings=settings,
        http_client=app.state.http_client,
        retriever=app.state.retriever,
        db_path=settings.runtime_db_path,
    )

    try:
        redis_client = aioredis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=2.0,
        )
        await asyncio.wait_for(redis_client.ping(), timeout=2.0)
        app.state.redis_client = redis_client
        logger.info("redis_connected", url=settings.redis_url)
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("redis_unavailable_at_startup", error=str(exc))

    dense_searcher = app.state.retriever.dense_searcher
    embed_fn = getattr(dense_searcher, "encode_query", None) if dense_searcher else None
    app.state.cache = CacheManager(
        redis_client=app.state.redis_client,
        ttl_seconds=settings.cache_ttl_seconds,
        max_turns=settings.session_max_turns,
        embed_fn=embed_fn,
    )
    app.state.llm = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )

    logger.info(
        "medipulse_startup_complete",
        version=settings.app_version,
        skip_model_load=settings.skip_model_load,
    )
    try:
        yield
    finally:
        await app.state.http_client.aclose()
        if app.state.redis_client is not None:
            await app.state.redis_client.aclose()
        logger.info("medipulse_shutdown_complete")


def create_app() -> FastAPI:
    """Create and configure the MediPulse AI FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Multi-Source Clinical Knowledge & Drug Safety Platform",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        payload = ErrorResponse(
            error="http_error",
            detail=str(exc.detail),
            status_code=exc.status_code,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        payload = ErrorResponse(
            error="validation_error",
            detail=str(exc.errors()),
            status_code=422,
        )
        return JSONResponse(
            status_code=422,
            content=payload.model_dump(),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_server_error", error=str(exc))
        payload = ErrorResponse(
            error="internal_server_error",
            detail="An unexpected internal error occurred.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    @application.get("/api/health", response_model=HealthResponse, tags=["system"])
    async def health_check(request: Request) -> HealthResponse:
        cfg: Settings = request.app.state.settings
        client: httpx.AsyncClient = request.app.state.http_client
        redis_client: aioredis.Redis | None = request.app.state.redis_client

        ollama_health, pinecone_health, redis_health = await asyncio.gather(
            _check_ollama(client, cfg),
            _check_pinecone(cfg),
            _check_redis(redis_client, cfg),
        )
        services = {
            "ollama": ollama_health,
            "pinecone": pinecone_health,
            "redis": redis_health,
        }
        overall = "healthy" if all(s.status == "ok" for s in services.values()) else "degraded"
        return HealthResponse(status=overall, version=cfg.app_version, services=services)

    @application.post("/api/chat/stream", tags=["chat"])
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        if not payload.query.strip():
            raise HTTPException(
                status_code=422,
                detail="Query must not be blank.",
            )

        async def _event_generator() -> AsyncIterator[str]:
            started = time.perf_counter()
            router: QueryRouter = request.app.state.router
            retriever: HybridRetriever = request.app.state.retriever
            cache: CacheManager = request.app.state.cache

            has_session_docs = retriever.session_store.has_documents(payload.session_id)
            cache_scope = f"sess:{payload.session_id}" if has_session_docs else "global"

            if payload.use_cache:
                cached = await cache.get_cached_response(payload.query, scope=cache_scope)
                if cached is not None:
                    yield _format_sse(
                        "meta",
                        {
                            "route": cached.route,
                            "cache_status": "HIT",
                            "session_id": payload.session_id,
                            "retrieval_ms": 0.0,
                        },
                    )
                    for token in cached.answer.split(" "):
                        yield _format_sse("token", {"text": f"{token} "})
                        await asyncio.sleep(0)
                    yield _format_sse("citations", {"citations": cached.citations})
                    await cache.append_session_turn(
                        payload.session_id,
                        payload.query,
                        cached.answer,
                    )
                    total_ms = round((time.perf_counter() - started) * 1000, 2)
                    yield _format_sse(
                        "done",
                        {
                            "route": cached.route,
                            "cache_status": "HIT",
                            "retrieval_ms": 0.0,
                            "total_ms": total_ms,
                        },
                    )
                    return

            route_result = await router.route_and_retrieve(
                payload.query,
                session_id=payload.session_id,
            )
            cache_status = "MISS" if payload.use_cache else "BYPASS"

            yield _format_sse(
                "meta",
                {
                    "route": route_result.route,
                    "cache_status": cache_status,
                    "session_id": payload.session_id,
                    "retrieval_ms": route_result.retrieval_ms,
                },
            )

            if route_result.short_circuit_message:
                text_out = route_result.short_circuit_message
                citations_payload: list[dict[str, Any]] = []
                for token in text_out.split(" "):
                    yield _format_sse("token", {"text": f"{token} "})
                    await asyncio.sleep(0)
                yield _format_sse("citations", {"citations": citations_payload})
                await cache.append_session_turn(payload.session_id, payload.query, text_out)
            else:
                llm: OllamaClient = request.app.state.llm
                citations_payload = [c.model_dump() for c in route_result.citations]
                history = await cache.get_session_history(payload.session_id)
                accumulated: list[str] = []
                llm_succeeded = True

                try:
                    async for token in llm.stream_answer(
                        payload.query,
                        route_result,
                        history=history,
                    ):
                        accumulated.append(token)
                        yield _format_sse("token", {"text": token})
                except LLMUnavailableError as exc:
                    llm_succeeded = False
                    yield _format_sse("error", {"detail": str(exc)})
                    fallback_msg = (
                        f"Local LLM ({request.app.state.settings.ollama_model}) is currently "
                        "unavailable. Verified clinical evidence retrieved:\n\n"
                        f"{route_result.context_text[:800]}"
                    )
                    accumulated = [fallback_msg]
                    for word in fallback_msg.split(" "):
                        yield _format_sse("token", {"text": f"{word} "})
                        await asyncio.sleep(0)

                full_answer = "".join(accumulated).strip()
                yield _format_sse("citations", {"citations": citations_payload})

                if llm_succeeded and full_answer:
                    if payload.use_cache:
                        await cache.set_cached_response(
                            query=payload.query,
                            answer=full_answer,
                            route=route_result.route,
                            citations=citations_payload,
                            scope=cache_scope,
                        )
                    await cache.append_session_turn(
                        payload.session_id,
                        payload.query,
                        full_answer,
                    )

            total_ms = round((time.perf_counter() - started) * 1000, 2)
            yield _format_sse(
                "done",
                {
                    "route": route_result.route,
                    "cache_status": cache_status,
                    "retrieval_ms": route_result.retrieval_ms,
                    "total_ms": total_ms,
                },
            )

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post(
        "/api/feedback",
        response_model=FeedbackResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["evaluation"],
    )
    async def submit_feedback(payload: FeedbackRequest, request: Request) -> FeedbackResponse:
        cfg: Settings = request.app.state.settings
        row_id = await asyncio.to_thread(_insert_feedback, cfg.runtime_db_path, payload)
        logger.info(
            "feedback_recorded",
            feedback_id=row_id,
            session_id=payload.session_id,
            route=payload.route,
            rating=payload.rating,
        )
        return FeedbackResponse(status="recorded", id=row_id)

    @application.post("/api/upload", tags=["session"])
    async def upload_session_pdf(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        session_id: Annotated[str, Form()] = "default",
    ) -> dict[str, Any]:
        filename = (file.filename or "uploaded.pdf").strip()
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
        if len(raw_bytes) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="PDF exceeds 15 MB limit.")

        retriever: HybridRetriever = request.app.state.retriever
        try:
            chunks_indexed = await asyncio.to_thread(
                retriever.session_store.add_pdf_bytes,
                session_id,
                filename,
                raw_bytes,
            )
        except (PdfReadError, ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid PDF file: {exc}") from exc

        if chunks_indexed == 0:
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in the uploaded PDF.",
            )

        logger.info(
            "session_pdf_indexed",
            session_id=session_id,
            filename=filename,
            chunks=chunks_indexed,
        )
        return {
            "status": "indexed",
            "filename": filename,
            "session_id": session_id,
            "chunks": chunks_indexed,
        }

    @application.delete("/api/session/{session_id}", tags=["session"])
    async def clear_session_history(session_id: str, request: Request) -> dict[str, str]:
        cache: CacheManager = request.app.state.cache
        await cache.clear_session(session_id)
        return {"status": "cleared", "session_id": session_id}

    return application


app = create_app()
