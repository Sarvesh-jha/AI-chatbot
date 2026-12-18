"""Async Ollama (llama3) client with SSE streaming and grounded inline citation prompts."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import ollama
import structlog

from backend.router import RouteResult

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are MediPulse AI, a clinical knowledge and drug safety assistant.
Follow these strict clinical grounding rules:
1. Answer ONLY using facts explicitly present in the Retrieved Clinical Evidence below.
2. NEVER invent dosages, mechanisms, contraindications, statistics, or citations.
3. Keep answers concise, clear, and clinically accurate (3 to 6 sentences or short bullet points).
4. Cite EVERY factual claim inline using the EXACT citation marker provided in the evidence:
   - Use [OpenFDA] for FDA drug label warnings or FAERS adverse events.
   - Use [DrugDB] for curated drug-interaction findings.
   - Use [PubMed: PMID <id>] for peer-reviewed PubMed abstracts.
   - Use [<filename>, p. <page>] for medical textbook or uploaded PDF snippets.
5. If the retrieved evidence does not contain enough information to answer safely, state clearly
   that verified information was not found in the retrieved clinical sources.
6. End with a brief reminder that this information is for clinical reference and does not replace
   personalized medical advice from a qualified healthcare professional."""


class LLMUnavailableError(RuntimeError):
    """Raised when the local Ollama service cannot complete inference."""


def build_messages(
    query: str,
    route_result: RouteResult,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Assemble system prompt, bounded multi-turn history, and grounded user prompt."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for turn in (history or [])[-8:]:
        role = turn.get("role", "")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})

    allowed_markers = ", ".join(dict.fromkeys(c.label for c in route_result.citations)) or "None"
    user_content = (
        f"Route: {route_result.route}\n"
        f"Allowed Citation Markers: {allowed_markers}\n\n"
        f"Retrieved Clinical Evidence:\n{route_result.context_text}\n\n"
        f"User Question: {query}"
    )
    messages.append({"role": "user", "content": user_content})
    return messages


def _extract_token(chunk: Any) -> str:
    """Extract token text from dict-like or object-like Ollama stream chunks."""
    if isinstance(chunk, dict):
        msg = chunk.get("message") or {}
        return str(msg.get("content") or "")
    msg_obj = getattr(chunk, "message", None)
    if msg_obj is not None:
        return str(getattr(msg_obj, "content", "") or "")
    return ""


class OllamaClient:
    """Async streaming client for local Ollama models."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3",
        timeout_seconds: float = 60.0,
        async_client: Any | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_seconds
        self._client = async_client or ollama.AsyncClient(
            host=self._base_url,
            timeout=self._timeout,
        )

    async def stream_answer(
        self,
        query: str,
        route_result: RouteResult,
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        """Yield generated tokens asynchronously from Ollama chat streaming API."""
        messages = build_messages(query=query, route_result=route_result, history=history)
        try:
            stream = await self._client.chat(
                model=self._model,
                messages=messages,
                stream=True,
                options={"temperature": 0.15, "num_ctx": 4096},
            )
            async for chunk in stream:
                token = _extract_token(chunk)
                if token:
                    yield token
        except (ollama.ResponseError, httpx.HTTPError, OSError, TimeoutError) as exc:
            logger.warning("ollama_stream_failed", model=self._model, error=str(exc))
            raise LLMUnavailableError(f"Ollama ({self._model}) unavailable: {exc}") from exc
