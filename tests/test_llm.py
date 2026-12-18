"""Tests for async Ollama llama3 SSE streaming and citation prompts."""

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.llm import LLMUnavailableError, OllamaClient, build_messages
from backend.main import create_app
from backend.retriever import BM25Index
from backend.router import RouteResult
from backend.schemas import CitationItem


class _FakeAsyncOllama:
    def __init__(self, tokens: list[str] | None = None, fail: bool = False) -> None:
        self.tokens = tokens or []
        self.fail = fail
        self.captured_messages: list[dict[str, str]] = []

    async def chat(self, model: str, messages, stream: bool = True, options=None):
        self.captured_messages = list(messages)
        if self.fail:
            raise httpx.ConnectError("Connection refused")

        async def _gen():
            for tok in self.tokens:
                yield {"message": {"content": tok}}

        return _gen()


def test_build_messages_enforces_citations_and_caps_history() -> None:
    route_result = RouteResult(
        route="DRUG_SAFETY",
        context_text="[OpenFDA] Warfarin carries a boxed warning for major bleeding.",
        citations=[
            CitationItem(
                id="OpenFDA-warfarin",
                label="[OpenFDA]",
                source_type="openfda",
                title="FDA Label: Coumadin",
                snippet="Boxed warning: major bleeding.",
            )
        ],
    )
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn-{i}"}
        for i in range(12)
    ]
    msgs = build_messages("What is the warning on warfarin?", route_result, history=history)

    assert msgs[0]["role"] == "system"
    assert "[OpenFDA]" in msgs[0]["content"]
    assert "[PubMed: PMID" in msgs[0]["content"]
    # 1 system + 8 trimmed history + 1 current user message = 10
    assert len(msgs) == 10
    assert msgs[1]["content"] == "turn-4"
    assert "[OpenFDA]" in msgs[-1]["content"]


@pytest.mark.asyncio
async def test_ollama_client_streams_tokens_and_handles_outage() -> None:
    fake = _FakeAsyncOllama(tokens=["Warfarin ", "has a boxed warning [OpenFDA]."])
    client = OllamaClient(async_client=fake)
    route_res = RouteResult(
        route="DRUG_SAFETY",
        context_text="[OpenFDA] Bleeding warning.",
        citations=[],
    )

    chunks = [tok async for tok in client.stream_answer("warfarin warning", route_res)]
    assert "".join(chunks) == "Warfarin has a boxed warning [OpenFDA]."

    broken_client = OllamaClient(async_client=_FakeAsyncOllama(fail=True))
    with pytest.raises(LLMUnavailableError):
        _ = [tok async for tok in broken_client.stream_answer("warfarin warning", route_res)]


def test_sse_endpoint_streams_llm_tokens_and_citations(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RUNTIME_DB_PATH", str(tmp_path / "llm_sse.db"))
    monkeypatch.setenv("SKIP_MODEL_LOAD", "true")
    monkeypatch.setenv("PINECONE_API_KEY", "")
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        app.state.retriever.bm25_index = BM25Index(
            [
                {
                    "content": "Metformin reduces hepatic glucose output.",
                    "source": "data/KD.pdf",
                    "page": 8,
                }
            ]
        )
        fake = _FakeAsyncOllama(tokens=["Metformin ", "reduces ", "glucose output [KD.pdf, p. 9]."])
        app.state.llm = OllamaClient(async_client=fake)

        resp = client.post(
            "/api/chat/stream",
            json={"query": "What does metformin do?", "session_id": "s-llm"},
        )
        assert resp.status_code == 200
        body = resp.text
        assert "event: meta" in body
        assert "event: token" in body
        assert "glucose output [KD.pdf, p. 9]." in body
        assert "event: citations" in body
        assert "event: done" in body

        # Parse final citations frame
        for block in body.strip().split("\n\n"):
            if block.startswith("event: citations"):
                data_line = block.split("\n")[1].removeprefix("data: ")
                parsed = json.loads(data_line)
                assert parsed["citations"][0]["label"] == "[KD.pdf, p. 9]"
