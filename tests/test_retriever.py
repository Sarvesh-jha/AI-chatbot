"""Unit tests for two-stage HybridRetriever (BM25 + Dense + RRF + Reranker)."""

from pathlib import Path

import pytest

from backend.retriever import (
    NO_VERIFIED_INFO_MESSAGE,
    BM25Index,
    HybridRetriever,
    RetrievedChunk,
    SessionDocumentStore,
    reciprocal_rank_fusion,
)


class _StubDenseSearcher:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def search(self, query: str, top_k: int = 20) -> list[RetrievedChunk]:
        return self._chunks[:top_k]


class _StubReranker:
    def __init__(self, scores_by_prefix: dict[str, float]) -> None:
        self._scores = scores_by_prefix

    def score_pairs(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        result: list[float] = []
        for chunk in chunks:
            score = 0.05
            for prefix, val in self._scores.items():
                if chunk.content.startswith(prefix):
                    score = val
                    break
            result.append(score)
        return result


def test_bm25_index_ranks_relevant_document_first(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "corpus.jsonl"
    rec1 = (
        '{"content": "Metformin reduces hepatic gluconeogenesis in type 2 diabetes.", '
        '"source": "data/KD.pdf", "page": 10}\n'
    )
    rec2 = (
        '{"content": "Amoxicillin is a beta-lactam antibiotic used for bacterial infections.", '
        '"source": "data/KD.pdf", "page": 50}\n'
    )
    jsonl_path.write_text(rec1 + rec2, encoding="utf-8")
    index = BM25Index.from_jsonl(jsonl_path)
    assert index.size == 2
    hits = index.search("metformin diabetes gluconeogenesis", top_k=5)
    assert len(hits) == 1
    assert hits[0].page == 10
    assert "Metformin" in hits[0].content


def test_rrf_deduplicates_and_caps_at_top_15() -> None:
    dense = [
        RetrievedChunk(
            chunk_id=f"d{i}",
            content=f"Shared clinical fact {i}",
            source="data/book.pdf",
            page=i,
            dense_score=0.9 - i * 0.01,
        )
        for i in range(12)
    ]
    bm25 = [
        RetrievedChunk(
            chunk_id="b0",
            content="Shared clinical fact 5",
            source="data/book.pdf",
            page=5,
            bm25_score=9.5,
        )
    ] + [
        RetrievedChunk(
            chunk_id=f"b{i}",
            content=f"Lexical fact {i}",
            source="data/pharma.pdf",
            page=100 + i,
            bm25_score=5.0 - i * 0.1,
        )
        for i in range(1, 10)
    ]

    fused = reciprocal_rank_fusion([dense, bm25], k=60, top_n=15)
    assert len(fused) == 15
    shared_five = [c for c in fused if c.content == "Shared clinical fact 5"]
    assert len(shared_five) == 1
    assert shared_five[0].dense_score is not None
    assert shared_five[0].bm25_score == 9.5


@pytest.mark.asyncio
async def test_hybrid_retriever_reranks_top_4_and_formats_citations() -> None:
    dense = [
        RetrievedChunk(
            chunk_id=f"c{i}",
            content=f"Chunk-{i}: pharmacology clinical note {i}",
            source="data/Medical_book.pdf",
            page=i,
            dense_score=0.8,
        )
        for i in range(6)
    ]
    bm25 = BM25Index(
        [
            {
                "content": "Chunk-4: pharmacology clinical note 4",
                "source": "data/Medical_book.pdf",
                "page": 4,
            },
            {
                "content": "Chunk-6: warfarin bleeding risk INR",
                "source": "data/KD.pdf",
                "page": 21,
            },
        ]
    )
    reranker = _StubReranker(
        {"Chunk-6": 0.94, "Chunk-4": 0.88, "Chunk-2": 0.72, "Chunk-1": 0.61, "Chunk-0": 0.40}
    )
    retriever = HybridRetriever(
        dense_searcher=_StubDenseSearcher(dense),
        bm25_index=bm25,
        reranker=reranker,
        confidence_threshold=0.25,
    )

    result = await retriever.retrieve("warfarin bleeding INR")
    assert result.is_confident is True
    assert len(result.chunks) == 4
    assert result.chunks[0].content.startswith("Chunk-6")
    assert result.top_rerank_score == pytest.approx(0.94)

    citations = result.to_citations()
    assert citations[0].label == "[KD.pdf, p. 22]"
    assert citations[0].page == 22


@pytest.mark.asyncio
async def test_hybrid_retriever_short_circuits_below_confidence_threshold() -> None:
    dense = [
        RetrievedChunk(
            chunk_id="c0",
            content="Irrelevant recipe text",
            source="data/Medical_book.pdf",
            page=1,
            dense_score=0.35,
        )
    ]
    reranker = _StubReranker({"Irrelevant": 0.11})
    retriever = HybridRetriever(
        dense_searcher=_StubDenseSearcher(dense),
        bm25_index=BM25Index([]),
        reranker=reranker,
        confidence_threshold=0.25,
    )

    result = await retriever.retrieve("unrelated query")
    assert result.is_confident is False
    assert result.chunks == []
    assert result.refusal_message == NO_VERIFIED_INFO_MESSAGE


def test_session_document_store_isolates_by_session() -> None:
    store = SessionDocumentStore()
    store._sessions["s1"] = BM25Index(
        [{"content": "Patient hemoglobin A1c is 8.4 percent.", "source": "lab.pdf", "page": 0}]
    )
    assert store.has_documents("s1") is True
    assert store.has_documents("s2") is False
    hits = store.search("s1", "hemoglobin A1c")
    assert len(hits) == 1
    assert hits[0].source_type == "session_pdf"
