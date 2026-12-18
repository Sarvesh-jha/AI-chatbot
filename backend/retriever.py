"""Two-stage Hybrid Retrieval (Pinecone Dense + BM25 + RRF) and Cross-Encoder Reranking."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import structlog
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, PineconeException
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from backend.config import Settings
from backend.schemas import CitationItem
from src.helper import filter_to_minimal_docs, load_pdf_file, text_split

logger = structlog.get_logger(__name__)

NO_VERIFIED_INFO_MESSAGE = (
    "I could not find verified clinical information in the reference corpus "
    "to answer this question reliably. Please consult a qualified clinician or "
    "rephrase your question with more specific clinical context."
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize_medical_text(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric and hyphenated clinical terms."""
    return _TOKEN_PATTERN.findall(text.lower())


def _content_fingerprint(text: str) -> str:
    """Compute a normalized content fingerprint for cross-source deduplication."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _sigmoid(logit: float) -> float:
    """Convert raw cross-encoder logit into a [0, 1] confidence probability."""
    clamped = max(min(float(logit), 50.0), -50.0)
    return 1.0 / (1.0 + math.exp(-clamped))


def _format_source_name(source: str) -> str:
    """Return clean filename for display in citations."""
    if not source:
        return "Reference Corpus"
    return Path(source).name.strip() or source


def _format_page_display(page: int | str | None) -> str | None:
    """Format PDF page metadata cleanly for user-facing citations."""
    if page is None:
        return None
    if isinstance(page, int):
        return str(page + 1) if page >= 0 else str(page)
    return str(page)


@dataclass
class RetrievedChunk:
    """Normalized document chunk passed across retrieval and reranking stages."""

    chunk_id: str
    content: str
    source: str
    page: int | str | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    source_type: Literal["pdf", "session_pdf"] = "pdf"
    metadata: dict[str, Any] = field(default_factory=dict)

    def citation_label(self) -> str:
        """Build inline citation marker matching prompt citation instructions."""
        name = _format_source_name(self.source)
        page_disp = _format_page_display(self.page)
        if page_disp is not None:
            return f"[{name}, p. {page_disp}]"
        return f"[{name}]"


@dataclass
class RetrievalResult:
    """Outcome of the two-stage retrieval pipeline."""

    chunks: list[RetrievedChunk]
    all_candidates_count: int
    top_rerank_score: float
    is_confident: bool
    refusal_message: str | None = None
    retrieval_ms: float = 0.0

    def to_citations(self) -> list[CitationItem]:
        """Convert final reranked chunks into CitationItem API objects."""
        items: list[CitationItem] = []
        for idx, chunk in enumerate(self.chunks, start=1):
            name = _format_source_name(chunk.source)
            page_disp = _format_page_display(chunk.page)
            items.append(
                CitationItem(
                    id=str(idx),
                    label=chunk.citation_label(),
                    source_type=chunk.source_type,
                    title=name if page_disp is None else f"{name} (p. {page_disp})",
                    snippet=chunk.content,
                    page=int(page_disp) if page_disp and page_disp.isdigit() else chunk.page,
                    score=round(chunk.rerank_score or chunk.rrf_score, 4),
                    metadata={
                        "source": chunk.source,
                        "dense_score": chunk.dense_score,
                        "bm25_score": chunk.bm25_score,
                        "rrf_score": round(chunk.rrf_score, 6),
                    },
                )
            )
        return items


class DenseSearcher(Protocol):
    """Protocol for dense vector search backends."""

    def search(self, query: str, top_k: int = 20) -> list[RetrievedChunk]: ...


class RerankerBackend(Protocol):
    """Protocol for cross-encoder rerankers."""

    def score_pairs(self, query: str, chunks: list[RetrievedChunk]) -> list[float]: ...


class BM25Index:
    """In-memory BM25 keyword retriever backed by rank_bm25."""

    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self._records: list[dict[str, Any]] = records or []
        self._corpus_token_sets: list[set[str]] = []
        self._bm25: BM25Okapi | None = None
        if self._records:
            corpus_tokens = [
                tokenize_medical_text(str(item.get("content", ""))) for item in self._records
            ]
            self._corpus_token_sets = [set(tokens) for tokens in corpus_tokens]
            if any(corpus_tokens):
                self._bm25 = BM25Okapi(corpus_tokens)

    @property
    def size(self) -> int:
        return len(self._records)

    @classmethod
    def from_jsonl(cls, path: Path) -> BM25Index:
        """Load pre-chunked documents from a JSONL file."""
        if not path.exists():
            return cls([])
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                records.append(json.loads(stripped))
        return cls(records)

    def search(
        self,
        query: str,
        top_k: int = 20,
        source_type: Literal["pdf", "session_pdf"] = "pdf",
    ) -> list[RetrievedChunk]:
        """Return top-k documents matching query keywords via BM25Okapi."""
        if self._bm25 is None or not self._records:
            return []
        query_tokens = tokenize_medical_text(query)
        if not query_tokens:
            return []
        query_token_set = set(query_tokens)

        raw_scores = self._bm25.get_scores(query_tokens)
        scored_indices: list[tuple[int, float]] = []
        for idx, raw_score in enumerate(raw_scores):
            overlap = len(self._corpus_token_sets[idx] & query_token_set)
            if overlap == 0:
                continue
            score = float(raw_score)
            # BM25Okapi IDF collapses to <= 0 when N <= 2; fall back to term overlap ratio.
            if score <= 0.0:
                score = overlap / len(query_token_set)
            scored_indices.append((idx, score))

        scored_indices.sort(key=lambda pair: pair[1], reverse=True)

        results: list[RetrievedChunk] = []
        for idx, score in scored_indices[:top_k]:
            rec = self._records[idx]
            content = str(rec.get("content", ""))
            source = str(rec.get("source", ""))
            page = rec.get("page")
            results.append(
                RetrievedChunk(
                    chunk_id=_content_fingerprint(content),
                    content=content,
                    source=source,
                    page=page,
                    bm25_score=score,
                    source_type=source_type,
                )
            )
        return results


class PineconeDenseSearcher:
    """Pinecone Serverless dense cosine similarity searcher."""

    def __init__(
        self,
        api_key: str,
        index_name: str,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedder: SentenceTransformer | None = None,
    ) -> None:
        self._embedder = embedder or SentenceTransformer(embedding_model)
        self._pc = Pinecone(api_key=api_key)
        self._index = self._pc.Index(index_name)

    def encode_query(self, query: str) -> list[float]:
        """Encode query string into normalized 384-dim vector."""
        return [float(x) for x in self._embedder.encode(query, normalize_embeddings=True).tolist()]

    def search(self, query: str, top_k: int = 20) -> list[RetrievedChunk]:
        """Encode query to 384-dim vector and query Pinecone index."""
        try:
            vector = self.encode_query(query)
            response = self._index.query(
                vector=vector,
                top_k=top_k,
                include_metadata=True,
            )
        except (PineconeException, OSError, ValueError) as exc:
            logger.warning("pinecone_query_failed", error=str(exc))
            return []

        matches = response.get("matches", []) if isinstance(response, dict) else response.matches
        results: list[RetrievedChunk] = []
        for match in matches or []:
            meta = (
                match.get("metadata", {})
                if isinstance(match, dict)
                else getattr(match, "metadata", {})
            ) or {}
            score = (
                match.get("score") if isinstance(match, dict) else getattr(match, "score", None)
            )
            content = str(meta.get("text") or meta.get("page_content") or "").strip()
            if not content:
                continue
            source = str(meta.get("source") or "medical-chatbot")
            page = meta.get("page")
            results.append(
                RetrievedChunk(
                    chunk_id=_content_fingerprint(content),
                    content=content,
                    source=source,
                    page=page,
                    dense_score=float(score) if score is not None else None,
                    source_type="pdf",
                )
            )
        return results


class CrossEncoderReranker:
    """Cross-encoder scorer using BAAI/bge-reranker-base with sigmoid normalization."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self._model = CrossEncoder(model_name)

    def score_pairs(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        """Compute normalized [0, 1] relevance scores for (query, chunk) pairs."""
        if not chunks:
            return []
        pairs = [(query, chunk.content) for chunk in chunks]
        raw_scores = self._model.predict(pairs)
        return [_sigmoid(float(s)) for s in raw_scores]


class SessionDocumentStore:
    """Ephemeral session-scoped PDF/lab-report store isolated from global Pinecone."""

    def __init__(self) -> None:
        self._sessions: dict[str, BM25Index] = {}
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

    def add_pdf_bytes(self, session_id: str, filename: str, data: bytes) -> int:
        """Extract text from an uploaded PDF and index chunks in-memory for the session."""
        reader = PdfReader(io.BytesIO(data))
        raw_docs: list[dict[str, Any]] = []
        for page_idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            for chunk in self._splitter.split_text(text):
                raw_docs.append({"content": chunk, "source": filename, "page": page_idx})

        existing = self._sessions.get(session_id)
        combined = (existing._records if existing else []) + raw_docs
        self._sessions[session_id] = BM25Index(combined)
        return len(raw_docs)

    def has_documents(self, session_id: str) -> bool:
        index = self._sessions.get(session_id)
        return index is not None and index.size > 0

    def search(self, session_id: str, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        index = self._sessions.get(session_id)
        if index is None:
            return []
        return index.search(query, top_k=top_k, source_type="session_pdf")


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = 60,
    top_n: int = 15,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked candidate lists via Reciprocal Rank Fusion (RRF)."""
    fused: dict[str, RetrievedChunk] = {}

    for candidates in ranked_lists:
        for rank, item in enumerate(candidates, start=1):
            fp = _content_fingerprint(item.content)
            rrf_delta = 1.0 / (k + rank)
            if fp not in fused:
                fused[fp] = RetrievedChunk(
                    chunk_id=fp,
                    content=item.content,
                    source=item.source,
                    page=item.page,
                    dense_score=item.dense_score,
                    bm25_score=item.bm25_score,
                    rrf_score=rrf_delta,
                    source_type=item.source_type,
                    metadata=dict(item.metadata),
                )
            else:
                existing = fused[fp]
                existing.rrf_score += rrf_delta
                if existing.dense_score is None and item.dense_score is not None:
                    existing.dense_score = item.dense_score
                if existing.bm25_score is None and item.bm25_score is not None:
                    existing.bm25_score = item.bm25_score
                if existing.page is None and item.page is not None:
                    existing.page = item.page

    ordered = sorted(fused.values(), key=lambda c: c.rrf_score, reverse=True)
    return ordered[:top_n]


class HybridRetriever:
    """Two-stage Hybrid Retrieval (Pinecone + BM25 -> RRF -> Cross-Encoder -> Cutoff)."""

    def __init__(
        self,
        dense_searcher: DenseSearcher | None = None,
        bm25_index: BM25Index | None = None,
        reranker: RerankerBackend | None = None,
        session_store: SessionDocumentStore | None = None,
        confidence_threshold: float = 0.25,
    ) -> None:
        self.dense_searcher = dense_searcher
        self.bm25_index = bm25_index or BM25Index()
        self.reranker = reranker
        self.session_store = session_store or SessionDocumentStore()
        self.confidence_threshold = confidence_threshold

    @classmethod
    def from_settings(cls, settings: Settings) -> HybridRetriever:
        """Build retriever components based on application settings."""
        bm25_index = BM25Index.from_jsonl(settings.bm25_corpus_path)
        if bm25_index.size == 0:
            logger.warning(
                "bm25_corpus_empty",
                path=str(settings.bm25_corpus_path),
                hint="Run `python -m backend.retriever --build-bm25` to populate local BM25.",
            )
        else:
            logger.info("bm25_corpus_loaded", chunks=bm25_index.size)

        dense_searcher: DenseSearcher | None = None
        reranker: RerankerBackend | None = None

        if not settings.skip_model_load:
            if settings.pinecone_api_key:
                try:
                    dense_searcher = PineconeDenseSearcher(
                        api_key=settings.pinecone_api_key,
                        index_name=settings.pinecone_index_name,
                        embedding_model=settings.embedding_model,
                    )
                    logger.info("pinecone_dense_searcher_ready", index=settings.pinecone_index_name)
                except (PineconeException, OSError, ValueError) as exc:
                    logger.warning("pinecone_init_failed", error=str(exc))

            try:
                reranker = CrossEncoderReranker(model_name=settings.reranker_model)
                logger.info("cross_encoder_ready", model=settings.reranker_model)
            except (OSError, ValueError) as exc:
                logger.warning("cross_encoder_init_failed", error=str(exc))

        return cls(
            dense_searcher=dense_searcher,
            bm25_index=bm25_index,
            reranker=reranker,
            session_store=SessionDocumentStore(),
            confidence_threshold=settings.reranker_threshold,
        )

    async def retrieve(
        self,
        query: str,
        session_id: str | None = None,
        dense_k: int = 20,
        bm25_k: int = 20,
        rrf_top_k: int = 15,
        final_top_k: int = 4,
    ) -> RetrievalResult:
        """Execute Stage 1 (Dense + BM25 + RRF) and Stage 2 (Cross-Encoder + Threshold)."""
        started = time.perf_counter()

        async def _empty() -> list[RetrievedChunk]:
            return []

        dense_task = (
            asyncio.to_thread(self.dense_searcher.search, query, dense_k)
            if self.dense_searcher is not None
            else _empty()
        )
        bm25_task = asyncio.to_thread(self.bm25_index.search, query, bm25_k)
        session_task = (
            asyncio.to_thread(self.session_store.search, session_id, query, 8)
            if session_id and self.session_store.has_documents(session_id)
            else _empty()
        )

        dense_hits, bm25_hits, session_hits = await asyncio.gather(
            dense_task, bm25_task, session_task
        )

        ranked_lists = [hits for hits in (dense_hits, bm25_hits, session_hits) if hits]
        if not ranked_lists:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return RetrievalResult(
                chunks=[],
                all_candidates_count=0,
                top_rerank_score=0.0,
                is_confident=False,
                refusal_message=NO_VERIFIED_INFO_MESSAGE,
                retrieval_ms=elapsed,
            )

        candidates = reciprocal_rank_fusion(ranked_lists, k=60, top_n=rrf_top_k)

        if self.reranker is not None:
            scores = await asyncio.to_thread(self.reranker.score_pairs, query, candidates)
            for chunk, score in zip(candidates, scores, strict=True):
                chunk.rerank_score = float(score)
            candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        else:
            for chunk in candidates:
                chunk.rerank_score = chunk.dense_score if chunk.dense_score is not None else min(
                    chunk.rrf_score * 30.0, 1.0
                )
            candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)

        top_chunks = candidates[:final_top_k]
        top_score = float(top_chunks[0].rerank_score or 0.0) if top_chunks else 0.0
        elapsed = round((time.perf_counter() - started) * 1000, 2)

        if top_score < self.confidence_threshold:
            logger.info(
                "retrieval_below_confidence_threshold",
                top_score=round(top_score, 4),
                threshold=self.confidence_threshold,
            )
            return RetrievalResult(
                chunks=[],
                all_candidates_count=len(candidates),
                top_rerank_score=top_score,
                is_confident=False,
                refusal_message=NO_VERIFIED_INFO_MESSAGE,
                retrieval_ms=elapsed,
            )

        return RetrievalResult(
            chunks=top_chunks,
            all_candidates_count=len(candidates),
            top_rerank_score=top_score,
            is_confident=True,
            refusal_message=None,
            retrieval_ms=elapsed,
        )


def build_bm25_corpus_from_pdfs(data_dir: Path, output_path: Path) -> int:
    """Parse PDFs in `data_dir` and serialize chunked records to JSONL for BM25."""
    raw_docs = load_pdf_file(str(data_dir))
    minimal_docs = filter_to_minimal_docs(raw_docs)
    chunks = text_split(minimal_docs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            record = {
                "content": chunk.page_content,
                "source": chunk.metadata.get("source", ""),
                "page": chunk.metadata.get("page"),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(chunks)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="MediPulse AI Hybrid Retriever tools")
    parser.add_argument(
        "--build-bm25",
        action="store_true",
        help="Build local BM25 JSONL corpus from PDFs in data/",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/bm25_corpus.jsonl"))
    args = parser.parse_args()
    if args.build_bm25:
        count = build_bm25_corpus_from_pdfs(args.data_dir, args.output)
        print(f"Built BM25 corpus with {count} chunks at {args.output}")


if __name__ == "__main__":
    _cli()
