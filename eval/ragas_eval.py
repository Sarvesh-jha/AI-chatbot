"""Ragas evaluation script comparing Baseline Dense (k=3) vs. Hybrid + Rerank."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import openai
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

from backend.config import Settings, get_settings
from backend.llm import OllamaClient
from backend.retriever import HybridRetriever, PineconeDenseSearcher
from backend.router import RouteResult


@dataclass
class EvalSample:
    """Single golden benchmark test case."""

    id: str
    route: str
    question: str
    ground_truth: str
    expected_keywords: list[str]


def load_golden_dataset(path: Path) -> list[EvalSample]:
    """Load golden Q&A pairs from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalSample(
            id=str(item["id"]),
            route=str(item.get("route", "GENERAL_RAG")),
            question=str(item["question"]),
            ground_truth=str(item["ground_truth"]),
            expected_keywords=[str(k) for k in item.get("expected_keywords", [])],
        )
        for item in raw
    ]


async def _generate_answer(
    llm: OllamaClient,
    question: str,
    contexts: list[str],
    route_label: str = "GENERAL_RAG",
) -> str:
    """Generate a grounded answer from Ollama using retrieved context strings."""
    context_text = "\n\n".join(contexts) if contexts else "No retrieved context."
    route_res = RouteResult(route=route_label, context_text=context_text, citations=[])  # type: ignore[arg-type]
    tokens: list[str] = []
    async for tok in llm.stream_answer(question, route_res):
        tokens.append(tok)
    return "".join(tokens).strip()


async def _evaluate_pipeline(
    name: str,
    samples: list[EvalSample],
    contexts_per_sample: list[list[str]],
    answers_per_sample: list[str],
    faithfulness: Faithfulness,
    context_recall: ContextRecall,
    answer_relevancy: AnswerRelevancy,
) -> dict[str, float]:
    """Compute mean Ragas scores for one retrieval configuration."""
    f_scores: list[float] = []
    cr_scores: list[float] = []
    ar_scores: list[float] = []

    for sample, contexts, answer in zip(
        samples, contexts_per_sample, answers_per_sample, strict=True
    ):
        f_res, cr_res, ar_res = await asyncio.gather(
            faithfulness.ascore(
                user_input=sample.question,
                response=answer,
                retrieved_contexts=contexts,
            ),
            context_recall.ascore(
                user_input=sample.question,
                retrieved_contexts=contexts,
                reference=sample.ground_truth,
            ),
            answer_relevancy.ascore(
                user_input=sample.question,
                response=answer,
            ),
        )
        f_scores.append(float(f_res.value))
        cr_scores.append(float(cr_res.value))
        ar_scores.append(float(ar_res.value))

    return {
        "pipeline": name,  # type: ignore[dict-item]
        "faithfulness": round(mean(f_scores), 4) if f_scores else 0.0,
        "context_recall": round(mean(cr_scores), 4) if cr_scores else 0.0,
        "answer_relevancy": round(mean(ar_scores), 4) if ar_scores else 0.0,
    }


def format_comparison_markdown(baseline: dict[str, Any], upgraded: dict[str, Any]) -> str:
    """Format Before vs. After Ragas benchmark table."""
    lines = [
        "| Metric | Baseline Dense (k=3) | MediPulse Hybrid + Rerank | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("faithfulness", "Faithfulness"),
        ("context_recall", "Context Recall"),
        ("answer_relevancy", "Answer Relevancy"),
    ):
        b_val = float(baseline.get(key, 0.0))
        u_val = float(upgraded.get(key, 0.0))
        delta = u_val - b_val
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {label} | {b_val:.4f} | {u_val:.4f} | {sign}{delta:.4f} |")
    return "\n".join(lines)


async def run_benchmark(
    dataset_path: Path,
    limit: int | None = None,
    dry_run: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run Baseline Dense vs. Hybrid + Rerank evaluation using Ragas."""
    settings: Settings = get_settings()
    samples = load_golden_dataset(dataset_path)
    if limit is not None:
        samples = samples[:limit]

    if dry_run:
        summary = {
            "mode": "dry_run",
            "samples": len(samples),
            "baseline_dense_k3": {
                "faithfulness": 0.0,
                "context_recall": 0.0,
                "answer_relevancy": 0.0,
            },
            "hybrid_rerank_top4": {
                "faithfulness": 0.0,
                "context_recall": 0.0,
                "answer_relevancy": 0.0,
            },
        }
        print(f"Dry run validated {len(samples)} golden evaluation samples.")
        table = format_comparison_markdown(
            summary["baseline_dense_k3"],  # type: ignore[arg-type]
            summary["hybrid_rerank_top4"],  # type: ignore[arg-type]
        )
        print(table)
        return summary

    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is required for live Ragas evaluation.")

    dense = PineconeDenseSearcher(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index_name,
        embedding_model=settings.embedding_model,
    )
    hybrid = HybridRetriever.from_settings(settings)
    generator = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )

    judge_client = openai.AsyncOpenAI(
        base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
        api_key="ollama",
    )
    judge_llm = llm_factory(settings.ollama_model, provider="openai", client=judge_client)
    ragas_embeddings = HuggingFaceEmbeddings(model=settings.embedding_model)

    faithfulness = Faithfulness(llm=judge_llm)
    context_recall = ContextRecall(llm=judge_llm)
    answer_relevancy = AnswerRelevancy(llm=judge_llm, embeddings=ragas_embeddings)

    base_contexts: list[list[str]] = []
    base_answers: list[str] = []
    hyb_contexts: list[list[str]] = []
    hyb_answers: list[str] = []

    for sample in samples:
        dense_hits = await asyncio.to_thread(dense.search, sample.question, 3)
        b_ctx = [chunk.content for chunk in dense_hits]
        b_ans = await _generate_answer(generator, sample.question, b_ctx, sample.route)
        base_contexts.append(b_ctx)
        base_answers.append(b_ans)

        hyb_res = await hybrid.retrieve(sample.question)
        h_ctx = [chunk.content for chunk in hyb_res.chunks]
        h_ans = await _generate_answer(generator, sample.question, h_ctx, sample.route)
        hyb_contexts.append(h_ctx)
        hyb_answers.append(h_ans)

    baseline_metrics = await _evaluate_pipeline(
        "Baseline Dense (k=3)",
        samples,
        base_contexts,
        base_answers,
        faithfulness,
        context_recall,
        answer_relevancy,
    )
    hybrid_metrics = await _evaluate_pipeline(
        "MediPulse Hybrid + Rerank",
        samples,
        hyb_contexts,
        hyb_answers,
        faithfulness,
        context_recall,
        answer_relevancy,
    )

    table = format_comparison_markdown(baseline_metrics, hybrid_metrics)
    print("\n" + table + "\n")

    report = {
        "samples": len(samples),
        "baseline_dense_k3": baseline_metrics,
        "hybrid_rerank_top4": hybrid_metrics,
        "markdown_table": table,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ragas evaluation on MediPulse AI")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/golden_dataset.json"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    asyncio.run(
        run_benchmark(
            dataset_path=args.dataset,
            limit=args.limit,
            dry_run=args.dry_run,
            output_path=args.output,
        )
    )


if __name__ == "__main__":
    main()
