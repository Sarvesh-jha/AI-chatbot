"""Validation tests for golden dataset and Ragas evaluation harness."""

from pathlib import Path

import pytest

from eval.ragas_eval import format_comparison_markdown, load_golden_dataset, run_benchmark


def test_golden_dataset_schema_and_size() -> None:
    samples = load_golden_dataset(Path("eval/golden_dataset.json"))
    assert 10 <= len(samples) <= 20
    ids = {s.id for s in samples}
    assert len(ids) == len(samples)
    for sample in samples:
        assert sample.question.strip()
        assert sample.ground_truth.strip()
        assert sample.route in {"GENERAL_RAG", "DRUG_SAFETY", "RESEARCH"}


def test_format_comparison_markdown() -> None:
    table = format_comparison_markdown(
        {"faithfulness": 0.71, "context_recall": 0.65, "answer_relevancy": 0.74},
        {"faithfulness": 0.89, "context_recall": 0.86, "answer_relevancy": 0.88},
    )
    assert "| Faithfulness | 0.7100 | 0.8900 | +0.1800 |" in table
    assert "| Context Recall | 0.6500 | 0.8600 | +0.2100 |" in table


@pytest.mark.asyncio
async def test_ragas_eval_dry_run() -> None:
    summary = await run_benchmark(
        dataset_path=Path("eval/golden_dataset.json"),
        limit=5,
        dry_run=True,
    )
    assert summary["mode"] == "dry_run"
    assert summary["samples"] == 5
