"""Tests for SQLite drug interaction DB and async QueryRouter."""

from pathlib import Path

import httpx
import pytest

from backend.config import Settings
from backend.drug_db import extract_known_drugs, lookup_interactions
from backend.retriever import BM25Index, HybridRetriever
from backend.router import EMERGENCY_BANNER, QueryRouter


def _make_router(
    tmp_path: Path,
    handler,
) -> QueryRouter:
    db_path = tmp_path / "router_test.db"
    settings = Settings(
        runtime_db_path=db_path,
        skip_model_load=True,
        pinecone_api_key="",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    bm25 = BM25Index(
        [
            {
                "content": "Metformin inhibits hepatic gluconeogenesis in type 2 diabetes.",
                "source": "data/KD.pdf",
                "page": 4,
            }
        ]
    )
    retriever = HybridRetriever(bm25_index=bm25, confidence_threshold=0.25)
    return QueryRouter(settings=settings, http_client=client, retriever=retriever, db_path=db_path)


def test_sqlite_drug_db_aliases_and_pair_lookup(tmp_path: Path) -> None:
    db_path = tmp_path / "drugs.db"
    drugs = extract_known_drugs("Can I take Advil with Coumadin?", db_path)
    assert set(drugs) == {"ibuprofen", "warfarin"}

    interactions = lookup_interactions(drugs, db_path)
    assert len(interactions) == 1
    assert interactions[0].severity == "Major"
    assert "bleeding" in interactions[0].clinical_effect.lower()


@pytest.mark.asyncio
async def test_router_emergency_short_circuit(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Network should not be called on EMERGENCY route")

    router = _make_router(tmp_path, handler)
    res = await router.route_and_retrieve("I have severe chest pain and can't breathe")
    assert res.route == "EMERGENCY"
    assert res.short_circuit_message == EMERGENCY_BANNER
    assert res.citations == []


@pytest.mark.asyncio
async def test_router_drug_safety_combines_sqlite_and_openfda(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "drug/label.json" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "openfda": {
                                "brand_name": ["COUMADIN"],
                                "generic_name": ["WARFARIN SODIUM"],
                            },
                            "boxed_warning": [
                                "WARNING: BLEEDING RISK. Warfarin can cause major or fatal "
                                "bleeding."
                            ],
                            "drug_interactions": ["NSAIDs increase bleeding risk."],
                        }
                    ]
                },
            )
        if "drug/event.json" in url:
            return httpx.Response(
                200,
                json={"results": [{"term": "HAEMORRHAGE", "count": 4120}]},
            )
        return httpx.Response(404)

    router = _make_router(tmp_path, handler)
    res = await router.route_and_retrieve("Is there an interaction between warfarin and aspirin?")
    assert res.route == "DRUG_SAFETY"
    assert res.short_circuit_message is None
    labels = {c.label for c in res.citations}
    assert "[DrugDB]" in labels
    assert "[OpenFDA]" in labels
    assert "BLEEDING RISK" in res.context_text


@pytest.mark.asyncio
async def test_router_research_queries_pubmed_esearch_and_efetch(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "esearch.fcgi" in url:
            return httpx.Response(200, json={"esearchresult": {"idlist": ["39123456"]}})
        if "efetch.fcgi" in url:
            xml = """<?xml version="1.0"?>
            <PubmedArticleSet>
              <PubmedArticle>
                <MedlineCitation>
                  <PMID>39123456</PMID>
                  <Article>
                    <Journal>
                      <Title>NEJM</Title>
                      <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue>
                    </Journal>
                    <ArticleTitle>GLP-1 Receptor Agonists in Metabolic Disease</ArticleTitle>
                    <Abstract>
                      <AbstractText>Semaglutide reduced cardiovascular events by 20%.</AbstractText>
                    </Abstract>
                  </Article>
                </MedlineCitation>
              </PubmedArticle>
            </PubmedArticleSet>"""
            return httpx.Response(200, text=xml)
        return httpx.Response(404)

    router = _make_router(tmp_path, handler)
    res = await router.route_and_retrieve("What do recent clinical trials say about semaglutide?")
    assert res.route == "RESEARCH"
    assert len(res.citations) == 1
    assert res.citations[0].label == "[PubMed: PMID 39123456]"
    assert res.citations[0].url == "https://pubmed.ncbi.nlm.nih.gov/39123456/"
    assert "Semaglutide reduced cardiovascular events" in res.context_text


@pytest.mark.asyncio
async def test_router_general_rag_route(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    router = _make_router(tmp_path, handler)
    res = await router.route_and_retrieve("How does metformin reduce blood sugar?")
    assert res.route == "GENERAL_RAG"
    assert len(res.citations) == 1
    assert res.citations[0].label == "[KD.pdf, p. 5]"
