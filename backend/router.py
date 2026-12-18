"""Async Query Router for MediPulse AI (Emergency, Drug Safety, Research, General RAG)."""

from __future__ import annotations

import asyncio
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import structlog

from backend.config import Settings
from backend.drug_db import (
    extract_known_drugs,
    interactions_to_citations,
    lookup_interactions,
)
from backend.retriever import HybridRetriever
from backend.schemas import CitationItem, RouteType

logger = structlog.get_logger(__name__)

EMERGENCY_BANNER = (
    "⚠️ **MEDICAL EMERGENCY ALERT**: Your message describes symptoms or a situation that "
    "may require immediate emergency medical attention. Please call your local emergency "
    "services (e.g., **911** in the US/Canada, **112** in the EU, **999** in the UK) or "
    "go to the nearest emergency department right away. If you are experiencing thoughts of "
    "self-harm or crisis, call or text **988** (US/Canada Suicide & Crisis Lifeline) or "
    "contact your local crisis hotline immediately."
)

_EMERGENCY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(chest pain|crushing chest|chest tightness|heart attack|cardiac arrest)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(can'?t breathe|cannot breathe|trouble breathing|difficulty breathing|"
        r"stopped breathing|not breathing|choking)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(throat swelling|tongue swelling|anaphylaxis|severe allergic reaction)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(face drooping|slurred speech|sudden numbness|sudden weakness|acute stroke)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(severe bleeding|uncontrolled bleeding|coughing up? blood|vomiting blood)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(unconscious|unresponsive|having a seizure|status epilepticus)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(overdose|took too many pills|poisoned|suicidal|kill myself|self-harm|want to die)\b",
        re.IGNORECASE,
    ),
)

_RESEARCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(pubmed|clinical trial|clinical trials|meta-analysis|meta analysis|"
        r"systematic review|randomized controlled|rct|peer-reviewed|peer reviewed|"
        r"recent studies|latest studies|latest research|recent research|"
        r"published study|medical literature|evidence from trials)\b",
        re.IGNORECASE,
    ),
)

_DRUG_SAFETY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(drug interaction|interactions?|interact with|side effects?|adverse effects?|"
        r"adverse events?|boxed warning|black box|contraindications?|fda label|"
        r"fda warning|fda recall|faers|toxicity|safe to take with|take .* with|"
        r"mix .* with|combine .* with|safe during pregnancy)\b",
        re.IGNORECASE,
    ),
)

_DRUG_CANDIDATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:side effects?|warnings?|boxed warning|contraindications?|interactions?|"
        r"adverse events?|safety|toxicity|label)\s+(?:of|for|with)\s+([a-zA-Z][a-zA-Z0-9-]{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b([a-zA-Z][a-zA-Z0-9-]{3,})\s+(?:side effects?|boxed warning|warnings?|"
        r"contraindications?|interactions?|adverse events?|fda label)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:take|mix|combine)\s+([a-zA-Z][a-zA-Z0-9-]{2,})\s+(?:and|with)\s+"
        r"([a-zA-Z][a-zA-Z0-9-]{2,})",
        re.IGNORECASE,
    ),
)

_DRUG_STOPWORDS = {
    "what",
    "which",
    "that",
    "this",
    "these",
    "those",
    "there",
    "drug",
    "drugs",
    "medication",
    "medications",
    "medicine",
    "medicines",
    "common",
    "major",
    "severe",
    "serious",
    "potential",
    "possible",
}

_PUBMED_NOISE_RE = re.compile(
    r"\b(what|does|do|the|recent|latest|pubmed|studies|study|clinical|trials?|papers?|"
    r"research|evidence|say|about|on|for|show|regarding|please|find|summarize)\b",
    re.IGNORECASE,
)


@dataclass
class RouteResult:
    """Output returned by the QueryRouter to feed SSE generation or short-circuit."""

    route: RouteType
    context_text: str
    citations: list[CitationItem] = field(default_factory=list)
    retrieval_ms: float = 0.0
    short_circuit_message: str | None = None


def _clean_pubmed_query(query: str) -> str:
    """Strip conversational filler to improve NCBI esearch precision."""
    cleaned = _PUBMED_NOISE_RE.sub(" ", query)
    cleaned = re.sub(r"[^\w\s-]", " ", cleaned)
    tokens = [tok for tok in cleaned.split() if len(tok) > 1]
    return " ".join(tokens) if tokens else query.strip()


def _extract_candidate_drugs(query: str, known_drugs: list[str]) -> list[str]:
    """Combine known SQLite drugs with regex-extracted drug candidates."""
    candidates = list(known_drugs)
    seen = set(candidates)
    for pattern in _DRUG_CANDIDATE_PATTERNS:
        for match in pattern.finditer(query):
            for group in match.groups():
                if not group:
                    continue
                token = group.strip().lower()
                if token not in _DRUG_STOPWORDS and token not in seen:
                    seen.add(token)
                    candidates.append(token)
    return candidates


def _truncate_text(text: str, max_chars: int = 750) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _parse_pubmed_efetch_xml(xml_text: str) -> list[dict[str, str]]:
    """Parse PubMed efetch XML payload into structured article summaries."""
    if not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    articles: list[dict[str, str]] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = (article.findtext(".//MedlineCitation/PMID") or "").strip()
        title = "".join(
            article.find(".//ArticleTitle").itertext()
        ).strip() if article.find(".//ArticleTitle") is not None else ""
        journal = (article.findtext(".//Journal/Title") or "PubMed").strip()
        year = (
            article.findtext(".//JournalIssue/PubDate/Year")
            or article.findtext(".//JournalIssue/PubDate/MedlineDate")
            or ""
        ).strip()
        abstract_parts = [
            "".join(elem.itertext()).strip()
            for elem in article.findall(".//Abstract/AbstractText")
        ]
        abstract = " ".join(part for part in abstract_parts if part)
        if not pmid:
            continue
        articles.append(
            {
                "pmid": pmid,
                "title": title or f"PubMed Article {pmid}",
                "journal": journal,
                "year": year,
                "abstract": abstract or "No abstract text available.",
            }
        )
    return articles


class QueryRouter:
    """Routes clinical inquiries across Emergency, OpenFDA/DrugDB, PubMed, and Hybrid RAG."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient,
        retriever: HybridRetriever,
        db_path: Path | None = None,
    ) -> None:
        self._settings = settings
        self._http = http_client
        self._retriever = retriever
        self._db_path = db_path or settings.runtime_db_path

    def classify_route(self, query: str) -> RouteType:
        """Classify a clinical query into one of 4 execution routes."""
        if any(p.search(query) for p in _EMERGENCY_PATTERNS):
            return "EMERGENCY"

        if any(p.search(query) for p in _RESEARCH_PATTERNS):
            return "RESEARCH"

        known_drugs = extract_known_drugs(query, self._db_path)
        if len(known_drugs) >= 2 or any(p.search(query) for p in _DRUG_SAFETY_PATTERNS):
            return "DRUG_SAFETY"

        return "GENERAL_RAG"

    async def route_and_retrieve(
        self,
        query: str,
        session_id: str | None = None,
    ) -> RouteResult:
        """Classify query and gather grounded evidence from the selected route."""
        route = self.classify_route(query)
        logger.info("query_routed", route=route, session_id=session_id)

        if route == "EMERGENCY":
            return RouteResult(
                route="EMERGENCY",
                context_text="",
                citations=[],
                retrieval_ms=0.0,
                short_circuit_message=EMERGENCY_BANNER,
            )

        if route == "DRUG_SAFETY":
            return await self._handle_drug_safety(query, session_id=session_id)

        if route == "RESEARCH":
            return await self._handle_research(query, session_id=session_id)

        return await self._handle_general_rag(query, session_id=session_id)

    async def _fetch_openfda_label(self, drug: str) -> list[CitationItem]:
        """Query OpenFDA drug/label.json for boxed warnings, interactions, and cautions."""
        params: dict[str, str | int] = {
            "search": f'openfda.generic_name:"{drug}" OR openfda.brand_name:"{drug}"',
            "limit": 1,
        }
        if self._settings.fda_api_key:
            params["api_key"] = self._settings.fda_api_key

        try:
            resp = await self._http.get(
                "https://api.fda.gov/drug/label.json",
                params=params,
                timeout=6.0,
            )
            if resp.status_code != 200:
                return []
            results = resp.json().get("results", [])
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("openfda_label_error", drug=drug, error=str(exc))
            return []

        if not results:
            return []

        entry = results[0]
        openfda_meta = entry.get("openfda", {})
        brand = (openfda_meta.get("brand_name") or [drug.title()])[0]
        generic = (openfda_meta.get("generic_name") or [drug.lower()])[0]

        sections: list[str] = []
        for key, heading in (
            ("boxed_warning", "Boxed Warning"),
            ("contraindications", "Contraindications"),
            ("drug_interactions", "Drug Interactions"),
            ("warnings_and_cautions", "Warnings & Cautions"),
            ("warnings", "Warnings"),
            ("adverse_reactions", "Adverse Reactions"),
        ):
            vals = entry.get(key)
            if vals and isinstance(vals, list):
                sections.append(f"{heading}: {_truncate_text(str(vals[0]), 450)}")

        if not sections:
            return []

        snippet = " | ".join(sections[:3])
        return [
            CitationItem(
                id=f"OpenFDA-{drug}",
                label="[OpenFDA]",
                source_type="openfda",
                title=f"FDA Label: {brand} ({generic})",
                snippet=snippet,
                url=f"https://api.fda.gov/drug/label.json?search={drug}",
                metadata={"drug": drug, "brand": brand, "generic": generic},
            )
        ]

    async def _fetch_openfda_events(self, drug: str) -> CitationItem | None:
        """Query OpenFDA drug/event.json for most frequently reported FAERS reactions."""
        params: dict[str, str | int] = {
            "search": f'patient.drug.medicinalproduct:"{drug}"',
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": 5,
        }
        if self._settings.fda_api_key:
            params["api_key"] = self._settings.fda_api_key

        try:
            resp = await self._http.get(
                "https://api.fda.gov/drug/event.json",
                params=params,
                timeout=6.0,
            )
            if resp.status_code != 200:
                return None
            counts = resp.json().get("results", [])
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("openfda_event_error", drug=drug, error=str(exc))
            return None

        if not counts:
            return None

        top_reactions = [f"{item.get('term')} ({item.get('count')} reports)" for item in counts[:5]]
        return CitationItem(
            id=f"OpenFDA-FAERS-{drug}",
            label="[OpenFDA]",
            source_type="openfda",
            title=f"OpenFDA FAERS Adverse Events: {drug.title()}",
            snippet="Top reported adverse reactions: " + ", ".join(top_reactions),
            url=f"https://api.fda.gov/drug/event.json?search={drug}",
            metadata={"drug": drug, "event_count": len(counts)},
        )

    async def _handle_drug_safety(
        self,
        query: str,
        session_id: str | None = None,
    ) -> RouteResult:
        """Query OpenFDA labels/events and local SQLite interaction database."""
        started = time.perf_counter()
        known_drugs = await asyncio.to_thread(extract_known_drugs, query, self._db_path)
        drug_candidates = _extract_candidate_drugs(query, known_drugs)[:3]

        interactions_task = asyncio.to_thread(lookup_interactions, known_drugs, self._db_path)
        label_tasks = [self._fetch_openfda_label(d) for d in drug_candidates]
        event_tasks = [self._fetch_openfda_events(d) for d in drug_candidates[:1]]

        gathered = await asyncio.gather(
            interactions_task,
            *label_tasks,
            *event_tasks,
        )

        interactions = gathered[0]
        label_lists = gathered[1 : 1 + len(label_tasks)]
        event_items = gathered[1 + len(label_tasks) :]

        citations: list[CitationItem] = []
        citations.extend(interactions_to_citations(interactions))
        for item_list in label_lists:
            citations.extend(item_list)
        for ev in event_items:
            if ev is not None:
                citations.append(ev)

        if not citations:
            fallback = await self._handle_general_rag(query, session_id=session_id)
            fallback.route = "DRUG_SAFETY"
            return fallback

        context_lines = [
            f"{c.label} {c.title}: {c.snippet}" for c in citations
        ]
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        return RouteResult(
            route="DRUG_SAFETY",
            context_text="\n\n".join(context_lines),
            citations=citations,
            retrieval_ms=elapsed,
        )

    async def _handle_research(
        self,
        query: str,
        session_id: str | None = None,
    ) -> RouteResult:
        """Query NCBI PubMed E-utilities (esearch + efetch) for peer-reviewed abstracts."""
        started = time.perf_counter()
        term = _clean_pubmed_query(query)
        esearch_params: dict[str, str | int] = {
            "db": "pubmed",
            "term": term,
            "retmax": 4,
            "retmode": "json",
            "sort": "relevance",
        }
        if self._settings.ncbi_api_key:
            esearch_params["api_key"] = self._settings.ncbi_api_key

        pmids: list[str] = []
        try:
            esearch_resp = await self._http.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params=esearch_params,
                timeout=6.0,
            )
            if esearch_resp.status_code == 200:
                pmids = esearch_resp.json().get("esearchresult", {}).get("idlist", [])
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("pubmed_esearch_failed", error=str(exc))

        articles: list[dict[str, str]] = []
        if pmids:
            efetch_params: dict[str, str] = {
                "db": "pubmed",
                "id": ",".join(pmids[:4]),
                "retmode": "xml",
            }
            if self._settings.ncbi_api_key:
                efetch_params["api_key"] = self._settings.ncbi_api_key
            try:
                efetch_resp = await self._http.get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                    params=efetch_params,
                    timeout=8.0,
                )
                if efetch_resp.status_code == 200:
                    articles = _parse_pubmed_efetch_xml(efetch_resp.text)
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("pubmed_efetch_failed", error=str(exc))

        if not articles:
            fallback = await self._handle_general_rag(query, session_id=session_id)
            fallback.route = "RESEARCH"
            return fallback

        citations: list[CitationItem] = []
        context_lines: list[str] = []
        for art in articles:
            pmid = art["pmid"]
            marker = f"[PubMed: PMID {pmid}]"
            title = f"{art['title']} ({art['journal']} {art['year']})".strip()
            snippet = _truncate_text(art["abstract"], 1000)
            citations.append(
                CitationItem(
                    id=f"PubMed-{pmid}",
                    label=marker,
                    source_type="pubmed",
                    title=title,
                    snippet=snippet,
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    metadata={"pmid": pmid, "journal": art["journal"], "year": art["year"]},
                )
            )
            context_lines.append(f"{marker} {title}\nAbstract: {snippet}")

        elapsed = round((time.perf_counter() - started) * 1000, 2)
        return RouteResult(
            route="RESEARCH",
            context_text="\n\n".join(context_lines),
            citations=citations,
            retrieval_ms=elapsed,
        )

    async def _handle_general_rag(
        self,
        query: str,
        session_id: str | None = None,
    ) -> RouteResult:
        """Execute two-stage hybrid retrieval and cross-encoder reranking."""
        retrieval = await self._retriever.retrieve(query, session_id=session_id)
        if not retrieval.is_confident:
            return RouteResult(
                route="GENERAL_RAG",
                context_text="",
                citations=[],
                retrieval_ms=retrieval.retrieval_ms,
                short_circuit_message=retrieval.refusal_message,
            )

        citations = retrieval.to_citations()
        context_lines = [
            f"{c.label} {c.snippet}" for c in citations
        ]
        return RouteResult(
            route="GENERAL_RAG",
            context_text="\n\n".join(context_lines),
            citations=citations,
            retrieval_ms=retrieval.retrieval_ms,
        )
