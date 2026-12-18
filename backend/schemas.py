"""Pydantic v2 request and response schemas for MediPulse AI."""

from typing import Any, Literal

from pydantic import BaseModel, Field

RouteType = Literal["EMERGENCY", "DRUG_SAFETY", "RESEARCH", "GENERAL_RAG"]
CacheStatus = Literal["HIT", "MISS", "BYPASS"]
SourceType = Literal["pdf", "openfda", "pubmed", "drug_db", "session_pdf"]


class CitationItem(BaseModel):
    """Verifiable evidence citation returned with an assistant response."""

    id: str = Field(..., description="Short citation identifier, e.g. 'OpenFDA' or '1'.")
    label: str = Field(..., description="Display badge label matching inline marker.")
    source_type: SourceType
    title: str
    snippet: str
    page: int | str | None = None
    url: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    """Incoming chat query payload."""

    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    use_cache: bool = True


class FeedbackRequest(BaseModel):
    """User feedback payload logged for evaluation."""

    session_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field(default="", max_length=10000)
    route: RouteType
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    """Confirmation payload returned after storing feedback."""

    status: Literal["recorded"] = "recorded"
    id: int


class ServiceHealth(BaseModel):
    """Health details for a single downstream dependency."""

    status: Literal["ok", "degraded", "unavailable", "not_configured"]
    detail: str | None = None


class HealthResponse(BaseModel):
    """Aggregated system health check response."""

    status: Literal["healthy", "degraded"]
    version: str
    services: dict[str, ServiceHealth]


class ErrorResponse(BaseModel):
    """Standardized JSON error payload."""

    error: str
    detail: str | None = None
    status_code: int
