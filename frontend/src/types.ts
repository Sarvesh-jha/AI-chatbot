export type RouteType = "EMERGENCY" | "DRUG_SAFETY" | "RESEARCH" | "GENERAL_RAG";
export type CacheStatus = "HIT" | "MISS" | "BYPASS";
export type SourceType = "pdf" | "openfda" | "pubmed" | "drug_db" | "session_pdf";

export interface CitationItem {
  id: string;
  label: string;
  source_type: SourceType;
  title: string;
  snippet: string;
  page?: number | string | null;
  url?: string | null;
  score?: number | null;
  metadata?: Record<string, unknown>;
}

export interface ServiceHealth {
  status: "ok" | "degraded" | "unavailable" | "not_configured";
  detail?: string | null;
}

export interface HealthResponse {
  status: "healthy" | "degraded";
  version: string;
  services: Record<string, ServiceHealth>;
}

export interface TelemetrySnapshot {
  id: string;
  query: string;
  route: RouteType;
  cache_status: CacheStatus;
  retrieval_ms: number;
  total_ms: number;
  citation_count: number;
  timestamp: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  queryForFeedback?: string;
  route?: RouteType;
  cacheStatus?: CacheStatus;
  retrievalMs?: number;
  totalMs?: number;
  citations: CitationItem[];
  streaming?: boolean;
  error?: string;
  feedback?: "up" | "down" | null;
}
