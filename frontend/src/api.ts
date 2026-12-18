import { CacheStatus, CitationItem, HealthResponse, RouteType } from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "";

export interface StreamHandlers {
  onMeta?: (data: {
    route: RouteType;
    cache_status: CacheStatus;
    session_id: string;
    retrieval_ms: number;
  }) => void;
  onToken?: (text: string) => void;
  onCitations?: (citations: CitationItem[]) => void;
  onError?: (detail: string) => void;
  onDone?: (data: {
    route: RouteType;
    cache_status: CacheStatus;
    retrieval_ms: number;
    total_ms: number;
  }) => void;
}

export async function streamChat(
  params: { query: string; session_id: string; use_cache?: boolean },
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      session_id: params.session_id,
      use_cache: params.use_cache ?? true,
    }),
    signal,
  });

  if (!response.ok || !response.body) {
    let detail = `HTTP ${response.status}`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // Ignore parse failure on non-JSON error payloads.
    }
    throw new Error(detail);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processFrame = (frame: string) => {
    const lines = frame.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    const parsed = JSON.parse(rawData) as Record<string, unknown>;

    switch (eventName) {
      case "meta":
        handlers.onMeta?.(
          parsed as {
            route: RouteType;
            cache_status: CacheStatus;
            session_id: string;
            retrieval_ms: number;
          },
        );
        break;
      case "token":
        if (typeof parsed.text === "string") {
          handlers.onToken?.(parsed.text);
        }
        break;
      case "citations":
        if (Array.isArray(parsed.citations)) {
          handlers.onCitations?.(parsed.citations as CitationItem[]);
        }
        break;
      case "error":
        if (typeof parsed.detail === "string") {
          handlers.onError?.(parsed.detail);
        }
        break;
      case "done":
        handlers.onDone?.(
          parsed as {
            route: RouteType;
            cache_status: CacheStatus;
            retrieval_ms: number;
            total_ms: number;
          },
        );
        break;
      default:
        break;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      if (frame.trim()) processFrame(frame);
    }
  }

  if (buffer.trim()) {
    processFrame(buffer);
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (HTTP ${res.status})`);
  }
  return (await res.json()) as HealthResponse;
}

export async function submitFeedback(payload: {
  session_id: string;
  query: string;
  answer: string;
  route: RouteType;
  rating: "up" | "down";
}): Promise<void> {
  const res = await fetch(`${API_BASE}/api/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`Feedback failed (HTTP ${res.status})`);
  }
}

export async function uploadSessionPdf(
  file: File,
  sessionId: string,
): Promise<{ status: string; filename: string; chunks: number }> {
  const form = new FormData();
  form.append("file", file);
  form.append("session_id", sessionId);

  const res = await fetch(`${API_BASE}/api/upload`, {
    method: "POST",
    body: form,
  });
  const body = (await res.json()) as {
    status?: string;
    filename?: string;
    chunks?: number;
    detail?: string;
  };
  if (!res.ok) {
    throw new Error(body.detail || `Upload failed (HTTP ${res.status})`);
  }
  return {
    status: body.status || "indexed",
    filename: body.filename || file.name,
    chunks: body.chunks || 0,
  };
}

export async function clearSession(sessionId: string): Promise<void> {
  await fetch(`${API_BASE}/api/session/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}
