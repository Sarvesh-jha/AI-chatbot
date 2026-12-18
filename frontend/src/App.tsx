import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  BookOpen,
  FileUp,
  MessageSquare,
  Paperclip,
  Plus,
  Send,
  Sparkles,
  Square,
  Stethoscope,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import {
  clearSession,
  fetchHealth,
  streamChat,
  submitFeedback,
  uploadSessionPdf,
} from "./api";
import { CitationText } from "./components/CitationText";
import { EvidenceDrawer } from "./components/EvidenceDrawer";
import { TelemetryBar, TelemetryPanel } from "./components/TelemetryBar";
import {
  CacheStatus,
  ChatMessage,
  CitationItem,
  HealthResponse,
  RouteType,
  TelemetrySnapshot,
} from "./types";

const STARTER_PROMPTS: { label: string; query: string }[] = [
  {
    label: "Pharmacology RAG",
    query: "How does metformin lower blood glucose and what are its main contraindications?",
  },
  {
    label: "Drug Safety & OpenFDA",
    query: "Is there an interaction between warfarin and ibuprofen, and what does the FDA warn?",
  },
  {
    label: "PubMed Research",
    query: "What do recent clinical trials say about semaglutide cardiovascular outcomes?",
  },
  {
    label: "Mechanism Review",
    query: "Explain the mechanism of action of ACE inhibitors like lisinopril.",
  },
];

function generateSessionId(): string {
  return `mp-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<"chat" | "telemetry">("chat");
  const [sessionId, setSessionId] = useState<string>(() => generateSessionId());
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [latestRoute, setLatestRoute] = useState<RouteType | null>(null);
  const [latestCache, setLatestCache] = useState<CacheStatus | null>(null);
  const [latestRetrievalMs, setLatestRetrievalMs] = useState<number | null>(null);
  const [latestTotalMs, setLatestTotalMs] = useState<number | null>(null);
  const [telemetryLog, setTelemetryLog] = useState<TelemetrySnapshot[]>([]);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerCitations, setDrawerCitations] = useState<CitationItem[]>([]);
  const [activeCitationId, setActiveCitationId] = useState<string | null>(null);

  const [uploadedFile, setUploadedFile] = useState<{ name: string; chunks: number } | null>(
    null,
  );
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const scrollAnchorRef = useRef<HTMLDivElement | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    const timer = window.setInterval(() => void refreshHealth(), 30000);
    return () => window.clearInterval(timer);
  }, [refreshHealth]);

  useEffect(() => {
    scrollAnchorRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const openEvidence = (citations: CitationItem[], selected?: CitationItem) => {
    setDrawerCitations(citations);
    setActiveCitationId(selected?.id ?? citations[0]?.id ?? null);
    setDrawerOpen(true);
  };

  const handleFileUpload = async (file: File) => {
    setUploadStatus("Indexing PDF for this session...");
    try {
      const result = await uploadSessionPdf(file, sessionId);
      setUploadedFile({ name: result.filename, chunks: result.chunks });
      setUploadStatus(`Session PDF ready: ${result.filename} (${result.chunks} chunks)`);
    } catch (err) {
      setUploadStatus(err instanceof Error ? err.message : "Failed to upload PDF");
    }
  };

  const handleNewChat = async () => {
    abortRef.current?.abort();
    setIsStreaming(false);
    await clearSession(sessionId).catch(() => undefined);
    setSessionId(generateSessionId());
    setMessages([]);
    setUploadedFile(null);
    setUploadStatus(null);
    setLatestRoute(null);
    setLatestCache(null);
    setLatestRetrievalMs(null);
    setLatestTotalMs(null);
  };

  const handleSend = async (rawQuery?: string) => {
    const query = (rawQuery ?? input).trim();
    if (!query || isStreaming) return;

    if (!rawQuery) setInput("");

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: query,
      citations: [],
    };
    const assistantId = `a-${Date.now()}`;
    const assistantPlaceholder: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      queryForFeedback: query,
      citations: [],
      streaming: true,
      feedback: null,
    };

    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    let streamRoute: RouteType = "GENERAL_RAG";
    let streamCache: CacheStatus = "MISS";
    let streamRetrievalMs = 0;
    let streamCitationsCount = 0;

    try {
      await streamChat(
        { query, session_id: sessionId },
        {
          onMeta: (meta) => {
            streamRoute = meta.route;
            streamCache = meta.cache_status;
            streamRetrievalMs = meta.retrieval_ms;
            setLatestRoute(meta.route);
            setLatestCache(meta.cache_status);
            setLatestRetrievalMs(meta.retrieval_ms);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      route: meta.route,
                      cacheStatus: meta.cache_status,
                      retrievalMs: meta.retrieval_ms,
                    }
                  : m,
              ),
            );
          },
          onToken: (token) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + token } : m,
              ),
            );
          },
          onCitations: (citations) => {
            streamCitationsCount = citations.length;
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, citations } : m)),
            );
          },
          onError: (detail) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, error: detail } : m)),
            );
          },
          onDone: (done) => {
            setLatestTotalMs(done.total_ms);
            setLatestRetrievalMs(done.retrieval_ms);
            setLatestRoute(done.route);
            setLatestCache(done.cache_status);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, streaming: false, totalMs: done.total_ms }
                  : m,
              ),
            );
            setTelemetryLog((prev) => [
              {
                id: assistantId,
                query,
                route: done.route || streamRoute,
                cache_status: done.cache_status || streamCache,
                retrieval_ms: done.retrieval_ms ?? streamRetrievalMs,
                total_ms: done.total_ms,
                citation_count: streamCitationsCount,
                timestamp: new Date().toLocaleTimeString(),
              },
              ...prev.slice(0, 29),
            ]);
          },
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        const message = err instanceof Error ? err.message : "Streaming request failed";
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, streaming: false, error: message }
              : m,
          ),
        );
      }
    } finally {
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m)),
      );
      setIsStreaming(false);
      abortRef.current = null;
    }
  };

  const handleFeedback = async (msg: ChatMessage, rating: "up" | "down") => {
    if (!msg.queryForFeedback || msg.feedback === rating) return;
    setMessages((prev) =>
      prev.map((m) => (m.id === msg.id ? { ...m, feedback: rating } : m)),
    );
    try {
      await submitFeedback({
        session_id: sessionId,
        query: msg.queryForFeedback,
        answer: msg.content,
        route: msg.route ?? "GENERAL_RAG",
        rating,
      });
    } catch {
      // Non-blocking feedback logging
    }
  };

  return (
    <div className="flex h-screen flex-col bg-[#080c12] text-slate-100">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/90 bg-[#0b1018] px-4 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-teal-500/30 bg-teal-500/10 text-teal-400">
            <Stethoscope className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight text-slate-100">
                MediPulse AI
              </h1>
              <span className="rounded-full border border-teal-500/30 bg-teal-500/10 px-2 py-0.5 font-mono text-[10px] text-teal-300">
                v2.0
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Multi-Source Clinical Knowledge &amp; Drug Safety Platform
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <nav
            aria-label="Workspace View"
            className="flex rounded-lg border border-slate-800 bg-slate-900/70 p-0.5"
          >
            <button
              type="button"
              onClick={() => setActiveTab("chat")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
                activeTab === "chat"
                  ? "bg-slate-800 text-slate-100"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <MessageSquare className="h-3.5 w-3.5" />
              Chat
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("telemetry")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
                activeTab === "telemetry"
                  ? "bg-slate-800 text-slate-100"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Telemetry
            </button>
          </nav>

          <button
            type="button"
            onClick={() => void handleNewChat()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-teal-500/40 hover:text-teal-300"
          >
            <Plus className="h-3.5 w-3.5" />
            New Chat
          </button>
        </div>
      </header>

      <TelemetryBar
        health={health}
        latestRoute={latestRoute}
        latestCache={latestCache}
        latestRetrievalMs={latestRetrievalMs}
        latestTotalMs={latestTotalMs}
      />

      {activeTab === "telemetry" ? (
        <main className="flex-1 overflow-y-auto">
          <TelemetryPanel
            health={health}
            snapshots={telemetryLog}
            onRefreshHealth={() => void refreshHealth()}
          />
        </main>
      ) : (
        <main className="flex flex-1 flex-col overflow-hidden">
          <div
            className="flex-1 overflow-y-auto px-4 py-6"
            aria-live="polite"
            aria-label="Clinical conversation transcript"
          >
            <div className="mx-auto max-w-3xl space-y-5">
              {messages.length === 0 ? (
                <div className="rounded-2xl border border-slate-800/90 bg-[#0d1420]/80 p-6">
                  <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-teal-500/25 bg-teal-500/10 px-3 py-1 text-xs text-teal-300">
                    <Sparkles className="h-3.5 w-3.5" />
                    Hybrid RAG + OpenFDA + PubMed + Local Llama 3
                  </div>
                  <h2 className="text-lg font-semibold text-slate-100">
                    Evidence-grounded clinical answers with verifiable citations
                  </h2>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                    Ask pharmacology questions, check FDA boxed warnings and drug interactions, or
                    query recent PubMed abstracts. Click any inline citation chip to inspect the
                    exact retrieved evidence.
                  </p>
                  <div className="mt-5 grid gap-2.5 sm:grid-cols-2">
                    {STARTER_PROMPTS.map((item) => (
                      <button
                        key={item.label}
                        type="button"
                        onClick={() => void handleSend(item.query)}
                        className="rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-left transition hover:border-teal-500/40 hover:bg-slate-900"
                      >
                        <div className="font-mono text-[10px] uppercase tracking-wider text-teal-400">
                          {item.label}
                        </div>
                        <div className="mt-1 text-xs text-slate-200">{item.query}</div>
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                messages.map((msg) => (
                  <div
                    key={msg.id}
                    className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
                  >
                    {msg.role === "user" ? (
                      <div className="max-w-[82%] rounded-2xl rounded-tr-sm border border-teal-500/25 bg-teal-500/10 px-4 py-3 text-sm text-slate-100">
                        {msg.content}
                      </div>
                    ) : (
                      <div
                        className={`w-full max-w-[92%] rounded-2xl rounded-tl-sm border p-4 ${
                          msg.route === "EMERGENCY"
                            ? "border-rose-500/40 bg-rose-950/20"
                            : "border-slate-800/90 bg-[#0d1420]"
                        }`}
                      >
                        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                          <div className="flex items-center gap-2">
                            {msg.route === "EMERGENCY" && (
                              <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
                            )}
                            <span className="font-mono text-slate-300">
                              {msg.route ?? "ROUTING"}
                            </span>
                            {msg.cacheStatus && (
                              <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px]">
                                {msg.cacheStatus}
                              </span>
                            )}
                            {msg.totalMs != null && (
                              <span className="font-mono text-[10px] text-slate-500">
                                {msg.totalMs.toFixed(0)} ms
                              </span>
                            )}
                          </div>
                          {msg.citations.length > 0 && (
                            <button
                              type="button"
                              onClick={() => openEvidence(msg.citations)}
                              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-sky-300 transition hover:border-sky-500/40"
                            >
                              <BookOpen className="h-3 w-3" />
                              View Evidence ({msg.citations.length})
                            </button>
                          )}
                        </div>

                        {msg.error && (
                          <div className="mb-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                            {msg.error}
                          </div>
                        )}

                        {msg.content ? (
                          <CitationText
                            text={msg.content}
                            citations={msg.citations}
                            onSelectCitation={(c) => openEvidence(msg.citations, c)}
                          />
                        ) : (
                          msg.streaming && (
                            <div className="flex items-center gap-2 py-1 text-xs text-slate-400">
                              <span className="h-2 w-2 animate-pulse rounded-full bg-teal-400" />
                              Retrieving clinical sources &amp; streaming Llama 3...
                            </div>
                          )
                        )}

                        {msg.citations.length > 0 && !msg.streaming && (
                          <div className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-800/80 pt-2.5">
                            {msg.citations.map((cit) => (
                              <button
                                key={cit.id}
                                type="button"
                                onClick={() => openEvidence(msg.citations, cit)}
                                className="rounded-md border border-slate-700/80 bg-slate-900/90 px-2 py-0.5 font-mono text-[11px] text-teal-300 transition hover:border-teal-500/50 hover:bg-slate-800"
                              >
                                {cit.label}
                              </button>
                            ))}
                          </div>
                        )}

                        {!msg.streaming && msg.content && (
                          <div className="mt-2.5 flex items-center justify-end gap-1.5">
                            <button
                              type="button"
                              aria-label="Thumbs up"
                              onClick={() => void handleFeedback(msg, "up")}
                              className={`rounded-md p-1 transition ${
                                msg.feedback === "up"
                                  ? "bg-emerald-500/20 text-emerald-300"
                                  : "text-slate-500 hover:bg-slate-800 hover:text-slate-300"
                              }`}
                            >
                              <ThumbsUp className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              aria-label="Thumbs down"
                              onClick={() => void handleFeedback(msg, "down")}
                              className={`rounded-md p-1 transition ${
                                msg.feedback === "down"
                                  ? "bg-rose-500/20 text-rose-300"
                                  : "text-slate-500 hover:bg-slate-800 hover:text-slate-300"
                              }`}
                            >
                              <ThumbsDown className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ))
              )}
              <div ref={scrollAnchorRef} />
            </div>
          </div>

          <div
            className="border-t border-slate-800/80 bg-[#0b1018] px-4 py-3"
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              const file = e.dataTransfer.files?.[0];
              if (file) void handleFileUpload(file);
            }}
          >
            <div className="mx-auto max-w-3xl">
              {(uploadedFile || uploadStatus) && (
                <div className="mb-2 flex items-center justify-between rounded-lg border border-violet-500/30 bg-violet-500/10 px-3 py-1.5 text-xs text-violet-200">
                  <span className="inline-flex items-center gap-1.5">
                    <Paperclip className="h-3.5 w-3.5" />
                    {uploadStatus ||
                      `Session PDF: ${uploadedFile?.name} (${uploadedFile?.chunks} chunks)`}
                  </span>
                  <span className="font-mono text-[10px] text-violet-300">Session-only</span>
                </div>
              )}

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void handleSend();
                }}
                className={`flex items-center gap-2 rounded-2xl border bg-[#080c12] p-2 transition ${
                  isDragging
                    ? "border-violet-500 ring-1 ring-violet-500/40"
                    : "border-slate-800 focus-within:border-teal-500/60"
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="application/pdf,.pdf"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void handleFileUpload(file);
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  title="Upload a session-scoped PDF or lab report"
                  aria-label="Upload session PDF"
                  className="inline-flex items-center gap-1 rounded-xl border border-slate-800 bg-slate-900/90 px-2.5 py-2 text-xs text-slate-300 transition hover:border-violet-500/50 hover:text-violet-300"
                >
                  <FileUp className="h-4 w-4" />
                  <span className="hidden sm:inline">PDF</span>
                </button>

                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask a clinical question, check drug interactions, or drop a lab PDF..."
                  className="flex-1 bg-transparent px-2 text-sm text-slate-100 placeholder-slate-500 focus:outline-none"
                />

                {isStreaming ? (
                  <button
                    type="button"
                    onClick={() => abortRef.current?.abort()}
                    aria-label="Stop streaming"
                    className="inline-flex items-center gap-1 rounded-xl bg-rose-500/20 px-3 py-2 text-xs font-medium text-rose-300 transition hover:bg-rose-500/30"
                  >
                    <Square className="h-3.5 w-3.5" />
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={!input.trim()}
                    aria-label="Send query"
                    className="inline-flex items-center gap-1.5 rounded-xl bg-teal-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:bg-teal-400 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Send className="h-3.5 w-3.5" />
                    Send
                  </button>
                )}
              </form>
            </div>
          </div>
        </main>
      )}

      <EvidenceDrawer
        open={drawerOpen}
        citations={drawerCitations}
        activeCitationId={activeCitationId}
        onSelectCitation={(c) => setActiveCitationId(c.id)}
        onClose={() => setDrawerOpen(false)}
      />
    </div>
  );
}
