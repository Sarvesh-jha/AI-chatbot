import React from "react";
import { Activity, Database, HardDrive, Zap } from "lucide-react";
import { CacheStatus, HealthResponse, RouteType, TelemetrySnapshot } from "../types";

interface TelemetryBarProps {
  health: HealthResponse | null;
  latestRoute: RouteType | null;
  latestCache: CacheStatus | null;
  latestRetrievalMs: number | null;
  latestTotalMs: number | null;
}

const ROUTE_STYLES: Record<RouteType, string> = {
  GENERAL_RAG: "border-teal-500/30 bg-teal-500/10 text-teal-300",
  DRUG_SAFETY: "border-amber-500/30 bg-amber-500/10 text-amber-300",
  RESEARCH: "border-sky-500/30 bg-sky-500/10 text-sky-300",
  EMERGENCY: "border-rose-500/40 bg-rose-500/15 text-rose-300",
};

const CACHE_STYLES: Record<CacheStatus, string> = {
  HIT: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  MISS: "border-slate-700 bg-slate-800/70 text-slate-300",
  BYPASS: "border-slate-700 bg-slate-800/70 text-slate-400",
};

function ServiceDot({ name, status }: { name: string; status?: string }) {
  const dotColor =
    status === "ok"
      ? "bg-emerald-400"
      : status === "degraded"
        ? "bg-amber-400"
        : "bg-rose-400";
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-md border border-slate-800 bg-slate-900/70 px-2 py-1 font-mono text-[11px] text-slate-300"
      title={`${name}: ${status || "unknown"}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dotColor}`} />
      {name}
    </span>
  );
}

export const TelemetryBar: React.FC<TelemetryBarProps> = ({
  health,
  latestRoute,
  latestCache,
  latestRetrievalMs,
  latestTotalMs,
}) => {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-[#0b1018]/90 px-4 py-2 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <span className="inline-flex items-center gap-1 font-medium text-slate-400">
          <Activity className="h-3.5 w-3.5 text-teal-400" />
          Route:
        </span>
        {latestRoute ? (
          <span
            className={`rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium ${ROUTE_STYLES[latestRoute]}`}
          >
            {latestRoute}
          </span>
        ) : (
          <span className="font-mono text-[11px] text-slate-500">IDLE</span>
        )}

        <span className="ml-1 inline-flex items-center gap-1 font-medium text-slate-400">
          <Zap className="h-3.5 w-3.5 text-emerald-400" />
          Cache:
        </span>
        {latestCache ? (
          <span
            className={`rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium ${CACHE_STYLES[latestCache]}`}
          >
            {latestCache}
          </span>
        ) : (
          <span className="font-mono text-[11px] text-slate-500">—</span>
        )}

        {latestRetrievalMs !== null && (
          <span className="ml-1 inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
            <Database className="h-3 w-3 text-sky-400" />
            Retrieval {latestRetrievalMs.toFixed(1)} ms
          </span>
        )}

        {latestTotalMs !== null && (
          <span className="ml-1 inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
            <HardDrive className="h-3 w-3 text-violet-400" />
            Total {latestTotalMs.toFixed(1)} ms
          </span>
        )}
      </div>

      <div className="flex items-center gap-1.5">
        <ServiceDot name="Ollama" status={health?.services?.ollama?.status} />
        <ServiceDot name="Pinecone" status={health?.services?.pinecone?.status} />
        <ServiceDot name="Redis" status={health?.services?.redis?.status} />
      </div>
    </div>
  );
};

export const TelemetryPanel: React.FC<{
  health: HealthResponse | null;
  snapshots: TelemetrySnapshot[];
  onRefreshHealth: () => void;
}> = ({ health, snapshots, onRefreshHealth }) => {
  return (
    <div className="mx-auto w-full max-w-4xl space-y-5 p-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-base font-semibold text-slate-100">System Telemetry &amp; Health</h2>
          <p className="text-xs text-slate-400">
            Live backend service probes and per-query routing/latency metrics
          </p>
        </div>
        <button
          type="button"
          onClick={onRefreshHealth}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-teal-500/50 hover:text-teal-300"
        >
          Refresh Health
        </button>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        {(["ollama", "pinecone", "redis"] as const).map((svc) => {
          const info = health?.services?.[svc];
          const ok = info?.status === "ok";
          return (
            <div
              key={svc}
              className="rounded-xl border border-slate-800 bg-[#0d1420] p-4"
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs uppercase tracking-wider text-slate-300">
                  {svc}
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 font-mono text-[11px] ${
                    ok
                      ? "bg-emerald-500/15 text-emerald-300"
                      : "bg-amber-500/15 text-amber-300"
                  }`}
                >
                  {info?.status ?? "checking"}
                </span>
              </div>
              <p className="mt-2 truncate font-mono text-[11px] text-slate-400">
                {info?.detail ?? "Waiting for health check..."}
              </p>
            </div>
          );
        })}
      </div>

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#0d1420]">
        <div className="border-b border-slate-800 px-4 py-3 text-xs font-semibold text-slate-200">
          Query Trace History ({snapshots.length})
        </div>
        {snapshots.length === 0 ? (
          <div className="p-6 text-center text-xs text-slate-400">
            Send a clinical query in the Chat tab to capture routing and latency telemetry.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/60 font-mono text-[11px] text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Query</th>
                  <th className="px-3 py-2.5">Route</th>
                  <th className="px-3 py-2.5">Cache</th>
                  <th className="px-3 py-2.5">Retrieval</th>
                  <th className="px-3 py-2.5">Total</th>
                  <th className="px-3 py-2.5">Sources</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {snapshots.map((row) => (
                  <tr key={row.id} className="hover:bg-slate-900/40">
                    <td className="max-w-xs truncate px-4 py-2.5 text-slate-200">
                      {row.query}
                    </td>
                    <td className="px-3 py-2.5">
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${ROUTE_STYLES[row.route]}`}
                      >
                        {row.route}
                      </span>
                    </td>
                    <td className="px-3 py-2.5">
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${CACHE_STYLES[row.cache_status]}`}
                      >
                        {row.cache_status}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-300">
                      {row.retrieval_ms.toFixed(1)} ms
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-300">
                      {row.total_ms.toFixed(1)} ms
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-400">
                      {row.citation_count}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
