import React, { useEffect } from "react";
import { BookOpen, ExternalLink, FileText, Pill, ShieldAlert, X } from "lucide-react";
import { CitationItem } from "../types";

interface EvidenceDrawerProps {
  open: boolean;
  citations: CitationItem[];
  activeCitationId: string | null;
  onSelectCitation: (citation: CitationItem) => void;
  onClose: () => void;
}

const SOURCE_META: Record<
  CitationItem["source_type"],
  { label: string; colorClass: string; Icon: React.FC<{ className?: string }> }
> = {
  openfda: {
    label: "OpenFDA Label / FAERS",
    colorClass: "border-amber-500/30 bg-amber-500/10 text-amber-300",
    Icon: ShieldAlert,
  },
  drug_db: {
    label: "Drug Interaction DB",
    colorClass: "border-orange-500/30 bg-orange-500/10 text-orange-300",
    Icon: Pill,
  },
  pubmed: {
    label: "PubMed Abstract",
    colorClass: "border-sky-500/30 bg-sky-500/10 text-sky-300",
    Icon: BookOpen,
  },
  pdf: {
    label: "Clinical Corpus PDF",
    colorClass: "border-teal-500/30 bg-teal-500/10 text-teal-300",
    Icon: FileText,
  },
  session_pdf: {
    label: "Session Lab / PDF",
    colorClass: "border-violet-500/30 bg-violet-500/10 text-violet-300",
    Icon: FileText,
  },
};

export const EvidenceDrawer: React.FC<EvidenceDrawerProps> = ({
  open,
  citations,
  activeCitationId,
  onSelectCitation,
  onClose,
}) => {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Clinical Evidence Drawer"
    >
      <aside
        className="flex h-full w-full max-w-lg flex-col border-l border-slate-800 bg-[#0b1018] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-800/80 px-5 py-4">
          <div>
            <h2 className="text-sm font-semibold tracking-wide text-slate-100">
              Verified Evidence Sources
            </h2>
            <p className="text-xs text-slate-400">
              {citations.length} grounded reference{citations.length === 1 ? "" : "s"} retrieved
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close evidence drawer"
            className="rounded-lg border border-slate-800 bg-slate-900/80 p-1.5 text-slate-400 transition hover:border-slate-700 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-5">
          {citations.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 text-sm text-slate-400">
              No external citations were attached to this response.
            </div>
          ) : (
            citations.map((item) => {
              const meta = SOURCE_META[item.source_type];
              const Icon = meta.Icon;
              const isSelected = activeCitationId === item.id;
              return (
                <div
                  key={item.id}
                  onClick={() => onSelectCitation(item)}
                  className={`cursor-pointer rounded-xl border p-4 transition ${
                    isSelected
                      ? "border-teal-500/60 bg-slate-900/95 ring-1 ring-teal-500/30"
                      : "border-slate-800/90 bg-slate-900/50 hover:border-slate-700"
                  }`}
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${meta.colorClass}`}
                    >
                      <Icon className="h-3 w-3" />
                      {meta.label}
                    </span>
                    <span className="font-mono text-[11px] text-slate-400">{item.label}</span>
                  </div>

                  <h3 className="mb-1.5 text-sm font-medium text-slate-100">{item.title}</h3>

                  <p className="whitespace-pre-wrap rounded-lg border border-slate-800/80 bg-[#080c12] p-3 text-xs leading-relaxed text-slate-300">
                    {item.snippet}
                  </p>

                  <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                    <div className="flex items-center gap-3 font-mono">
                      {item.page != null && <span>Page {item.page}</span>}
                      {item.score != null && <span>Relevance {item.score.toFixed(3)}</span>}
                    </div>
                    {item.url && (
                      <a
                        href={item.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        onClick={(e) => e.stopPropagation()}
                        className="inline-flex items-center gap-1 text-sky-400 hover:text-sky-300 hover:underline"
                      >
                        Open source
                        <ExternalLink className="h-3 w-3" />
                      </a>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
};
