import React from "react";
import { CitationItem } from "../types";

interface CitationTextProps {
  text: string;
  citations: CitationItem[];
  onSelectCitation: (citation: CitationItem) => void;
}

const CITATION_TOKEN_RE = /(\[(?:OpenFDA|DrugDB|PubMed:[^\]]+|[^\]\n]{2,90},\s*p\.\s*[^\]]+|[^\]\n]+\.pdf[^\]]*)\])/g;

function resolveCitation(marker: string, citations: CitationItem[]): CitationItem | undefined {
  const exact = citations.find((c) => c.label.toLowerCase() === marker.toLowerCase());
  if (exact) return exact;

  const lower = marker.toLowerCase();
  if (lower.includes("openfda")) {
    return citations.find((c) => c.source_type === "openfda");
  }
  if (lower.includes("drugdb")) {
    return citations.find((c) => c.source_type === "drug_db");
  }
  const pmidMatch = lower.match(/pmid\s*:?\s*(\d+)/);
  if (pmidMatch) {
    return citations.find(
      (c) => c.source_type === "pubmed" && c.label.includes(pmidMatch[1]),
    );
  }
  return citations.find((c) => lower.includes(c.title.split(" ")[0].toLowerCase()));
}

export const CitationText: React.FC<CitationTextProps> = ({
  text,
  citations,
  onSelectCitation,
}) => {
  if (!text) return null;

  const parts = text.split(CITATION_TOKEN_RE);

  return (
    <div className="whitespace-pre-wrap text-[14.5px] leading-relaxed text-slate-200">
      {parts.map((part, idx) => {
        if (idx % 2 === 1) {
          const matched = resolveCitation(part, citations);
          if (matched) {
            return (
              <button
                key={`${idx}-${part}`}
                type="button"
                onClick={() => onSelectCitation(matched)}
                title={`Inspect evidence: ${matched.title}`}
                className="mx-0.5 inline-flex items-center rounded-md border border-teal-500/35 bg-teal-500/10 px-1.5 py-0.5 font-mono text-[11px] font-medium text-teal-300 transition hover:border-teal-400/60 hover:bg-teal-500/20 focus:outline-none focus:ring-2 focus:ring-teal-400/50"
              >
                {part}
              </button>
            );
          }
          return (
            <span
              key={`${idx}-${part}`}
              className="mx-0.5 inline-flex items-center rounded-md border border-slate-700 bg-slate-800/80 px-1.5 py-0.5 font-mono text-[11px] text-slate-300"
            >
              {part}
            </span>
          );
        }
        return <React.Fragment key={idx}>{part}</React.Fragment>;
      })}
    </div>
  );
};
