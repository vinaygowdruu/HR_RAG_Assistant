"use client";

import { useEffect, useState } from "react";
import { api, Citation, CitationDetail, fileUrl } from "@/lib/api";
import AnswerText from "./AnswerText";

export default function CitationPanel({ citation, onClose }: { citation: Citation; onClose: () => void }) {
  const [detail, setDetail] = useState<CitationDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDetail(null);
    setError(null);
    api
      .citation(citation.chunk_id)
      .then(setDetail)
      .catch((e) => setError(e.message));
  }, [citation.chunk_id]);

  const openPdf = async () => {
    try {
      window.open(await fileUrl(citation.document_id, citation.page), "_blank", "noopener");
    } catch {
      setError("The PDF is not available.");
    }
  };

  return (
    <aside className="citation-panel" aria-label="Source passage">
      <div className="panel-head">
        <div>
          <div className="eyebrow">Source {citation.n}</div>
          <h3>{citation.title}</h3>
          <div className="muted">
            Version {citation.version} · page {citation.page}
            {citation.page_end !== citation.page ? `-${citation.page_end}` : ""}
          </div>
        </div>
        <button className="icon-btn" aria-label="Close" onClick={onClose}>
          ✕
        </button>
      </div>
      {citation.section && <div className="section-path">{citation.section}</div>}
      {error && <p className="error-text">{error}</p>}
      {!detail && !error && <p className="muted">Loading passage…</p>}
      {detail && (
        <>
          {!detail.is_current && <p className="warning">This passage is from a superseded version.</p>}
          <div className="passage">
            <AnswerText text={detail.text} />
          </div>
        </>
      )}
      <button className="secondary" onClick={openPdf}>
        Open PDF at page {citation.page}
      </button>
    </aside>
  );
}
