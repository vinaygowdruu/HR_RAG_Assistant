"use client";

import { useState } from "react";
import { api, ChatMessage, Citation } from "@/lib/api";
import AnswerText from "./AnswerText";

const STATUS_LABEL: Record<string, string> = {
  partial: "Partly covered by policy",
  conflicting: "Policies disagree",
  no_evidence: "Not found in policy documents",
  clarify: "Needs a detail from you",
};

const REASONS = [
  ["wrong", "Wrong"],
  ["outdated", "Outdated"],
  ["incomplete", "Incomplete"],
  ["unclear", "Unclear"],
] as const;

export default function Message({
  msg,
  onOpenCitation,
}: {
  msg: ChatMessage;
  onOpenCitation: (c: Citation) => void;
}) {
  if (msg.role === "user") {
    return (
      <div className="msg user">
        <div className="bubble">{msg.content}</div>
      </div>
    );
  }
  const cites = msg.citations || [];
  const byN = new Map(cites.map((c) => [c.n, c]));
  const status = msg.status || "answered";
  return (
    <div className={`msg assistant status-${status}`}>
      <div className="bubble">
        {msg.pending && !msg.content && (
          <div className="thinking">
            <span className="dot" />
            <span className="dot" />
            <span className="dot" />
            <span className="stage">{msg.stage || "thinking"}…</span>
          </div>
        )}
        {STATUS_LABEL[status] && !msg.pending && <div className="status-badge">{STATUS_LABEL[status]}</div>}
        {msg.content && (
          <AnswerText
            text={msg.content}
            available={new Set(byN.keys())}
            onCite={(n) => {
              const c = byN.get(n);
              if (c) onOpenCitation(c);
            }}
          />
        )}
        {msg.error && <p className="error-text">{msg.error}</p>}
        {cites.length > 0 && !msg.pending && (
          <div className="sources">
            <div className="sources-label">Sources</div>
            {cites.map((c) => (
              <button key={c.n} className="source-row" onClick={() => onOpenCitation(c)}>
                <span className="cite-chip static">{c.n}</span>
                <span className="source-title">{c.title}</span>
                <span className="muted">
                  v{c.version} · p.{c.page === c.page_end ? c.page : `${c.page}-${c.page_end}`}
                  {c.section ? ` · ${c.section}` : ""}
                </span>
              </button>
            ))}
          </div>
        )}
        {msg.disclaimer && !msg.pending && <p className="disclaimer">{msg.disclaimer}</p>}
        {msg.hr_contact && !msg.pending && <p className="hr-contact">{msg.hr_contact}</p>}
        {msg.message_id && !msg.pending && <Feedback messageId={msg.message_id} />}
      </div>
    </div>
  );
}

function Feedback({ messageId }: { messageId: string }) {
  const [state, setState] = useState<"idle" | "up" | "down-ask" | "down" | "error">("idle");
  const send = async (rating: 1 | -1, reason?: string) => {
    try {
      await api.feedback(messageId, rating, reason);
      setState(rating === 1 ? "up" : "down");
    } catch {
      setState("error");
    }
  };
  if (state === "up" || state === "down") return <div className="feedback muted">Thanks for the feedback.</div>;
  if (state === "down-ask")
    return (
      <div className="feedback">
        <span className="muted">What was wrong?</span>
        {REASONS.map(([value, label]) => (
          <button key={value} className="pill" onClick={() => send(-1, value)}>
            {label}
          </button>
        ))}
      </div>
    );
  return (
    <div className="feedback">
      <button className="icon-btn" aria-label="Helpful" onClick={() => send(1)}>
        👍
      </button>
      <button className="icon-btn" aria-label="Not helpful" onClick={() => setState("down-ask")}>
        👎
      </button>
      {state === "error" && <span className="error-text">Could not save feedback.</span>}
    </div>
  );
}
