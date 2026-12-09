"use client";

import { useEffect, useState } from "react";
import { SignIn, useSession } from "@/components/session";
import { api, EvalRunRow, ReviewItem, ReviewStats } from "@/lib/api";

export default function ReviewPage() {
  const { me, loading, hasRole } = useSession();
  if (loading) return <div className="center muted">Loading…</div>;
  if (!me) return <SignIn />;
  if (!hasRole("reviewer", "hr_agent")) return <div className="center muted">You need the reviewer role.</div>;
  return <Review showEval={hasRole("reviewer")} />;
}

const pct = (v: number | null | undefined) => (v == null ? "-" : `${Math.round(v * 100)}%`);

function Review({ showEval }: { showEval: boolean }) {
  const [stats, setStats] = useState<ReviewStats | null>(null);
  const [items, setItems] = useState<ReviewItem[]>([]);
  const [runs, setRuns] = useState<EvalRunRow[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.reviewStats().then(setStats).catch((e) => setError(e.message));
    api.reviewFeedback().then(setItems).catch((e) => setError(e.message));
    if (showEval) api.evalRuns().then(setRuns).catch(() => undefined);
  }, [showEval]);

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Answer quality</h1>
          <p className="muted">Live usage, unhelpful answers to review, and offline evaluation runs.</p>
        </div>
      </div>
      {error && <p className="error-text">{error}</p>}

      {stats && (
        <div className="stat-row">
          <Stat label="Answers" value={String(stats.answers)} />
          <Stat label="Abstention rate" value={pct(stats.abstention_rate)} />
          <Stat label="Helpful votes" value={pct(stats.helpful_rate)} sub={`${stats.helpful_votes} up · ${stats.unhelpful_votes} down`} />
          <Stat label="p95 latency" value={stats.latency_p95_ms ? `${(stats.latency_p95_ms / 1000).toFixed(1)} s` : "-"} />
        </div>
      )}

      <h2>Unhelpful answers</h2>
      {items.length === 0 && <p className="muted">No downvoted answers.</p>}
      <div className="review-list">
        {items.map((it) => (
          <div key={it.feedback_id} className="review-card">
            <div className="review-meta">
              <span className="status-pill s-failed">{it.reason || "unhelpful"}</span>
              <span className="muted small">{new Date(it.created_at).toLocaleString()}</span>
              <span className="muted small">status: {it.status}</span>
              {it.trace_id && <span className="muted small mono">trace {it.trace_id.slice(0, 8)}</span>}
            </div>
            <div className="strong">{it.question}</div>
            <p className="review-answer">{it.answer}</p>
            {it.comment && <p className="muted">“{it.comment}”</p>}
            <div className="muted small">
              {it.citations.map((c) => `${c.title} p.${c.page}`).join(" · ") || "no citations"}
            </div>
          </div>
        ))}
      </div>

      {showEval && (
        <>
          <h2>Evaluation runs</h2>
          <table className="data-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Dataset</th>
                <th>Config</th>
                <th>Recall@5</th>
                <th>MRR@10</th>
                <th>Fact recall</th>
                <th>Citation acc.</th>
                <th>Correct abstention</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const ret = (r.metrics.retrieval || {}) as Record<string, number>;
                const ans = (r.metrics.answer || {}) as Record<string, number>;
                return (
                  <tr key={r.id}>
                    <td className="mono small">{new Date(r.created_at).toLocaleString()}</td>
                    <td>{r.dataset_version}</td>
                    <td className="mono small">{r.config_hash}</td>
                    <td>{pct(ret["recall@5"])}</td>
                    <td>{ret["mrr@10"]?.toFixed?.(2) ?? "-"}</td>
                    <td>{pct(ans.fact_recall)}</td>
                    <td>{pct(ans.citation_accuracy)}</td>
                    <td>{pct(ans.correct_abstention)}</td>
                  </tr>
                );
              })}
              {runs.length === 0 && (
                <tr>
                  <td colSpan={8} className="muted">
                    No runs yet. Run <span className="mono">hr-assistant eval run</span>.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </>
      )}
    </div>
  );
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="stat">
      <div className="muted small">{label}</div>
      <div className="stat-value">{value}</div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  );
}
