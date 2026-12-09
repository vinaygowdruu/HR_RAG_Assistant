"use client";

import { useCallback, useEffect, useState } from "react";
import { SignIn, useSession } from "@/components/session";
import { api, PolicyDocument } from "@/lib/api";

const CATEGORIES = ["leave", "gratuity", "insurance", "travel", "wfh", "settlement", "conduct", "other"];

export default function AdminPage() {
  const { me, loading, hasRole } = useSession();
  if (loading) return <div className="center muted">Loading…</div>;
  if (!me) return <SignIn />;
  if (!hasRole("doc_admin", "hr_agent", "reviewer"))
    return <div className="center muted">You need the document admin role to view this page.</div>;
  return <Documents canEdit={hasRole("doc_admin")} />;
}

function Documents({ canEdit }: { canEdit: boolean }) {
  const [docs, setDocs] = useState<PolicyDocument[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [replaceFor, setReplaceFor] = useState<PolicyDocument | null>(null);

  const load = useCallback(() => {
    api.documents().then(setDocs).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
    const timer = setInterval(load, 4000); // refresh ingestion status
    return () => clearInterval(timer);
  }, [load]);

  const retire = async (d: PolicyDocument) => {
    if (!confirm(`Retire "${d.title}"? It will stop appearing in answers immediately.`)) return;
    await api.retire(d.id).catch((e) => setError(e.message));
    load();
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Policy documents</h1>
          <p className="muted">Only the current version of each document is used to answer questions.</p>
        </div>
      </div>
      {error && <p className="error-text">{error}</p>}
      {message && <p className="notice">{message}</p>}

      {canEdit && (
        <UploadForm
          replaceFor={replaceFor}
          onCancel={() => setReplaceFor(null)}
          onDone={(m) => {
            setMessage(m);
            setReplaceFor(null);
            load();
          }}
          onError={setError}
        />
      )}

      <table className="data-table">
        <thead>
          <tr>
            <th>Document</th>
            <th>Category</th>
            <th>Version</th>
            <th>Effective from</th>
            <th>Status</th>
            <th>Chunks</th>
            {canEdit && <th />}
          </tr>
        </thead>
        <tbody>
          {docs.map((d) => {
            const cur = d.versions.find((v) => v.is_current) || d.versions[0];
            return (
              <tr key={d.id}>
                <td>
                  <div className="strong">{d.title}</div>
                  <div className="muted small">{d.id}</div>
                </td>
                <td>{d.category}</td>
                <td>{cur ? `v${cur.version_no}` : "-"}</td>
                <td>{cur?.effective_from || "-"}</td>
                <td>
                  <span className={`status-pill s-${d.status}`}>{d.status}</span>
                  {d.versions[0]?.last_error && <div className="error-text small">{d.versions[0].last_error}</div>}
                </td>
                <td>{cur?.chunk_count ?? 0}</td>
                {canEdit && (
                  <td className="actions">
                    {d.status !== "retired" && (
                      <>
                        <button className="ghost small" onClick={() => setReplaceFor(d)}>
                          New version
                        </button>
                        <button className="ghost small danger" onClick={() => retire(d)}>
                          Retire
                        </button>
                      </>
                    )}
                  </td>
                )}
              </tr>
            );
          })}
          {docs.length === 0 && (
            <tr>
              <td colSpan={7} className="muted">
                No documents yet.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

function UploadForm({
  replaceFor,
  onCancel,
  onDone,
  onError,
}: {
  replaceFor: PolicyDocument | null;
  onCancel: () => void;
  onDone: (msg: string) => void;
  onError: (msg: string) => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [category, setCategory] = useState("leave");
  const [effective, setEffective] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    if (effective) form.append("effective_from", effective);
    if (!replaceFor) {
      form.append("title", title || file.name.replace(/\.pdf$/i, ""));
      form.append("category", category);
    }
    setBusy(true);
    try {
      const res = await api.upload(form, replaceFor?.id);
      onDone(res.duplicate ? "This exact file was already ingested." : "Upload accepted, processing now.");
      setFile(null);
      setTitle("");
      setEffective("");
    } catch (err) {
      onError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <form className="upload-card" onSubmit={submit}>
      <div className="upload-title">
        {replaceFor ? `Upload a new version of "${replaceFor.title}"` : "Add a policy document"}
      </div>
      <div className="upload-grid">
        <input type="file" accept="application/pdf" onChange={(e) => setFile(e.target.files?.[0] || null)} />
        {!replaceFor && (
          <>
            <input placeholder="Title" value={title} onChange={(e) => setTitle(e.target.value)} />
            <select value={category} onChange={(e) => setCategory(e.target.value)}>
              {CATEGORIES.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </>
        )}
        <label className="inline-label">
          Effective from
          <input type="date" value={effective} onChange={(e) => setEffective(e.target.value)} />
        </label>
        <button className="primary" disabled={!file || busy}>
          {busy ? "Uploading…" : "Upload"}
        </button>
        {replaceFor && (
          <button type="button" className="ghost" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
    </form>
  );
}
