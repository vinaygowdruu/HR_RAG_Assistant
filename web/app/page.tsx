"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import CitationPanel from "@/components/CitationPanel";
import Message from "@/components/Message";
import { SignIn, useSession } from "@/components/session";
import { api, ApiError, ChatMessage, Citation, streamChat, Thread } from "@/lib/api";

const STARTERS = [
  "How many days of annual leave do I get?",
  "How is gratuity calculated?",
  "Can I add my parents to the health insurance?",
  "What is the per diem for business travel?",
  "How many days a week can I work from home?",
  "What happens in the full and final settlement?",
];

export default function ChatPage() {
  const { me, loading } = useSession();
  if (loading) return <div className="center muted">Loading…</div>;
  if (!me) return <SignIn />;
  return <Chat />;
}

function groupByDay(threads: Thread[]) {
  const groups: Record<string, Thread[]> = {};
  const today = new Date().toDateString();
  const yesterday = new Date(Date.now() - 864e5).toDateString();
  for (const t of threads) {
    const d = new Date(t.last_active_at).toDateString();
    const key = d === today ? "Today" : d === yesterday ? "Yesterday" : "Earlier";
    (groups[key] ||= []).push(t);
  }
  return groups;
}

function Chat() {
  const [threads, setThreads] = useState<Thread[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [citation, setCitation] = useState<Citation | null>(null);
  const [error, setError] = useState<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);

  const loadThreads = useCallback(() => {
    api.threads().then(setThreads).catch(() => undefined);
  }, []);

  useEffect(() => {
    loadThreads();
  }, [loadThreads]);
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const openThread = async (id: string) => {
    abort.current?.abort();
    setThreadId(id);
    setCitation(null);
    setError(null);
    try {
      setMessages(await api.messages(id));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load the conversation");
    }
  };

  const newThread = () => {
    abort.current?.abort();
    setThreadId(null);
    setMessages([]);
    setCitation(null);
    setError(null);
  };

  const removeThread = async (id: string) => {
    if (!confirm("Delete this conversation? This cannot be undone.")) return;
    await api.deleteThread(id).catch(() => undefined);
    if (id === threadId) newThread();
    loadThreads();
  };

  const updateLast = (patch: Partial<ChatMessage> | ((m: ChatMessage) => Partial<ChatMessage>)) =>
    setMessages((prev) => {
      const next = [...prev];
      const last = next[next.length - 1];
      next[next.length - 1] = { ...last, ...(typeof patch === "function" ? patch(last) : patch) };
      return next;
    });

  const send = async (text: string) => {
    const question = text.trim();
    if (!question || busy) return;
    setInput("");
    setError(null);
    setBusy(true);
    setMessages((prev) => [
      ...prev,
      { role: "user", content: question },
      { role: "assistant", content: "", pending: true, stage: "thinking" },
    ]);
    const controller = new AbortController();
    abort.current = controller;
    try {
      for await (const ev of streamChat(question, threadId, controller.signal)) {
        if (ev.event === "thread") setThreadId(ev.data.thread_id);
        else if (ev.event === "status") updateLast({ stage: ev.data.stage });
        else if (ev.event === "token") updateLast((m) => ({ content: m.content + ev.data.text }));
        else if (ev.event === "citations") updateLast({ citations: ev.data.citations });
        else if (ev.event === "done")
          updateLast({
            pending: false,
            status: ev.data.status,
            message_id: ev.data.message_id,
            disclaimer: ev.data.disclaimer,
            hr_contact: ev.data.hr_contact,
          });
        else if (ev.event === "error")
          updateLast({ pending: false, status: "no_evidence", error: `Something went wrong (${ev.data.code}). Please try again.` });
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError") {
        const msg =
          e instanceof ApiError && e.status === 429
            ? "You're sending questions too quickly. Please wait a moment."
            : e instanceof ApiError
              ? e.message
              : "Could not reach the assistant.";
        updateLast({ pending: false, error: msg });
      }
    } finally {
      setBusy(false);
      loadThreads();
    }
  };

  const groups = groupByDay(threads);

  return (
    <div className={citation ? "chat-layout with-panel" : "chat-layout"}>
      <aside className="sidebar">
        <button className="primary wide" onClick={newThread}>
          + New conversation
        </button>
        <div className="thread-list">
          {threads.length === 0 && <p className="muted small">No conversations yet.</p>}
          {Object.entries(groups).map(([label, items]) => (
            <div key={label}>
              <div className="group-label">{label}</div>
              {items.map((t) => (
                <div key={t.id} className={t.id === threadId ? "thread-item active" : "thread-item"}>
                  <button className="thread-title" onClick={() => openThread(t.id)} title={t.title}>
                    {t.title}
                  </button>
                  <button className="icon-btn subtle" aria-label="Delete conversation" onClick={() => removeThread(t.id)}>
                    ✕
                  </button>
                </div>
              ))}
            </div>
          ))}
        </div>
      </aside>

      <section className="conversation">
        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <h2>Ask about company HR policy</h2>
              <p className="muted">
                Answers come only from approved policy documents. Every fact links to its source page, and the
                assistant tells you when the policies don&apos;t cover something.
              </p>
              <div className="starters">
                {STARTERS.map((s) => (
                  <button key={s} className="starter" onClick={() => send(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m, i) => (
            <Message key={i} msg={m} onOpenCitation={setCitation} />
          ))}
          {error && <p className="error-text">{error}</p>}
          <div ref={bottom} />
        </div>
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            send(input);
          }}
        >
          <textarea
            value={input}
            maxLength={2000}
            rows={1}
            placeholder="Ask a question about leave, insurance, travel, gratuity…"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send(input);
              }
            }}
          />
          <button className="primary" disabled={busy || !input.trim()}>
            {busy ? "…" : "Send"}
          </button>
        </form>
        <p className="footnote">Informational only. HR makes final decisions on individual cases.</p>
      </section>

      {citation && <CitationPanel citation={citation} onClose={() => setCitation(null)} />}
    </div>
  );
}
