// Thin client for the HR Policy Assistant API.

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");

export type Status = "answered" | "partial" | "conflicting" | "no_evidence" | "clarify";

export interface Citation {
  n: number;
  chunk_id: string;
  document_id: string;
  title: string;
  version: number;
  page: number;
  page_end: number;
  section: string;
  snippet: string;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  message_id?: string | null;
  status?: Status | null;
  citations?: Citation[];
  disclaimer?: string | null;
  hr_contact?: string | null;
  pending?: boolean;
  stage?: string;
  error?: string;
}

export interface Thread {
  id: string;
  title: string;
  created_at: string;
  last_active_at: string;
}

export interface Me {
  user_id: string;
  roles: string[];
}

export interface CitationDetail {
  chunk_id: string;
  document_id: string;
  title: string;
  version: number;
  page_start: number;
  page_end: number;
  section: string;
  text: string;
  is_current: boolean;
}

export interface DocumentVersion {
  id: string;
  version_no: number;
  filename: string;
  status: string;
  is_current: boolean;
  effective_from: string | null;
  page_count: number | null;
  chunk_count: number;
  uploaded_by: string | null;
  created_at: string;
  last_error: string | null;
}

export interface PolicyDocument {
  id: string;
  title: string;
  category: string;
  current_version: number | null;
  status: string;
  versions: DocumentVersion[];
}

const TOKEN_KEY = "hr-assistant-credential";

export function getCredential(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setCredential(value: string | null) {
  try {
    if (value) localStorage.setItem(TOKEN_KEY, value);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage unavailable */
  }
}

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public requestId?: string) {
    super(message);
  }
}

function headers(extra: Record<string, string> = {}): Record<string, string> {
  const cred = getCredential();
  const h: Record<string, string> = { ...extra };
  if (cred) h["Authorization"] = `Bearer ${cred}`;
  return h;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: headers((init.headers as Record<string, string>) || {}),
  });
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const err = body?.error;
    throw new ApiError(res.status, err?.code || "ERROR", err?.message || res.statusText, body?.request_id);
  }
  return body as T;
}

export const api = {
  me: () => request<Me>("/v1/me"),
  threads: () => request<Thread[]>("/v1/threads"),
  messages: (id: string) => request<ChatMessage[]>(`/v1/threads/${encodeURIComponent(id)}/messages`),
  renameThread: (id: string, title: string) =>
    request<Thread>(`/v1/threads/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    }),
  deleteThread: (id: string) => request<void>(`/v1/threads/${encodeURIComponent(id)}`, { method: "DELETE" }),
  feedback: (messageId: string, rating: 1 | -1, reason?: string, comment?: string) =>
    request<void>(`/v1/messages/${messageId}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rating, reason, comment }),
    }),
  citation: (chunkId: string) => request<CitationDetail>(`/v1/citations/${chunkId}`),
  documents: () => request<PolicyDocument[]>("/v1/documents"),
  upload: (form: FormData, documentId?: string) =>
    request<{ document_id: string; job_id: string; status: string; duplicate: boolean }>(
      documentId ? `/v1/documents/${documentId}/versions` : "/v1/documents",
      { method: "POST", body: form },
    ),
  retire: (id: string) => request<void>(`/v1/documents/${id}`, { method: "DELETE" }),
  retryJob: (jobId: string) => request<unknown>(`/v1/jobs/${jobId}/retry`, { method: "POST" }),
  reviewFeedback: () => request<ReviewItem[]>("/v1/review/feedback?rating=-1"),
  reviewStats: () => request<ReviewStats>("/v1/review/stats"),
  evalRuns: () => request<EvalRunRow[]>("/v1/review/eval-runs"),
};

export async function fileUrl(documentId: string, page?: number): Promise<string> {
  // Fetch with auth, then open as a blob URL so credentials never go into the URL.
  const res = await fetch(`${API_URL}/v1/documents/${documentId}/file`, { headers: headers() });
  if (!res.ok) throw new ApiError(res.status, "NOT_FOUND", "file not available");
  const blob = await res.blob();
  return URL.createObjectURL(blob) + (page ? `#page=${page}` : "");
}

export interface ReviewItem {
  feedback_id: string;
  rating: number;
  reason: string | null;
  comment: string | null;
  created_at: string;
  message_id: string;
  question: string;
  answer: string;
  status: string;
  citations: Citation[];
  trace_id: string | null;
  model: string | null;
  prompt_version: string | null;
}

export interface ReviewStats {
  answers: number;
  by_status: Record<string, number>;
  abstention_rate: number | null;
  helpful_votes: number;
  unhelpful_votes: number;
  helpful_rate: number | null;
  latency_p95_ms: number | null;
}

export interface EvalRunRow {
  id: string;
  dataset_version: string;
  git_sha: string | null;
  config_hash: string;
  metrics: Record<string, Record<string, unknown>>;
  duration_s: number;
  created_at: string;
}

export type StreamEvent =
  | { event: "thread"; data: { thread_id: string } }
  | { event: "status"; data: { stage: string } }
  | { event: "token"; data: { text: string } }
  | { event: "citations"; data: { citations: Citation[] } }
  | {
      event: "done";
      data: {
        status: Status;
        message_id: string;
        thread_id: string;
        trace_id: string;
        disclaimer: string | null;
        hr_contact: string | null;
      };
    }
  | { event: "error"; data: { code: string; message: string; request_id?: string } };

/** POST /v1/chat/stream and yield parsed Server-Sent Events. */
export async function* streamChat(
  message: string,
  threadId: string | null,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const res = await fetch(`${API_URL}/v1/chat/stream`, {
    method: "POST",
    headers: headers({ "Content-Type": "application/json", Accept: "text/event-stream" }),
    body: JSON.stringify(threadId ? { message, thread_id: threadId } : { message }),
    signal,
  });
  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => null);
    throw new ApiError(res.status, body?.error?.code || "ERROR", body?.error?.message || res.statusText, body?.request_id);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      let event = "message";
      let data = "";
      for (const line of raw.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7).trim();
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) yield { event, data: JSON.parse(data) } as StreamEvent;
    }
  }
}
