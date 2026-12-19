"""Assistant service: runs one chat turn through the graph, owns threads and the message log."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass

from sqlalchemy import select

from ..core.db import DocumentVersion, MessageLog, Thread, session_scope, utcnow
from ..core.logging import get_logger, log_event
from ..core.pii import redact
from ..core.settings import RunConfig, get_settings
from ..retrieval.retriever import HybridRetriever
from .checkpoint import make_checkpointer
from .graph import build_graph

log = get_logger(__name__)

_STATUS_FOR_NODE = {
    "condense": "understanding",
    "retrieve": "retrieving",
    "grade": "checking evidence",
    "rewrite": "refining search",
    "generate": "generating",
    "check": "verifying citations",
    "revise": "revising",
}


class ThreadAccessError(PermissionError):
    pass


@dataclass
class TurnResult:
    thread_id: str
    message_id: str
    status: str
    answer: str
    citations: list[dict]
    disclaimer: str | None
    hr_contact: str | None
    trace_id: str
    debug: dict


def user_prefix(user_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", user_id)[:64] or "user"


def new_thread_id(user_id: str) -> str:
    return f"{user_prefix(user_id)}:{uuid.uuid4().hex}"


class AssistantService:
    def __init__(
        self, config: RunConfig | None = None, checkpoint_url: str | None = None, persist: bool = True
    ):
        settings = get_settings()
        self.persist = persist  # False = no thread / message-log rows (used by the eval runner)
        self.config = config or settings.run_config()
        self.checkpointer = make_checkpointer(checkpoint_url or settings.checkpoint_url)
        self.retriever = HybridRetriever(self.config.retrieval)
        self.graph = build_graph(self.config, self.retriever, self.checkpointer)

    # ------------------------------------------------------------------ threads

    def resolve_thread(self, user_id: str, thread_id: str | None, first_message: str) -> str:
        if not self.persist:
            return thread_id or new_thread_id(user_id)
        with session_scope() as s:
            if thread_id:
                thread = s.get(Thread, thread_id)
                if thread is None:
                    if not thread_id.startswith(user_prefix(user_id) + ":"):
                        raise ThreadAccessError("thread does not belong to the caller")
                    s.add(Thread(id=thread_id, user_id=user_id, title=first_message[:60]))
                elif thread.user_id != user_id:
                    raise ThreadAccessError("thread does not belong to the caller")
                else:
                    thread.last_active_at = utcnow()
                return thread_id
            tid = new_thread_id(user_id)
            s.add(Thread(id=tid, user_id=user_id, title=first_message[:60]))
            return tid

    def assert_owner(self, user_id: str, thread_id: str) -> Thread:
        with session_scope() as s:
            thread = s.get(Thread, thread_id)
            if thread is None or thread.user_id != user_id:
                raise ThreadAccessError("thread not found")
            return thread

    def history(self, user_id: str, thread_id: str) -> list[dict]:
        self.assert_owner(user_id, thread_id)
        state = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        messages = (state.values or {}).get("messages", []) if state else []
        with session_scope() as s:
            logs = list(
                s.scalars(
                    select(MessageLog)
                    .where(MessageLog.thread_id == thread_id)
                    .order_by(MessageLog.created_at)
                )
            )
            log_rows = [(m.id, m.status, m.citations, m.disclaimer, m.hr_contact) for m in logs]
        out, ai_index = [], 0
        for m in messages:
            if m.type == "human":
                out.append({"role": "user", "content": str(m.content)})
            else:
                empty = (None, None, [], None, None)
                mid, status, cites, disclaimer, hr_contact = (
                    log_rows[ai_index] if ai_index < len(log_rows) else empty
                )
                out.append(
                    {
                        "role": "assistant",
                        "content": str(m.content),
                        "message_id": mid,
                        "status": status,
                        "citations": cites,
                        "disclaimer": disclaimer,
                        "hr_contact": hr_contact,
                    }
                )
                ai_index += 1
        return out

    def delete_thread(self, user_id: str, thread_id: str) -> None:
        self.assert_owner(user_id, thread_id)
        if hasattr(self.checkpointer, "delete_thread"):
            self.checkpointer.delete_thread(thread_id)
        with session_scope() as s:
            thread = s.get(Thread, thread_id)
            if thread is not None:
                s.delete(thread)

    # ------------------------------------------------------------------ turns

    def _config(self, thread_id: str, run_id: uuid.UUID, user_id: str) -> dict:
        return {
            "configurable": {"thread_id": thread_id},
            "run_id": run_id,
            "run_name": "hr_assistant_turn",
            "recursion_limit": self.config.agent.recursion_limit,
            "tags": [f"prompt:{self.config.prompt_version}", f"config:{self.config.config_hash()}"],
            "metadata": {"user_prefix": user_prefix(user_id)},
        }

    def _record(
        self, user_id: str, thread_id: str, question: str, result: dict, trace_id: str, latency_ms: int
    ) -> str:
        usage = result.get("usage") or {}
        if not self.persist:
            return ""
        with session_scope() as s:
            row = MessageLog(
                thread_id=thread_id,
                user_id=user_id,
                question_redacted=redact(question),
                answer_redacted=redact(result["answer"]),
                status=result["status"],
                citations=result["citations"],
                chunk_ids=result.get("chunk_ids", []),
                trace_id=trace_id,
                model=",".join(usage.get("models", [])) or None,
                prompt_version=self.config.prompt_version,
                config_hash=self.config.config_hash(),
                latency_ms=latency_ms,
                tokens_in=usage.get("tokens_in", 0),
                tokens_out=usage.get("tokens_out", 0),
            )
            s.add(row)
            s.flush()
            thread = s.get(Thread, thread_id)
            if thread is not None:
                thread.last_active_at = utcnow()
            message_id = row.id
        log_event(
            log,
            "chat turn",
            thread_id=thread_id,
            status=result["status"],
            latency_ms=latency_ms,
            rewrites=result.get("rewrites"),
            revisions=result.get("revisions"),
            support=result.get("support"),
            injection=(result.get("flags") or {}).get("injection"),
            filters=result.get("filters"),
            trace_id=trace_id,
        )
        return message_id

    def _to_turn(self, thread_id: str, message_id: str, trace_id: str, result: dict) -> TurnResult:
        return TurnResult(
            thread_id=thread_id,
            message_id=message_id,
            status=result["status"],
            answer=result["answer"],
            citations=result["citations"],
            disclaimer=result.get("disclaimer"),
            hr_contact=result.get("hr_contact"),
            trace_id=trace_id,
            debug={
                k: result.get(k)
                for k in (
                    "standalone_q",
                    "search_queries",
                    "filters",
                    "grade",
                    "rewrites",
                    "revisions",
                    "support",
                    "chunk_ids",
                    "flags",
                )
            },
        )

    @staticmethod
    def _input(message: str, filters: dict | None) -> dict:
        # always set "filters" so a filter from an earlier turn of the thread never carries over
        active = {k: list(v) for k, v in (filters or {}).items() if v}
        return {"question": message, "filters": active or None}

    def unknown_documents(self, document_ids: list[str]) -> list[str]:
        """Ids that are not a document with a current (searchable) version."""
        if not document_ids:
            return []
        with session_scope() as s:
            known = set(
                s.scalars(
                    select(DocumentVersion.document_id).where(
                        DocumentVersion.document_id.in_(document_ids), DocumentVersion.is_current.is_(True)
                    )
                )
            )
        return [d for d in document_ids if d not in known]

    def ask(
        self, user_id: str, message: str, thread_id: str | None = None, filters: dict | None = None
    ) -> TurnResult:
        """``filters`` restricts retrieval for this turn only: ``{"categories": [...], "document_ids": [...]}``."""
        tid = self.resolve_thread(user_id, thread_id, message)
        run_id = uuid.uuid4()
        start = time.perf_counter()
        state = self.graph.invoke(self._input(message, filters), self._config(tid, run_id, user_id))
        result = state["result"]
        latency = int((time.perf_counter() - start) * 1000)
        mid = self._record(user_id, tid, message, result, str(run_id), latency)
        return self._to_turn(tid, mid, str(run_id), result)

    def ask_stream(
        self, user_id: str, message: str, thread_id: str | None = None, filters: dict | None = None
    ) -> Iterator[tuple[str, dict]]:
        """Yields (event, data). The answer is streamed only after it has passed the output checks."""
        tid = self.resolve_thread(user_id, thread_id, message)
        run_id = uuid.uuid4()
        start = time.perf_counter()
        yield "thread", {"thread_id": tid}
        result: dict | None = None
        for update in self.graph.stream(
            self._input(message, filters), self._config(tid, run_id, user_id), stream_mode="updates"
        ):
            for node, values in update.items():
                if node in _STATUS_FOR_NODE:
                    yield "status", {"stage": _STATUS_FOR_NODE[node]}
                if node == "finalize" and values:
                    result = values.get("result")
        if result is None:
            raise RuntimeError("graph finished without a result")
        latency = int((time.perf_counter() - start) * 1000)
        mid = self._record(user_id, tid, message, result, str(run_id), latency)
        for piece in re.findall(r"\S+\s*", result["answer"]):
            yield "token", {"text": piece}
        yield "citations", {"citations": result["citations"]}
        turn = self._to_turn(tid, mid, str(run_id), result)
        yield (
            "done",
            {
                "status": turn.status,
                "message_id": mid,
                "thread_id": tid,
                "trace_id": turn.trace_id,
                "disclaimer": turn.disclaimer,
                "hr_contact": turn.hr_contact,
            },
        )
