"""LangGraph agent: an explicit state graph with bounded corrective loops.

    screen -> condense -> retrieve -> [grade] -> generate -> check -> finalize
                              ^          |                     |
                              +- rewrite (max 1)        revise (max 1)
                                         |-> clarify          |-> finalize (partial)
                                         +-> abstain

``check`` always runs the rule-based marker / number checks; with ``agent.support_check`` on it also
asks the grader model whether each sentence is supported by its sources (Self-RAG style).

Every loop has a hard cap, and a request-level time budget skips optional loops when it runs out.
"""

from __future__ import annotations

import time
from functools import lru_cache
from importlib import resources
from typing import Annotated, Any, Literal, TypedDict

import yaml
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from ..core.logging import get_logger
from ..core.providers import get_llm
from ..core.schemas import AnswerDraft, EvidenceGrade
from ..core.settings import RunConfig, get_settings
from ..retrieval.multi_query import expand_query
from ..retrieval.retriever import Filters, HybridRetriever
from .safety import (
    NO_EVIDENCE_REPLY,
    PERSONAL_DATA_REPLY,
    check_answer,
    drop_sentences,
    is_sensitive,
    screen_input,
)
from .support import verify_support

log = get_logger(__name__)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]  # thread history (checkpointed)
    question: str
    filters: dict | None  # per-turn retrieval filters: {"categories": [...], "document_ids": [...]}
    standalone_q: str
    search_queries: list[str]
    chunks: list[dict]
    grade: Literal["relevant", "irrelevant", "ambiguous"] | None
    clarifying_question: str | None
    draft: dict | None
    unsupported: list[str]
    support: dict | None  # summary of the last model support check
    rewrites: int
    revisions: int
    flags: dict
    usage: dict
    started_at: float
    result: dict


@lru_cache(maxsize=4)
def load_prompts(version: str = "v1") -> dict:
    text = (
        resources.files("hr_assistant.agent.prompts").joinpath(f"{version}.yaml").read_text(encoding="utf-8")
    )
    return yaml.safe_load(text)


def _format_sources(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        pages = (
            str(c["page_start"]) if c["page_start"] == c["page_end"] else f"{c['page_start']}-{c['page_end']}"
        )
        eff = f' effective="{c["effective_from"]}"' if c.get("effective_from") else ""
        parts.append(
            f'<source n="{i}" doc="{c["doc_title"]} v{c["version_no"]}" page="{pages}" '
            f'section="{c["section_path"]}"{eff}>\n{c["text"]}\n</source>'
        )
    return "<policy_context>\n" + "\n".join(parts) + "\n</policy_context>"


def _history_text(messages: list[BaseMessage], turns: int) -> tuple[str, list[str]]:
    recent = messages[-turns * 2 :] if messages else []
    lines, users = [], []
    for m in recent:
        role = "Employee" if isinstance(m, HumanMessage) else "Assistant"
        content = str(m.content)[:600]
        lines.append(f"{role}: {content}")
        if isinstance(m, HumanMessage):
            users.append(str(m.content))
    return "\n".join(lines), users


def _add_usage(state: AgentState, result) -> dict:
    usage = dict(state.get("usage") or {"tokens_in": 0, "tokens_out": 0, "models": []})
    usage["tokens_in"] = usage.get("tokens_in", 0) + result.tokens_in
    usage["tokens_out"] = usage.get("tokens_out", 0) + result.tokens_out
    if result.model not in usage.get("models", []):
        usage["models"] = [*usage.get("models", []), result.model]
    return usage


def build_graph(config: RunConfig | None = None, retriever: HybridRetriever | None = None, checkpointer=None):
    cfg = config or get_settings().run_config()
    retriever = retriever or HybridRetriever(cfg.retrieval)
    prompts = load_prompts(cfg.prompt_version)
    acfg = cfg.agent

    def out_of_time(state: AgentState) -> bool:
        return time.monotonic() - state.get("started_at", time.monotonic()) > acfg.request_budget_s * 0.7

    # ------------------------------------------------------------------ nodes

    def screen(state: AgentState) -> dict:
        s = screen_input(state["question"])
        return {
            "flags": {"injection": s.injection, "personal_data": s.personal_data},
            "rewrites": 0,
            "revisions": 0,
            "chunks": [],
            "draft": None,
            "grade": None,
            "clarifying_question": None,
            "unsupported": [],
            "support": None,
            "search_queries": [],
            "result": {},
            "usage": {"tokens_in": 0, "tokens_out": 0, "models": []},
            "started_at": time.monotonic(),
        }

    def condense(state: AgentState) -> dict:
        history = state.get("messages") or []
        if not acfg.query_condense or not history:
            return {"standalone_q": state["question"]}
        text, users = _history_text(history, acfg.history_turns)
        user = f"<history>\n{text}\n</history>\n<message>{state['question']}</message>"
        try:
            res = get_llm().text(
                "condense",
                prompts["condense"]["system"],
                user,
                role="grader",
                payload={"question": state["question"], "history_user_turns": users},
            )
            q = res.parsed.strip().strip('"') or state["question"]
            return {"standalone_q": q[:1000], "usage": _add_usage(state, res)}
        except Exception as exc:  # noqa: BLE001 - fall back to the raw question
            log.warning("condense failed: %s", exc)
            return {"standalone_q": state["question"]}

    def retrieve(state: AgentState) -> dict:
        q = state.get("standalone_q") or state["question"]
        rcfg = retriever.config
        update: dict[str, Any] = {}
        extra: list[str] = []
        if rcfg.multi_query and not out_of_time(state):
            extra, res = expand_query(q, rcfg.multi_query_count, prompts["multi_query"]["system"])
            if res is not None:
                update["usage"] = _add_usage(state, res)
        f = state.get("filters") or {}
        filters = Filters(categories=f.get("categories") or None, document_ids=f.get("document_ids") or None)
        chunks = retriever.search(q, filters, extra_queries=extra)
        return {
            "chunks": [c.model_dump(mode="json") for c in chunks],
            "search_queries": [q, *extra],
            **update,
        }

    def grade(state: AgentState) -> dict:
        chunks = state.get("chunks") or []
        if not chunks:
            return {"grade": "irrelevant"}
        q = state.get("standalone_q") or state["question"]
        user = f"<question>{q}</question>\n{_format_sources(chunks)}"
        payload = {
            "question": q,
            "sources": [
                {"n": i, "text": c["text"], "section": c["section_path"]} for i, c in enumerate(chunks, 1)
            ],
        }
        try:
            res = get_llm().structured(
                "grade", prompts["grade"]["system"], user, EvidenceGrade, role="grader", payload=payload
            )
        except Exception as exc:  # noqa: BLE001 - fail open: generation is still checked
            log.warning("grade failed: %s", exc)
            return {"grade": "relevant"}
        g: EvidenceGrade = res.parsed
        update: dict[str, Any] = {
            "grade": g.grade,
            "usage": _add_usage(state, res),
            "clarifying_question": g.clarifying_question,
        }
        if g.grade == "relevant" and g.relevant_sources:
            keep = [chunks[n - 1] for n in g.relevant_sources if 1 <= n <= len(chunks)]
            if keep:
                update["chunks"] = keep
        return update

    def rewrite(state: AgentState) -> dict:
        q = state.get("standalone_q") or state["question"]
        try:
            res = get_llm().text(
                "rewrite",
                prompts["rewrite"]["system"],
                f"<question>{q}</question>",
                role="grader",
                payload={"question": q},
            )
            new_q = res.parsed.strip() or q
            return {
                "standalone_q": new_q[:1000],
                "rewrites": state.get("rewrites", 0) + 1,
                "usage": _add_usage(state, res),
            }
        except Exception as exc:  # noqa: BLE001
            log.warning("rewrite failed: %s", exc)
            return {"rewrites": state.get("rewrites", 0) + 1}

    def generate(state: AgentState) -> dict:
        chunks = state.get("chunks") or []
        q = state.get("standalone_q") or state["question"]
        history, _ = _history_text(state.get("messages") or [], acfg.history_turns)
        system = prompts["generate"]["system"]
        unsupported = state.get("unsupported") or []
        if unsupported:
            system += "\n\n" + prompts["revise"]["note"].format(
                unsupported="\n".join(f"- {u}" for u in unsupported)
            )
        user = (
            f"{_format_sources(chunks)}\n<history>\n{history}\n</history>\n"
            f"<question>{state['question']}</question>\n"
            + (f"<standalone_question>{q}</standalone_question>" if q != state["question"] else "")
        )
        payload = {
            "question": q,
            "unsupported_sentences": unsupported,
            "sources": [
                {"n": i, "text": c["text"], "section": c["section_path"]} for i, c in enumerate(chunks, 1)
            ],
        }
        res = get_llm().structured("generate", system, user, AnswerDraft, role="answer", payload=payload)
        draft: AnswerDraft = res.parsed
        return {"draft": draft.model_dump(), "usage": _add_usage(state, res)}

    def check(state: AgentState) -> dict:
        draft = state.get("draft") or {}
        chunks = state.get("chunks") or []
        sources = {i: c["text"] for i, c in enumerate(chunks, start=1)}
        result = check_answer(
            draft.get("answer", ""),
            draft.get("status", "no_evidence"),
            draft.get("used_sources", []),
            sources,
        )
        new_draft = {
            **draft,
            "answer": result.answer,
            "status": result.status,
            "used_sources": result.used_sources,
        }
        unsupported = list(result.unsupported_sentences)
        update: dict[str, Any] = {}
        if acfg.support_check and result.status != "no_evidence" and result.answer and not out_of_time(state):
            support = verify_support(
                result.answer,
                sources,
                prompts["support_check"]["system"],
                context=_format_sources(chunks),
                max_sentences=acfg.support_check_max_sentences,
            )
            if support.result is not None:
                update["usage"] = _add_usage(state, support.result)
            # the rule-based check may already have flagged the same sentence
            unsupported += [s for s in support.unsupported if not any(s in u or u in s for u in unsupported)]
            update["support"] = support.summary()
        return {"draft": new_draft, "unsupported": unsupported, **update}

    def revise(state: AgentState) -> dict:
        return {"revisions": state.get("revisions", 0) + 1}

    def finalize(state: AgentState) -> dict:
        settings = get_settings()
        flags = state.get("flags") or {}
        chunks = state.get("chunks") or []
        draft = state.get("draft") or {}
        status, answer, citations = "no_evidence", NO_EVIDENCE_REPLY, []

        if flags.get("personal_data"):
            status, answer = "no_evidence", PERSONAL_DATA_REPLY
        elif state.get("grade") == "ambiguous" and state.get("clarifying_question"):
            status, answer = "clarify", state["clarifying_question"]
        elif draft and draft.get("status") != "no_evidence" and draft.get("answer"):
            status, answer = draft["status"], draft["answer"]
            leftover = state.get("unsupported") or []
            if leftover:  # revision budget spent: drop what is still unsupported
                answer = drop_sentences(answer, leftover)
                status = "partial" if answer else "no_evidence"
                if not answer:
                    answer = NO_EVIDENCE_REPLY
            if status != "no_evidence":
                for n in draft.get("used_sources", []):
                    if 1 <= n <= len(chunks):
                        c = chunks[n - 1]
                        citations.append(
                            {
                                "n": n,
                                "chunk_id": c["chunk_id"],
                                "document_id": c["document_id"],
                                "title": c["doc_title"],
                                "version": c["version_no"],
                                "page": c["page_start"],
                                "page_end": c["page_end"],
                                "section": c["section_path"],
                                "snippet": c["text"][:280] + ("..." if len(c["text"]) > 280 else ""),
                            }
                        )
                if draft.get("unanswered_parts") and status == "partial":
                    answer += (
                        "\n\nNot covered by the policy documents: "
                        + "; ".join(draft["unanswered_parts"])
                        + "."
                    )

        categories = {c["category"] for c in chunks}
        result = {
            "status": status,
            "answer": answer,
            "citations": citations,
            "disclaimer": settings.disclaimer
            if status not in ("no_evidence", "clarify") and is_sensitive(state["question"], categories)
            else None,
            "hr_contact": settings.hr_contact if status in ("no_evidence", "partial") else None,
            "chunk_ids": [c["chunk_id"] for c in chunks],
            "standalone_q": state.get("standalone_q"),
            "search_queries": state.get("search_queries") or [],
            "filters": state.get("filters"),
            "flags": flags,
            "grade": state.get("grade"),
            "rewrites": state.get("rewrites", 0),
            "revisions": state.get("revisions", 0),
            "support": state.get("support"),
            "usage": state.get("usage") or {},
        }
        return {
            "result": result,
            "messages": [HumanMessage(content=state["question"]), AIMessage(content=answer)],
        }

    # ------------------------------------------------------------------ routing

    def after_screen(state: AgentState) -> str:
        return "finalize" if (state.get("flags") or {}).get("personal_data") else "condense"

    def after_retrieve(state: AgentState) -> str:
        if acfg.corrective:
            return "grade"
        return "generate" if state.get("chunks") else "finalize"

    def after_grade(state: AgentState) -> str:
        g = state.get("grade")
        if g == "relevant":
            return "generate"
        if g == "ambiguous" and state.get("clarifying_question"):
            return "finalize"
        if state.get("rewrites", 0) < acfg.max_rewrites and not out_of_time(state):
            return "rewrite"
        if g == "ambiguous" and state.get("chunks"):
            return "generate"
        return "finalize"

    def after_check(state: AgentState) -> str:
        draft = state.get("draft") or {}
        if draft.get("status") == "no_evidence":
            return "finalize"
        if (
            state.get("unsupported")
            and state.get("revisions", 0) < acfg.max_revisions
            and not out_of_time(state)
        ):
            return "revise"
        return "finalize"

    g = StateGraph(AgentState)
    for name, fn in [
        ("screen", screen),
        ("condense", condense),
        ("retrieve", retrieve),
        ("grade", grade),
        ("rewrite", rewrite),
        ("generate", generate),
        ("check", check),
        ("revise", revise),
        ("finalize", finalize),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "screen")
    g.add_conditional_edges("screen", after_screen, {"condense": "condense", "finalize": "finalize"})
    g.add_edge("condense", "retrieve")
    g.add_conditional_edges(
        "retrieve", after_retrieve, {"grade": "grade", "generate": "generate", "finalize": "finalize"}
    )
    g.add_conditional_edges(
        "grade", after_grade, {"generate": "generate", "rewrite": "rewrite", "finalize": "finalize"}
    )
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "check")
    g.add_conditional_edges("check", after_check, {"revise": "revise", "finalize": "finalize"})
    g.add_edge("revise", "generate")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
