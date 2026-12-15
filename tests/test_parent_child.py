from __future__ import annotations

from datetime import date

import pytest
from sqlalchemy import delete, func, select

from conftest import SAMPLES, TMP
from helpers import make_pdf
from hr_assistant.agent.service import AssistantService
from hr_assistant.core.db import ChildChunk, Chunk, bump_corpus_version, session_scope
from hr_assistant.core.settings import RetrievalConfig, RunConfig, get_settings
from hr_assistant.core.tokens import count_tokens
from hr_assistant.eval.metrics import hit_at_k
from hr_assistant.eval.runner import evaluate, load_jsonl, relevant_chunks
from hr_assistant.ingestion.chunk import chunk_document, split_children
from hr_assistant.ingestion.parse import parse_pdf
from hr_assistant.ingestion.pipeline import index_children, ingest_file, retire_document
from hr_assistant.retrieval.corpus import corpus_cache
from hr_assistant.retrieval.retriever import Filters, HybridRetriever

PARENT_CHILD = RetrievalConfig(rerank=False, parent_child=True)
CHILD_TOKENS = 40  # the sample sections are short, so use small passages to get real splits


def _clear_children() -> None:
    with session_scope() as s:
        s.execute(delete(ChildChunk))
        bump_corpus_version(s)


@pytest.fixture()
def children():
    report = index_children(CHILD_TOKENS)
    yield report
    _clear_children()


# --------------------------------------------------------------------------- splitting


def test_small_chunk_is_its_own_child():
    assert split_children("One short clause.", 120) == ["One short clause."]


def test_children_cover_the_parent_and_respect_the_size():
    for draft in chunk_document(parse_pdf(SAMPLES / "leave-policy.pdf")):
        if "|" in draft.text:
            continue
        pieces = split_children(draft.text, CHILD_TOKENS)
        assert " ".join(" ".join(pieces).split()) == " ".join(draft.text.split())
        # a single sentence longer than the limit stays whole
        assert all(count_tokens(p) <= CHILD_TOKENS or p.count(". ") == 0 for p in pieces)


def test_table_children_repeat_the_header_and_keep_every_row():
    header = "| City tier | Hotel limit |\n| --- | --- |"
    rows = [f"| Tier {i} | Rs {i},500 per night |" for i in range(1, 13)]
    pieces = split_children("Limits by city\n" + "\n".join([header, *rows]), 60)
    assert pieces[0] == "Limits by city"
    tables = pieces[1:]
    assert len(tables) > 1
    assert all(t.startswith(header) for t in tables)
    assert [line for t in tables for line in t.split("\n")[2:]] == rows


# --------------------------------------------------------------------------- indexing


def test_index_children_covers_every_chunk_and_is_repeatable(children):
    assert children["child_chunks"] > children["chunks"] > 0
    assert index_children(CHILD_TOKENS) == children
    with session_scope() as s:
        assert s.scalar(select(func.count()).select_from(ChildChunk)) == children["child_chunks"]
    snap = corpus_cache.get()
    assert snap.children is not None and snap.children.uncovered == []


def test_ingestion_builds_children_and_retiring_removes_them(monkeypatch):
    cfg_path = TMP / "parent_child.yaml"
    cfg_path.write_text(
        f"extends: {get_settings().run_config_path}\n"
        "retrieval:\n  parent_child: true\nchunking:\n  child_tokens: 30\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(get_settings(), "run_config_path", str(cfg_path))
    pdf = make_pdf(
        TMP / "gym.pdf",
        "Gym Policy",
        [
            (
                "1. Gym Membership",
                [
                    "Employees may claim a wellness allowance for any registered gym near the office. "
                    "Claims are submitted every quarter through the expenses portal with a receipt.",
                    "Swimming lessons are reimbursed up to Rs 7,250 per year for each employee. "
                    "The allowance cannot be transferred to a colleague or carried to another year.",
                ],
            )
        ],
    )
    reg, report = ingest_file(
        pdf, document_id="gym-policy", category="other", effective_from=date(2026, 1, 1)
    )
    try:
        assert "error" not in report
        assert report["child_chunks"] > report["chunks"]
        hits = HybridRetriever(PARENT_CHILD).search("swimming lessons reimbursed", apply_threshold=False)
        top = hits[0]
        assert top.document_id == "gym-policy"
        # the passage matched, the whole section came back
        assert "7,250" in top.text and "expenses portal" in top.text
    finally:
        retire_document("gym-policy")
    with session_scope() as s:
        assert s.scalar(select(func.count()).select_from(ChildChunk)) == 0


# --------------------------------------------------------------------------- retrieval


def test_results_are_distinct_parent_chunks(children):
    hits = HybridRetriever(PARENT_CHILD).search("annual leave carry forward", apply_threshold=False)
    ids = [h.chunk_id for h in hits]
    assert hits[0].document_id == "leave-policy"
    assert len(ids) == len(set(ids))
    with session_scope() as s:
        stored = dict(s.execute(select(Chunk.id, Chunk.text).where(Chunk.id.in_(ids))).all())
    assert all(stored[h.chunk_id] == h.text for h in hits)


def test_filters_apply_to_children(children):
    hits = HybridRetriever(PARENT_CHILD).search(
        "how many days", Filters(categories=["travel"]), apply_threshold=False
    )
    assert hits and all(h.category == "travel" for h in hits)


def test_chunks_without_children_stay_searchable(children):
    with session_scope() as s:
        ids = select(Chunk.id).where(Chunk.document_id == "gratuity-policy")
        s.execute(delete(ChildChunk).where(ChildChunk.chunk_id.in_(ids)))
        bump_corpus_version(s)
    assert corpus_cache.get().children.uncovered
    for cfg in (PARENT_CHILD, PARENT_CHILD.model_copy(update={"use_bm25": False})):
        hits = HybridRetriever(cfg).search("gratuity calculation formula", apply_threshold=False)
        assert hits[0].document_id == "gratuity-policy"


def test_falls_back_to_chunks_when_no_children_are_indexed():
    q = "gratuity calculation formula"
    on, off = HybridRetriever(PARENT_CHILD), HybridRetriever(RetrievalConfig(rerank=False))
    got = [h.chunk_id for h in on.search(q, apply_threshold=False)]
    assert got == [h.chunk_id for h in off.search(q, apply_threshold=False)]
    assert on.last_debug["parent_child"] is False


def test_off_by_default_even_when_children_exist(children):
    assert RunConfig().retrieval.parent_child is False
    r = HybridRetriever(RetrievalConfig(rerank=False))
    assert r.search("gratuity", apply_threshold=False)
    assert r.last_debug["parent_child"] is False


def test_retrieval_quality_on_the_golden_set(children):
    items = [i for i in load_jsonl("golden/v1.jsonl") if not i.get("abstain")]
    r = HybridRetriever(PARENT_CHILD)
    hits = [
        hit_at_k(
            [c.chunk_id for c in r.search(i["question"], apply_threshold=False, final_k=5)],
            relevant_chunks(i),
            5,
        )
        for i in items
    ]
    assert r.last_debug["parent_child"] is True
    assert sum(hits) / len(items) >= 0.85


def test_agent_and_eval_run_with_parent_child(children):
    cfg = RunConfig.from_yaml("configs/parent_child.yaml")
    assert cfg.retrieval.parent_child
    cfg.retrieval.rerank = False
    turn = AssistantService(cfg).ask(
        "alice", "How many days of annual leave does a full-time employee get each year?"
    )
    assert "18" in turn.answer and turn.citations
    result = evaluate("golden/v1.jsonl", cfg, out_root=str(TMP / "reports-pc"), answers=False, limit=12)
    assert result.metrics["retrieval"]["hit@5"] >= 0.8
