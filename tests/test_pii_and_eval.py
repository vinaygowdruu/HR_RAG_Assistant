from __future__ import annotations

import json

from conftest import TMP
from hr_assistant.core.pii import redact
from hr_assistant.core.settings import RunConfig
from hr_assistant.eval.metrics import fact_recall, precision_at_k, recall_at_k, reciprocal_rank, score_answer
from hr_assistant.eval.runner import check_gates, compare, evaluate


def test_redaction():
    text = "Mail priya.k@example.com or call +91 98765 43210. PAN ABCDE1234F, Aadhaar 1234 5678 9012."
    out = redact(text)
    for secret in ("priya.k@example.com", "98765 43210", "ABCDE1234F", "1234 5678 9012"):
        assert secret not in out
    assert "<EMAIL>" in out and "<PAN>" in out


def test_ranking_metrics():
    assert precision_at_k(["a", "x", "b"], {"a", "b"}, 2) == 0.5
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, 3) == 1.0
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == 1 / 3


def test_fact_recall_ignores_separators():
    assert fact_recall(["20,00,000", "Form F"], "maximum is Rs 2000000 using form f") == 1.0
    assert fact_recall(["18"], "you get 180 days") == 0.0


def test_score_answer_handles_abstention():
    s = score_answer({"abstain": True}, "no_evidence", "", [])
    assert s.abstain_correct
    s = score_answer(
        {"abstain": False, "must_include": ["10"], "doc_id": "d", "pages": [2]},
        "answered",
        "10 days [1]",
        [{"document_id": "d", "page": 2, "page_end": 2}],
    )
    assert s.fact_recall == 1.0 and s.citation_correct


def test_gates_and_compare(tmp_path):
    gates = check_gates(
        {"answer": {"false_abstention": 0.2, "fact_recall": 0.9}},
        {"answer.false_abstention_max": 0.1, "answer.fact_recall": 0.8},
    )
    assert gates["answer.fact_recall"]["passed"] and not gates["answer.false_abstention_max"]["passed"]
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "summary.json").write_text(json.dumps({"metrics": {"retrieval": {"recall@5": 0.9}}}))
    (b / "summary.json").write_text(json.dumps({"metrics": {"retrieval": {"recall@5": 0.8}}}))
    diffs, ok = compare(a, b)
    assert not ok and diffs[0]["regressed"]


def test_eval_runner_writes_reports():
    cfg = RunConfig.from_yaml("configs/base.yaml")
    cfg.retrieval.rerank = False
    result = evaluate(
        "golden/v1.jsonl",
        cfg,
        out_root=str(TMP / "reports"),
        conversations="golden/conversations_v1.jsonl",
        limit=12,
    )
    for name in ("per_query.csv", "summary.json", "report.md", "conversations.csv"):
        assert (result.out_dir / name).exists()
    assert result.metrics["retrieval"]["hit@5"] >= 0.8
    assert result.metrics["meta"]["config_hash"] == cfg.config_hash()
