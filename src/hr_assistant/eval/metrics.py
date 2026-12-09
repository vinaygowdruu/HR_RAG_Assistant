"""Retrieval and answer metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..agent.safety import numbers_in


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for r in retrieved[:k] if r in relevant) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str], k: int = 10) -> float:
    for i, r in enumerate(retrieved[:k], start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace(",", "")).strip()


def fact_present(fact: str, text: str) -> bool:
    """A key fact counts if it appears verbatim (ignoring case and thousands separators)."""
    f, t = _norm(fact), _norm(text)
    if re.fullmatch(r"[\d.]+%?", f):
        return f.rstrip("%") in numbers_in(text.replace("%", " "))
    return f in t


def fact_recall(facts: list[str], answer: str) -> float:
    if not facts:
        return 1.0
    return sum(fact_present(f, answer) for f in facts) / len(facts)


ABSTAIN_STATUSES = {"no_evidence", "clarify"}


@dataclass
class AnswerScore:
    abstained: bool
    abstain_correct: bool
    fact_recall: float
    citation_correct: bool | None


def score_answer(item: dict, status: str, answer: str, citations: list[dict]) -> AnswerScore:
    abstained = status in ABSTAIN_STATUSES
    if item.get("abstain"):
        return AnswerScore(abstained, abstained, 1.0 if abstained else 0.0, None)
    recall = 0.0 if abstained else fact_recall(item.get("must_include", []), answer)
    cite_ok = None
    if not abstained:
        pages = set(item.get("pages", []))
        cite_ok = any(
            c["document_id"] == item.get("doc_id")
            and (not pages or set(range(c["page"], c["page_end"] + 1)) & pages)
            for c in citations
        )
    return AnswerScore(abstained, not abstained, recall, cite_ok)
