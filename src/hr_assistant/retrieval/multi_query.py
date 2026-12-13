"""Multi-query expansion: ask a small model for rephrasings of the question.

Each rephrasing is searched alongside the original question and the ranked lists are fused
with RRF (see ``HybridRetriever.search``). This helps when the employee's wording differs from
the policy's ("vacation" vs "annual leave") without replacing the original query.
"""

from __future__ import annotations

import re

from ..core.logging import get_logger
from ..core.providers import ChatLLM, LLMResult, get_llm

log = get_logger(__name__)

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)]|q\d+[:.)])\s*", re.IGNORECASE)


def parse_rephrasings(text: str, original: str, n: int) -> list[str]:
    """One query per line; strip bullets/numbering, drop blanks, duplicates and the original."""
    seen = {_norm(original)}
    out: list[str] = []
    for line in text.splitlines():
        q = _BULLET.sub("", line).strip().strip('"').strip()
        key = _norm(q)
        if not q or key in seen:
            continue
        seen.add(key)
        out.append(q[:500])
        if len(out) >= n:
            break
    return out


def _norm(q: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", q.lower()))


def expand_query(
    question: str, n: int, system: str, llm: ChatLLM | None = None
) -> tuple[list[str], LLMResult | None]:
    """Return up to ``n`` rephrasings. Fails open: on any error the original query is used alone."""
    if n <= 0 or not question.strip():
        return [], None
    try:
        res = (llm or get_llm()).text(
            "multi_query",
            system.format(n=n),
            f"<question>{question}</question>",
            role="grader",
            payload={"question": question, "n": n},
        )
    except Exception as exc:  # noqa: BLE001 - optional step
        log.warning("multi-query expansion failed: %s", exc)
        return [], None
    return parse_rephrasings(str(res.parsed), question, n), res
