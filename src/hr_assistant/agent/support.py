"""Self-RAG style support check: a model pass that verifies each answer sentence against its sources.

The rule-based check in ``safety.py`` only catches invented numbers and citation markers. This
pass asks the grader model whether every sentence is actually backed by the passages it cites
(or by any supplied passage when it cites none), which also catches wrong eligibility rules,
reversed conditions and facts from outside knowledge. Sentences judged unsupported feed the same
revise / drop path as the rule-based check. The pass is optional and fails open.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.logging import get_logger
from ..core.providers import ChatLLM, LLMResult, get_llm
from ..core.schemas import SupportVerdicts

log = get_logger(__name__)

_MARKER = re.compile(r"\[(\d+)\]")
# a sentence ends at . ! or ? plus any trailing [n] markers, before whitespace and a new sentence
_END = re.compile(r"([.!?](?:[ \t]*\[\d+\])*)[ \t]+(?=[A-Z(\-•*])")
_WORD = re.compile(r"[A-Za-z]")


def split_claims(answer: str) -> list[str]:
    """Split an answer into sentences that are exact substrings of it (so they can be dropped)."""
    out: list[str] = []
    for line in answer.splitlines():
        start = 0
        for m in _END.finditer(line):
            out.append(line[start : m.end(1)])
            start = m.end()
        out.append(line[start:])
    claims = []
    for piece in out:
        piece = piece.strip()
        text = _MARKER.sub("", piece).strip(" -•*:")
        # headings and list labels ("Details:") carry no claim on their own
        if len(text) < 12 or not _WORD.search(text) or (piece.endswith(":") and not _MARKER.search(piece)):
            continue
        claims.append(piece)
    return claims


@dataclass
class SupportResult:
    checked: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    skipped: int = 0  # sentences over the max_sentences cap, left unchecked
    result: LLMResult | None = None
    failed: bool = False

    def summary(self) -> dict:
        return {
            "checked": len(self.checked),
            "unsupported": len(self.unsupported),
            "skipped": self.skipped,
            "failed": self.failed,
        }


def _format_claims(claims: list[dict]) -> str:
    rows = [
        f'<sentence n="{c["n"]}" cites="{",".join(map(str, c["cited"])) or "none"}">{c["text"]}</sentence>'
        for c in claims
    ]
    return "<sentences>\n" + "\n".join(rows) + "\n</sentences>"


def verify_support(
    answer: str,
    sources: dict[int, str],
    system: str,
    *,
    context: str = "",
    max_sentences: int = 12,
    llm: ChatLLM | None = None,
) -> SupportResult:
    """Ask the grader model which sentences of ``answer`` the sources do not support.

    ``sources`` maps source numbers to their text; ``context`` is the formatted
    ``<policy_context>`` block the answer model saw. Fails open: on any error nothing is flagged.
    """
    claims = split_claims(answer)
    if not claims or not sources:
        return SupportResult()
    checked, skipped = claims[:max_sentences], max(0, len(claims) - max_sentences)
    items = [
        {
            "n": i,
            "text": _MARKER.sub("", c).strip(),
            "cited": sorted({int(m) for m in _MARKER.findall(c)} & set(sources)),
        }
        for i, c in enumerate(checked, start=1)
    ]
    payload = {
        "sentences": items,
        "sources": [{"n": n, "text": t} for n, t in sorted(sources.items())],
    }
    try:
        res = (llm or get_llm()).structured(
            "support_check",
            system,
            f"{context}\n{_format_claims(items)}",
            SupportVerdicts,
            role="grader",
            payload=payload,
        )
    except Exception as exc:  # noqa: BLE001 - optional step; the rule-based check still ran
        log.warning("support check failed: %s", exc)
        return SupportResult(checked=checked, skipped=skipped, failed=True)
    verdicts: SupportVerdicts = res.parsed
    flagged = {v.n for v in verdicts.verdicts if not v.supported}
    unsupported = [checked[n - 1] for n in sorted(flagged) if 1 <= n <= len(checked)]
    return SupportResult(checked=checked, unsupported=unsupported, skipped=skipped, result=res)
