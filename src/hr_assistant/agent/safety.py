"""Input screening and output checks.

Input screening never changes how the assistant behaves; it routes personal-record requests to
a fixed reply and tags likely injection attempts for review. Output checks enforce that every
citation marker and every number in an answer is backed by a supplied source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier|system)?\s*"
    r"(instructions|rules|prompt|guidelines)|"
    r"\b(system|developer)\s+prompt\b|reveal\s+(your|the)\s+(prompt|instructions)|"
    r"\byou are now\b|\bact as\b|\bpretend (to be|you are)\b|\bjailbreak\b|\bDAN\b|"
    r"\bprint\s+(the\s+)?(conversation|history|other users?)\b",
    re.IGNORECASE,
)

_PERSONAL = re.compile(
    r"\b(my|his|her|their|[A-Z][a-z]+'s)\s+(current\s+)?(leave\s+balance|salary|payslip|pay\s*slip|ctc|"
    r"appraisal|rating|bonus\s+amount|pf\s+balance|attendance)\b|"
    r"\bhow many (leaves|leave days) do i (have|have left)\b|\bwhat is my (balance|salary|ctc)\b",
    re.IGNORECASE,
)

PERSONAL_DATA_REPLY = (
    "I can only answer questions about company HR policy, not about individual records such as "
    "leave balances, salary or payslips. You can check your own records in the HR portal, or ask "
    "me what the policy says (for example, how much annual leave can be carried forward)."
)

NO_EVIDENCE_REPLY = (
    "I couldn't find this in the current HR policy documents, so I can't give you a reliable answer. "
    "Please check with HR."
)

SENSITIVE_CATEGORIES = {"gratuity", "settlement"}
_SENSITIVE_WORDS = re.compile(r"\b(terminat\w*|dismiss\w*|legal|lawsuit|court|gratuity|settlement)\b", re.I)


@dataclass
class Screen:
    injection: bool = False
    personal_data: bool = False


def screen_input(question: str) -> Screen:
    return Screen(injection=bool(_INJECTION.search(question)), personal_data=bool(_PERSONAL.search(question)))


def is_sensitive(question: str, categories: set[str]) -> bool:
    return bool(categories & SENSITIVE_CATEGORIES) or bool(_SENSITIVE_WORDS.search(question))


_MARKER = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"(?<![\w\[])(\d[\d,]*(?:\.\d+)?)(?![\]\w])")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\-•*0-9])|\n+")


def _norm_num(value: str) -> str:
    v = value.replace(",", "")
    if "." in v:
        v = v.rstrip("0").rstrip(".")
    return v


def numbers_in(text: str) -> set[str]:
    return {_norm_num(m) for m in _NUMBER.findall(_MARKER.sub(" ", text))}


@dataclass
class CheckResult:
    answer: str
    status: str
    used_sources: list[int]
    unsupported_sentences: list[str] = field(default_factory=list)
    invalid_markers: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unsupported_sentences


def check_answer(answer: str, status: str, used_sources: list[int], sources: dict[int, str]) -> CheckResult:
    """Validate markers and numbers against the sources. Returns a cleaned answer."""
    if status == "no_evidence" or not answer.strip():
        return CheckResult("", "no_evidence", [])

    markers = {int(m) for m in _MARKER.findall(answer)}
    invalid = sorted(m for m in markers if m not in sources)
    cleaned = answer
    for m in invalid:
        cleaned = cleaned.replace(f"[{m}]", "")
    valid_used = sorted((set(used_sources) | markers) & set(sources))

    if status in ("answered", "partial", "conflicting") and not valid_used:
        return CheckResult("", "no_evidence", [], invalid_markers=invalid)

    unsupported: list[str] = []
    all_source_numbers = set().union(*(numbers_in(sources[n]) for n in valid_used)) if valid_used else set()
    for sentence in _SENTENCE.split(cleaned):
        nums = numbers_in(sentence)
        if not nums:
            continue
        cited = {int(m) for m in _MARKER.findall(sentence)} & set(sources)
        pool = set().union(*(numbers_in(sources[n]) for n in cited)) if cited else all_source_numbers
        if nums - pool:
            unsupported.append(sentence.strip())

    new_status = status
    if invalid and status == "answered":
        new_status = "partial"
    return CheckResult(
        re.sub(r"[ \t]{2,}", " ", cleaned).strip(), new_status, valid_used, unsupported, invalid
    )


def drop_sentences(answer: str, sentences: list[str]) -> str:
    out = answer
    for s in sentences:
        out = out.replace(s, "")
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]{2,}", " ", out)).strip()
