"""PII redaction for logs, traces and the message log.

Regex rules cover the identifiers most likely to appear in HR questions in India (email,
phone, PAN, Aadhaar-pattern numbers, bank account / IFSC, card numbers). If Microsoft Presidio
is installed (``pip install .[pii]``) and ``use_presidio=True``, person names and locations are
also redacted.
"""

from __future__ import annotations

import re
from functools import lru_cache

_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    ("ACCOUNT", re.compile(r"(?i)\b(?:a/c|account(?:\s*(?:no|number))?)[:.\s#-]*\d{9,18}\b")),
]


@lru_cache(maxsize=1)
def _presidio():  # pragma: no cover - optional dependency
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine
    except ImportError:
        return None
    return AnalyzerEngine(), AnonymizerEngine()


def redact(text: str | None, use_presidio: bool = False) -> str:
    if not text:
        return text or ""
    out = text
    for label, pattern in _RULES:
        out = pattern.sub(f"<{label}>", out)
    if use_presidio:  # pragma: no cover - optional dependency
        engines = _presidio()
        if engines:
            analyzer, anonymizer = engines
            results = analyzer.analyze(text=out, language="en", entities=["PERSON", "LOCATION"])
            out = anonymizer.anonymize(text=out, analyzer_results=results).text
    return out


def contains_pii(text: str) -> bool:
    return any(p.search(text) for _, p in _RULES)
