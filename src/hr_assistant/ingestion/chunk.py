"""Section-aware chunking.

Chunks follow the document's heading structure: a chunk never crosses a section boundary,
except that consecutive sections shorter than ``min_section_tokens`` are merged so tiny
clauses still carry enough context. Long sections are split on paragraph, then sentence,
boundaries with a token overlap. Tables are kept whole where they fit.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from ..core.settings import ChunkingConfig
from ..core.tokens import count_tokens
from .parse import ParsedDocument

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(0-9])")


@dataclass
class ChunkDraft:
    ordinal: int
    text: str
    section_path: str
    page_start: int
    page_end: int
    token_count: int

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()

    def embedding_text(self, doc_title: str, version_no: int) -> str:
        header = (
            f"[{doc_title} v{version_no} · {self.section_path}]" if self.section_path else f"[{doc_title}]"
        )
        return f"{header}\n{self.text}"


@dataclass
class _Section:
    path: str
    parts: list[tuple[str, int]]  # (text, page)

    @property
    def tokens(self) -> int:
        return sum(count_tokens(t) for t, _ in self.parts)


def _sections(parsed: ParsedDocument) -> list[_Section]:
    stack: list[tuple[int, str]] = []
    sections: list[_Section] = []
    current = _Section(path="", parts=[])
    for el in parsed.elements:
        if el.kind == "heading":
            if el.level == 0:
                continue  # document title
            if current.parts:
                sections.append(current)
            while stack and stack[-1][0] >= el.level:
                stack.pop()
            stack.append((el.level, el.text))
            current = _Section(path=" > ".join(h for _, h in stack), parts=[])
        else:
            current.parts.append((el.text, el.page))
    if current.parts:
        sections.append(current)
    return sections


def _combined_path(a: str, b: str) -> str:
    if not a:
        return b
    if not b:
        return a
    pa, _, la = a.rpartition(" > ")
    pb, _, lb = b.rpartition(" > ")
    if pa == pb:
        return f"{pa} > {la} / {lb}" if pa else f"{la} / {lb}"
    return f"{a} / {b}"


def _merge_small(sections: list[_Section], min_tokens: int) -> list[_Section]:
    """Fold sections shorter than ``min_tokens`` into the following section."""
    merged: list[_Section] = []
    for sec in sections:
        prev = merged[-1] if merged else None
        if prev is not None and prev.tokens < min_tokens:
            label = sec.path.split(" > ")[-1] if sec.path else ""
            first_text, first_page = sec.parts[0]
            prev.parts.append((f"{label}\n{first_text}" if label else first_text, first_page))
            prev.parts.extend(sec.parts[1:])
            prev.path = _combined_path(prev.path, sec.path)
            continue
        merged.append(_Section(sec.path or "Overview", list(sec.parts)))
    return merged


def _split_long(text: str, max_tokens: int) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text]
    pieces, buf = [], ""
    for sent in _SENT_SPLIT.split(text):
        candidate = f"{buf} {sent}".strip()
        if buf and count_tokens(candidate) > max_tokens:
            pieces.append(buf)
            buf = sent
        else:
            buf = candidate
    if buf:
        pieces.append(buf)
    return pieces


def chunk_document(parsed: ParsedDocument, cfg: ChunkingConfig | None = None) -> list[ChunkDraft]:
    cfg = cfg or ChunkingConfig()
    drafts: list[ChunkDraft] = []

    for sec in _merge_small(_sections(parsed), cfg.min_section_tokens):
        units: list[tuple[str, int]] = []
        for text, page in sec.parts:
            units.extend((piece, page) for piece in _split_long(text, cfg.max_tokens))

        window: list[tuple[str, int]] = []
        window_tokens = 0

        def emit(window: list[tuple[str, int]], path: str) -> None:
            body = "\n\n".join(t for t, _ in window).strip()
            if not body:
                return
            pages = [p for _, p in window]
            drafts.append(
                ChunkDraft(
                    ordinal=len(drafts),
                    text=body,
                    section_path=path,
                    page_start=min(pages),
                    page_end=max(pages),
                    token_count=count_tokens(body),
                )
            )

        for text, page in units:
            t = count_tokens(text)
            if window and window_tokens + t > cfg.target_tokens:
                emit(window, sec.path)
                # carry an overlap tail of whole sentences into the next window
                tail_sents = _SENT_SPLIT.split(window[-1][0])
                tail: list[str] = []
                while tail_sents and count_tokens(" ".join([tail_sents[-1], *tail])) <= cfg.overlap_tokens:
                    tail.insert(0, tail_sents.pop())
                window = (
                    [(" ".join(tail), window[-1][1])] if tail and not window[-1][0].startswith("|") else []
                )
                window_tokens = sum(count_tokens(x) for x, _ in window)
            window.append((text, page))
            window_tokens += t
        emit(window, sec.path)

    return drafts


def chunk_id(version_id: str, ordinal: int) -> str:
    return "c_" + hashlib.sha1(f"{version_id}:{ordinal}".encode()).hexdigest()[:16]
