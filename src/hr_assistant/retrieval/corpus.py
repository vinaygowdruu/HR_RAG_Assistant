"""In-memory view of the current corpus, rebuilt whenever ``corpus_state.version`` changes.

Holds chunk metadata and the BM25 index for every deployment, and (on SQLite only) the
embedding matrix for brute-force cosine search. On Postgres, vectors stay in pgvector.
When child passages are indexed, the same structures are kept for them as well.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy import select

from ..core.db import (
    ChildChunk,
    Chunk,
    Document,
    DocumentVersion,
    current_corpus_version,
    get_engine,
    session_scope,
)
from ..core.providers import _stem, tokenize


def bm25_tokens(text: str) -> list[str]:
    return [_stem(t) for t in tokenize(text)]


@dataclass
class ChunkMeta:
    chunk_id: str
    document_id: str
    version_id: str
    doc_title: str
    version_no: int
    category: str
    section_path: str
    page_start: int
    page_end: int
    text: str
    effective_from: object


class ChildIndex:
    """Search rows for parent-child retrieval: ``metas[i]`` is the parent of passage ``i``.

    Chunks without child passages (indexed before the feature was turned on) are searched whole,
    so a partly converted corpus never hides a document.
    """

    def __init__(
        self, metas: list[ChunkMeta], texts: list[str], embeddings: np.ndarray | None, uncovered: list[str]
    ):
        self.metas = metas
        self.embeddings = embeddings
        self.uncovered = uncovered
        self.bm25 = BM25Okapi(
            [bm25_tokens(f"{m.doc_title} {m.section_path} {t}") for m, t in zip(metas, texts, strict=True)]
        )


class CorpusSnapshot:
    def __init__(
        self,
        version: int,
        metas: list[ChunkMeta],
        embeddings: np.ndarray | None,
        children: ChildIndex | None = None,
    ):
        self.version = version
        self.metas = metas
        self.by_id = {m.chunk_id: m for m in metas}
        self.embeddings = embeddings
        self.children = children
        corpus = [bm25_tokens(f"{m.doc_title} {m.section_path} {m.text}") for m in metas]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def __len__(self) -> int:
        return len(self.metas)


class CorpusCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: CorpusSnapshot | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._snapshot = None

    def get(self) -> CorpusSnapshot:
        version = current_corpus_version()
        snap = self._snapshot
        if snap is not None and snap.version == version:
            return snap
        with self._lock:
            if self._snapshot is None or self._snapshot.version != version:
                self._snapshot = self._load(version)
            return self._snapshot

    @staticmethod
    def _load(version: int) -> CorpusSnapshot:
        want_vectors = get_engine().dialect.name != "postgresql"
        cols = [
            Chunk.id,
            Chunk.document_id,
            Chunk.version_id,
            Document.title,
            DocumentVersion.version_no,
            Document.category,
            Chunk.section_path,
            Chunk.page_start,
            Chunk.page_end,
            Chunk.text,
            DocumentVersion.effective_from,
        ]
        if want_vectors:
            cols.append(Chunk.embedding)
        stmt = (
            select(*cols)
            .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
            .join(Document, Document.id == Chunk.document_id)
            .where(DocumentVersion.is_current.is_(True))
            .order_by(Chunk.document_id, Chunk.ordinal)
        )
        metas: list[ChunkMeta] = []
        vectors: list[list[float]] = []
        with session_scope() as s:
            for row in s.execute(stmt):
                metas.append(ChunkMeta(*row[:11]))
                if want_vectors:
                    vectors.append(row[11] or [])
            child_cols = [ChildChunk.chunk_id, ChildChunk.text]
            if want_vectors:
                child_cols.append(ChildChunk.embedding)
            child_rows = s.execute(
                select(*child_cols).order_by(ChildChunk.chunk_id, ChildChunk.ordinal)
            ).all()
        emb = _normalised(vectors) if want_vectors and vectors else None
        return CorpusSnapshot(version, metas, emb, _child_index(metas, vectors, child_rows, want_vectors))


def _normalised(vectors: list[list[float]]) -> np.ndarray:
    emb = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return emb / norms


def _child_index(
    metas: list[ChunkMeta], vectors: list[list[float]], child_rows: Sequence, want_vectors: bool
) -> ChildIndex | None:
    by_id = {m.chunk_id: m for m in metas}
    rows = [r for r in child_rows if r[0] in by_id]
    if not rows:
        return None
    parents = [by_id[r[0]] for r in rows]
    texts = [r[1] for r in rows]
    child_vectors = [r[2] or [] for r in rows] if want_vectors else []
    covered = {r[0] for r in rows}
    uncovered = []
    for i, m in enumerate(metas):
        if m.chunk_id not in covered:
            uncovered.append(m.chunk_id)
            parents.append(m)
            texts.append(m.text)
            if want_vectors:
                child_vectors.append(vectors[i])
    return ChildIndex(parents, texts, _normalised(child_vectors) if want_vectors else None, uncovered)


corpus_cache = CorpusCache()
