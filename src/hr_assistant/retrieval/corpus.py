"""In-memory view of the current corpus, rebuilt whenever ``corpus_state.version`` changes.

Holds chunk metadata and the BM25 index for every deployment, and (on SQLite only) the
embedding matrix for brute-force cosine search. On Postgres, vectors stay in pgvector.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy import select

from ..core.db import Chunk, Document, DocumentVersion, current_corpus_version, get_engine, session_scope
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


class CorpusSnapshot:
    def __init__(self, version: int, metas: list[ChunkMeta], embeddings: np.ndarray | None):
        self.version = version
        self.metas = metas
        self.by_id = {m.chunk_id: m for m in metas}
        self.embeddings = embeddings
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
        emb = None
        if want_vectors and vectors:
            emb = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            emb = emb / norms
        return CorpusSnapshot(version, metas, emb)


corpus_cache = CorpusCache()
