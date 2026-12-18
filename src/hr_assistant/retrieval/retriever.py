"""Hybrid retriever: vector + BM25 in parallel, Reciprocal Rank Fusion, FlashRank rerank.

    score(d) = sum_r  w_r / (rrf_k + rank_r(d))

With multi-query retrieval, every extra query adds its own vector and BM25 lists to the same
fusion, and scores are divided by the total query weight so thresholds keep their meaning.

With parent-child retrieval, both searches run over small child passages and every hit is mapped
to its parent chunk before fusion, so the results (and their citations) are still whole chunks.

Only chunks of *current* document versions are ever returned. ``Filters`` (category, document)
restrict every list before fusion; on Postgres a filtered vector search is an exact scan over the
allowed chunks, so a narrow filter never comes back empty because of approximate-index recall.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sqlalchemy import text

from ..core.db import get_engine, session_scope
from ..core.logging import get_logger
from ..core.providers import get_embedder
from ..core.schemas import RetrievedChunk
from ..core.settings import RetrievalConfig, get_settings
from .corpus import ChildIndex, ChunkMeta, CorpusSnapshot, bm25_tokens, corpus_cache

log = get_logger(__name__)
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="retrieval")


@dataclass
class Filters:
    categories: list[str] | None = None
    document_ids: list[str] | None = None

    @property
    def active(self) -> bool:
        return bool(self.categories or self.document_ids)

    def allows(self, meta) -> bool:
        if self.categories and meta.category not in self.categories:
            return False
        return not (self.document_ids and meta.document_id not in self.document_ids)


def rrf_fuse(
    rankings: dict[str, list[str]], weights: dict[str, float], k: int = 60
) -> list[tuple[str, float]]:
    """Fuse ranked id lists. ``rankings[name]`` is best-first."""
    scores: dict[str, float] = {}
    for name, ids in rankings.items():
        w = weights.get(name, 1.0)
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Reranker:
    def __init__(self, model: str):
        self.model = model
        self._ranker = None
        self.available = True

    def _get(self):
        if self._ranker is None and self.available:
            try:
                from flashrank import Ranker

                self._ranker = Ranker(model_name=self.model, cache_dir=get_settings().storage_dir + "/models")
            except Exception as exc:  # noqa: BLE001 - optional dependency / model download
                log.warning("reranker unavailable, using fused order: %s", exc)
                self.available = False
        return self._ranker

    def score(self, query: str, passages: list[tuple[str, str]]) -> dict[str, float] | None:
        ranker = self._get()
        if ranker is None:
            return None
        from flashrank import RerankRequest

        results = ranker.rerank(
            RerankRequest(query=query, passages=[{"id": i, "text": t} for i, t in passages])
        )
        return {r["id"]: float(r["score"]) for r in results}


@lru_cache(maxsize=4)
def _reranker(model: str) -> Reranker:
    return Reranker(model)


class HybridRetriever:
    def __init__(self, config: RetrievalConfig | None = None):
        self.config = config or get_settings().run_config().retrieval
        self.last_debug: dict = {}
        self._warned_no_children = False

    # ---------------------------------------------------------------- individual retrievers

    def _index(self, snap: CorpusSnapshot) -> CorpusSnapshot | ChildIndex:
        """What to search: child passages when parent-child is on and they exist, else chunks."""
        if not self.config.parent_child:
            return snap
        if snap.children is None:
            if not self._warned_no_children:
                log.warning(
                    "parent_child is on but no child passages exist; run: hr-assistant index-children"
                )
                self._warned_no_children = True
            return snap
        return snap.children

    @staticmethod
    def _collect(order: Iterable[int], metas: list[ChunkMeta], k: int, filters: Filters) -> list[str]:
        """First ``k`` distinct allowed chunk ids, best first. Children count once, at their best rank."""
        out: dict[str, None] = {}
        for idx in order:
            meta = metas[int(idx)]
            if filters.allows(meta):
                out[meta.chunk_id] = None
            if len(out) >= k:
                break
        return list(out)

    def _vector(self, query: str, snap: CorpusSnapshot, k: int, filters: Filters) -> list[str]:
        qvec = get_embedder().embed_query(query)
        index = self._index(snap)
        if index.embeddings is not None:
            q = np.asarray(qvec, dtype=np.float32)
            q /= np.linalg.norm(q) or 1.0
            return self._collect(np.argsort(-(index.embeddings @ q)), index.metas, k, filters)
        if get_engine().dialect.name == "postgresql":
            # snapshot chunks are all current, so the allowed ids already exclude old versions
            allowed = [m.chunk_id for m in snap.metas if filters.allows(m)] if filters.active else None
            if allowed == []:
                return []
            if isinstance(index, ChildIndex):
                return self._pg_children(qvec, index, snap, k, allowed)
            qliteral = "[" + ",".join(f"{x:.7f}" for x in qvec) + "]"
            if allowed is None:
                sql = (
                    "SELECT c.id FROM chunk c JOIN document_version v ON v.id = c.version_id "
                    "WHERE v.is_current ORDER BY c.embedding <=> CAST(:q AS vector) LIMIT :k"
                )
                params: dict = {"q": qliteral, "k": k}
            else:
                # MATERIALIZED keeps the planner off the HNSW index: exact search over the subset
                sql = (
                    "WITH c AS MATERIALIZED (SELECT id, embedding FROM chunk WHERE id = ANY(:ids)) "
                    "SELECT id FROM c ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"
                )
                params = {"q": qliteral, "k": k, "ids": allowed}
            with session_scope() as s:
                ids = list(s.scalars(text(sql), params))
            return [i for i in ids if i in snap.by_id and filters.allows(snap.by_id[i])][:k]
        return []

    @staticmethod
    def _pg_children(
        qvec: Sequence[float], index: ChildIndex, snap: CorpusSnapshot, k: int, allowed: list[str] | None
    ) -> list[str]:
        """pgvector search over child passages, plus whole chunks that have no children yet.

        ``allowed`` (parent chunk ids that pass the filters) switches to an exact scan of their passages.
        """
        # several passages of one parent can rank together, so fetch more rows than parents needed
        params: dict = {"q": "[" + ",".join(f"{x:.7f}" for x in qvec) + "]", "k": min(k * 4, 1000)}
        uncovered = index.uncovered
        if allowed is not None:
            keep = set(allowed)
            uncovered = [cid for cid in uncovered if cid in keep]
        hits: list[tuple[str, float]] = []
        with session_scope() as s:
            if allowed is None:
                # the HNSW index returns at most ef_search rows (40 by default)
                s.execute(
                    text("SELECT set_config('hnsw.ef_search', :n, true)"), {"n": str(max(params["k"], 40))}
                )
                sql = (
                    "SELECT chunk_id, embedding <=> CAST(:q AS vector) AS dist "
                    "FROM child_chunk ORDER BY dist LIMIT :k"
                )
                hits += [(r[0], r[1]) for r in s.execute(text(sql), params)]
            else:
                sql = (
                    "WITH cc AS MATERIALIZED "
                    "(SELECT chunk_id, embedding FROM child_chunk WHERE chunk_id = ANY(:ids)) "
                    "SELECT chunk_id, embedding <=> CAST(:q AS vector) AS dist FROM cc ORDER BY dist LIMIT :k"
                )
                hits += [(r[0], r[1]) for r in s.execute(text(sql), {**params, "ids": allowed})]
            if uncovered:
                sql = (
                    "WITH c AS MATERIALIZED (SELECT id, embedding FROM chunk WHERE id = ANY(:ids)) "
                    "SELECT id, embedding <=> CAST(:q AS vector) AS dist FROM c ORDER BY dist LIMIT :k"
                )
                hits += [(r[0], r[1]) for r in s.execute(text(sql), {**params, "ids": uncovered})]
        hits.sort(key=lambda h: h[1])
        ids = dict.fromkeys(cid for cid, _ in hits)
        return [i for i in ids if i in snap.by_id][:k]

    def _bm25(self, query: str, snap: CorpusSnapshot, k: int, filters: Filters) -> list[str]:
        index = self._index(snap)
        if index.bm25 is None:
            return []
        tokens = bm25_tokens(query)
        if not tokens:
            return []
        scores = index.bm25.get_scores(tokens)
        order = (i for i in np.argsort(-scores) if scores[i] > 0)
        return self._collect(order, index.metas, k, filters)

    # ---------------------------------------------------------------- public API

    def search(
        self,
        query: str,
        filters: Filters | None = None,
        *,
        apply_threshold: bool = True,
        final_k: int | None = None,
        extra_queries: Sequence[str] = (),
    ) -> list[RetrievedChunk]:
        """Search for ``query``. ``extra_queries`` (rephrasings) are fused in; reranking and
        compression always use the original query."""
        cfg = self.config
        filters = filters or Filters()
        snap = corpus_cache.get()
        if len(snap) == 0:
            self.last_debug = {"empty_corpus": True}
            return []

        queries = [query, *[q for q in dict.fromkeys(extra_queries) if q and q != query]]
        futures = {}
        weights: dict[str, float] = {}
        for i, q in enumerate(queries):
            suffix = "" if i == 0 else f"#{i}"
            qw = 1.0 if i == 0 else cfg.multi_query_weight
            if cfg.use_vector:
                futures["vector" + suffix] = _pool.submit(self._vector, q, snap, cfg.vector_k, filters)
                weights["vector" + suffix] = cfg.weight_vector * qw
            if cfg.use_bm25:
                futures["bm25" + suffix] = _pool.submit(self._bm25, q, snap, cfg.bm25_k, filters)
                weights["bm25" + suffix] = cfg.weight_bm25 * qw
        rankings = {name: f.result() for name, f in futures.items()}
        fused = rrf_fuse(rankings, weights, cfg.rrf_k)
        total_weight = 1.0 + cfg.multi_query_weight * (len(queries) - 1)
        if total_weight > 0 and len(queries) > 1:
            fused = [(cid, score / total_weight) for cid, score in fused]

        vec_rank = {cid: i for i, cid in enumerate(rankings.get("vector", []), start=1)}
        bm_rank = {cid: i for i, cid in enumerate(rankings.get("bm25", []), start=1)}
        candidates = fused[: cfg.rerank_candidates]
        results: list[RetrievedChunk] = []
        for cid, score in candidates:
            m = snap.by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    document_id=m.document_id,
                    version_id=m.version_id,
                    doc_title=m.doc_title,
                    version_no=m.version_no,
                    category=m.category,
                    section_path=m.section_path,
                    page_start=m.page_start,
                    page_end=m.page_end,
                    text=m.text,
                    effective_from=m.effective_from,
                    vector_rank=vec_rank.get(cid),
                    bm25_rank=bm_rank.get(cid),
                    fused_score=round(score, 6),
                )
            )

        reranked = False
        if cfg.rerank and results:
            scores = _reranker(cfg.rerank_model).score(
                query, [(r.chunk_id, f"{r.section_path}\n{r.text}") for r in results]
            )
            if scores is not None:
                reranked = True
                for r in results:
                    r.rerank_score = round(scores.get(r.chunk_id, 0.0), 6)
                results.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)

        if apply_threshold:
            if reranked:
                results = [r for r in results if (r.rerank_score or 0) >= cfg.min_rerank_score]
            elif cfg.min_fused_score:
                results = [r for r in results if r.fused_score >= cfg.min_fused_score]

        results = results[: final_k or cfg.final_k]
        if cfg.compression:
            results = [self._compress(query, r) for r in results]
        self.last_debug = {
            "vector": rankings.get("vector", [])[:10],
            "bm25": rankings.get("bm25", [])[:10],
            "queries": queries,
            "reranked": reranked,
            "parent_child": isinstance(self._index(snap), ChildIndex),
            "filters": {"categories": filters.categories, "document_ids": filters.document_ids}
            if filters.active
            else None,
            "returned": [r.chunk_id for r in results],
            "corpus_version": snap.version,
        }
        return results

    def _compress(self, query: str, chunk: RetrievedChunk) -> RetrievedChunk:
        """Keep sentences similar to the query (plus one neighbour). Tables are kept whole."""
        if chunk.text.lstrip().startswith("|") or len(chunk.text) < 1200:
            return chunk
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
        emb = get_embedder()
        q = np.asarray(emb.embed_query(query))
        vecs = np.asarray(emb.embed_documents(sentences))
        sims = vecs @ q / ((np.linalg.norm(vecs, axis=1) * (np.linalg.norm(q) or 1.0)) + 1e-9)
        keep = set()
        for i, s in enumerate(sims):
            if s >= self.config.compression_threshold:
                keep.update({i - 1, i, i + 1})
        kept = [sentences[i] for i in sorted(keep) if 0 <= i < len(sentences)]
        return chunk.model_copy(update={"text": " ".join(kept) or chunk.text})


_default: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _default
    if _default is None:
        _default = HybridRetriever()
    return _default


def reset_retriever() -> None:
    global _default
    _default = None
    corpus_cache.invalidate()
