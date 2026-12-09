from __future__ import annotations

from hr_assistant.core.settings import RetrievalConfig
from hr_assistant.eval.metrics import hit_at_k
from hr_assistant.eval.runner import load_jsonl, relevant_chunks
from hr_assistant.retrieval.retriever import Filters, HybridRetriever, rrf_fuse


def test_rrf_rewards_agreement_between_retrievers():
    fused = dict(
        rrf_fuse({"vector": ["a", "b", "c"], "bm25": ["b", "d"]}, {"vector": 1.0, "bm25": 1.0}, k=60)
    )
    assert max(fused, key=fused.get) == "b"
    assert fused["b"] == 1 / 62 + 1 / 61


def test_rrf_weights_are_applied():
    fused = dict(rrf_fuse({"vector": ["a"], "bm25": ["b"]}, {"vector": 0.9, "bm25": 0.1}))
    assert fused["a"] > fused["b"]


def test_results_keep_metadata():
    hits = HybridRetriever().search("gratuity calculation formula", apply_threshold=False)
    top = hits[0]
    assert top.document_id == "gratuity-policy"
    assert top.page_start >= 1 and top.section_path and top.doc_title == "Gratuity Policy"
    assert top.vector_rank is not None or top.bm25_rank is not None


def test_category_filter():
    hits = HybridRetriever().search("how many days", Filters(categories=["travel"]), apply_threshold=False)
    assert hits and all(h.category == "travel" for h in hits)


def test_hybrid_is_at_least_as_good_as_vector_only():
    items = [i for i in load_jsonl("golden/v1.jsonl") if not i.get("abstain")]
    hybrid = HybridRetriever(RetrievalConfig(rerank=False))
    vector = HybridRetriever(RetrievalConfig(rerank=False, use_bm25=False))

    def score(r: HybridRetriever) -> float:
        total = 0.0
        for item in items:
            got = [c.chunk_id for c in r.search(item["question"], apply_threshold=False, final_k=5)]
            total += hit_at_k(got, relevant_chunks(item), 5)
        return total / len(items)

    assert score(hybrid) >= score(vector)
    assert score(hybrid) >= 0.85
