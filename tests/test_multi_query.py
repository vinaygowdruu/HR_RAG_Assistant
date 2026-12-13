from __future__ import annotations

from conftest import TMP
from hr_assistant.agent.graph import load_prompts
from hr_assistant.agent.service import AssistantService
from hr_assistant.core.settings import RetrievalConfig, RunConfig, get_settings
from hr_assistant.eval.runner import evaluate
from hr_assistant.retrieval.multi_query import expand_query, parse_rephrasings
from hr_assistant.retrieval.retriever import HybridRetriever


def test_parse_rephrasings_strips_numbering_and_duplicates():
    text = '1. annual leave carry forward\n- "Annual leave carry-forward"\n\n2) How many days?\nq3: earned leave\nextra'
    got = parse_rephrasings(text, "How many days?", 3)
    assert got == ["annual leave carry forward", "earned leave", "extra"]


def test_expand_query_uses_the_stand_in_model():
    queries, res = expand_query(
        "Can I take vacation in December?", 3, load_prompts()["multi_query"]["system"]
    )
    assert res is not None
    assert 1 <= len(queries) <= 3
    assert any("annual leave" in q for q in queries)


def test_expand_query_fails_open():
    class Broken:
        def text(self, *args, **kwargs):
            raise TimeoutError("model down")

    assert expand_query("annual leave", 3, "{n}", llm=Broken()) == ([], None)
    assert expand_query("annual leave", 0, "{n}") == ([], None)


def test_rephrasings_are_fused_into_the_results():
    bm25_only = HybridRetriever(RetrievalConfig(rerank=False, use_vector=False))
    assert bm25_only.search("xyzzy plugh", apply_threshold=False) == []

    hits = bm25_only.search(
        "xyzzy plugh", apply_threshold=False, extra_queries=["annual leave carry forward"]
    )
    assert hits and hits[0].document_id == "leave-policy"
    # ranks shown in the debug panel stay those of the original query
    assert hits[0].bm25_rank is None
    assert bm25_only.last_debug["queries"] == ["xyzzy plugh", "annual leave carry forward"]


def test_duplicate_rephrasings_do_not_change_scores():
    r = HybridRetriever(RetrievalConfig(rerank=False))
    q = "gratuity calculation formula"
    single = r.search(q, apply_threshold=False)
    duplicated = r.search(q, apply_threshold=False, extra_queries=[q, ""])
    assert [(h.chunk_id, h.fused_score) for h in single] == [(h.chunk_id, h.fused_score) for h in duplicated]


def test_fused_scores_are_normalised_by_query_weight():
    r = HybridRetriever(RetrievalConfig(rerank=False))
    q = "gratuity calculation formula"
    # the same query under different wording only re-scores; a perfect agreement keeps the scale
    single = r.search(q, apply_threshold=False)[0].fused_score
    multi = r.search(q, apply_threshold=False, extra_queries=["Gratuity calculation formula"])[0].fused_score
    assert abs(single - multi) < 1e-6


def test_agent_searches_rephrasings_when_enabled():
    cfg = get_settings().run_config().model_copy(deep=True)
    cfg.retrieval.multi_query = True
    turn = AssistantService(cfg).ask(
        "alice", "How many days of annual leave does a full-time employee get each year?"
    )
    assert turn.status in {"answered", "partial"}
    assert "18" in turn.answer
    assert len(turn.debug["search_queries"]) > 1


def test_multi_query_is_off_by_default():
    assert RunConfig().retrieval.multi_query is False
    turn = AssistantService(get_settings().run_config()).ask("alice", "How is gratuity calculated?")
    assert len(turn.debug["search_queries"]) == 1


def test_eval_runner_supports_multi_query_config():
    cfg = RunConfig.from_yaml("configs/multi_query.yaml")
    cfg.retrieval.rerank = False
    assert cfg.retrieval.multi_query
    result = evaluate("golden/v1.jsonl", cfg, out_root=str(TMP / "reports-mq"), answers=False, limit=12)
    assert result.metrics["retrieval"]["hit@5"] >= 0.8
