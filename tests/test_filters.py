"""Metadata filters (category, document) in the chat API, the service and the retriever."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from conftest import EMP
from hr_assistant.agent.service import AssistantService
from hr_assistant.core.schemas import ChatFilters, ChatRequest
from hr_assistant.core.settings import get_settings
from hr_assistant.retrieval.retriever import Filters, HybridRetriever


def _svc() -> AssistantService:
    return AssistantService(get_settings().run_config())


# ------------------------------------------------------------------ schema


def test_filters_are_optional_and_deduplicated():
    assert ChatRequest(message="hi").filters is None
    f = ChatFilters(categories=["leave", "leave", "travel"], document_ids=["leave-policy", "leave-policy"])
    assert f.categories == ["leave", "travel"] and f.document_ids == ["leave-policy"]
    assert f.active and not ChatFilters().active


@pytest.mark.parametrize(
    "filters",
    [
        {"categories": ["vacation"]},  # not a known category
        {"document_ids": ["Leave Policy"]},  # not a slug
        {"document_ids": [f"doc-{i}" for i in range(21)]},  # too many
    ],
)
def test_invalid_filters_are_rejected(filters):
    with pytest.raises(ValidationError):
        ChatFilters(**filters)


# ------------------------------------------------------------------ retriever


def test_document_filter_and_combined_filters():
    r = HybridRetriever()
    hits = r.search("how many days", Filters(document_ids=["wfh-policy"]), apply_threshold=False)
    assert hits and {h.document_id for h in hits} == {"wfh-policy"}
    assert r.last_debug["filters"] == {"categories": None, "document_ids": ["wfh-policy"]}
    # both lists must match: a document outside the category leaves nothing to search
    none = r.search(
        "how many days", Filters(categories=["travel"], document_ids=["leave-policy"]), apply_threshold=False
    )
    assert none == []
    r.search("how many days", apply_threshold=False)
    assert r.last_debug["filters"] is None


# ------------------------------------------------------------------ service


def test_filter_limits_sources_and_does_not_carry_over():
    svc = _svc()
    filtered = svc.ask(
        "alice", "What is the maximum gratuity amount payable?", filters={"categories": ["travel"]}
    )
    assert filtered.debug["filters"] == {"categories": ["travel"]}
    assert all(c["document_id"] == "travel-policy" for c in filtered.citations)

    follow_up = svc.ask("alice", "What is the maximum gratuity amount payable?", filtered.thread_id)
    assert follow_up.debug["filters"] is None
    assert follow_up.citations and follow_up.citations[0]["document_id"] == "gratuity-policy"


def test_matching_filter_still_answers():
    turn = _svc().ask(
        "alice",
        "How many days of annual leave does a full-time employee get each year?",
        filters={"document_ids": ["leave-policy"], "categories": []},
    )
    assert turn.status in {"answered", "partial"} and "18" in turn.answer
    assert turn.debug["filters"] == {"document_ids": ["leave-policy"]}


def test_unknown_documents():
    svc = _svc()
    assert svc.unknown_documents([]) == []
    assert svc.unknown_documents(["leave-policy", "no-such-policy"]) == ["no-such-policy"]


# ------------------------------------------------------------------ API


def test_chat_api_applies_filters(client):
    r = client.post(
        "/v1/chat",
        json={"message": "How many days a week can I work from home?", "filters": {"categories": ["wfh"]}},
        headers=EMP,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["citations"] and {c["document_id"] for c in body["citations"]} == {"wfh-policy"}


def test_chat_api_rejects_bad_filters(client):
    r = client.post(
        "/v1/chat", json={"message": "hello there", "filters": {"categories": ["vacation"]}}, headers=EMP
    )
    assert r.status_code == 422
    assert r.json()["error"]["details"][0]["field"].startswith("filters.categories")

    r = client.post(
        "/v1/chat",
        json={"message": "hello there", "filters": {"document_ids": ["leave-policy", "no-such-policy"]}},
        headers=EMP,
    )
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "VALIDATION_ERROR" and "no-such-policy" in err["message"]
    assert "leave-policy" not in err["message"]


def test_stream_rejects_unknown_document_before_streaming(client):
    r = client.post(
        "/v1/chat/stream",
        json={"message": "hello there", "filters": {"document_ids": ["no-such-policy"]}},
        headers=EMP,
    )
    assert r.status_code == 422 and r.headers["content-type"].startswith("application/json")


def test_stream_applies_filters(client):
    with client.stream(
        "POST",
        "/v1/chat/stream",
        json={
            "message": "How many days a week can I work from home?",
            "filters": {"document_ids": ["wfh-policy"]},
        },
        headers=EMP,
    ) as r:
        assert r.status_code == 200
        lines = list(r.iter_lines())
    data = [line for line in lines if line.startswith("data: ") and '"citations"' in line]
    assert data and "wfh-policy" in data[0] and "leave-policy" not in data[0]
