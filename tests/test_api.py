from __future__ import annotations

import json

from conftest import ADMIN, EMP, EMP2, TMP
from helpers import make_pdf


def test_health_and_ready(client):
    assert client.get("/v1/health").json()["status"] == "ok"
    r = client.get("/v1/ready")
    assert r.status_code == 200 and r.json()["chunks_indexed"] > 0
    assert r.headers.get("X-Request-ID")


def test_auth_required(client):
    r = client.post("/v1/chat", json={"message": "hi"})
    assert r.status_code == 401
    body = r.json()
    assert body["error"]["code"] == "UNAUTHENTICATED" and body["request_id"]
    assert client.post("/v1/chat", json={"message": "hi"}, headers={"X-API-Key": "nope"}).status_code == 401


def test_validation_errors_use_the_envelope(client):
    r = client.post("/v1/chat", json={"message": ""}, headers=EMP)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "VALIDATION_ERROR" and err["details"][0]["field"] == "message"
    r = client.post("/v1/chat", json={"message": "hello", "thread_id": "bad id!"}, headers=EMP)
    assert r.status_code == 422


def test_chat_returns_structured_answer(client):
    r = client.post("/v1/chat", json={"message": "What is the maximum gratuity amount payable?"}, headers=EMP)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in {"answered", "partial"}
    assert body["thread_id"].startswith("alice:")
    assert body["citations"][0]["document_id"] == "gratuity-policy"
    assert {"page", "section", "snippet", "chunk_id"} <= set(body["citations"][0])
    assert body["message_id"]


def test_stream_emits_events_in_order(client):
    with client.stream(
        "POST", "/v1/chat/stream", json={"message": "How many days a week can I work from home?"}, headers=EMP
    ) as r:
        assert r.status_code == 200
        events = [line.split(": ", 1)[1] for line in r.iter_lines() if line.startswith("event: ")]
    assert events[0] == "thread"
    assert "status" in events and "token" in events
    assert events.index("citations") > max(i for i, e in enumerate(events) if e == "token")
    assert events[-1] == "done"


def test_other_users_thread_is_forbidden(client):
    t = client.post("/v1/chat", json={"message": "What is the notice period?"}, headers=EMP).json()[
        "thread_id"
    ]
    r = client.post("/v1/chat", json={"message": "and during probation?", "thread_id": t}, headers=EMP2)
    assert r.status_code == 403 and r.json()["error"]["code"] == "FORBIDDEN"
    assert client.get(f"/v1/threads/{t}/messages", headers=EMP2).status_code == 403
    # a made-up id in someone else's namespace is also refused
    r = client.post(
        "/v1/chat", json={"message": "hi there", "thread_id": "alice:deadbeefdeadbeef"}, headers=EMP2
    )
    assert r.status_code == 403


def test_threads_history_feedback_and_citation(client):
    body = client.post(
        "/v1/chat", json={"message": "How many sick leave days are there?"}, headers=EMP
    ).json()
    threads = client.get("/v1/threads", headers=EMP).json()
    assert any(t["id"] == body["thread_id"] for t in threads)
    msgs = client.get(f"/v1/threads/{body['thread_id']}/messages", headers=EMP).json()
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["message_id"] == body["message_id"]

    r = client.post(
        f"/v1/messages/{body['message_id']}/feedback",
        json={"rating": -1, "reason": "incomplete"},
        headers=EMP,
    )
    assert r.status_code == 204
    assert (
        client.post(
            f"/v1/messages/{body['message_id']}/feedback", json={"rating": 1}, headers=EMP2
        ).status_code
        == 404
    )

    chunk_id = body["citations"][0]["chunk_id"]
    detail = client.get(f"/v1/citations/{chunk_id}", headers=EMP).json()
    assert detail["is_current"] and detail["document_id"] == "leave-policy"
    pdf = client.get(f"/v1/documents/{detail['document_id']}/file", headers=EMP)
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"

    assert client.delete(f"/v1/threads/{body['thread_id']}", headers=EMP).status_code == 204
    assert client.get(f"/v1/threads/{body['thread_id']}/messages", headers=EMP).status_code == 403


def test_admin_endpoints_require_role(client):
    assert client.get("/v1/documents", headers=EMP).status_code == 403
    docs = client.get("/v1/documents", headers=ADMIN).json()
    assert {d["id"] for d in docs} >= {"leave-policy", "gratuity-policy"}
    assert client.get("/v1/review/stats", headers=ADMIN).json()["answers"] >= 0


def test_upload_index_and_retire_flow(client):
    pdf = make_pdf(
        TMP / "relocation.pdf",
        "Relocation Policy",
        [
            (
                "1. Relocation Allowance",
                ["Employees asked to relocate receive a one-time relocation allowance of Rs 75,000."],
            ),
        ],
    )
    with pdf.open("rb") as fh:
        r = client.post(
            "/v1/documents",
            headers=ADMIN,
            files={"file": ("relocation.pdf", fh, "application/pdf")},
            data={"title": "Relocation Policy", "category": "other", "effective_from": "2026-05-01"},
        )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = client.get(f"/v1/jobs/{job_id}", headers=ADMIN).json()
    assert job["status"] == "done", job

    ans = client.post(
        "/v1/chat", json={"message": "What is the relocation allowance amount?"}, headers=EMP
    ).json()
    assert "75,000" in ans["answer"]

    with pdf.open("rb") as fh:
        dup = client.post(
            "/v1/documents",
            headers=ADMIN,
            files={"file": ("relocation.pdf", fh, "application/pdf")},
            data={"title": "Relocation Policy", "category": "other"},
        )
    assert dup.json()["duplicate"] is True

    assert client.delete("/v1/documents/relocation-policy", headers=ADMIN).status_code == 204
    ans = client.post(
        "/v1/chat", json={"message": "What is the relocation allowance amount?"}, headers=EMP
    ).json()
    assert ans["status"] == "no_evidence"


def test_upload_rejects_non_pdf(client):
    r = client.post(
        "/v1/documents",
        headers=ADMIN,
        files={"file": ("x.txt", b"hello", "text/plain")},
        data={"title": "X", "category": "other"},
    )
    assert r.status_code == 415
    r = client.post(
        "/v1/documents",
        headers=EMP,
        files={"file": ("x.pdf", b"%PDF-1.4", "application/pdf")},
        data={"title": "X"},
    )
    assert r.status_code == 403


def test_me_endpoint(client):
    assert client.get("/v1/me", headers=ADMIN).json() == {
        "user_id": "dana",
        "roles": sorted(["doc_admin", "employee", "reviewer"]),
    }


def test_logs_do_not_contain_secrets_or_pii(client, capsys):
    import logging

    from hr_assistant.core.logging import configure_logging

    configure_logging("INFO")
    client.post(
        "/v1/chat",
        json={"message": "My phone is 9876543210, how do I add my newborn to insurance?"},
        headers=EMP,
    )
    out = capsys.readouterr().out
    logging.getLogger().handlers.clear()
    assert "9876543210" not in out
    assert "emp-key" not in out
    for line in out.splitlines():
        json.loads(line)  # every log line is JSON
