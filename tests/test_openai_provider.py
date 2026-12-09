"""Exercise the real OpenAI provider classes against a local OpenAI-compatible stub server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hr_assistant.core.providers import HashingEmbedder, OpenAIChat, OpenAIEmbedder
from hr_assistant.core.schemas import AnswerDraft, EvidenceGrade
from hr_assistant.core.settings import Settings

CALLS: list[dict] = []


class _Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def _send(self, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):  # noqa: N802
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CALLS.append({"path": self.path, "body": req})
        usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        if self.path.endswith("/embeddings"):
            inputs = req["input"] if isinstance(req["input"], list) else [req["input"]]
            emb = HashingEmbedder(8)
            data = [
                {"object": "embedding", "index": i, "embedding": emb.embed_query(str(x))}
                for i, x in enumerate(inputs)
            ]
            return self._send({"object": "list", "data": data, "model": req["model"], "usage": usage})
        tools = req.get("tools") or []
        message: dict = {"role": "assistant", "content": "Can unused annual leave be carried forward?"}
        if tools:
            name = tools[0]["function"]["name"]
            args = (
                {
                    "status": "answered",
                    "answer": "Up to 10 days can be carried forward [1].",
                    "used_sources": [1],
                    "unanswered_parts": [],
                }
                if name == "AnswerDraft"
                else {"grade": "relevant", "relevant_sources": [1]}
            )
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        self._send(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": req["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": usage,
            }
        )


@pytest.fixture(scope="module")
def stub_settings():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Settings(
        openai_api_key="sk-test",
        openai_base_url=f"http://127.0.0.1:{server.server_port}/v1",
        embedding_dim=8,
        embedding_model="text-embedding-3-small",
        fallback_model=None,
        llm_max_retries=0,
    )
    server.shutdown()


def test_structured_answer_and_grade(stub_settings):
    chat = OpenAIChat(stub_settings)
    res = chat.structured("generate", "system", "user", AnswerDraft, role="answer")
    assert isinstance(res.parsed, AnswerDraft) and res.parsed.used_sources == [1]
    assert res.tokens_in == 11 and res.tokens_out == 7 and res.model == stub_settings.answer_model
    grade = chat.structured("grade", "system", "user", EvidenceGrade, role="grader").parsed
    assert grade.grade == "relevant"
    sent = [c for c in CALLS if c["path"].endswith("/chat/completions")][-1]["body"]
    assert sent["model"] == stub_settings.grader_model and sent["temperature"] == 0


def test_plain_text_call(stub_settings):
    res = OpenAIChat(stub_settings).text("condense", "system", "user")
    assert res.parsed.startswith("Can unused annual leave")


def test_embeddings_batching(stub_settings):
    emb = OpenAIEmbedder(stub_settings, batch_size=2)
    vectors = emb.embed_documents(["a", "b", "c"])
    assert len(vectors) == 3 and len(vectors[0]) == 8
    assert len(emb.embed_query("leave")) == 8
