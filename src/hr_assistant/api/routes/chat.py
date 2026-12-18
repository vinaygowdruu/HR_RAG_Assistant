"""Chat endpoints: full response and Server-Sent Events streaming."""

from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from ...agent.service import AssistantService, ThreadAccessError
from ...core.logging import get_logger, request_id_var
from ...core.schemas import ChatRequest, ChatResponse, Citation
from ..deps import Principal, get_service, rate_limited

router = APIRouter(prefix="/v1", tags=["chat"])
log = get_logger(__name__)


def _filters(body: ChatRequest, svc: AssistantService) -> dict | None:
    """Validated per-turn filters, or None. Unknown or retired document ids are a 422, not an empty answer."""
    f = body.filters
    if f is None or not f.active:
        return None
    unknown = svc.unknown_documents(f.document_ids)
    if unknown:
        raise HTTPException(422, detail=f"unknown or retired document_ids: {', '.join(unknown)}")
    return f.model_dump()


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest, p: Principal = Depends(rate_limited), svc: AssistantService = Depends(get_service)
) -> ChatResponse:
    turn = svc.ask(p.user_id, body.message, body.thread_id, _filters(body, svc))
    return ChatResponse(
        request_id=request_id_var.get() or "",
        thread_id=turn.thread_id,
        message_id=turn.message_id,
        status=turn.status,
        answer=turn.answer,
        citations=[Citation(**c) for c in turn.citations],
        disclaimer=turn.disclaimer,
        hr_contact=turn.hr_contact,
        trace_id=turn.trace_id,
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/chat/stream")
def chat_stream(
    body: ChatRequest, p: Principal = Depends(rate_limited), svc: AssistantService = Depends(get_service)
) -> StreamingResponse:
    # Validate filters and resolve ownership before streaming starts, so errors get a clean status code.
    filters = _filters(body, svc)
    if body.thread_id:
        svc.resolve_thread(p.user_id, body.thread_id, body.message)
    rid = request_id_var.get() or ""

    def events() -> Iterator[str]:
        try:
            for event, data in svc.ask_stream(p.user_id, body.message, body.thread_id, filters):
                yield _sse(event, data)
        except ThreadAccessError:
            yield _sse(
                "error", {"code": "FORBIDDEN", "message": "thread not owned by the caller", "request_id": rid}
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("stream failed")
            yield _sse(
                "error", {"code": "UPSTREAM_UNAVAILABLE", "message": type(exc).__name__, "request_id": rid}
            )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": rid},
    )
