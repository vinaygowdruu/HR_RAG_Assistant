"""Threads, history, feedback and citation lookup for employees."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import select

from ...agent.service import AssistantService
from ...core.db import Chunk, Document, DocumentVersion, Feedback, MessageLog, Thread, session_scope
from ...core.schemas import CitationDetail, FeedbackIn, MessageOut, ThreadOut
from ..deps import Principal, get_principal, get_service

router = APIRouter(prefix="/v1", tags=["threads"])


@router.get("/threads", response_model=list[ThreadOut])
def list_threads(p: Principal = Depends(get_principal), limit: int = 50) -> list[ThreadOut]:
    with session_scope() as s:
        rows = s.scalars(
            select(Thread)
            .where(Thread.user_id == p.user_id)
            .order_by(Thread.last_active_at.desc())
            .limit(min(limit, 200))
        ).all()
        return [
            ThreadOut(id=t.id, title=t.title, created_at=t.created_at, last_active_at=t.last_active_at)
            for t in rows
        ]


@router.get("/threads/{thread_id}/messages", response_model=list[MessageOut])
def thread_messages(
    thread_id: str, p: Principal = Depends(get_principal), svc: AssistantService = Depends(get_service)
) -> list[MessageOut]:
    return [MessageOut(**m) for m in svc.history(p.user_id, thread_id)]


@router.patch("/threads/{thread_id}", response_model=ThreadOut)
def rename_thread(
    thread_id: str,
    body: dict,
    p: Principal = Depends(get_principal),
    svc: AssistantService = Depends(get_service),
) -> ThreadOut:
    svc.assert_owner(p.user_id, thread_id)
    title = str(body.get("title", "")).strip()[:120]
    if not title:
        raise HTTPException(422, detail="title is required")
    with session_scope() as s:
        t = s.get(Thread, thread_id)
        t.title = title
        return ThreadOut(id=t.id, title=t.title, created_at=t.created_at, last_active_at=t.last_active_at)


@router.delete("/threads/{thread_id}", status_code=204)
def delete_thread(
    thread_id: str, p: Principal = Depends(get_principal), svc: AssistantService = Depends(get_service)
) -> Response:
    svc.delete_thread(p.user_id, thread_id)
    return Response(status_code=204)


@router.post("/messages/{message_id}/feedback", status_code=204)
def feedback(message_id: str, body: FeedbackIn, p: Principal = Depends(get_principal)) -> Response:
    with session_scope() as s:
        msg = s.get(MessageLog, message_id)
        if msg is None or msg.user_id != p.user_id:
            raise HTTPException(404, detail="message not found")
        existing = s.scalar(
            select(Feedback).where(Feedback.message_id == message_id, Feedback.user_id == p.user_id)
        )
        if existing:
            existing.rating, existing.reason, existing.comment = body.rating, body.reason, body.comment
        else:
            s.add(
                Feedback(
                    message_id=message_id,
                    user_id=p.user_id,
                    rating=body.rating,
                    reason=body.reason,
                    comment=body.comment,
                )
            )
    return Response(status_code=204)


@router.get("/citations/{chunk_id}", response_model=CitationDetail)
def citation(chunk_id: str, p: Principal = Depends(get_principal)) -> CitationDetail:
    with session_scope() as s:
        row = s.execute(
            select(Chunk, DocumentVersion, Document)
            .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.id == chunk_id)
        ).first()
        if row is None:
            raise HTTPException(
                404, detail="passage not found (the document may have been replaced or retired)"
            )
        c, v, d = row
        return CitationDetail(
            chunk_id=c.id,
            document_id=d.id,
            title=d.title,
            version=v.version_no,
            page_start=c.page_start,
            page_end=c.page_end,
            section=c.section_path,
            text=c.text,
            is_current=v.is_current,
        )
