"""Document administration (doc_admin), policy file download (employees) and reviewer views."""

from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select

from ...core.db import Document, DocumentVersion, EvalRun, Feedback, IngestionJob, MessageLog, session_scope
from ...core.schemas import DocumentOut, DocumentVersionOut, UploadAccepted
from ...core.settings import get_settings
from ...ingestion.pipeline import CATEGORIES, register_document, retire_document, run_job
from ..deps import Principal, get_principal, require_role

router = APIRouter(prefix="/v1", tags=["documents"])


def _doc_out(doc: Document, s) -> DocumentOut:
    versions = []
    for v in sorted(doc.versions, key=lambda v: v.version_no, reverse=True):
        job = s.scalar(
            select(IngestionJob)
            .where(IngestionJob.version_id == v.id)
            .order_by(IngestionJob.created_at.desc())
        )
        versions.append(
            DocumentVersionOut(
                id=v.id,
                version_no=v.version_no,
                filename=v.filename,
                status=v.status,
                is_current=v.is_current,
                effective_from=v.effective_from,
                page_count=v.page_count,
                chunk_count=v.chunk_count,
                uploaded_by=v.uploaded_by,
                created_at=v.created_at,
                last_error=f"{job.error_code}: {job.error_detail}"
                if job and job.status == "failed"
                else None,
            )
        )
    current = next((v for v in versions if v.is_current), None)
    status = current.status if current else (versions[0].status if versions else "empty")
    return DocumentOut(
        id=doc.id,
        title=doc.title,
        category=doc.category,
        current_version=current.version_no if current else None,
        status=status,
        versions=versions,
    )


def _accept_upload(
    file: UploadFile,
    background: BackgroundTasks,
    user: str,
    *,
    document_id: str | None,
    title: str | None,
    category: str,
    effective_from: date | None,
) -> UploadAccepted:
    settings = get_settings()
    if category not in CATEGORIES:
        raise HTTPException(422, detail=f"category must be one of {sorted(CATEGORIES)}")
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, detail="only PDF files are accepted")
    limit = settings.max_upload_mb * 1024 * 1024
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        size = 0
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                raise HTTPException(413, detail=f"file is larger than {settings.max_upload_mb} MB")
            tmp.write(chunk)
        tmp_path = Path(tmp.name)
    try:
        if not tmp_path.read_bytes()[:5].startswith(b"%PDF"):
            raise HTTPException(415, detail="file is not a valid PDF")
        reg = register_document(
            tmp_path,
            document_id=document_id,
            title=title,
            category=category,
            effective_from=effective_from,
            uploaded_by=user,
            original_filename=file.filename,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    if not reg.duplicate and settings.ingest_inline:
        background.add_task(run_job, reg.job_id)
    return UploadAccepted(
        document_id=reg.document_id,
        version_id=reg.version_id,
        job_id=reg.job_id,
        status="duplicate" if reg.duplicate else "queued",
        duplicate=reg.duplicate,
    )


@router.post("/documents", response_model=UploadAccepted, status_code=202)
def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    title: str = Form(...),
    category: str = Form("other"),
    effective_from: date | None = Form(None),
    document_id: str | None = Form(None),
    p: Principal = Depends(require_role("doc_admin")),
) -> UploadAccepted:
    return _accept_upload(
        file,
        background,
        p.user_id,
        document_id=document_id,
        title=title,
        category=category,
        effective_from=effective_from,
    )


@router.post("/documents/{document_id}/versions", response_model=UploadAccepted, status_code=202)
def upload_version(
    document_id: str,
    background: BackgroundTasks,
    file: UploadFile = File(...),
    effective_from: date | None = Form(None),
    p: Principal = Depends(require_role("doc_admin")),
) -> UploadAccepted:
    with session_scope() as s:
        doc = s.get(Document, document_id)
        if doc is None:
            raise HTTPException(404, detail="document not found")
        title, category = doc.title, doc.category
    return _accept_upload(
        file,
        background,
        p.user_id,
        document_id=document_id,
        title=title,
        category=category,
        effective_from=effective_from,
    )


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(
    p: Principal = Depends(require_role("doc_admin", "hr_agent", "reviewer")),
) -> list[DocumentOut]:
    with session_scope() as s:
        return [_doc_out(d, s) for d in s.scalars(select(Document).order_by(Document.title))]


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, p: Principal = Depends(require_role("doc_admin", "hr_agent", "reviewer"))):
    with session_scope() as s:
        doc = s.get(Document, document_id)
        if doc is None:
            raise HTTPException(404, detail="document not found")
        return _doc_out(doc, s)


@router.get("/jobs/{job_id}")
def get_job(job_id: str, p: Principal = Depends(require_role("doc_admin"))) -> dict:
    with session_scope() as s:
        job = s.get(IngestionJob, job_id)
        if job is None:
            raise HTTPException(404, detail="job not found")
        return {
            "id": job.id,
            "version_id": job.version_id,
            "status": job.status,
            "step": job.step,
            "error_code": job.error_code,
            "error_detail": job.error_detail,
            "report": job.report,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
        }


@router.post("/jobs/{job_id}/retry", status_code=202)
def retry_job(
    job_id: str, background: BackgroundTasks, p: Principal = Depends(require_role("doc_admin"))
) -> dict:
    with session_scope() as s:
        job = s.get(IngestionJob, job_id)
        if job is None:
            raise HTTPException(404, detail="job not found")
        if job.status != "failed":
            raise HTTPException(409, detail="only failed jobs can be retried")
        job.status, job.step, job.error_code, job.error_detail = "queued", "queued", None, None
    if get_settings().ingest_inline:
        background.add_task(run_job, job_id)
    return {"id": job_id, "status": "queued"}


@router.delete("/documents/{document_id}", status_code=204)
def retire(document_id: str, p: Principal = Depends(require_role("doc_admin"))) -> Response:
    if not retire_document(document_id):
        raise HTTPException(404, detail="document not found")
    return Response(status_code=204)


@router.get("/documents/{document_id}/file")
def download(document_id: str, version: int | None = None, p: Principal = Depends(get_principal)):
    """Approved policy PDFs are readable by every employee (used by the citation viewer)."""
    with session_scope() as s:
        q = select(DocumentVersion).where(DocumentVersion.document_id == document_id)
        q = (
            q.where(DocumentVersion.version_no == version)
            if version
            else q.where(DocumentVersion.is_current.is_(True))
        )
        v = s.scalar(q)
        if v is None or (not v.is_current and not p.has("doc_admin", "hr_agent", "reviewer")):
            raise HTTPException(404, detail="file not found")
        path, name = v.storage_uri, v.filename
    if not Path(path).exists():
        raise HTTPException(404, detail="file missing from storage")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=name,
        headers={"Content-Disposition": f'inline; filename="{name}"'},
    )


# ------------------------------------------------------------------ reviewer views


@router.get("/review/feedback")
def review_feedback(
    rating: int | None = -1, limit: int = 100, p: Principal = Depends(require_role("reviewer", "hr_agent"))
) -> list[dict]:
    with session_scope() as s:
        q = select(Feedback, MessageLog).join(MessageLog, MessageLog.id == Feedback.message_id)
        if rating is not None:
            q = q.where(Feedback.rating == rating)
        rows = s.execute(q.order_by(Feedback.created_at.desc()).limit(min(limit, 500))).all()
        return [
            {
                "feedback_id": f.id,
                "rating": f.rating,
                "reason": f.reason,
                "comment": f.comment,
                "created_at": f.created_at,
                "message_id": m.id,
                "question": m.question_redacted,
                "answer": m.answer_redacted,
                "status": m.status,
                "citations": m.citations,
                "trace_id": m.trace_id,
                "model": m.model,
                "prompt_version": m.prompt_version,
            }
            for f, m in rows
        ]


@router.get("/review/stats")
def review_stats(p: Principal = Depends(require_role("reviewer", "hr_agent"))) -> dict:
    with session_scope() as s:
        by_status = dict(s.execute(select(MessageLog.status, func.count()).group_by(MessageLog.status)).all())
        total = sum(by_status.values())
        up = s.scalar(select(func.count()).select_from(Feedback).where(Feedback.rating == 1)) or 0
        down = s.scalar(select(func.count()).select_from(Feedback).where(Feedback.rating == -1)) or 0
        p95 = None
        lat = sorted(s.scalars(select(MessageLog.latency_ms)).all())
        if lat:
            p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))]
        return {
            "answers": total,
            "by_status": by_status,
            "abstention_rate": round(by_status.get("no_evidence", 0) / total, 3) if total else None,
            "helpful_votes": up,
            "unhelpful_votes": down,
            "helpful_rate": round(up / (up + down), 3) if up + down else None,
            "latency_p95_ms": p95,
        }


@router.get("/review/eval-runs")
def eval_runs(limit: int = 20, p: Principal = Depends(require_role("reviewer"))) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit)).all()
        return [
            {
                "id": r.id,
                "dataset_version": r.dataset_version,
                "git_sha": r.git_sha,
                "config_hash": r.config_hash,
                "metrics": r.metrics,
                "duration_s": r.duration_s,
                "created_at": r.created_at,
            }
            for r in rows
        ]
