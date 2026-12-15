"""Ingestion pipeline: register -> parse -> chunk -> embed -> index -> verify.

Idempotent and versioned: the same file twice is a no-op, and a new version replaces the old
one in a single transaction, so no answer ever mixes two versions of a policy.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from sqlalchemy import delete, func, select, update

from ..core.db import (
    ChildChunk,
    Chunk,
    Document,
    DocumentVersion,
    IngestionJob,
    bump_corpus_version,
    session_scope,
    utcnow,
)
from ..core.logging import get_logger, log_event
from ..core.providers import get_embedder
from ..core.settings import get_settings
from .chunk import ChunkDraft, chunk_document, chunk_id, split_children, with_header
from .parse import ParseError, parse_pdf

log = get_logger(__name__)

CATEGORIES = {"leave", "gratuity", "insurance", "travel", "wfh", "settlement", "conduct", "other"}
_SUSPICIOUS = re.compile(
    r"(ignore (all|any|the)? ?(previous|prior|above) (instructions|rules)|you are now|system prompt|"
    r"assistant (must|should) (always|never)|disregard .{0,30}instructions|reveal .{0,20}prompt)",
    re.IGNORECASE,
)


@dataclass
class Registration:
    document_id: str
    version_id: str
    job_id: str
    version_no: int
    duplicate: bool


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:64] or "document"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def register_document(
    path: str | Path,
    *,
    document_id: str | None = None,
    title: str | None = None,
    category: str = "other",
    effective_from: date | None = None,
    uploaded_by: str | None = None,
    owner_email: str | None = None,
    original_filename: str | None = None,
) -> Registration:
    """Store the file and queue an ingestion job. Returns ``duplicate=True`` if already ingested."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(src)
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {sorted(CATEGORIES)}")
    filename = original_filename or src.name
    if not filename.lower().endswith(".pdf"):
        raise ValueError("only PDF files are accepted")
    sha = file_sha256(src)
    doc_id = slugify(document_id or title or Path(filename).stem)

    with session_scope() as s:
        existing = s.scalar(select(DocumentVersion).where(DocumentVersion.file_sha256 == sha))
        if existing is not None:
            job = s.scalar(
                select(IngestionJob)
                .where(IngestionJob.version_id == existing.id)
                .order_by(IngestionJob.created_at.desc())
            )
            return Registration(
                existing.document_id, existing.id, job.id if job else "", existing.version_no, True
            )

        doc = s.get(Document, doc_id)
        if doc is None:
            doc = Document(
                id=doc_id,
                title=title or Path(filename).stem.replace("_", " ").title(),
                category=category,
                owner_email=owner_email,
            )
            s.add(doc)
        else:
            if title:
                doc.title = title
            doc.category = category or doc.category
        s.flush()
        version_no = (
            s.scalar(
                select(func.max(DocumentVersion.version_no)).where(DocumentVersion.document_id == doc_id)
            )
            or 0
        ) + 1

        store = Path(get_settings().storage_dir) / doc_id
        store.mkdir(parents=True, exist_ok=True)
        dest = store / f"v{version_no}_{re.sub(r'[^A-Za-z0-9._-]+', '_', filename)}"
        if src.resolve() != dest.resolve():
            shutil.copyfile(src, dest)

        version = DocumentVersion(
            document_id=doc_id,
            version_no=version_no,
            file_sha256=sha,
            filename=filename,
            storage_uri=str(dest),
            effective_from=effective_from,
            status="queued",
            uploaded_by=uploaded_by,
        )
        s.add(version)
        s.flush()
        job = IngestionJob(version_id=version.id)
        s.add(job)
        s.flush()
        log_event(log, "document registered", document_id=doc_id, version=version_no, job_id=job.id)
        return Registration(doc_id, version.id, job.id, version_no, False)


def _set_job(job_id: str, **fields) -> None:
    with session_scope() as s:
        s.execute(update(IngestionJob).where(IngestionJob.id == job_id).values(**fields))


def run_job(job_id: str, *, verify: bool = True) -> dict:
    """Run one ingestion job to completion. Never raises; failures are recorded on the job."""
    settings = get_settings()
    run_cfg = settings.run_config()
    cfg = run_cfg.chunking
    with session_scope() as s:
        job = s.get(IngestionJob, job_id)
        if job is None:
            raise KeyError(job_id)
        version = s.get(DocumentVersion, job.version_id)
        assert version is not None
        doc = s.get(Document, version.document_id)
        assert doc is not None
        job.status, job.step, job.started_at = "running", "parse", utcnow()
        version.status = "processing"
        version_id, version_no, path = version.id, version.version_no, version.storage_uri
        doc_id, doc_title = doc.id, doc.title

    report: dict = {}
    try:
        parsed = parse_pdf(path)
        report.update(
            page_count=parsed.page_count,
            ocr_pages=parsed.ocr_pages,
            headings=sum(1 for e in parsed.elements if e.kind == "heading"),
            tables=sum(1 for e in parsed.elements if e.kind == "table"),
        )

        _set_job(job_id, step="chunk")
        drafts: list[ChunkDraft] = chunk_document(parsed, cfg)
        if not drafts:
            raise ParseError("NO_CHUNKS", "no text chunks were produced")
        report["chunks"] = len(drafts)

        _set_job(job_id, step="embed")
        vectors = get_embedder().embed_documents([d.embedding_text(doc_title, version_no) for d in drafts])
        children: list[ChildDraft] = []
        if run_cfg.retrieval.parent_child:
            children = _embed_children(
                [
                    ParentText(
                        chunk_id(version_id, d.ordinal), d.text, doc_title, version_no, d.section_path, vec
                    )
                    for d, vec in zip(drafts, vectors, strict=True)
                ],
                cfg.child_tokens,
            )
            report["child_chunks"] = len(children)

        _set_job(job_id, step="index")
        suspicious = 0
        with session_scope() as s:
            s.execute(delete(Chunk).where(Chunk.version_id == version_id))
            for draft, vec in zip(drafts, vectors, strict=True):
                flag = bool(_SUSPICIOUS.search(draft.text))
                suspicious += flag
                s.add(
                    Chunk(
                        id=chunk_id(version_id, draft.ordinal),
                        version_id=version_id,
                        document_id=doc_id,
                        ordinal=draft.ordinal,
                        text=draft.text,
                        section_path=draft.section_path,
                        page_start=draft.page_start,
                        page_end=draft.page_end,
                        token_count=draft.token_count,
                        content_hash=draft.content_hash,
                        suspicious=flag,
                        embedding=vec,
                    )
                )
            s.flush()  # parents first: child rows reference them
            s.add_all(c.row() for c in children)
            version = s.get(DocumentVersion, version_id)
            previous = s.scalars(
                select(DocumentVersion).where(
                    DocumentVersion.document_id == doc_id,
                    DocumentVersion.is_current.is_(True),
                    DocumentVersion.id != version_id,
                )
            ).all()
            for prev in previous:
                prev.is_current = False
                prev.status = "superseded" if prev.status == "indexed" else prev.status
                if version.effective_from and not prev.effective_to:
                    prev.effective_to = version.effective_from - timedelta(days=1)
                s.execute(delete(Chunk).where(Chunk.version_id == prev.id))
            version.is_current = True
            version.status = "indexed"
            version.page_count = parsed.page_count
            version.chunk_count = len(drafts)
            report["suspicious_chunks"] = suspicious
            report["corpus_version"] = bump_corpus_version(s)

        if verify:
            _set_job(job_id, step="verify")
            report["smoke"] = _smoke_check(parsed, doc_id)

        _set_job(job_id, step="done", status="done", finished_at=utcnow(), report=report)
        log_event(
            log,
            "ingestion done",
            job_id=job_id,
            document_id=doc_id,
            **{k: v for k, v in report.items() if k != "smoke"},
        )
        return report
    except Exception as exc:  # noqa: BLE001
        code = exc.code if isinstance(exc, ParseError) else type(exc).__name__.upper()
        detail = exc.detail if isinstance(exc, ParseError) else str(exc)
        _set_job(
            job_id,
            status="failed",
            error_code=code,
            error_detail=detail[:2000],
            finished_at=utcnow(),
            report=report,
        )
        with session_scope() as s:
            v = s.get(DocumentVersion, version_id)
            if v is not None:
                v.status = "failed"
        log_event(log, "ingestion failed", level=40, job_id=job_id, error_code=code)
        return {**report, "error_code": code, "error": detail}


@dataclass
class ParentText:
    chunk_id: str
    text: str
    doc_title: str
    version_no: int
    section_path: str
    embedding: list[float] | None


@dataclass
class ChildDraft:
    chunk_id: str
    ordinal: int
    text: str
    embedding: list[float]

    def row(self) -> ChildChunk:
        return ChildChunk(
            id=f"{self.chunk_id}_{self.ordinal}",
            chunk_id=self.chunk_id,
            ordinal=self.ordinal,
            text=self.text,
            embedding=self.embedding,
        )


def _embed_children(parents: list[ParentText], child_tokens: int) -> list[ChildDraft]:
    """Split each parent into passages and embed them. Every parent gets at least one child."""
    children: list[ChildDraft] = []
    to_embed: list[tuple[ChildDraft, str]] = []
    for p in parents:
        pieces = split_children(p.text, child_tokens)
        for i, piece in enumerate(pieces):
            child = ChildDraft(p.chunk_id, i, piece, [])
            children.append(child)
            if len(pieces) == 1 and p.embedding is not None:
                child.embedding = p.embedding  # same text as the parent
            else:
                to_embed.append((child, with_header(piece, p.doc_title, p.version_no, p.section_path)))
    if to_embed:
        vectors = get_embedder().embed_documents([t for _, t in to_embed])
        for (child, _), vec in zip(to_embed, vectors, strict=True):
            child.embedding = vec
    return children


def index_children(child_tokens: int | None = None) -> dict:
    """(Re)build the child passages of every indexed chunk from the stored text.

    Lets an existing corpus switch to parent-child retrieval, or change ``child_tokens``, without
    parsing or re-uploading the documents.
    """
    size = child_tokens or get_settings().run_config().chunking.child_tokens
    with session_scope() as s:
        stmt = (
            select(
                Chunk.id,
                Chunk.text,
                Document.title,
                DocumentVersion.version_no,
                Chunk.section_path,
                Chunk.embedding,
            )
            .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
            .join(Document, Document.id == Chunk.document_id)
            .where(DocumentVersion.is_current.is_(True))
            .order_by(Chunk.document_id, Chunk.ordinal)
        )
        parents = [ParentText(*row) for row in s.execute(stmt)]
    children = _embed_children(parents, size)
    with session_scope() as s:
        # a document may have been replaced or retired while its passages were being embedded
        texts = dict(s.execute(select(Chunk.id, Chunk.text)).all())
        live = {p.chunk_id for p in parents if texts.get(p.chunk_id) == p.text}
        s.execute(delete(ChildChunk).where(ChildChunk.chunk_id.in_(live)))
        rows = [c.row() for c in children if c.chunk_id in live]
        s.add_all(rows)
        bump_corpus_version(s)
    report = {"chunks": len(live), "child_chunks": len(rows)}
    log_event(log, "child passages indexed", **report)
    return report


def _smoke_check(parsed, doc_id: str) -> dict:
    """Query with the document's own headings; record whether this document comes back."""
    from ..retrieval.retriever import get_retriever

    headings = [e.text for e in parsed.elements if e.kind == "heading" and e.level >= 1][:3]
    retriever = get_retriever()
    hits = 0
    for h in headings:
        results = retriever.search(h, apply_threshold=False)
        hits += any(r.document_id == doc_id for r in results)
    return {"queries": len(headings), "hits": hits}


def retire_document(document_id: str) -> bool:
    with session_scope() as s:
        doc = s.get(Document, document_id)
        if doc is None:
            return False
        for v in doc.versions:
            v.is_current = False
            v.status = "retired"
            s.execute(delete(Chunk).where(Chunk.version_id == v.id))
        bump_corpus_version(s)
    log_event(log, "document retired", document_id=document_id)
    return True


def queued_jobs(limit: int = 10) -> list[str]:
    with session_scope() as s:
        return list(
            s.scalars(
                select(IngestionJob.id)
                .where(IngestionJob.status == "queued")
                .order_by(IngestionJob.created_at)
                .limit(limit)
            )
        )


def ingest_file(path: str | Path, **kwargs) -> tuple[Registration, dict]:
    reg = register_document(path, **kwargs)
    if reg.duplicate:
        return reg, {"duplicate": True}
    return reg, run_job(reg.job_id)
