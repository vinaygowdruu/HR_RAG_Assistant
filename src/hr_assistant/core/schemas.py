"""Shared Pydantic schemas: retrieval results, agent output and API contracts."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

AnswerStatus = Literal["answered", "partial", "conflicting", "no_evidence", "clarify"]
Category = Literal["leave", "gratuity", "insurance", "travel", "wfh", "settlement", "conduct", "other"]
THREAD_ID_PATTERN = r"^[A-Za-z0-9:_\-]{8,160}$"
DocumentId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    version_id: str
    doc_title: str
    version_no: int
    category: str
    section_path: str
    page_start: int
    page_end: int
    text: str
    effective_from: date | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None

    @property
    def best_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.fused_score


class AnswerDraft(BaseModel):
    """What the answer model must return (structured output)."""

    status: Literal["answered", "partial", "conflicting", "no_evidence"] = Field(
        description="answered = fully supported; partial = only part supported; "
        "conflicting = current sources disagree; no_evidence = sources do not answer."
    )
    answer: str = Field(
        description="Plain-English answer. Mark each factual sentence with [n] source markers."
    )
    used_sources: list[int] = Field(default_factory=list, description="Source numbers actually relied on.")
    unanswered_parts: list[str] = Field(
        default_factory=list, description="Parts of the question the sources do not cover."
    )


class EvidenceGrade(BaseModel):
    grade: Literal["relevant", "irrelevant", "ambiguous"]
    relevant_sources: list[int] = Field(default_factory=list)
    clarifying_question: str | None = None


class SentenceSupport(BaseModel):
    n: int = Field(description="Sentence number.")
    supported: bool = Field(
        description="True only if the cited passages (or, with no citation, any passage) state this."
    )
    reason: str | None = Field(default=None, description="For unsupported sentences: what is missing.")


class SupportVerdicts(BaseModel):
    """What the support check model must return: one verdict per answer sentence."""

    verdicts: list[SentenceSupport] = Field(default_factory=list)


class Citation(BaseModel):
    n: int
    chunk_id: str
    document_id: str
    title: str
    version: int
    page: int
    page_end: int
    section: str
    snippet: str


# ------------------------------------------------------------------ API: chat


class ChatFilters(BaseModel):
    """Restrict retrieval for one turn. Empty lists mean "no restriction"; both lists must match."""

    categories: list[Category] = Field(
        default_factory=list, max_length=8, description="Only search documents in these categories."
    )
    document_ids: list[DocumentId] = Field(
        default_factory=list, max_length=20, description="Only search these documents (ids are slugs)."
    )

    @field_validator("categories", "document_ids")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(v))

    @property
    def active(self) -> bool:
        return bool(self.categories or self.document_ids)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = Field(default=None, pattern=THREAD_ID_PATTERN)
    filters: ChatFilters | None = None

    @field_validator("message")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message must not be blank")
        return v


class ChatResponse(BaseModel):
    request_id: str
    thread_id: str
    message_id: str
    status: AnswerStatus
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    disclaimer: str | None = None
    hr_contact: str | None = None
    trace_id: str | None = None


class ThreadOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    last_active_at: datetime


class MessageOut(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    message_id: str | None = None
    status: AnswerStatus | None = None
    citations: list[Citation] = Field(default_factory=list)
    disclaimer: str | None = None
    hr_contact: str | None = None


class FeedbackIn(BaseModel):
    rating: Literal[1, -1]
    reason: Literal["wrong", "outdated", "incomplete", "unclear", "other"] | None = None
    comment: str | None = Field(default=None, max_length=1000)


class CitationDetail(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    version: int
    page_start: int
    page_end: int
    section: str
    text: str
    is_current: bool


# ------------------------------------------------------------------ API: documents


class DocumentVersionOut(BaseModel):
    id: str
    version_no: int
    filename: str
    status: str
    is_current: bool
    effective_from: date | None
    page_count: int | None
    chunk_count: int
    uploaded_by: str | None
    created_at: datetime
    last_error: str | None = None


class DocumentOut(BaseModel):
    id: str
    title: str
    category: str
    current_version: int | None
    status: str
    versions: list[DocumentVersionOut] = Field(default_factory=list)


class UploadAccepted(BaseModel):
    document_id: str
    version_id: str
    job_id: str
    status: str
    duplicate: bool = False


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict] = Field(default_factory=list)


class ErrorEnvelope(BaseModel):
    request_id: str
    error: ErrorBody
