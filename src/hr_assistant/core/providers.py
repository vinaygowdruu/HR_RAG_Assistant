"""Model providers behind small interfaces, chosen by config.

* ``openai``  - real models through LangChain (works with any OpenAI-compatible endpoint via
  ``OPENAI_BASE_URL``, e.g. Azure OpenAI, Groq, vLLM or Ollama's OpenAI API).
* ``fake``    - deterministic, offline stand-ins used by tests and for a no-key local demo.
  They are heuristic and are not a substitute for a real model.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from .settings import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

# ---------------------------------------------------------------------------- embeddings


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "under",
        "up",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
        "am",
        "any",
        "all",
        "about",
        "after",
        "before",
        "also",
        "each",
        "get",
        "got",
        "into",
        "per",
    ]
)


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


class HashingEmbedder:
    """Bag-of-words feature hashing. Deterministic and offline; similarity ~ word overlap."""

    def __init__(self, dim: int):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = [_stem(w) for w in tokenize(text)]
        for token in words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]:
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class OpenAIEmbedder:
    def __init__(self, settings: Settings, batch_size: int = 64):
        from langchain_openai import OpenAIEmbeddings

        self.dim = settings.embedding_dim
        self._batch = batch_size
        self._client = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            dimensions=settings.embedding_dim if "text-embedding-3" in settings.embedding_model else None,
            max_retries=3,
            timeout=settings.llm_timeout_s,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            out.extend(self._client.embed_documents(texts[i : i + self._batch]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)


@lru_cache(maxsize=4)
def _embedder_for(provider: str, model: str, dim: int) -> Embedder:
    settings = get_settings()
    if provider == "fake":
        return HashingEmbedder(dim)
    return OpenAIEmbedder(settings)


def get_embedder() -> Embedder:
    s = get_settings()
    return _embedder_for(s.embedding_provider, s.embedding_model, s.embedding_dim)


# ---------------------------------------------------------------------------- chat models


@dataclass
class LLMResult:
    parsed: Any
    model: str
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass
class UsageTracker:
    tokens_in: int = 0
    tokens_out: int = 0
    models: list[str] = field(default_factory=list)

    def add(self, result: LLMResult) -> None:
        self.tokens_in += result.tokens_in
        self.tokens_out += result.tokens_out
        if result.model not in self.models:
            self.models.append(result.model)


class ChatLLM(Protocol):
    def structured(
        self,
        task: str,
        system: str,
        user: str,
        schema: type[T],
        *,
        role: str = "answer",
        payload: dict | None = None,
    ) -> LLMResult: ...

    def text(
        self, task: str, system: str, user: str, *, role: str = "grader", payload: dict | None = None
    ) -> LLMResult: ...


class OpenAIChat:
    """LangChain ``ChatOpenAI`` with timeouts, retries and an optional fallback model."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @lru_cache(maxsize=8)  # noqa: B019 - one instance per process
    def _model(self, role: str):
        from langchain_openai import ChatOpenAI

        s = self.settings
        name = s.answer_model if role == "answer" else s.grader_model
        common = dict(
            api_key=s.openai_api_key,
            base_url=s.openai_base_url,
            timeout=s.llm_timeout_s,
            max_retries=s.llm_max_retries,
            temperature=0,
        )
        primary = ChatOpenAI(model=name, **common)
        fallback = ChatOpenAI(model=s.fallback_model, **common) if s.fallback_model else None
        return name, primary, fallback

    def structured(self, task, system, user, schema, *, role="answer", payload=None) -> LLMResult:
        name, primary, fallback = self._model(role)
        runnable = primary.with_structured_output(schema, method="function_calling", include_raw=True)
        if fallback is not None:
            runnable = runnable.with_fallbacks(
                [fallback.with_structured_output(schema, method="function_calling", include_raw=True)]
            )
        out = runnable.invoke(
            [("system", system), ("human", user)], config={"run_name": task, "tags": [task, role]}
        )
        if out.get("parsing_error") or out.get("parsed") is None:
            raise ValueError(f"structured output failed for {task}: {out.get('parsing_error')}")
        usage = getattr(out.get("raw"), "usage_metadata", None) or {}
        return LLMResult(out["parsed"], name, usage.get("input_tokens", 0), usage.get("output_tokens", 0))

    def text(self, task, system, user, *, role="grader", payload=None) -> LLMResult:
        name, primary, fallback = self._model(role)
        runnable = primary.with_fallbacks([fallback]) if fallback is not None else primary
        msg = runnable.invoke(
            [("system", system), ("human", user)], config={"run_name": task, "tags": [task, role]}
        )
        usage = getattr(msg, "usage_metadata", None) or {}
        return LLMResult(
            str(msg.content).strip(), name, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        )


class FakeChat:
    """Heuristic offline model. Uses ``payload`` (structured inputs) instead of reading prompts."""

    model = "fake-extractive"

    def text(self, task, system, user, *, role="grader", payload=None) -> LLMResult:
        payload = payload or {}
        if task == "condense":
            q = payload["question"]
            history = payload.get("history_user_turns") or []
            if history and re.search(r"\b(it|they|them|that|this|those|these|also|and)\b", q.lower()):
                return LLMResult(f"{history[-1]} {q}", self.model)
            return LLMResult(q, self.model)
        if task == "rewrite":
            q = payload["question"]
            extra = []
            for word, syn in _SYNONYMS.items():
                if word in q.lower():
                    extra.append(syn)
            return LLMResult(f"{q} {' '.join(extra)}".strip(), self.model)
        if task == "multi_query":
            q = payload["question"]
            terms = " ".join(w for w in tokenize(q) if w not in _GENERIC)
            synonyms = " ".join(syn for word, syn in _SYNONYMS.items() if word in q.lower())
            variants = [
                f"{terms} {synonyms}".strip(),
                f"{terms} policy rules",
                f"{synonyms or terms} eligibility",
            ]
            return LLMResult("\n".join(variants[: payload.get("n", 3)]), self.model)
        return LLMResult("", self.model)

    def structured(self, task, system, user, schema, *, role="answer", payload=None) -> LLMResult:
        from .schemas import AnswerDraft, EvidenceGrade, SentenceSupport, SupportVerdicts

        payload = payload or {}
        question: str = payload.get("question", "")
        sources: list[dict] = payload.get("sources", [])
        q_terms = {_stem(w) for w in tokenize(question) if len(w) > 2 and w not in _GENERIC}

        def overlap(text: str) -> int:
            return len(q_terms & {_stem(w) for w in tokenize(text)})

        if schema is EvidenceGrade:
            if len(q_terms) <= 1 and question.strip().lower().rstrip("?") in _AMBIGUOUS:
                return LLMResult(
                    EvidenceGrade(
                        grade="ambiguous",
                        clarifying_question=_AMBIGUOUS[question.strip().lower().rstrip("?")],
                    ),
                    self.model,
                )
            need = 1 if len(q_terms) <= 2 else 2
            relevant = [s["n"] for s in sources if overlap(s["text"] + " " + s.get("section", "")) >= need]
            return LLMResult(
                EvidenceGrade(grade="relevant" if relevant else "irrelevant", relevant_sources=relevant),
                self.model,
            )

        if schema is AnswerDraft:
            exclude = set(payload.get("unsupported_sentences", []))
            picked: list[tuple[int, str]] = []
            for s in sources:
                for sent in re.split(r"(?<=[.!?])\s+|\n+", s["text"]):
                    sent = sent.strip(" -•")
                    if len(sent) < 25 or sent in exclude:
                        continue
                    score = overlap(sent)
                    if score >= max(1, min(2, len(q_terms) // 2)):
                        picked.append((score * 100 - len(picked), f"{sent} [{s['n']}]"))
            picked.sort(reverse=True)
            sentences = [p[1] for p in picked[:3]]
            if not sentences:
                draft = AnswerDraft(status="no_evidence", answer="", used_sources=[])
            else:
                used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", " ".join(sentences))})
                draft = AnswerDraft(status="answered", answer=" ".join(sentences), used_sources=used)
            return LLMResult(draft, self.model)

        if schema is SupportVerdicts:
            # supported when most of the sentence's content words appear in the passages it cites
            texts = {src["n"]: src["text"] for src in sources}
            verdicts = []
            for item in payload.get("sentences", []):
                pool = [texts[n] for n in item.get("cited") or texts if n in texts]
                vocab = {_stem(w) for t in pool for w in tokenize(t)}
                words = {_stem(w) for w in tokenize(item["text"]) if len(w) > 2 and not w.isdigit()}
                share = len(words & vocab) / len(words) if words else 1.0
                ok = share >= 0.6
                verdicts.append(
                    SentenceSupport(n=item["n"], supported=ok, reason=None if ok else "not in the sources")
                )
            return LLMResult(SupportVerdicts(verdicts=verdicts), self.model)

        raise NotImplementedError(f"FakeChat has no behaviour for {schema.__name__}")


_GENERIC = frozenset(
    ["company", "companies", "employee", "employees", "policy", "policies", "staff", "rule", "rules", "days"]
)

_SYNONYMS = {
    "vacation": "annual leave earned leave",
    "holiday": "annual leave",
    "time off": "leave",
    "baby": "maternity paternity leave",
    "remote": "work from home",
    "wfh": "work from home",
    "resign": "resignation notice period final settlement",
    "quit": "resignation notice period",
    "medical": "health insurance hospitalisation",
    "trip": "travel per diem",
}

_AMBIGUOUS = {
    "leave": "Which leave type do you mean: annual, sick, casual, maternity or paternity leave?",
    "insurance": "Do you mean health (mediclaim), term life or personal accident insurance?",
    "allowance": "Which allowance do you mean: travel per diem, internet for work from home, or relocation?",
    "policy": "Which policy are you asking about: leave, gratuity, insurance, travel, work from home or final settlement?",
}


@lru_cache(maxsize=2)
def _llm_for(provider: str) -> ChatLLM:
    if provider == "fake":
        return FakeChat()
    return OpenAIChat(get_settings())


def get_llm() -> ChatLLM:
    return _llm_for(get_settings().llm_provider)
