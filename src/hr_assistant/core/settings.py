"""Application settings, loaded from environment variables (and an optional .env file).

Retrieval and agent tuning knobs live in YAML files under ``configs/`` so the evaluation
pipeline can sweep them without touching code.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RetrievalConfig(BaseModel):
    vector_k: int = 20
    bm25_k: int = 20
    rrf_k: int = 60
    weight_vector: float = 0.6
    weight_bm25: float = 0.4
    use_vector: bool = True
    use_bm25: bool = True
    rerank: bool = True
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    rerank_candidates: int = 20
    final_k: int = 6
    min_rerank_score: float = 0.30
    min_fused_score: float = 0.0
    compression: bool = False
    compression_threshold: float = 0.5
    multi_query: bool = False  # also search LLM rephrasings of the question and fuse with RRF
    multi_query_count: int = 3
    parent_child: bool = False  # search small child passages, return the parent chunk they belong to
    multi_query_weight: float = 1.0  # RRF weight of each rephrasing relative to the original query


class AgentConfig(BaseModel):
    query_condense: bool = True
    history_turns: int = 4
    corrective: bool = True  # CRAG-style grade / rewrite / clarify
    max_rewrites: int = 1
    max_revisions: int = 1
    support_check: bool = False  # model pass that verifies every answer sentence against its sources
    support_check_max_sentences: int = 12
    request_budget_s: float = 25.0
    recursion_limit: int = 12


class ChunkingConfig(BaseModel):
    target_tokens: int = 500
    max_tokens: int = 600
    overlap_tokens: int = 80
    min_section_tokens: int = 40  # sections shorter than this merge with the next one
    child_tokens: int = 120  # size of the child passages used by retrieval.parent_child


class RunConfig(BaseModel):
    """Tunable behaviour. Hashed and stored with every eval run."""

    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    prompt_version: str = "v1"

    def config_hash(self) -> str:
        raw = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:12]

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> RunConfig:
        if not path:
            return cls()
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        base = data.pop("extends", None)
        merged: dict = {}
        if base:
            merged = cls.from_yaml(Path(path).parent / base).model_dump()
        _deep_merge(merged, data)
        return cls.model_validate(merged)


def _deep_merge(dst: dict, src: dict) -> dict:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], value)
        else:
            dst[key] = value
    return dst


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "HR Policy Assistant"
    environment: Literal["dev", "test", "staging", "prod"] = "dev"
    log_level: str = "INFO"

    # Storage
    database_url: str = "sqlite:///./data/hr_assistant.db"
    checkpoint_url: str = "sqlite:///./data/checkpoints.db"
    storage_dir: str = "./data/store"

    # Providers
    llm_provider: Literal["openai", "fake"] = "openai"
    embedding_provider: Literal["openai", "fake"] = "openai"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    answer_model: str = "gpt-4.1-mini"
    grader_model: str = "gpt-4.1-nano"
    fallback_model: str | None = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    llm_timeout_s: float = 20.0
    llm_max_retries: int = 2

    # Behaviour
    run_config_path: str | None = "configs/base.yaml"
    hr_contact: str = "HR Helpdesk: hr-help@yourcompany.example (ext. 4040)"
    disclaimer: str = "Informational only. HR makes final decisions on individual cases."
    retention_days: int = 90

    # API
    auth_mode: Literal["none", "api_key", "jwt"] = "api_key"
    api_keys: str = ""  # "key:user_id:role1|role2,key2:user2:employee"
    jwt_secret: str | None = None
    jwt_algorithm: str = "HS256"
    jwt_audience: str | None = None
    jwt_issuer: str | None = None
    cors_origins: str = "http://localhost:3000"
    rate_limit_per_minute: int = 30
    max_upload_mb: int = 25
    ingest_inline: bool = True  # run ingestion in the API process (dev); False = separate worker

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def run_config(self) -> RunConfig:
        path = self.run_config_path
        if path and Path(path).exists():
            return RunConfig.from_yaml(path)
        return RunConfig()


@lru_cache
def get_settings() -> Settings:
    return Settings()
