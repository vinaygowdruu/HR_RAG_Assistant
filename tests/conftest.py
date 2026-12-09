"""Test setup: offline providers, a temporary SQLite database, and the sample policies ingested once."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="hr-assistant-tests-"))
TEST_CONFIG = TMP / "test.yaml"
TEST_CONFIG.write_text(
    "extends: {}\nretrieval:\n  rerank: false\n".format((ROOT / "configs" / "base.yaml").as_posix()),
    encoding="utf-8",
)

os.environ.update(
    ENVIRONMENT="test",
    # Set TEST_DATABASE_URL / TEST_CHECKPOINT_URL to run the suite against Postgres + pgvector.
    DATABASE_URL=os.environ.get("TEST_DATABASE_URL", f"sqlite:///{(TMP / 'app.db').as_posix()}"),
    CHECKPOINT_URL=os.environ.get("TEST_CHECKPOINT_URL", f"sqlite:///{(TMP / 'checkpoints.db').as_posix()}"),
    STORAGE_DIR=str(TMP / "store"),
    LLM_PROVIDER="fake",
    EMBEDDING_PROVIDER="fake",
    EMBEDDING_DIM="256",
    RUN_CONFIG_PATH=str(TEST_CONFIG),
    AUTH_MODE="api_key",
    API_KEYS="emp-key:alice:employee,emp2-key:bob:employee,admin-key:dana:doc_admin|reviewer",
    RATE_LIMIT_PER_MINUTE="1000",
    INGEST_INLINE="true",
    LOG_LEVEL="WARNING",
)

sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

SAMPLES = ROOT / "data" / "raw"


def _ensure_sample_pdfs() -> None:
    if all((SAMPLES / f"{n}.pdf").exists() for n in ("leave-policy", "gratuity-policy", "travel-policy")):
        return
    from make_sample_pdfs import build
    from sample_policies import POLICIES

    SAMPLES.mkdir(parents=True, exist_ok=True)
    for p in POLICIES:
        build(p, SAMPLES)


@pytest.fixture(scope="session", autouse=True)
def corpus():
    """Ingest the sample policies once for the whole session."""
    _ensure_sample_pdfs()
    from sample_policies import POLICIES

    from hr_assistant.core.db import init_db
    from hr_assistant.ingestion.pipeline import ingest_file

    init_db()
    for p in POLICIES:
        reg, report = ingest_file(
            SAMPLES / f"{p['id']}.pdf",
            document_id=p["id"],
            title=p["title"],
            category=p["category"],
            effective_from=date.fromisoformat(p["effective_from"]),
        )
        assert "error" not in report, report
    yield
    shutil.rmtree(TMP, ignore_errors=True)


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from hr_assistant.api.deps import reset_singletons
    from hr_assistant.api.main import create_app

    reset_singletons()
    with TestClient(create_app()) as c:
        yield c


EMP = {"X-API-Key": "emp-key"}
EMP2 = {"X-API-Key": "emp2-key"}
ADMIN = {"X-API-Key": "admin-key"}
