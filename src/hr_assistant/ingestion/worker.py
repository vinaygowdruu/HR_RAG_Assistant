"""Polling ingestion worker: picks queued jobs from the database and runs them."""

from __future__ import annotations

import time

from sqlalchemy import update

from ..core.db import IngestionJob, init_db, session_scope
from ..core.logging import configure_logging, get_logger, log_event
from ..core.settings import get_settings
from .pipeline import queued_jobs, run_job

log = get_logger(__name__)


def claim(job_id: str) -> bool:
    """Atomically move a job from queued to running so two workers never take the same job."""
    with session_scope() as s:
        result = s.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id, IngestionJob.status == "queued")
            .values(status="claimed")
        )
        return result.rowcount == 1


def run_forever(poll_seconds: float = 3.0, once: bool = False) -> int:
    processed = 0
    while True:
        for job_id in queued_jobs():
            if claim(job_id):
                run_job(job_id)
                processed += 1
        if once:
            return processed
        time.sleep(poll_seconds)


def main() -> None:  # pragma: no cover - entry point
    configure_logging(get_settings().log_level)
    init_db()
    log_event(log, "ingestion worker started")
    run_forever()


if __name__ == "__main__":  # pragma: no cover
    main()
