"""Command-line interface: ``hr-assistant --help``."""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

import typer
import yaml

from .core.db import init_db, session_scope, utcnow
from .core.logging import configure_logging
from .core.settings import RunConfig, get_settings

app = typer.Typer(help="HR Policy Assistant", no_args_is_help=True, add_completion=False)
eval_app = typer.Typer(help="Evaluation", no_args_is_help=True)
app.add_typer(eval_app, name="eval")


def _boot() -> None:
    configure_logging(get_settings().log_level)
    init_db()


@app.command("init-db")
def init_db_cmd() -> None:
    """Create tables (and the pgvector extension on Postgres)."""
    _boot()
    typer.echo("database ready")


@app.command()
def ingest(
    path: Path = typer.Argument(..., exists=True, dir_okay=False),
    title: str = typer.Option(None, help="Document title"),
    category: str = typer.Option(
        "other", help="leave|gratuity|insurance|travel|wfh|settlement|conduct|other"
    ),
    document_id: str = typer.Option(None, "--id", help="Stable document id (slug); same id = new version"),
    effective_from: str = typer.Option(None, help="YYYY-MM-DD"),
) -> None:
    """Ingest one policy PDF."""
    from .ingestion.pipeline import ingest_file

    _boot()
    reg, report = ingest_file(
        path,
        document_id=document_id,
        title=title,
        category=category,
        effective_from=date.fromisoformat(effective_from) if effective_from else None,
        uploaded_by="cli",
    )
    status = (
        "duplicate (already ingested)" if reg.duplicate else ("failed" if "error" in report else "indexed")
    )
    typer.echo(f"{reg.document_id} v{reg.version_no}: {status}")
    typer.echo(json.dumps(report, indent=2, default=str))
    if "error" in report:
        raise typer.Exit(1)


@app.command("ingest-dir")
def ingest_dir(
    directory: Path = typer.Argument(Path("data/raw"), exists=True, file_okay=False),
    manifest: Path = typer.Option(None, help="YAML with per-file metadata (default: <dir>/manifest.yaml)"),
) -> None:
    """Ingest every PDF in a folder, using manifest.yaml metadata when present."""
    from .ingestion.pipeline import ingest_file

    _boot()
    manifest = manifest or directory / "manifest.yaml"
    meta = {}
    if manifest.exists():
        for d in (yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}).get("documents", []):
            meta[d["file"]] = d
    failed = 0
    for pdf in sorted(directory.glob("*.pdf")):
        m = meta.get(pdf.name, {})
        eff = m.get("effective_from")
        reg, report = ingest_file(
            pdf,
            document_id=m.get("id"),
            title=m.get("title"),
            category=m.get("category", "other"),
            effective_from=eff if isinstance(eff, date) else (date.fromisoformat(eff) if eff else None),
            uploaded_by="cli",
        )
        state = (
            "duplicate"
            if reg.duplicate
            else (
                "FAILED " + report.get("error", "") if "error" in report else f"{report.get('chunks')} chunks"
            )
        )
        failed += "error" in report
        typer.echo(f"{pdf.name:40s} -> {reg.document_id} v{reg.version_no}: {state}")
    if failed:
        raise typer.Exit(1)


@app.command("index-children")
def index_children_cmd() -> None:
    """Build child passages for documents that are already indexed (parent-child retrieval)."""
    from .ingestion.pipeline import index_children

    _boot()
    report = index_children()
    typer.echo(f"{report['child_chunks']} child passages for {report['chunks']} chunks")


@app.command("list")
def list_docs() -> None:
    """List documents and their current version."""
    from sqlalchemy import select

    from .core.db import Document

    _boot()
    with session_scope() as s:
        for d in s.scalars(select(Document).order_by(Document.id)):
            cur = next((v for v in d.versions if v.is_current), None)
            typer.echo(
                f"{d.id:32s} {d.category:11s} "
                f"{'v' + str(cur.version_no) if cur else '-':4s} {cur.status if cur else 'no current version':10s}"
                f" {cur.chunk_count if cur else 0:4d} chunks  {d.title}"
            )


@app.command()
def retire(document_id: str) -> None:
    """Retire a document: it stops appearing in answers immediately."""
    from .ingestion.pipeline import retire_document

    _boot()
    typer.echo("retired" if retire_document(document_id) else "not found")


@app.command()
def worker(
    poll: float = 3.0, once: bool = typer.Option(False, help="Process the queue once and exit")
) -> None:
    """Run the ingestion worker (use when INGEST_INLINE=false)."""
    from .ingestion.worker import run_forever

    _boot()
    n = run_forever(poll, once=once)
    if once:
        typer.echo(f"processed {n} job(s)")


@app.command()
def ask(question: str = typer.Argument(None), user: str = "cli-user", debug: bool = False) -> None:
    """Ask a question (or start an interactive session when no question is given)."""
    from .agent.service import AssistantService

    _boot()
    svc = AssistantService()
    thread = None

    def run(q: str) -> None:
        nonlocal thread
        t0 = time.perf_counter()
        turn = svc.ask(user, q, thread)
        thread = turn.thread_id
        typer.secho(f"\n[{turn.status}] ({int((time.perf_counter() - t0) * 1000)} ms)", fg="cyan")
        typer.echo(turn.answer)
        for c in turn.citations:
            typer.secho(
                f"  [{c['n']}] {c['title']} v{c['version']}, p.{c['page']} - {c['section']}", fg="green"
            )
        if turn.disclaimer:
            typer.secho(turn.disclaimer, fg="yellow")
        if turn.hr_contact:
            typer.secho(turn.hr_contact, fg="yellow")
        if debug:
            typer.echo(json.dumps(turn.debug, indent=2))

    if question:
        run(question)
        return
    typer.echo("Ask an HR policy question (empty line to quit).")
    while True:
        q = typer.prompt(">", default="", show_default=False).strip()
        if not q:
            break
        run(q)


@app.command()
def purge(
    days: int = typer.Option(
        None, help="Delete threads inactive for this many days (default: RETENTION_DAYS)"
    ),
) -> None:
    """Apply the chat retention policy: delete old threads, their checkpoints and logs."""
    from sqlalchemy import select

    from .agent.service import AssistantService
    from .core.db import Thread

    _boot()
    cutoff = utcnow() - timedelta(days=days or get_settings().retention_days)
    svc = AssistantService()
    with session_scope() as s:
        old = [(t.id, t.user_id) for t in s.scalars(select(Thread).where(Thread.last_active_at < cutoff))]
    for tid, uid in old:
        svc.delete_thread(uid, tid)
    typer.echo(f"deleted {len(old)} thread(s) inactive since {cutoff.date()}")


@app.command("make-token")
def make_token(user: str, roles: str = "employee", hours: int = 12) -> None:
    """Mint a development JWT (AUTH_MODE=jwt with JWT_SECRET). Use your IdP in production."""
    import jwt

    s = get_settings()
    if not s.jwt_secret:
        raise typer.BadParameter("set JWT_SECRET first")
    now = int(time.time())
    claims = {"sub": user, "roles": roles.split(","), "iat": now, "exp": now + hours * 3600}
    if s.jwt_audience:
        claims["aud"] = s.jwt_audience
    if s.jwt_issuer:
        claims["iss"] = s.jwt_issuer
    typer.echo(jwt.encode(claims, s.jwt_secret, algorithm=s.jwt_algorithm))


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000, reload: bool = False) -> None:
    """Run the API server."""
    import uvicorn

    uvicorn.run("hr_assistant.api.main:app", host=host, port=port, reload=reload)


@eval_app.command("run")
def eval_run(
    dataset: Path = typer.Option(Path("golden/v1.jsonl"), exists=True),
    config: Path = typer.Option(Path("configs/base.yaml"), exists=True),
    conversations: Path = typer.Option(Path("golden/conversations_v1.jsonl")),
    out: Path = typer.Option(Path("reports")),
    retrieval_only: bool = typer.Option(False, help="Skip the answer pass (no LLM calls)"),
    ragas: bool = typer.Option(False, help="Also compute Ragas faithfulness / answer relevancy"),
    limit: int = typer.Option(None, help="Only the first N items (smoke run)"),
    fail_on_gate: bool = typer.Option(False, help="Exit non-zero if a release gate fails"),
) -> None:
    """Run the golden dataset and write reports/<run_id>/."""
    from .eval.runner import evaluate

    _boot()
    cfg = RunConfig.from_yaml(config)
    result = evaluate(
        str(dataset),
        cfg,
        out_root=str(out),
        conversations=str(conversations),
        answers=not retrieval_only,
        ragas=ragas,
        limit=limit,
    )
    typer.secho(f"run {result.run_id} -> {result.out_dir}", fg="cyan")
    typer.echo(json.dumps({k: v for k, v in result.metrics.items() if k != "meta"}, indent=2))
    for k, g in result.gates.items():
        typer.secho(
            f"{'PASS' if g['passed'] else 'FAIL'}  {k} = {g['value']} (threshold {g['threshold']})",
            fg="green" if g["passed"] else "red",
        )
    if fail_on_gate and not result.passed:
        raise typer.Exit(1)


@eval_app.command("compare")
def eval_compare(run_a: Path, run_b: Path, max_drop: float = 0.02) -> None:
    """Compare two eval runs; exits non-zero if a gated metric regresses by more than --max-drop."""
    from .eval.runner import compare

    diffs, ok = compare(run_a, run_b, max_drop)
    for d in diffs:
        typer.secho(
            f"{d['metric']:30s} {d['before']} -> {d['after']} ({d['delta']:+})",
            fg="red" if d["regressed"] else "white",
        )
    if not ok:
        raise typer.Exit(1)


if __name__ == "__main__":  # pragma: no cover
    app()
