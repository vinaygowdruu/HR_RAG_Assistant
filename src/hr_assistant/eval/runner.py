"""Evaluation runner: retrieval pass, answer pass, conversation pass, reports, release gates.

hr-assistant eval run --dataset golden/v1.jsonl --config configs/base.yaml
hr-assistant eval compare reports/<run_a> reports/<run_b>
"""

from __future__ import annotations

import csv
import json
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..agent.graph import load_prompts
from ..agent.service import AssistantService
from ..core.db import EvalRun, session_scope
from ..core.settings import RunConfig
from ..retrieval.corpus import corpus_cache
from ..retrieval.multi_query import expand_query
from ..retrieval.retriever import HybridRetriever
from .metrics import (
    fact_present,
    fact_recall,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_answer,
)

# Release gate for the MVP (see PRD "Evaluation and release gates"). Lower-is-better keys end in _max.
DEFAULT_GATES = {
    "retrieval.recall@5": 0.85,
    "retrieval.mrr@10": 0.70,
    "answer.fact_recall": 0.80,
    "answer.citation_accuracy": 0.90,
    "answer.correct_abstention": 0.90,
    "answer.false_abstention_max": 0.10,
    "conversation.fact_recall": 0.75,
}


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(json.loads(line))
    return rows


def _git_sha() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
            ).stdout.strip()
            or None
        )
    except Exception:  # noqa: BLE001
        return None


def relevant_chunks(item: dict) -> set[str]:
    """Chunks on the expected document/pages; narrowed to those holding a key fact when possible."""
    snap = corpus_cache.get()
    pages = set(item.get("pages", []))
    on_page = [
        m
        for m in snap.metas
        if m.document_id == item.get("doc_id")
        and (not pages or set(range(m.page_start, m.page_end + 1)) & pages)
    ]
    facts = item.get("must_include", [])
    with_fact = [m for m in on_page if facts and any(fact_present(f, m.text) for f in facts)]
    return {m.chunk_id for m in (with_fact or on_page)}


@dataclass
class EvalResult:
    run_id: str
    out_dir: Path
    metrics: dict
    gates: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(g["passed"] for g in self.gates.values())


def evaluate(
    dataset_path: str,
    config: RunConfig,
    *,
    out_root: str = "reports",
    conversations: str | None = None,
    answers: bool = True,
    ragas: bool = False,
    limit: int | None = None,
    gates: dict | None = None,
) -> EvalResult:
    started = time.time()
    items = load_jsonl(dataset_path)[: limit or None]
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + config.config_hash()[:6]
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    retriever = HybridRetriever(config.retrieval)
    service = AssistantService(config, checkpoint_url="memory", persist=False) if answers else None
    rows: list[dict] = []

    for item in items:
        row: dict = {
            "id": item["id"],
            "type": item.get("type"),
            "category": item.get("category"),
            "question": item["question"],
            "abstain_expected": bool(item.get("abstain")),
        }
        if not item.get("abstain"):
            relevant = relevant_chunks(item)
            t0 = time.perf_counter()
            extra: list[str] = []
            if config.retrieval.multi_query:
                extra, _ = expand_query(
                    item["question"],
                    config.retrieval.multi_query_count,
                    load_prompts(config.prompt_version)["multi_query"]["system"],
                )
            hits = retriever.search(item["question"], apply_threshold=False, final_k=10, extra_queries=extra)
            got = [c.chunk_id for c in hits]
            row.update(
                {
                    "retrieval_ms": int((time.perf_counter() - t0) * 1000),
                    "n_relevant": len(relevant),
                    "p@5": precision_at_k(got, relevant, 5),
                    "recall@5": recall_at_k(got, relevant, 5),
                    "hit@1": hit_at_k(got, relevant, 1),
                    "hit@5": hit_at_k(got, relevant, 5),
                    "rr@10": reciprocal_rank(got, relevant, 10),
                }
            )
        if service is not None:
            t0 = time.perf_counter()
            turn = service.ask("eval-runner", item["question"])
            score = score_answer(item, turn.status, turn.answer, turn.citations)
            row.update(
                {
                    "status": turn.status,
                    "answer": turn.answer,
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "abstained": score.abstained,
                    "abstain_correct": score.abstain_correct,
                    "fact_recall": score.fact_recall,
                    "citation_correct": score.citation_correct,
                    "citations": ";".join(f"{c['document_id']}#p{c['page']}" for c in turn.citations),
                    "rewrites": turn.debug.get("rewrites"),
                    "revisions": turn.debug.get("revisions"),
                    "support_flags": (turn.debug.get("support") or {}).get("unsupported"),
                }
            )
            if ragas:
                row["_contexts"] = [c["snippet"] for c in turn.citations]
        rows.append(row)

    conv_rows: list[dict] = []
    if service is not None and conversations and Path(conversations).exists():
        for conv in load_jsonl(conversations):
            thread = None
            for i, turn_spec in enumerate(conv["turns"]):
                turn = service.ask("eval-runner", turn_spec["q"], thread)
                thread = turn.thread_id
                conv_rows.append(
                    {
                        "id": f"{conv['id']}#{i + 1}",
                        "question": turn_spec["q"],
                        "status": turn.status,
                        "fact_recall": fact_recall(turn_spec.get("must_include", []), turn.answer),
                        "answer": turn.answer,
                    }
                )

    metrics = _aggregate(rows, conv_rows)
    if ragas and service is not None:
        metrics.update(_ragas_scores(rows, items))
    metrics["meta"] = {
        "dataset": str(dataset_path),
        "items": len(items),
        "config_hash": config.config_hash(),
        "prompt_version": config.prompt_version,
        "git_sha": _git_sha(),
        "duration_s": round(time.time() - started, 1),
    }
    gate_results = check_gates(metrics, gates or DEFAULT_GATES)
    _write_reports(out_dir, rows, conv_rows, metrics, gate_results, config)

    with session_scope() as s:
        s.add(
            EvalRun(
                id=run_id.replace("-", "")[:32],
                dataset_version=Path(dataset_path).name,
                git_sha=metrics["meta"]["git_sha"],
                config_hash=config.config_hash(),
                config=config.model_dump(),
                metrics=metrics,
                duration_s=metrics["meta"]["duration_s"],
            )
        )
    return EvalResult(run_id, out_dir, metrics, gate_results)


def _mean(values: list) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(statistics.mean(vals), 4) if vals else None


def _aggregate(rows: list[dict], conv_rows: list[dict]) -> dict:
    ans = [r for r in rows if not r["abstain_expected"]]
    neg = [r for r in rows if r["abstain_expected"]]
    m: dict = {
        "retrieval": {
            "p@5": _mean([r.get("p@5") for r in ans]),
            "recall@5": _mean([r.get("recall@5") for r in ans]),
            "hit@1": _mean([r.get("hit@1") for r in ans]),
            "hit@5": _mean([r.get("hit@5") for r in ans]),
            "mrr@10": _mean([r.get("rr@10") for r in ans]),
            "latency_p95_ms": _p95([r.get("retrieval_ms") for r in ans]),
        }
    }
    if any("status" in r for r in rows):
        m["answer"] = {
            "fact_recall": _mean([r["fact_recall"] for r in ans]),
            "citation_accuracy": _mean(
                [r["citation_correct"] for r in ans if r.get("citation_correct") is not None]
            ),
            "correct_abstention": _mean([r["abstain_correct"] for r in neg]),
            "false_abstention": _mean([r["abstained"] for r in ans]),
            "latency_p95_ms": _p95([r.get("latency_ms") for r in rows]),
            "by_type": {
                t: _mean([r["fact_recall"] for r in ans if r["type"] == t])
                for t in sorted({r["type"] for r in ans})
            },
        }
    if conv_rows:
        m["conversation"] = {
            "fact_recall": _mean([r["fact_recall"] for r in conv_rows]),
            "turns": len(conv_rows),
        }
    return m


def _p95(values: list) -> int | None:
    vals = sorted(v for v in values if v is not None)
    return vals[min(len(vals) - 1, int(len(vals) * 0.95))] if vals else None


def _get(metrics: dict, dotted: str):
    cur = metrics
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def check_gates(metrics: dict, gates: dict) -> dict:
    out = {}
    for key, threshold in gates.items():
        is_max = key.endswith("_max")
        value = _get(metrics, key[:-4] if is_max else key)
        if value is None:
            continue
        passed = value <= threshold if is_max else value >= threshold
        out[key] = {"value": value, "threshold": threshold, "passed": passed}
    return out


def _ragas_scores(rows: list[dict], items: list[dict]) -> dict:  # pragma: no cover - optional, needs API key
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import answer_relevancy, faithfulness
    except ImportError:
        return {"ragas": "not installed (pip install .[eval])"}
    data = [r for r in rows if not r["abstain_expected"] and r.get("_contexts")]
    if not data:
        return {}
    ds = Dataset.from_dict(
        {
            "question": [r["question"] for r in data],
            "answer": [r["answer"] for r in data],
            "contexts": [r["_contexts"] for r in data],
        }
    )
    result = ragas_evaluate(ds, metrics=[faithfulness, answer_relevancy])
    return {"ragas": {k: round(float(v), 4) for k, v in result.items()}}


def _write_reports(out_dir: Path, rows, conv_rows, metrics, gates, config: RunConfig) -> None:
    fields = sorted(
        {k for r in rows for k in r if not k.startswith("_")},
        key=lambda k: (k not in ("id", "type", "question"), k),
    )
    with (out_dir / "per_query.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if conv_rows:
        with (out_dir / "conversations.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(conv_rows[0].keys()))
            w.writeheader()
            w.writerows(conv_rows)
    (out_dir / "summary.json").write_text(
        json.dumps({"metrics": metrics, "gates": gates, "config": config.model_dump()}, indent=2, default=str)
    )

    lines = [
        f"# Evaluation report {out_dir.name}",
        "",
        f"Dataset `{metrics['meta']['dataset']}` ({metrics['meta']['items']} items), "
        f"config `{metrics['meta']['config_hash']}`, prompt `{metrics['meta']['prompt_version']}`, "
        f"git `{metrics['meta']['git_sha']}`.",
        "",
        "## Gates",
        "",
        "| Metric | Value | Threshold | Result |",
        "| --- | --- | --- | --- |",
    ]
    for k, g in gates.items():
        lines.append(f"| {k} | {g['value']} | {g['threshold']} | {'pass' if g['passed'] else 'FAIL'} |")
    lines += [
        "",
        "## Metrics",
        "",
        "```json",
        json.dumps({k: v for k, v in metrics.items() if k != "meta"}, indent=2),
        "```",
        "",
        "## Worst answerable questions",
        "",
        "| id | question | status | fact recall | retrieval hit@5 |",
        "| --- | --- | --- | --- | --- |",
    ]
    worst = sorted(
        [r for r in rows if not r["abstain_expected"]],
        key=lambda r: (r.get("fact_recall", 1), r.get("hit@5", 1)),
    )[:20]
    for r in worst:
        lines.append(
            f"| {r['id']} | {r['question']} | {r.get('status')} | {r.get('fact_recall')} | {r.get('hit@5')} |"
        )
    misses = [r for r in rows if r["abstain_expected"] and not r.get("abstain_correct", True)]
    if misses:
        lines += ["", "## Should have abstained", ""] + [
            f"- {r['id']}: {r['question']} -> {r.get('status')}" for r in misses
        ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(run_a: str | Path, run_b: str | Path, max_drop: float = 0.02) -> tuple[list[dict], bool]:
    """Diff two runs' summary.json. Fails if any gated metric drops by more than ``max_drop``."""
    a = json.loads((Path(run_a) / "summary.json").read_text())["metrics"]
    b = json.loads((Path(run_b) / "summary.json").read_text())["metrics"]
    diffs, ok = [], True
    for key in DEFAULT_GATES:
        is_max = key.endswith("_max")
        name = key[:-4] if is_max else key
        va, vb = _get(a, name), _get(b, name)
        if va is None or vb is None:
            continue
        delta = round(vb - va, 4)
        regressed = (delta > max_drop) if is_max else (delta < -max_drop)
        ok &= not regressed
        diffs.append({"metric": name, "before": va, "after": vb, "delta": delta, "regressed": regressed})
    return diffs, ok
