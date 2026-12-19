# HR Policy Assistant

A retrieval-augmented assistant that answers employee questions about company HR policy using **only approved policy documents**. Every factual sentence carries a citation to the document, page and section it came from, and the assistant says plainly when the policies don't cover a question instead of guessing.

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688) ![LangGraph](https://img.shields.io/badge/LangGraph-agent-1c3c3c) ![Next.js](https://img.shields.io/badge/Next.js-16-black)

## Features

- **Grounded answers with citations.** Structured output forces source markers; the server builds citations from the sources actually supplied, so the model cannot invent a document or page.
- **Hybrid retrieval.** pgvector similarity + BM25 keyword search, fused with Reciprocal Rank Fusion and reranked with FlashRank. Optional multi-query retrieval also searches three LLM rephrasings of the question and fuses all the lists. Optional parent-child retrieval searches small passages and returns the larger chunk around them.
- **Corrective agent (CRAG-style).** A LangGraph state graph grades the evidence, rewrites the query once if nothing relevant came back, asks a clarifying question when a request is ambiguous, and abstains otherwise. Every loop is capped.
- **Output checks.** Citation markers must reference real sources, and every number in an answer must appear in a cited passage. An optional Self-RAG style support check also asks the grader model whether each sentence is stated by the passages it cites. Unsupported sentences trigger one revision, then are removed.
- **Versioned documents.** Re-uploading the same file is a no-op; a new version replaces the old one in one transaction, so answers never mix versions. Retiring a document removes it from answers immediately.
- **Thread memory.** Conversations persist per thread (SQLite or Postgres checkpoints), are bound to the user who created them, and survive restarts.
- **Safety.** Prompt-injection screening, instruction-like text in documents flagged at ingestion, personal-record requests refused politely, PII redacted from logs, role-based access on every admin route.
- **Evaluation pipeline.** Versioned golden dataset, retrieval metrics (Precision@K, Recall@K, MRR, hit@K), answer metrics (key-fact recall, citation accuracy, correct and false abstention), multi-turn checks, release gates and run-to-run comparison. Optional Ragas scores.
- **Web app.** Next.js chat with streaming, thread history, a citation viewer that opens the PDF at the cited page, feedback, a document admin console and a quality dashboard.

## Architecture

```
            Next.js web app            API clients / eval
                   \                      /
                    v                    v
           +-----------------------------------------+
           | FastAPI  (auth, roles, validation, SSE)  |
           +-----------------------------------------+
                               |
           +-----------------------------------------+       LangSmith
           | LangGraph agent                          | ----> (traces)
           | screen > condense > retrieve > grade >   |
           | generate > check > finalize              |
           +-----------------------------------------+
              |                 |                 |
     Hybrid retriever     LLM provider       Checkpointer
     vector + BM25        answer + grader    thread state
     RRF + FlashRank      models
              |                                   |
           +-----------------------------------------+
           | Postgres 16 + pgvector (SQLite for dev)  |  <---- Ingestion worker
           +-----------------------------------------+        parse > chunk > embed > index
```

```
src/hr_assistant/
  core/        settings, database models, schemas, providers (LLM / embeddings), logging, PII redaction
  ingestion/   PDF parsing, section-aware chunking, versioned indexing pipeline, worker
  retrieval/   corpus cache, BM25, vector search, RRF fusion, reranking
  agent/       LangGraph graph, prompts, safety checks, chat service, checkpointer
  api/         FastAPI app, auth and roles, routes, error envelope
  eval/        metrics, evaluation runner, reports, release gates
web/           Next.js + TypeScript front end
golden/        versioned evaluation datasets (JSONL)
configs/       retrieval / agent configurations (the eval pipeline sweeps these)
data/raw/      sample policy PDFs + manifest
```

More detail: [docs/architecture.md](docs/architecture.md) · [docs/evaluation.md](docs/evaluation.md)

## Quick start (local, no Docker)

Requirements: Python 3.11+, Node 20+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,rerank]"

cp .env.example .env                 # then set OPENAI_API_KEY
hr-assistant ingest-dir data/raw     # index the sample policies
hr-assistant ask "How many days of annual leave do I get?"
```

Run the API and the web app:

```bash
hr-assistant serve --reload          # http://localhost:8000/docs
cd web && cp .env.example .env.local && npm install && npm run dev   # http://localhost:3000
```

Sign in to the web app with a key from `API_KEYS` in `.env` (for example `change-me-admin` for the admin views).

**No API key yet?** Set `LLM_PROVIDER=fake` and `EMBEDDING_PROVIDER=fake` to try the whole flow offline. The stand-ins are simple extractive heuristics meant for tests and demos, not real answers.

## Run with Docker

```bash
cp .env.example .env                 # set OPENAI_API_KEY and change the API keys
docker compose up -d --build
docker compose run --rm api hr-assistant ingest-dir data/raw
```

- Web app: http://localhost:3000
- API docs: http://localhost:8000/docs

Compose runs Postgres + pgvector, the API, a separate ingestion worker and the web app.

## Using your own policies

1. Put PDFs in a folder and describe them in `manifest.yaml` (see `data/raw/manifest.yaml`): id, title, category, effective date.
2. `hr-assistant ingest-dir path/to/folder`, or upload through **Documents** in the web app (`doc_admin` role).
3. To publish a revised policy, upload it as a **new version** of the same document. The old version stops being used as soon as the new one is indexed.
4. Write golden questions for your corpus in `golden/` and run the evaluation before going live.

The sample policies describe an invented company (Arkavathi Technologies) and exist only for demos and tests. `scripts/make_sample_pdfs.py` regenerates them.

## API

All endpoints are under `/v1` and return errors as `{request_id, error: {code, message, details}}`.

| Method | Path | Role | Purpose |
| --- | --- | --- | --- |
| GET | `/health`, `/ready` | public | Liveness, readiness (database, index, model config) |
| GET | `/me` | any | Current user and roles |
| POST | `/chat` | employee | Ask; full JSON response |
| POST | `/chat/stream` | employee | Ask; Server-Sent Events (`thread`, `status`, `token`, `citations`, `done`) |
| GET | `/threads` | employee | Own threads |
| GET / PATCH / DELETE | `/threads/{id}` (`/messages`) | owner | History, rename, delete |
| POST | `/messages/{id}/feedback` | owner | Helpful / not helpful + reason |
| GET | `/citations/{chunk_id}` | employee | Full cited passage |
| GET | `/documents/{id}/file` | employee | Current policy PDF (citation viewer) |
| POST | `/documents` | doc_admin | Upload a policy (202 + job id) |
| POST | `/documents/{id}/versions` | doc_admin | Upload a new version |
| GET | `/documents`, `/documents/{id}` | doc_admin, hr_agent, reviewer | Inventory and versions |
| GET / POST | `/jobs/{id}`, `/jobs/{id}/retry` | doc_admin | Ingestion status, retry a failed job |
| DELETE | `/documents/{id}` | doc_admin | Retire a document |
| GET | `/review/feedback`, `/review/stats`, `/review/eval-runs` | reviewer | Quality views |

Example:

```bash
curl -s localhost:8000/v1/chat -H "X-API-Key: change-me-employee" \
  -H "Content-Type: application/json" \
  -d '{"message": "How is gratuity calculated?"}'
```

```json
{
  "status": "answered",
  "answer": "Gratuity is 15 days of last drawn salary for every completed year of service [1]. ...",
  "citations": [{"n": 1, "title": "Gratuity Policy", "version": 1, "page": 1, "section": "3. Calculation", "...": "..."}],
  "disclaimer": "Informational only. HR makes final decisions on individual cases.",
  "thread_id": "asha:6f1c...",
  "message_id": "e4ad...",
  "trace_id": "0a63..."
}
```

`status` is one of `answered`, `partial`, `conflicting`, `no_evidence`, `clarify`.

To search only some policies, add `filters` to a `/chat` or `/chat/stream` body. Both lists are optional, a chunk must match both when both are given, and the filter applies to that turn only:

```json
{"message": "How many days can I carry forward?", "filters": {"categories": ["leave"], "document_ids": ["leave-policy"]}}
```

Categories are `leave`, `gratuity`, `insurance`, `travel`, `wfh`, `settlement`, `conduct` and `other`; document ids are slugs, the same `document_id` that citations and the document inventory return. An unknown category, or a document id that does not exist or has been retired, returns `422 VALIDATION_ERROR`.

## Authentication

- `AUTH_MODE=api_key` (default): `API_KEYS="key:user_id:role1|role2,..."`. Send `X-API-Key: <key>` or `Authorization: Bearer <key>`.
- `AUTH_MODE=jwt`: HS256 tokens with `sub`, `exp` and a `roles` (or `groups`) claim. `hr-assistant make-token alice --roles employee` mints a development token; use your identity provider in production.
- Roles: `employee`, `hr_agent`, `doc_admin`, `reviewer`, `admin`.

## Evaluation

```bash
hr-assistant eval run                              # golden/v1.jsonl with configs/base.yaml
hr-assistant eval run --config configs/no_rerank.yaml
hr-assistant eval run --config configs/multi_query.yaml   # with multi-query retrieval
hr-assistant index-children                        # once, before the parent-child config below
hr-assistant eval run --config configs/parent_child.yaml  # with parent-child retrieval
hr-assistant eval run --config configs/support_check.yaml # with the sentence-level support check
hr-assistant eval run --retrieval-only             # no LLM calls (multi-query configs make one small-model call per question)
hr-assistant eval compare reports/<run_a> reports/<run_b>
```

Each run writes `reports/<run_id>/` with `per_query.csv`, `summary.json` and `report.md`, records the dataset, config hash, prompt version and git commit, and checks the release gates. See [docs/evaluation.md](docs/evaluation.md).

## Development

```bash
pytest                      # 69 tests, offline (SQLite + stand-in models)
TEST_DATABASE_URL=postgresql+psycopg://hr:hr@localhost:5432/hr_test \
TEST_CHECKPOINT_URL=postgresql://hr:hr@localhost:5432/hr_test pytest    # same suite on Postgres
ruff check src tests scripts && ruff format src tests scripts
cd web && npm run lint && npm run build
```

Other commands: `hr-assistant --help` (`list`, `retire`, `index-children`, `worker`, `purge` for the retention policy, `make-token`).

Schema changes: the app creates tables on start. There are no migrations yet, so after pulling a schema change on an existing database, recreate it (or add Alembic before production).

## Limitations

- The assistant is informational and does not make or approve HR decisions.
- It does not read employee-specific records (balances, salary); those questions get a fixed reply.
- PDF parsing is tuned for text-based policy documents. Scanned PDFs need the `ocr` extra and Tesseract.
- Built-in rate limiting is per process; put a gateway in front of a multi-instance deployment.

## License

MIT, see [LICENSE](LICENSE).
