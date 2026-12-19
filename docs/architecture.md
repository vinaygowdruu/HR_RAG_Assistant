# Architecture

## Request flow

1. **API** (`api/`) authenticates the caller (API key or JWT), checks the role, validates the body and applies a per-user rate limit. Thread ids are `"{user}:{uuid}"`; a thread is loaded only if it belongs to the caller.
2. **Agent** (`agent/graph.py`) runs a LangGraph state graph with the thread's checkpoint:

| Node | What it does |
| --- | --- |
| `screen` | Flags prompt-injection attempts (for review only) and routes personal-record questions to a fixed reply |
| `condense` | Rewrites a follow-up into a standalone question from the last 4 turns |
| `retrieve` | Hybrid search restricted to current document versions and the turn's `filters` (plus rephrasings when multi-query is on) |
| `grade` | Labels evidence relevant / irrelevant / ambiguous (small model) |
| `rewrite` | Rewrites the query in policy vocabulary, at most once |
| `generate` | Structured answer (`status`, `answer`, `used_sources`, `unanswered_parts`) from `<policy_context>` only |
| `check` | Validates citation markers and numbers against the sources; with `agent.support_check` on, the small model also verifies every sentence (see below) |
| `revise` | One regeneration listing the unsupported sentences |
| `finalize` | Builds citations from the sources, adds the disclaimer / HR contact, appends the turn to memory |

The request costs at most 2 retrievals and 2 generations (with multi-query on, each retrieval adds one small-model call for the rephrasings; with the support check on, each generation adds one small-model call). `recursion_limit` and a time budget are backstops.

3. **Streaming**: `/chat/stream` emits stage events while the graph runs and streams the answer text only after it has passed the output checks, so a user never sees an unchecked claim.

### Support check (Self-RAG)

`agent.support_check` (off by default; `configs/support_check.yaml` turns it on) adds a model pass to `check`. The answer is split into sentences (each keeps its `[n]` markers), and the grader model gets the same `<policy_context>` plus the numbered sentences and returns a `supported` verdict for each one. A sentence must be stated or directly implied by the passages it cites, or by any passage when it cites none, so the pass catches what the number check cannot: invented conditions, loosened eligibility rules, facts attributed to the wrong source and general labour-law knowledge. Flagged sentences join the rule-based ones in the existing path: one revision that lists them, then removal and status `partial` if they are still there. At most `support_check_max_sentences` (12) sentences are checked; the rest are counted as `skipped`. The pass is skipped when the time budget is low and fails open on a model error. The turn's `support` debug field (`checked`, `unsupported`, `skipped`, `failed`) is also logged on the `chat turn` line, and eval runs record `support_flags` per question in `per_query.csv`.

## Retrieval

- **Vector**: pgvector HNSW cosine index on Postgres; brute-force NumPy cosine on SQLite.
- **BM25**: `rank_bm25` over title + section path + chunk text, rebuilt in memory whenever `corpus_state.version` changes (every ingest, new version or retirement bumps it).
- **Fusion**: Reciprocal Rank Fusion, `score = sum(w_r / (60 + rank_r))`, default weights 0.6 vector / 0.4 BM25.
- **Multi-query** (`retrieval.multi_query`, off by default): the small model writes `multi_query_count` (3) rephrasings of the question in policy vocabulary. Each one gets its own vector and BM25 lists in the same RRF fusion (weight `multi_query_weight` relative to the original), and fused scores are divided by the total query weight so `min_fused_score` keeps its meaning. Reranking, compression and the debug ranks use the original question. If the expansion call fails or the time budget is low, the original question is searched alone. The queries used are returned in the turn's `search_queries` debug field. Costs one extra small-model call per retrieval.
- **Parent-child** (`retrieval.parent_child`, off by default): vector and BM25 search run over child passages of about `chunking.child_tokens` (120) tokens, so one specific sentence or table row is not diluted by the rest of its section. Each hit is mapped to its parent chunk at its best-ranked passage before fusion, so reranking, thresholds, answers and citations all keep working on whole chunks. A parent is a normal chunk: a full section, or one part of a section longer than `target_tokens`. Chunks that have no children yet are searched whole.
- **Metadata filters**: a chat request may carry `filters: {categories, document_ids}`. They reach the retriever through the graph state for that turn only (every turn sets them, so a filter never leaks into the next question of the thread). BM25 and the SQLite vector search skip chunks outside the filter; on Postgres a filtered vector search is an exact scan over the allowed chunk (or child passage) ids instead of an HNSW lookup, so a narrow filter cannot come back empty because of approximate-index recall. The filters used are returned in the turn's `filters` debug field and the `chat turn` log line.
- **Rerank**: FlashRank `ms-marco-MiniLM-L-12-v2` on the top 20, keep 6 with score >= 0.30. If the reranker is unavailable, the fused order is used.
- Every knob lives in `configs/*.yaml`, so the eval pipeline can compare settings.

## Ingestion

`register -> parse -> chunk -> embed -> index -> verify`, recorded step by step in `ingestion_job`.

- **Parse** (PyMuPDF): text per page with font sizes; tables become Markdown; lines in the top/bottom page margins and lines repeated on most pages are dropped; headings are detected from size, bold and numbering (`3.2 Carry forward`).
- **Chunk**: section-aware, never across a heading except that sections under 40 tokens fold into the next one; long sections split on sentence boundaries with overlap. The embedding text gets a header `[Title vN · section path]`.
- **Child passages** (only when `retrieval.parent_child` is on in the config at `RUN_CONFIG_PATH`): chunks are split between paragraphs and sentences, tables between rows with the header repeated, and stored with their own embeddings in `child_chunk`. `hr-assistant index-children` builds them from the stored text for documents that are already indexed; run it again after changing `child_tokens`.
- **Index**: in one transaction, insert chunks, mark the new version current, end-date and remove chunks of the previous version, bump the corpus version.
- **Verify**: three smoke queries from the document's own headings must find the document.
- Failures carry a code (`PDF_ENCRYPTED`, `PDF_CORRUPT`, `NO_TEXT_AFTER_OCR`, ...) and leave the previous version current.

## Data model

`document` 1-n `document_version` 1-n `chunk` 1-n `child_chunk` (+ `ingestion_job`), plus `thread`, `message_log` (redacted), `feedback`, `eval_run`, `corpus_state`. LangGraph manages its own checkpoint tables.

## Safety

- Policy text and user text are wrapped in tags and declared as data in the system prompt.
- The model's output is parsed into a schema; citations are built server-side from `used_sources`.
- Numbers in the answer must appear in a cited source (`agent/safety.py`); optionally every sentence is verified by the grader model (`agent/support.py`).
- Chunks with instruction-like text are flagged `suspicious` at ingestion for admin review.
- Logs are JSON, PII-redacted (email, phone, PAN, Aadhaar-pattern, IFSC, account and card numbers) and never include credentials.
- `hr-assistant purge` deletes threads past `RETENTION_DAYS`.

## Swapping components

| Component | How |
| --- | --- |
| LLM | Any OpenAI-compatible endpoint via `OPENAI_BASE_URL` (Azure OpenAI, Groq, vLLM, Ollama) or a new class in `core/providers.py` |
| Embeddings | `EMBEDDING_MODEL` / `EMBEDDING_DIM`; re-ingest after changing |
| Vector store | Postgres + pgvector by default; another store means a new `_vector` implementation in `retrieval/retriever.py` |
| Checkpoints | `CHECKPOINT_URL`: `sqlite:///...`, `postgresql://...` or `memory` |
