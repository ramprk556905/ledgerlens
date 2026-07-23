# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

LedgerLens is a table-aware RAG (Retrieval-Augmented Generation) backend for financial
documents (10-K/10-Q/earnings reports). It preserves table structure instead of
flattening PDFs to plain text, runs semantic + keyword + hybrid + re-ranked search, and
generates grounded, cited answers. Backend: Python 3.11+ / FastAPI / SQLAlchemy 2.0
(async) / PostgreSQL + pgvector / Alembic. Frontend (`frontend/`): React + Vite + TypeScript
SPA that talks to the API.

`README.md` documents every pipeline phase (chunking, table extraction, summarization,
embeddings, keyword/hybrid/reranked search, question answering, production hardening) in
detail, including exact scoring formulas, config variables, and example requests/responses.
Read it before touching any of those subsystems — this file only covers what's needed to
navigate the code and run commands.

## Commands

### Backend setup

```bash
python -m venv .venv && .venv\Scripts\activate   # Windows; source .venv/bin/activate elsewhere
pip install -e ".[dev]"                          # add ".[tables]" too for Camelot support
# Create a .env file (see app/config.py for every supported field); never commit it.
```

### Database

Postgres + pgvector is required (SQLite is used only by the offline test suite).

```bash
docker compose up -d postgres        # or point DATABASE_URL at your own Postgres 16+pgvector
alembic upgrade head                 # applies all migrations, including enabling pgvector
alembic revision --autogenerate -m "add x table"   # after model changes
```

The DB URL comes from application settings (env), not `alembic.ini` — see `alembic/env.py`.
If `alembic upgrade head` seems to hang, it's almost always Postgres not actually being
reachable (Docker Desktop not running, wrong `DATABASE_URL`), not a slow migration.

### Run

```bash
uvicorn app.main:app --reload        # API on http://localhost:8000, docs at /docs
cd frontend && npm install && npm run dev   # SPA on http://localhost:5173, proxies /api to :8000
```

### Lint, format, type-check (must all pass — this is what CI runs)

```bash
ruff check .
ruff format --check .
mypy app
```

### Tests

```bash
pytest                       # full suite; postgres-marked tests skip without a live DB
pytest -m "not postgres"     # what CI's main test job runs (SQLite-backed, fully offline)
pytest -m postgres           # requires a live PostgreSQL + pgvector (CI has a dedicated job)
pytest tests/unit/test_document_service.py::test_delete_document_removes_row_and_file
pytest -k "hybrid"           # run by name substring
```

Markers (`unit`, `integration`, `postgres`, `slow`) are declared in `pyproject.toml`. Test
env vars are seeded in `tests/conftest.py` (e.g. `OPENAI_API_KEY` is forced to `""` there so
tests never pick up a developer's real key from a local `.env` — see the "optional provider"
pattern below).

### Frontend

```bash
cd frontend
npx tsc -b            # type-check (also run as part of `npm run build`)
npm run build          # tsc -b && vite build
```

No frontend test suite or linter is currently configured.

### Docker / ops

```bash
docker build -t ledgerlens:latest .
docker compose up -d postgres
docker compose run --rm migrate     # migrations are never run automatically at startup
docker compose up -d api
```

`docs/DEPLOYMENT.md`, `docs/RUNBOOK.md`, `docs/SECURITY.md`, and `docs/EVALUATION.md` cover
production deployment, incident response, security posture, and retrieval-quality
evaluation (`python -m scripts.evaluate_retrieval --dataset ...`) respectively.

## Architecture

### Layering

Every feature follows the same four-layer path, and route handlers must stay thin:

```
app/api/routes/*.py  → app/schemas/*.py → app/services/*.py → app/repositories/*.py → app/models/*.py
```

- **Routes** validate input via FastAPI/Pydantic and delegate immediately to a service.
- **Schemas** are the Pydantic request/response contracts (never reuse ORM models as API schemas).
- **Services** hold all business logic, orchestrate multiple repositories/clients, and own
  transaction boundaries (commit/rollback).
- **Repositories** are the only place that issues SQLAlchemy queries for a given model.
- All dependency wiring (which service gets which repository/client) happens in
  `app/dependencies.py` — start there to see how a request reaches its service, and note that
  composite services (hybrid → semantic + keyword, reranked → hybrid, question-answering →
  reranked) reuse the *same request-scoped `AsyncSession`* through nested `Depends`, so
  their internal calls run sequentially, never concurrently, on one session.

### Config

`app/config.py` defines a single `Settings` (pydantic-settings) class loaded from env vars
and an optional `.env` file, exposed via a cached `get_settings()`. Env vars always win over
`.env` values. Nearly everything is configurable this way (chunking sizes, table-extraction
thresholds, search weights/limits, rerank bonuses, answer-generation limits, auth, rate
limiting, CORS) — check `app/config.py` and the relevant `README.md` section before adding a
new hardcoded constant. `Settings` validates cross-field invariants at construction time
(e.g. `chunk_overlap_tokens < chunk_target_tokens`, production-mode safety checks) and never
reveals secrets in its `repr`/`str`.

### Optional AI-provider pattern

Embeddings (`app/services/embedding_client.py`), table summarization
(`app/services/llm_client.py`), and answer generation (`app/services/answer_client.py`) all
follow the same shape: a `build_x_client(settings) -> XClient | None` factory that returns
`None` when the provider is unsupported or `OPENAI_API_KEY` is unset, and the `openai`
package is imported lazily inside the client method (never at module import time). This
means **the app always starts without any API key**, and only the specific endpoint that
needs a provider fails at call time with a typed error (`EMBEDDING_PROVIDER_UNAVAILABLE`,
`ANSWER_PROVIDER_UNAVAILABLE`, etc.), not at startup. When adding a new provider-backed
feature, follow this exact pattern rather than requiring credentials eagerly. Provider
errors are always classified into transient (retryable: timeouts, rate limits, 5xx) vs
fatal (auth, bad request) exception types so calling services can apply a bounded retry
policy consistently.

### Search/answering pipeline

The four search endpoints are independent and additive, not replacements for each other:

```
POST /api/v1/search          semantic only (pgvector cosine similarity)
POST /api/v1/search/keyword  lexical only (Postgres tsvector/ts_rank; no embeddings needed)
POST /api/v1/search/hybrid   normalizes + fuses semantic and keyword scores
POST /api/v1/search/reranked hybrid + rule-based query classification + explainable re-ranking
POST /api/v1/questions       reranked retrieval → expand to full paragraph/table → grounded answer + citations
```

Each later stage is document-scoped and requires the prior stage's data to exist (e.g.
hybrid/reranked require `EMBEDDINGS_NOT_GENERATED` to not apply); there is deliberately no
silent fallback from one search mode to another. Query classification
(`app/services/query_classifier.py`) and re-ranking (`app/services/reranking_service.py`)
are fully deterministic/rule-based — no LLM involved. See `README.md` for the exact fusion
formula, normalization method, classification priority order, and rerank bonus terms.

### Data model

Full paragraphs and full tables are always stored separately from the small chunks used for
search (`Paragraph.full_text` / `Table` rows+headers vs `TextChunk.chunk_text`), and every
chunk/table-summary links back to its full source. Retrieval matches on chunks; answer
generation always expands back to the complete paragraph/table before building context —
never answers from a truncated chunk alone. All child rows (pages, paragraphs, chunks,
tables, table summaries) cascade-delete at the DB level (`ondelete="CASCADE"`) when a
`Document` is deleted, so deleting a document is a single `session.delete(document)` +
commit; no manual per-table cleanup is needed in services.

### Error handling

Every error response uses one envelope (`app/core/exceptions.py`):
`{"error": {"code", "message", "details", "request_id"}}`. Raise `AppException(code, message,
status_code)` from services for expected, client-facing failures — never let a raw exception
or stack trace reach the client. `code` values are the machine-readable identifiers listed
throughout `README.md` (e.g. `DOCUMENT_NOT_FOUND`, `DUPLICATE_DOCUMENT`,
`EMBEDDINGS_NOT_GENERATED`).

### Database portability (Postgres vs SQLite)

Production/dev runs on PostgreSQL with pgvector; the offline test suite runs on in-memory
SQLite (via `aiosqlite`) for speed and CI portability. Code that depends on a
Postgres-only feature (pgvector cosine ops, generated `tsvector` columns) has an explicit
SQLite-compatible fallback path used *only* in tests (e.g. cosine similarity computed in
Python, token-overlap keyword scoring) — these fallbacks are never used as a silent
production degradation. `tests/postgres/` holds tests that require a real Postgres+pgvector
and are marked `@pytest.mark.postgres`; everything else must pass against SQLite.

### Tests

- `tests/unit/` — fast, no ASGI app, no real I/O; services/repositories tested directly
  against an in-memory SQLite session, with fake provider clients from `tests/fixtures/`
  (`fake_embedding.py`, `fake_answer.py`) so no network calls ever happen.
- `tests/integration/` — exercises the ASGI app via `httpx.AsyncClient` (async) or
  `TestClient` (sync) with `get_session` overridden to the SQLite test DB; see
  `tests/fixtures/app_builder.py` for the `build_client(session_factory, monkeypatch,
  **settings_overrides)` helper used to test security/config-dependent behavior (auth,
  rate limiting, CORS) without a live Postgres.
- `tests/postgres/` — the same behavior verified against a real PostgreSQL+pgvector.
- On Windows, `tests/conftest.py` forces the asyncio *selector* event loop policy because
  psycopg's async mode is incompatible with the default proactor loop; this only matters
  for `postgres`-marked tests running locally on Windows.

### Frontend

`frontend/src/api.ts` is a single typed client mirroring every backend response schema —
when a backend schema changes, update the matching interface there. `App.tsx` owns
top-level state (documents, selected document, health) and composes `DocumentsPanel`
(upload + ingestion-pipeline stepper + delete), `SearchPanel` (4 search modes), and
`QaPanel`. Shared presentational primitives live in `src/components/ui/`. Theme
(light/dark) is applied via a `data-theme` attribute set by an inline script in
`index.html` (before React mounts, to avoid a flash) and `src/hooks/useTheme.ts`
thereafter. The dev server proxies `/api` to `localhost:8000` (`vite.config.ts`) so no CORS
setup is needed locally.
