# LedgerLens

A table-aware Retrieval-Augmented Generation (RAG) system for financial reports
that preserves structured tables, performs hybrid search, and delivers
context-aware answers with page-level citations.

> Implementation status: **Phase 1 — Project Foundation** complete.

## Tech Stack

- Python 3.11+ / FastAPI
- PostgreSQL + pgvector
- SQLAlchemy 2.0 (async) + Alembic
- Pydantic v2 / pydantic-settings
- Pytest, Ruff, Black, MyPy

## Project Layout

```text
app/
  main.py            # FastAPI app factory + entrypoint
  config.py          # Environment-based Pydantic settings
  dependencies.py    # Shared DI (settings, db session)
  api/               # Routes + central router (/api/v1)
  core/              # Logging + exception handling
  database/          # Declarative base + async engine/session
  schemas/           # Pydantic request/response models
alembic/             # Migrations (async env)
tests/               # unit + integration tests
```

## Local Setup

1. Create and activate a virtual environment, then install dependencies:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate

   pip install -e ".[dev]"
   ```

2. Create a `.env` file in the project root with your configuration (see
   `app/config.py` for every supported field and its default, and the
   "Configuration" section below for the most commonly tuned variables). At a
   minimum, set `DATABASE_URL` and, if you want AI-backed search/answering,
   `OPENAI_API_KEY`.

   Never commit `.env` — it is ignored by git.

## PostgreSQL + pgvector Setup

1. Create the database:

   ```sql
   CREATE DATABASE ledgerlens;
   ```

2. Enable the pgvector extension (also handled by the initial Alembic
   migration):

   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```

3. Set `DATABASE_URL` in `.env`, e.g.:

   ```env
   DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/ledgerlens
   ```

## Alembic Migrations

The database URL is read from application settings (environment variables), not
from `alembic.ini`.

```bash
# Apply all migrations (enables pgvector)
alembic upgrade head

# Create a new migration after model changes
alembic revision --autogenerate -m "add documents table"
```

## Running the Application

```bash
uvicorn app.main:app --reload
```

Health check:

```http
GET /api/v1/health
```

Response:

```json
{ "status": "healthy" }
```

## Tests & Quality Checks

```bash
ruff check .
ruff format --check .
mypy app
pytest
```

## Paragraph-Aware Chunking

Search operates on small chunks, but answer generation must be able to retrieve
the complete source paragraph. Every text chunk therefore references its source
paragraph (and page, document, and section) via foreign keys.

Chunks are produced from processed paragraphs by a deterministic, sentence-first
algorithm:

- Text is split on sentence boundaries (`.`, `!`, `?`), protecting decimals
  (`3.14`), percentages (`12.5%`), abbreviations (`U.S.`, `Inc.`), and
  enumerators (`Item 1A.`).
- Sentences are accumulated up to a target token budget; a maximum budget is
  never exceeded except for a single indivisible unit.
- A single oversized sentence falls back to secondary boundaries
  (`;`, `:`, `,`, `)`) and finally to fixed token windows, with no text loss.
- Configurable overlap repeats trailing sentence context into the next chunk.
- A below-minimum trailing chunk is merged back into its predecessor.

Character offsets satisfy `paragraph.full_text[start_char:end_char] == chunk_text`
for contiguous ranges, so the exact source span is always recoverable.

### Tokenizer

Token counts use a deterministic, dependency-free regex tokenizer
(`regex_word`) by default. It requires no network access and preserves numeric
and financial content. A `Tokenizer` protocol and `get_tokenizer` factory allow
a subword tokenizer (e.g. `tiktoken`) to be plugged in later without changing
chunking logic.

### Re-chunking

A document whose `processing_status` is `completed` may be re-chunked. Existing
chunks are deleted and recreated in a single transaction, so regeneration never
produces duplicates. A document currently chunking is rejected with `409`.

### Endpoints

```http
POST /api/v1/documents/{document_id}/chunks/generate
GET  /api/v1/documents/{document_id}/chunks
GET  /api/v1/documents/{document_id}/chunks/{chunk_id}
```

The list endpoint supports `page`, `page_size`, `page_number`, `paragraph_id`,
and `section_title` query parameters.

Example:

```bash
curl -X POST http://localhost:8000/api/v1/documents/$ID/chunks/generate
curl "http://localhost:8000/api/v1/documents/$ID/chunks?page=1&page_size=50"
```

### Limitations

- The default tokenizer is an approximation, not model-specific subword tokens.
- Sentence splitting is heuristic and English-oriented.
- No embeddings, full-text search vectors, or PostgreSQL FTS are created in this
  phase.

## Table Extraction

LedgerLens extracts structured financial tables from a processed document while
preserving structure: title, page, section, headers (including multi-level),
row labels, cells, derived units and currency, negatives, percentages,
decimals, bounding box, extraction method, a rule-based confidence score, and
warnings. Each table is stored as structured JSON plus a Markdown rendering and
a raw text form. The structured JSON is the source of truth; Markdown is for
display only.

### Pipeline

1. **Detection** — pdfplumber ruling-line and aligned-text signals, augmented by
   Phase 3 probable-table regions.
2. **Extraction** — pdfplumber runs first (`lines` strategy, then `text`).
   Camelot is an optional fallback (`lattice` when ruling lines are present,
   otherwise `stream`) used only when pdfplumber yields nothing valid and
   Camelot is installed and enabled.
3. **Normalization** — Unicode NFKC, multi-line cell merging, whitespace
   collapsing, empty row/column removal, width alignment; financial symbols,
   signs, parentheses, and dashes are preserved.
4. **Header detection & flattening** — single or multi-level headers.
5. **Validation** — rejects prose, bullet/numbered lists, page-number strips,
   and punctuation-only blocks; keeps recoverable issues as warnings.
6. **Confidence, fingerprinting & de-duplication** — a deterministic score plus
   a SHA-256 content fingerprint that collapses duplicates from multiple
   strategies.
7. **Title & section association**, then **continuation detection** across
   pages (tables are stored separately; page citations are preserved).

Stored extraction-method values: `pdfplumber_lines`, `pdfplumber_text`,
`camelot_lattice`, `camelot_stream`.

### Camelot (optional)

Camelot requires heavy optional dependencies (`pandas`, OpenCV) and, for
lattice, a system Ghostscript install. It is never imported at startup and its
absence never breaks the app. Install with:

```bash
pip install ".[tables]"
```

When Camelot is unavailable, extraction continues with pdfplumber and logs a
safe warning. In tests the runner is injected/mocked, so no Ghostscript, Java,
or network access is required.

### Re-extraction and no-table behavior

- Re-extraction is allowed for `completed` or previously `failed` documents; a
  document currently extracting is rejected with `409`.
- Existing tables are deleted and recreated in a single transaction; a failure
  rolls back and records a separate failure state.
- A document with no detected tables **succeeds** with `table_count == 0`.

### Endpoints

```http
POST /api/v1/documents/{document_id}/tables/extract
GET  /api/v1/documents/{document_id}/tables
GET  /api/v1/documents/{document_id}/tables/{table_id}
```

The list endpoint supports `page`, `page_size`, `page_number`, `section_title`,
`extraction_method`, and `min_confidence` query parameters.

Example:

```bash
curl -X POST http://localhost:8000/api/v1/documents/$ID/tables/extract
curl "http://localhost:8000/api/v1/documents/$ID/tables?min_confidence=0.5"
```

Example table response (abridged):

```json
{
  "id": "…",
  "page_number": 1,
  "section_title": null,
  "table_title": "Table 1. Consolidated Statements of Operations",
  "headers": ["Metric", "2023", "2024"],
  "rows": [["Revenue", "12.4", "14.6"], ["Net income", "2.1", "2.8"]],
  "markdown_content": "| Metric | 2023 | 2024 |\n| --- | --- | --- |\n| Revenue | 12.4 | 14.6 |",
  "extraction_method": "pdfplumber_lines",
  "extraction_confidence": 0.96,
  "warnings": [],
  "units": "millions",
  "currency": "$",
  "is_continuation": false
}
```

### Limitations

- Camelot is not installed in this environment; the fallback is wired but
  inactive. Extraction currently relies on pdfplumber.
- Detection is signal-driven and may miss highly irregular or image-only tables
  (no OCR is performed).
- Units/currency are heuristic hints derived from cell text, not authoritative.
- Embeddings and semantic search are not created in this phase.

## Table Summarization

Each extracted table is given a concise, searchable textual summary describing
what the table represents, its key rows and columns, time periods, notable
changes, totals, and units. Summaries are stored separately from tables (one
summary per table) and are guaranteed not to invent values.

### Pipeline

1. Build a prompt that renders the full structured table (title, section,
   headers, rows, unit/currency hints) and instructs the model to use only
   values present in the table.
2. Call the configured language model and validate the response: every numeric
   value mentioned in the summary must appear in the table's cells (currency
   symbols, grouping commas, decimals, parentheses, percentages, and scale
   words such as "billion" are normalized before comparison).
3. Retry on transient model errors or failed validation, up to
   `TABLE_SUMMARY_MAX_ATTEMPTS`.
4. Build a combined `search_text` (title, section, headers, row labels,
   selected values, and the summary) for later search.

### Language model (optional)

The language model is optional. When `OPENAI_API_KEY` is unset (or the provider
is unsupported), or when the model repeatedly returns values not present in the
table, the service falls back to a **deterministic template summary** built
solely from the table's own data. This guarantees that every table has a
hallucination-free summary and lets the feature run fully offline. The
`source_model` field records which path produced each summary
(`fallback_template` for the deterministic path).

### Re-generation and no-table behavior

Generating summaries requires that tables have already been extracted
(`table_extraction_status == completed`), otherwise the request is rejected with
`DOCUMENT_TABLES_NOT_EXTRACTED` (409). Re-running generation replaces existing
summaries in a single transaction. A document with no tables succeeds with
`summary_count == 0`.

### Endpoints

```http
POST /api/v1/documents/{document_id}/tables/summaries/generate
GET  /api/v1/documents/{document_id}/tables/summaries
GET  /api/v1/documents/{document_id}/tables/{table_id}/summary
```

Example:

```bash
curl -X POST http://localhost:8000/api/v1/documents/$ID/tables/summaries/generate
curl "http://localhost:8000/api/v1/documents/$ID/tables/summaries"
```

Example summary response (abridged):

```json
{
  "id": "…",
  "table_id": "…",
  "summary_text": "This table, titled 'Income Statement', appears in the section 'Financials'. It contains the columns: Metric, 2023, 2024. The rows cover: Revenue, Net income.",
  "source_model": "fallback_template",
  "is_validated": true,
  "validation_warnings": []
}
```

### Limitations

- When no language model is configured, summaries are structural (built from
  headers and row labels) rather than analytical.

## Embeddings and Semantic Search

Text chunks and table summaries are embedded into vectors and stored on their
respective rows, enabling semantic (meaning-based) search across a document's
narrative text and tables.

### What is embedded

- **Text chunks** are embedded from their `chunk_text`.
- **Table summaries** are embedded from their `search_text` (title, section,
  headers, row labels, selected values, and the generated summary), so a table
  is retrievable by the concepts it describes.

Embeddings are stored in a pgvector `vector` column on PostgreSQL. For the
offline test suite (SQLite) the same column is stored as a JSON list and cosine
similarity is computed in Python; this is a test-portability path only and is
never used as a silent production fallback.

### Pipeline

1. Generation requires that chunking (`chunking_status == completed`) and table
   summarization (`table_summary_status == completed`) are both complete;
   otherwise the request is rejected with `DOCUMENT_NOT_CHUNKED` (409) or
   `DOCUMENT_TABLES_NOT_SUMMARIZED` (409).
2. Chunk texts and summary search texts are embedded in batches of
   `EMBEDDING_BATCH_SIZE` (one provider call per batch). Only transient provider
   failures are retried, up to `EMBEDDING_MAX_RETRIES`.
3. Every returned vector is validated against `EMBEDDING_DIMENSION`; a mismatch
   fails the run with `EMBEDDING_DIMENSION_MISMATCH`.
4. All vectors are computed first, then assigned and committed in a single
   transaction, so a document is never left partially embedded. Re-running
   replaces existing embeddings atomically.

When chunks or table summaries are regenerated, the document's embeddings are
marked stale (`embedding_status` reset to `pending`) so they can be regenerated.

### Embedding provider (optional)

The embedding provider is optional and constructed lazily. When
`OPENAI_API_KEY` is unset (or the provider is unsupported), embedding and search
requests are rejected with `EMBEDDING_PROVIDER_UNAVAILABLE` (503) or
`SEARCH_PROVIDER_UNAVAILABLE` (503) and the application still starts normally. No
network client is created at import time.

### Semantic search

Search embeds the query with a single provider call and ranks text chunks and
table summaries together by cosine similarity, returning results with full
provenance (document, page, section, and source ids). Searches can be scoped to
a single document and filtered by `content_type` (`text_chunk` or
`table_summary`), `page_number`, and `section_title`. Results are capped by
`top_k` (bounded by `SEARCH_MAX_LIMIT`, defaulting to `SEARCH_DEFAULT_LIMIT`).
This phase performs pure semantic search only; it never falls back to keyword
search.

### Endpoints

```http
POST /api/v1/documents/{document_id}/embeddings/generate
GET  /api/v1/documents/{document_id}/embeddings/status
POST /api/v1/search
```

Example:

```bash
curl -X POST http://localhost:8000/api/v1/documents/$ID/embeddings/generate
curl "http://localhost:8000/api/v1/documents/$ID/embeddings/status"
curl -X POST http://localhost:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "total revenue growth", "document_id": "'$ID'", "top_k": 5}'
```

Example search response (abridged):

```json
{
  "query": "total revenue growth",
  "count": 1,
  "results": [
    {
      "result_type": "table_summary",
      "id": "…",
      "document_id": "…",
      "page_number": 3,
      "section_title": "Financials",
      "score": 0.87,
      "content": "This table, titled 'Income Statement'…",
      "table_id": "…"
    }
  ]
}
```

### Configuration variables

- `EMBEDDING_BATCH_SIZE`, `EMBEDDING_REQUEST_TIMEOUT_SECONDS`,
  `EMBEDDING_MAX_RETRIES`, `EMBEDDING_RETRY_BASE_DELAY_SECONDS`,
  `EMBEDDING_INDEX_TYPE`, `EMBEDDING_INDEX_LISTS`
- `SEARCH_DEFAULT_LIMIT`, `SEARCH_MAX_LIMIT`, `SEARCH_MAX_QUERY_LENGTH`

## Keyword Search

Keyword (lexical) search runs independently from semantic search and does **not**
require embeddings. It matches the exact words, phrases, years, and numbers in a
query against the same text chunks and table summaries. Semantic search
(`POST /api/v1/search`) and keyword search (`POST /api/v1/search/keyword`) are
separate endpoints and their scores are never combined; hybrid scoring is a
later phase.

### PostgreSQL full-text search

On PostgreSQL each searchable row has a persisted, generated `tsvector`
`search_vector` column (backed by a GIN index). For text chunks the section
title is weighted `A` and the searchable text `B`; for table summaries the
structured searchable text (title, section, headers, row labels, and values) is
weighted `A` and the narrative summary `B`. Because the columns are
`GENERATED ALWAYS ... STORED`, PostgreSQL recomputes them automatically whenever
the underlying text changes — including when chunks or summaries are
regenerated — so the search vectors never go stale, with no triggers or
application writes. Queries use `websearch_to_tsquery` and rank with
`ts_rank_cd`; user input is always passed as a bound parameter and never
concatenated into SQL. The text-search configuration is set by
`KEYWORD_SEARCH_LANGUAGE` (default `english`).

### SQLite (test-only) path

The offline test suite runs on SQLite, which has no `tsvector` support. There
the keyword path loads the structurally-filtered candidate rows and computes a
deterministic token-overlap score in Python. This is a test-portability
approximation only and is **not** equivalent to PostgreSQL full-text search.

### Ranking

The lexical score is `ts_rank_cd` (PostgreSQL) or token overlap (SQLite),
normalized to `[0, 1]`, plus configurable bonuses for exact-phrase, exact-token,
numeric, year, and title/section matches. No semantic similarity is involved.
Each result reports its `matched_terms` and a `match_type` of `full_text`,
`phrase`, `exact`, `numeric`, `year`, or `mixed`.

### Filters and readiness

Keyword search can be scoped to a single document and filtered by `page_number`,
`section_title`, `result_types` (`text_chunk` and/or `table_summary`), and
`minimum_score`. Results are capped by `top_k` (bounded by
`KEYWORD_SEARCH_MAX_LIMIT`, defaulting to `KEYWORD_SEARCH_DEFAULT_LIMIT`).
Document-scoped search requires only that the document exists
(`DOCUMENT_NOT_FOUND`, 404); it does not require embeddings. Returning zero
results is not an error.

### Endpoint

```http
POST /api/v1/search/keyword
```

Example:

```bash
curl -X POST http://localhost:8000/api/v1/search/keyword \
  -H "Content-Type: application/json" \
  -d '{"document_id":"DOCUMENT_UUID","query":"\"net income\" 2025","top_k":10}'
```

Example keyword-search response (abridged):

```json
{
  "query": "\"net income\" 2025",
  "search_type": "keyword",
  "count": 1,
  "results": [
    {
      "result_type": "text_chunk",
      "source_id": "…",
      "document_id": "…",
      "page_number": 3,
      "section_title": "Income Statement",
      "content": "Net income increased in 2025…",
      "score": 0.92,
      "matched_terms": ["net income", "net", "income", "2025"],
      "match_type": "mixed"
    }
  ]
}
```

### Configuration variables

- `KEYWORD_SEARCH_LANGUAGE`, `KEYWORD_SEARCH_MAX_QUERY_LENGTH`,
  `KEYWORD_SEARCH_DEFAULT_LIMIT`, `KEYWORD_SEARCH_MAX_LIMIT`,
  `KEYWORD_SEARCH_PREFIX_MATCHING`
- `KEYWORD_SEARCH_EXACT_MATCH_BONUS`, `KEYWORD_SEARCH_PHRASE_MATCH_BONUS`,
  `KEYWORD_SEARCH_NUMERIC_MATCH_BONUS`, `KEYWORD_SEARCH_YEAR_MATCH_BONUS`,
  `KEYWORD_SEARCH_TITLE_MATCH_BONUS`

## Hybrid Search

Hybrid search combines the semantic (Phase 7) and keyword (Phase 8) systems into
one ranked list, so a document can be retrieved both by meaning and by exact
wording. It runs both retrieval systems, normalizes their scores onto a common
scale, fuses them with configurable weights, merges duplicate sources, balances
result types, and returns a stable ranked list. The standalone
`POST /api/v1/search` and `POST /api/v1/search/keyword` endpoints are unchanged.

### Why normalization matters

Semantic (cosine-based) and keyword (lexical `ts_rank`) scores use different
ranges. Combining raw scores would let one system dominate purely because of its
scale. Hybrid search therefore normalizes each candidate set independently
before weighting.

### Score normalization

`HYBRID_SCORE_NORMALIZATION` selects the method (`min_max` default, or `rank`).
`min_max` rescales each candidate set to `[0, 1]`:

```text
normalized = (score - min) / (max - min)
```

Edge cases are deterministic: an empty set yields no results; a single candidate
or an all-equal set maps to `1.0` when the shared value is positive and `0.0`
otherwise (never dividing by zero). The `rank` method uses reciprocal rank
`1 / (60 + rank)` and is robust to score outliers.

### Fusion formula

```text
hybrid_score =
    normalized_semantic * semantic_weight +
    normalized_keyword  * keyword_weight
    (+ HYBRID_BOTH_MATCH_BONUS if the source was found by both systems)
```

The result is clamped to `[0, 1]`. A source missing from one system contributes
a normalized component score of `0` for that system and is **not** discarded.
Weights come from `HYBRID_SEMANTIC_WEIGHT` and `HYBRID_KEYWORD_WEIGHT` and are
normalized internally so they always sum to `1.0` (e.g. `3` and `2` behave like
`0.6` and `0.4`); the raw values need not sum to `1`. The public response returns
the **normalized** component scores as `semantic_score` and `keyword_score`.

### Candidate oversampling

Each system is queried for more candidates than the final `top_k` so a result
ranking moderately in both systems can still rank highly overall:

```text
candidates_per_source =
    min(top_k * HYBRID_CANDIDATE_MULTIPLIER, HYBRID_MAX_CANDIDATES_PER_SOURCE)
```

Retrieval is always bounded. The final `minimum_score` threshold is applied only
to the fused hybrid score — component retrieval uses a zero threshold so strong
single-system candidates survive to fusion.

### Result-type balancing

When enabled (`HYBRID_ENABLE_RESULT_BALANCING`) and both result types are
requested, hybrid search reserves `HYBRID_MIN_TEXT_RESULTS` /
`HYBRID_MIN_TABLE_RESULTS` slots so answers are not dominated by one type. It
ranks globally, reserves the minimum slots, then fills the rest by score.
Balancing affects selection only — it never changes scores, never fabricates a
missing type, and never includes results below `minimum_score`. If `top_k` is
too small for both minimums, results fall back to top-`top_k` by score.

### Ranking order

Ties are broken deterministically: hybrid score (desc), both-source matches
before single-source, higher of the two normalized component scores (desc), page
number (asc), result type, then source id.

### Readiness

Hybrid search is document-scoped and depends on semantic retrieval. The document
must exist (`DOCUMENT_NOT_FOUND`, 404) and its embeddings must be generated
(`EMBEDDINGS_NOT_GENERATED`, 409). Hybrid search never silently degrades into
keyword-only search when embeddings are missing; standalone keyword search
remains available without embeddings.

### Execution

Semantic and keyword retrieval run sequentially because the composed services
share one SQLAlchemy `AsyncSession`, which must not execute concurrent
operations. Correctness is favored over concurrency.

### Endpoint

```http
POST /api/v1/search/hybrid
```

Example:

```bash
curl -X POST http://localhost:8000/api/v1/search/hybrid \
  -H "Content-Type: application/json" \
  -d '{
    "document_id": "DOCUMENT_UUID",
    "query": "\"net income\" growth in 2025",
    "top_k": 10
  }'
```

Example hybrid-search response (abridged):

```json
{
  "query": "\"net income\" growth in 2025",
  "search_type": "hybrid",
  "semantic_weight": 0.6,
  "keyword_weight": 0.4,
  "count": 1,
  "results": [
    {
      "result_type": "table_summary",
      "source_id": "…",
      "document_id": "…",
      "page_number": 48,
      "section_title": "Financial Statements",
      "title": "Consolidated Statements of Operations",
      "content": "The table compares revenue and net income…",
      "semantic_score": 0.88,
      "keyword_score": 0.94,
      "hybrid_score": 0.9,
      "matched_terms": ["net income", "2025"],
      "match_type": "mixed"
    }
  ]
}
```

### Current limitations

- Hybrid search returns chunk and table-summary content only; it does not expand
  to full paragraphs or full tables and generates no answers.
- The `rank` normalization mode is available but `min_max` is the tested default.
- Query-aware classification and re-ranking are provided by the separate
  `/search/reranked` endpoint (below); the hybrid endpoint itself uses fixed
  configured weights.

### Configuration variables

- `HYBRID_SEMANTIC_WEIGHT`, `HYBRID_KEYWORD_WEIGHT`, `HYBRID_BOTH_MATCH_BONUS`
- `HYBRID_CANDIDATE_MULTIPLIER`, `HYBRID_MAX_CANDIDATES_PER_SOURCE`
- `HYBRID_SCORE_NORMALIZATION`
- `HYBRID_ENABLE_RESULT_BALANCING`, `HYBRID_MIN_TEXT_RESULTS`,
  `HYBRID_MIN_TABLE_RESULTS`
- `HYBRID_SEARCH_MAX_QUERY_LENGTH`, `HYBRID_SEARCH_DEFAULT_LIMIT`,
  `HYBRID_SEARCH_MAX_LIMIT`

## Reranked Search (Query Classification + Re-Ranking)

Reranked search classifies the financial question, biases hybrid retrieval by
query type, and re-ranks the candidates using deterministic financial-document
signals. It returns the classification and an explainable per-result signal
breakdown. The `/search`, `/search/keyword`, and `/search/hybrid` endpoints are
unchanged. No answer is generated yet — this phase improves retrieval quality
only.

### Query types

Queries are classified into one of: `narrative`, `table_lookup`, `comparison`,
`calculation`, `trend`, `definition`, `risk_analysis`, `summary`.

### Classification behavior

A deterministic, rule-based classifier inspects extracted query features
(years, numbers, percentages, currency values, financial terms, and intent
markers). Rules are applied in a fixed priority so overlapping signals resolve
predictably:

```text
calculation > comparison > trend > risk_analysis > summary > definition
            > table_lookup > narrative
```

For example, "What was the percentage increase in revenue between 2024 and
2025?" classifies as `calculation` (not comparison or table lookup), and
"What is revenue in 2025?" classifies as `table_lookup` (a metric lookup, not a
`definition`, even though it starts with "what is").

### Rule-based confidence

Confidence is a deterministic rule score in `[0, 1]` (not a calibrated
probability): a matched primary indicator scores `0.85`, each supporting signal
adds `0.05` up to `0.95`, and the `narrative` fallback is `0.5`.

### Retrieval profiles

Each query type maps to a central profile of effective `semantic / keyword`
weights (normalized to sum to 1.0), a preferred result type, and whether the
numeric-table bonus applies:

| Query type | semantic | keyword | prefers |
| --- | --- | --- | --- |
| narrative | 0.70 | 0.30 | text_chunk |
| table_lookup | 0.35 | 0.65 | table_summary |
| comparison | 0.45 | 0.55 | table_summary |
| calculation | 0.35 | 0.65 | table_summary |
| trend | 0.60 | 0.40 | table_summary |
| definition | 0.75 | 0.25 | text_chunk |
| risk_analysis | 0.65 | 0.35 | text_chunk |
| summary | 0.75 | 0.25 | text_chunk |

### Re-ranking formula

Candidates are oversampled from hybrid retrieval
(`min(top_k * RERANK_CANDIDATE_MULTIPLIER, RERANK_MAX_CANDIDATES)`) and re-scored
(clamped to `[0, 1]`):

```text
rerank_score =
    hybrid_score * RERANK_HYBRID_BASE_WEIGHT
    + exact_year_match
    + financial_term_match
    + numeric_table_bonus
    + section_match
    + title_match
    + result_type_bonus
    + page_proximity
```

Every bonus is configuration-driven. Exact-year and financial-term signals scale
by the proportion of query years/terms found in the content, title, and section.
The numeric-table bonus applies only to table summaries for numeric query types.
The result-type bonus applies only when a result matches the profile's preferred
type (the non-preferred type is never filtered out).

### Ranking signals

Each result carries an explainable `ranking_signals` object: `exact_year_match`,
`financial_term_match`, `numeric_table_bonus`, `section_match`, `title_match`,
`result_type_bonus`, `page_proximity`.

### Page proximity

Proximity is measured from the page of the top pre-rerank candidate: same page
×1.0, one page away ×0.5, two pages away ×0.25, otherwise 0 — scaled by
`RERANK_PAGE_PROXIMITY_BONUS`. It is skipped when page numbers are unavailable
and is deliberately small so it never dominates content relevance.

### Readiness

Same as hybrid search: the document must exist (`DOCUMENT_NOT_FOUND`, 404) and
its embeddings must be generated (`EMBEDDINGS_NOT_GENERATED`, 409). There is no
silent keyword-only fallback, and no-result queries return an empty list.

### Endpoint

```http
POST /api/v1/search/reranked
```

Example:

```bash
curl -X POST http://localhost:8000/api/v1/search/reranked \
  -H "Content-Type: application/json" \
  -d '{
    "document_id": "DOCUMENT_UUID",
    "query": "Compare revenue and net income between 2024 and 2025",
    "top_k": 10
  }'
```

Example response (abridged):

```json
{
  "query": "Compare revenue and net income between 2024 and 2025",
  "search_type": "reranked",
  "query_classification": {
    "query_type": "comparison",
    "confidence": 0.95,
    "detected_years": [2024, 2025],
    "detected_numbers": [],
    "financial_terms": ["revenue", "net income"],
    "requires_table": true,
    "requires_calculation": false
  },
  "effective_weights": { "semantic": 0.45, "keyword": 0.55 },
  "count": 1,
  "results": [
    {
      "result_type": "table_summary",
      "source_id": "…",
      "page_number": 48,
      "section_title": "Financial Statements",
      "title": "Consolidated Statements of Operations",
      "content": "The table compares revenue and net income…",
      "semantic_score": 0.82,
      "keyword_score": 0.96,
      "hybrid_score": 0.9,
      "rerank_score": 0.97,
      "matched_terms": ["2024", "2025", "revenue", "net income"],
      "match_type": "mixed",
      "ranking_signals": {
        "exact_year_match": 0.1,
        "financial_term_match": 0.1,
        "numeric_table_bonus": 0.15,
        "section_match": 0.05,
        "title_match": 0.05,
        "result_type_bonus": 0.1,
        "page_proximity": 0.0
      }
    }
  ]
}
```

### Current limitations

- No answer is generated: this phase returns ranked evidence with classification
  and ranking metadata only. Answer generation, context expansion, and citations
  are deferred to a later phase.
- Classification is deterministic and rule-based (no LLM); confidence is a rule
  score, not a calibrated probability.

### Configuration variables

- `RERANK_SEARCH_MAX_QUERY_LENGTH`, `RERANK_SEARCH_DEFAULT_LIMIT`,
  `RERANK_SEARCH_MAX_LIMIT`
- `RERANK_CANDIDATE_MULTIPLIER`, `RERANK_MAX_CANDIDATES`
- `RERANK_HYBRID_BASE_WEIGHT`
- `RERANK_EXACT_YEAR_BONUS`, `RERANK_FINANCIAL_TERM_BONUS`,
  `RERANK_NUMERIC_TABLE_BONUS`, `RERANK_SECTION_MATCH_BONUS`,
  `RERANK_TITLE_MATCH_BONUS`, `RERANK_RESULT_TYPE_BONUS`,
  `RERANK_PAGE_PROXIMITY_BONUS`

## Question Answering

The question-answering pipeline produces a grounded, cited answer from a single
document's evidence. Retrieval uses the Phase 10 reranked search; the selected
small chunks are then **expanded to their complete source paragraphs and
complete structured tables** before an answer is generated. The four search
endpoints are unchanged.

### Pipeline

```text
Question -> reranked retrieval -> evidence expansion (full paragraph / full table)
        -> deduplication -> token-budgeted context -> answer provider
        -> citation validation -> answer + citations
```

### Grounding rules

The provider is instructed to answer only from the supplied evidence; never
invent values; preserve every number, currency symbol, unit, date, percentage,
decimal place, parenthesis, and negative sign; match table values to the correct
row/column; cite each claim with a `[SOURCE n]` marker; show formulas (with cited
inputs) for calculations; and, when evidence is insufficient, return the exact
no-answer sentence. No investment/tax/legal advice is given.

### Evidence expansion

Retrieval works on small chunks, but the answer generator receives complete
evidence. Each retrieved text chunk is expanded to its full `Paragraph`
(`full_text`), and each retrieved table summary is expanded to its full `Table`
(headers, rows, units/currency). Evidence is de-duplicated by paragraph id and
table id — multiple chunks from one paragraph collapse to a single source — and
sources are bulk-fetched to avoid N+1 queries. Every source is verified to belong
to the requested document.

### Context limits

Evidence is assembled into `[SOURCE n]` blocks within a deterministic token
budget (`ANSWER_CONTEXT_MAX_TOKENS` minus the system prompt, question, and
`ANSWER_RESERVED_OUTPUT_TOKENS`). Evidence is added in re-rank order up to
`ANSWER_MAX_EVIDENCE_ITEMS`; the lowest-ranked items are dropped first. Oversized
paragraphs are truncated on whole-sentence boundaries (never mid-number); tables
always keep their headers, prefer query-relevant rows, cap rows/cells
(`ANSWER_MAX_TABLE_ROWS`, `ANSWER_MAX_CELL_LENGTH`), and show a
`[Table truncated: X of Y rows included]` marker.

### Provider configuration

The answer provider is optional and built lazily: with no `OPENAI_API_KEY` (or
an unsupported `ANSWER_PROVIDER`) the app still starts, and the endpoint returns
`ANSWER_PROVIDER_UNAVAILABLE` (503) when called. Transient failures (timeouts,
rate limits, 5xx) are retried up to `ANSWER_MAX_RETRIES`; authentication failures
are not retried. Temperature defaults to `0` for deterministic answers.

### Citations and no-answer

Citations are validated against the built context: unknown, out-of-range, or
wrong-document markers are dropped, duplicates collapse, and order follows first
appearance. Paragraph citations use the paragraph id; table citations use the
table id. When there is no evidence, the provider reports insufficient evidence,
or it returns the exact fallback, the response is:

```text
The provided document does not contain enough information to answer this question.
```

with `citations: []` and `no_answer: true`. Confidence is a documented heuristic
(`0.7 * mean top-evidence re-rank + 0.3 * citation coverage`), `0.0` for
no-answer.

### Endpoint

```http
POST /api/v1/questions
```

Example:

```bash
curl -X POST http://localhost:8000/api/v1/questions \
  -H "Content-Type: application/json" \
  -d '{
    "document_id": "DOCUMENT_UUID",
    "question": "How did revenue and net income change between 2024 and 2025?",
    "top_k": 8
  }'
```

Example response (abridged):

```json
{
  "document_id": "…",
  "question": "How did revenue and net income change between 2024 and 2025?",
  "answer": "Revenue increased from $12.4B to $14.6B while net income rose from $2.1B to $2.8B [SOURCE 1].",
  "query_type": "comparison",
  "confidence": 0.88,
  "citations": [
    {
      "source_type": "table",
      "source_id": "…",
      "page_number": 48,
      "section_title": "Financial Statements",
      "title": "Consolidated Statements of Operations",
      "evidence_excerpt": "Consolidated Statements of Operations",
      "source_marker": "SOURCE 1"
    }
  ],
  "retrieval": { "candidate_count": 8, "evidence_count": 5 },
  "no_answer": false
}
```

### Current limitations

- Single-document questions only; no multi-document or cross-company comparison.
- No answer streaming, conversation memory, or chat history.
- The application does not perform financial calculations for the user; it asks
  the provider to show formulas with cited inputs and declines when inputs are
  missing.
- The offline token budget uses the deterministic word/punctuation tokenizer, an
  approximation of provider tokenization.
- Query logging is intentionally deferred (no `query_logs` table, no migration).

### Configuration variables

- `QUESTION_MAX_LENGTH`, `ANSWER_RETRIEVAL_TOP_K`, `ANSWER_MAX_RETRIEVAL_TOP_K`
- `ANSWER_CONTEXT_MAX_TOKENS`, `ANSWER_RESERVED_OUTPUT_TOKENS`,
  `ANSWER_MAX_EVIDENCE_ITEMS`, `ANSWER_MAX_TABLE_ROWS`, `ANSWER_MAX_CELL_LENGTH`
- `ANSWER_PROVIDER`, `ANSWER_MODEL`, `ANSWER_TEMPERATURE`,
  `ANSWER_MAX_OUTPUT_TOKENS`, `ANSWER_REQUEST_TIMEOUT_SECONDS`,
  `ANSWER_MAX_RETRIES`

## Production Readiness

LedgerLens ships with production-hardening features that stay safe by default in
development and test (authentication and rate limiting are opt-in) and are
enabled through configuration for production.

### Environments

`APP_ENV` selects behavior: `development` (human-readable logs, docs on, auth
optional), `test` (deterministic, SQLite-compatible, fake providers), and
`production` (structured JSON logs, docs optionally off, auth recommended). In
production the app refuses to start with `APP_DEBUG=true`, empty/wildcard
`TRUSTED_HOSTS`, `AUTH_ENABLED=true` without `API_KEYS`, or a wildcard CORS
origin combined with credentials.

### Authentication

Set `AUTH_ENABLED=true` and `API_KEYS=key-one,key-two` to require an `X-API-Key`
header on all document, search, and question endpoints (health endpoints stay
public). Keys are compared in constant time and multiple keys are supported for
zero-downtime rotation. Missing/invalid keys return `401`
(`AUTHENTICATION_REQUIRED` / `INVALID_API_KEY`). See `docs/SECURITY.md`.

### Rate limiting

Set `RATE_LIMIT_ENABLED=true` to apply an in-memory fixed-window limit
(`RATE_LIMIT_REQUESTS` per `RATE_LIMIT_WINDOW_SECONDS`), keyed by API key or
client IP. Rejections return `429` with `Retry-After` and `X-RateLimit-*`
headers. The limiter is per process; use a gateway limiter for multi-instance
deployments.

### Request tracing and logging

Every response carries an `X-Request-ID` (a safe incoming value is reused, else
one is generated). `LOG_FORMAT=json` emits structured logs with the request id,
method, path, status, and duration. A redaction filter masks secret-looking
fields; bodies, document text, prompts, and answers are never logged.

### Security headers, hosts, and CORS

Every response includes `X-Content-Type-Options`, `X-Frame-Options`,
`Referrer-Policy`, `Permissions-Policy`, and a strict `Content-Security-Policy`
(relaxed only for docs). `TRUSTED_HOSTS` rejects unexpected `Host` headers, and
CORS is disabled unless configured (no wildcard-with-credentials).

### Health probes

- `GET /api/v1/health/live` — liveness, no I/O.
- `GET /api/v1/health/ready` — database, upload directory, pgvector, and
  provider-configuration checks (no network calls); `503` when not ready.
- `GET /api/v1/health` — legacy liveness alias.

### Docker

```bash
docker build -t ledgerlens:latest .
docker compose up -d postgres
docker compose run --rm migrate     # apply migrations explicitly
docker compose up -d api
```

The image runs as a non-root user with a writable uploads volume and a liveness
healthcheck. Migrations are never run automatically at startup. See
`docs/DEPLOYMENT.md` and `docs/RUNBOOK.md`.

### Testing markers

```bash
pytest                 # full offline suite (postgres tests skip cleanly)
pytest -m "not postgres"
pytest -m postgres     # requires a live PostgreSQL + pgvector (CI)
```

### Retrieval evaluation

```bash
python -m scripts.evaluate_retrieval --dataset scripts/eval_dataset.example.json
```

Computes Recall@5/@10, MRR, and table-retrieval accuracy. See
`docs/EVALUATION.md`.

## Configuration

All configuration is environment-driven. See `app/config.py` for the complete
list of supported variables and their defaults (application, database,
uploads, embeddings, LLM, chunking, and search weights). No secrets, URLs, or
paths are hardcoded.

Chunking variables: `CHUNK_TARGET_TOKENS`, `CHUNK_OVERLAP_TOKENS`,
`CHUNK_MAX_TOKENS`, `CHUNK_MIN_TOKENS`, `CHUNK_TOKENIZER`,
`CHUNK_TOKENIZER_ENCODING`. Invalid combinations (for example overlap ≥ target)
are rejected at startup.

Table variables: `TABLE_MIN_ROWS`, `TABLE_MIN_COLUMNS`, `TABLE_MIN_CONFIDENCE`,
`TABLE_ENABLE_CAMELOT`, `TABLE_TRY_LATTICE`, `TABLE_TRY_STREAM`,
`TABLE_MAX_TABLES_PER_PAGE`, `TABLE_MAX_ROWS`, `TABLE_MAX_COLUMNS`,
`TABLE_CONTINUATION_HEADER_SIMILARITY`, `TABLE_DUPLICATE_BBOX_TOLERANCE`.
Invalid combinations (for example max rows &lt; min rows) are rejected at
startup.

Table-summary variables: `TABLE_SUMMARY_MAX_ATTEMPTS`,
`TABLE_SUMMARY_TEMPERATURE`, `TABLE_SUMMARY_MAX_OUTPUT_TOKENS`,
`TABLE_SUMMARY_MAX_ROWS_IN_PROMPT`. The language model is selected via
`LLM_PROVIDER`, `LLM_MODEL`, and `OPENAI_API_KEY`; when unset, summaries use the
deterministic fallback.
