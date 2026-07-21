# Retrieval Evaluation

`scripts/evaluate_retrieval.py` measures how well reranked retrieval surfaces the
expected evidence for a set of labelled questions. It is deterministic and makes
no external API calls by default.

## Dataset format

A JSON array of objects:

```json
[
  {
    "document_id": "00000000-0000-0000-0000-000000000001",
    "question": "What was revenue in 2025?",
    "expected_page": 48,
    "expected_source_type": "table"
  }
]
```

- `document_id` — a valid UUID of an already-ingested document.
- `question` — non-empty natural-language question.
- `expected_page` — the page number that should be retrieved.
- `expected_source_type` — `"table"` or `"text"` (`"paragraph"` is accepted as
  an alias for `"text"`).

Malformed datasets (invalid JSON, missing fields, empty questions, unknown
source types) fail fast with a clear error and a non-zero exit code. See
`scripts/eval_dataset.example.json`.

## Metrics

- **Recall@5 / Recall@10** — fraction of questions whose expected
  (page, source type) appears in the top 5 / top 10 ranked results.
- **Mean Reciprocal Rank (MRR)** — mean of `1 / rank` of the first matching
  result (0 when no match).
- **Table retrieval accuracy** — Recall@5 restricted to questions whose expected
  source type is `table` (`null` when the dataset has no table questions).

A match requires both the page number and the normalized source type to agree.

## Commands

```
# Human-readable summary + machine-readable JSON
python -m scripts.evaluate_retrieval --dataset scripts/eval_dataset.example.json

# JSON only (for CI / dashboards)
python -m scripts.evaluate_retrieval --dataset path/to/dataset.json --json
```

Live runs use the reranked-search stack against the configured database. To
exercise real semantic ranking, configure an embedding provider or run against a
database populated with embeddings; otherwise recall reflects keyword/lexical
retrieval only.

## Interpreting results

- High Recall@5 with lower MRR: the right evidence is retrieved but not ranked
  first — tune re-ranking bonuses (`RERANK_*`).
- Low table retrieval accuracy on numeric questions: revisit table
  summarization and the numeric-table bonus.
- Recall of 0 across the board usually means the target documents have no
  embeddings or the `document_id`s do not exist.

## Limitations

- The tool measures retrieval, not answer correctness.
- Scores are only as meaningful as the labelled dataset; keep it representative
  and version it alongside the code.
- The offline default does not call an LLM or embedding API; results then reflect
  lexical retrieval only.
