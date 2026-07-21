"""Offline retrieval-evaluation tool.

Scores reranked retrieval quality against a small labelled dataset using
Recall@5, Recall@10, Mean Reciprocal Rank, and table-retrieval accuracy. The
metric computation is pure and deterministic (unit-tested without a database);
``main`` wires the real reranked-search stack for end-to-end runs.

Usage::

    python -m scripts.evaluate_retrieval --dataset scripts/eval_dataset.example.json

By default no external API is called: configure a real embedding provider (or
run against a database populated with embeddings) to exercise live retrieval.
The tool never invents scores — an unpopulated database yields zero recall.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

# Source-type normalization: retrieval result types -> evaluation categories.
_TABLE_TYPES = {"table", "table_summary"}
_TEXT_TYPES = {"text", "text_chunk", "paragraph"}


@dataclass(frozen=True)
class EvalItem:
    """A single labelled evaluation question."""

    document_id: UUID
    question: str
    expected_page: int
    expected_source_type: str


@dataclass(frozen=True)
class EvalOutcome:
    """The ranked retrieval results for one evaluation item."""

    item: EvalItem
    ranked: list[tuple[int | None, str]]


def _normalize_type(source_type: str) -> str:
    lowered = source_type.strip().lower()
    if lowered in _TABLE_TYPES:
        return "table"
    if lowered in _TEXT_TYPES:
        return "text"
    return lowered


def load_dataset(path: str | Path) -> list[EvalItem]:
    """Load and validate an evaluation dataset, raising ``ValueError`` if malformed."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"dataset is not valid JSON: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError("dataset must be a non-empty JSON array")

    items: list[EvalItem] = []
    for index, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ValueError(f"item {index} must be an object")
        try:
            document_id = UUID(str(entry["document_id"]))
            question = str(entry["question"]).strip()
            expected_page = int(entry["expected_page"])
            expected_source_type = _normalize_type(str(entry["expected_source_type"]))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"item {index} is invalid: {exc}") from exc
        if not question:
            raise ValueError(f"item {index} has an empty question")
        if expected_source_type not in {"table", "text"}:
            raise ValueError(f"item {index} expected_source_type must be 'table' or 'text'")
        items.append(EvalItem(document_id, question, expected_page, expected_source_type))
    return items


def _matches(result: tuple[int | None, str], item: EvalItem) -> bool:
    page, source_type = result
    return page == item.expected_page and _normalize_type(source_type) == item.expected_source_type


def _first_match_rank(outcome: EvalOutcome) -> int | None:
    for rank, result in enumerate(outcome.ranked, start=1):
        if _matches(result, outcome.item):
            return rank
    return None


def compute_metrics(outcomes: list[EvalOutcome]) -> dict[str, Any]:
    """Return Recall@5/@10, MRR, and table-retrieval accuracy for the outcomes."""
    total = len(outcomes)
    if total == 0:
        raise ValueError("no outcomes to score")

    ranks = [_first_match_rank(outcome) for outcome in outcomes]
    recall_at_5 = sum(1 for r in ranks if r is not None and r <= 5) / total
    recall_at_10 = sum(1 for r in ranks if r is not None and r <= 10) / total
    mrr = sum((1.0 / r) if r is not None else 0.0 for r in ranks) / total

    table_indices = [i for i, o in enumerate(outcomes) if o.item.expected_source_type == "table"]
    if table_indices:
        table_hits = sum(1 for i in table_indices if ranks[i] is not None and ranks[i] <= 5)
        table_accuracy = table_hits / len(table_indices)
    else:
        table_accuracy = None

    return {
        "questions": total,
        "recall_at_5": round(recall_at_5, 4),
        "recall_at_10": round(recall_at_10, 4),
        "mean_reciprocal_rank": round(mrr, 4),
        "table_retrieval_accuracy": (
            round(table_accuracy, 4) if table_accuracy is not None else None
        ),
    }


def format_summary(metrics: dict[str, Any]) -> str:
    """Return a human-readable metric summary."""
    lines = [
        "Retrieval evaluation",
        "--------------------",
        f"Questions:               {metrics['questions']}",
        f"Recall@5:                {metrics['recall_at_5']}",
        f"Recall@10:               {metrics['recall_at_10']}",
        f"Mean Reciprocal Rank:    {metrics['mean_reciprocal_rank']}",
        f"Table retrieval @5:      {metrics['table_retrieval_accuracy']}",
    ]
    return "\n".join(lines)


async def _default_retriever(question: str, document_id: UUID) -> list[tuple[int | None, str]]:
    """Run reranked search and return (page_number, result_type) in ranked order."""
    from app.config import get_settings
    from app.database.session import async_session_factory
    from app.services.embedding_client import build_embedding_client
    from app.services.hybrid_search_service import HybridSearchService
    from app.services.keyword_search_service import KeywordSearchService
    from app.services.query_classifier import RuleBasedQueryClassifier
    from app.services.reranked_search_service import RerankedSearchQuery, RerankedSearchService
    from app.services.reranking_service import ReRankingService
    from app.services.semantic_search_service import SemanticSearchService

    settings = get_settings()
    embedding_client = build_embedding_client(settings)
    async with async_session_factory() as session:
        semantic = SemanticSearchService(session, settings, embedding_client=embedding_client)
        keyword = KeywordSearchService(session, settings)
        hybrid_service = HybridSearchService(session, settings, semantic, keyword)
        reranked = RerankedSearchService(
            session,
            settings,
            hybrid_service,
            RuleBasedQueryClassifier(),
            ReRankingService(settings),
        )
        outcome = await reranked.search(
            RerankedSearchQuery(query=question, document_id=document_id, top_k=10)
        )
        return [(r.candidate.page_number, r.candidate.result_type) for r in outcome.results]


async def _run(items: list[EvalItem]) -> list[EvalOutcome]:
    outcomes: list[EvalOutcome] = []
    for item in items:
        ranked = await _default_retriever(item.question, item.document_id)
        outcomes.append(EvalOutcome(item=item, ranked=ranked))
    return outcomes


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate LedgerLens retrieval quality.")
    parser.add_argument("--dataset", required=True, help="Path to the evaluation dataset JSON.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON only.")
    args = parser.parse_args(argv)

    try:
        items = load_dataset(args.dataset)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    outcomes = asyncio.run(_run(items))
    metrics = compute_metrics(outcomes)
    if args.json:
        print(json.dumps(metrics, indent=2))
    else:
        print(format_summary(metrics))
        print()
        print(json.dumps(metrics))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
