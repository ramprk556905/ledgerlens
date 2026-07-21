"""Unit tests for the retrieval-evaluation tooling."""

import json
from uuid import UUID

import pytest

from scripts.evaluate_retrieval import (
    EvalItem,
    EvalOutcome,
    compute_metrics,
    load_dataset,
)


def _item(page: int, source_type: str) -> EvalItem:
    return EvalItem(
        document_id=UUID(int=1),
        question="q",
        expected_page=page,
        expected_source_type=source_type,
    )


def test_load_valid_dataset(tmp_path) -> None:
    path = tmp_path / "d.json"
    path.write_text(
        json.dumps(
            [
                {
                    "document_id": "00000000-0000-0000-0000-000000000001",
                    "question": "What was revenue in 2025?",
                    "expected_page": 48,
                    "expected_source_type": "table",
                }
            ]
        )
    )
    items = load_dataset(path)
    assert len(items) == 1
    assert items[0].expected_page == 48
    assert items[0].expected_source_type == "table"


def test_load_paragraph_alias_normalized(tmp_path) -> None:
    path = tmp_path / "d.json"
    path.write_text(
        json.dumps(
            [
                {
                    "document_id": "00000000-0000-0000-0000-000000000001",
                    "question": "risks?",
                    "expected_page": 3,
                    "expected_source_type": "paragraph",
                }
            ]
        )
    )
    assert load_dataset(path)[0].expected_source_type == "text"


def test_load_rejects_invalid_json(tmp_path) -> None:
    path = tmp_path / "d.json"
    path.write_text("{not json")
    with pytest.raises(ValueError):
        load_dataset(path)


def test_load_rejects_missing_field(tmp_path) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps([{"question": "q", "expected_page": 1}]))
    with pytest.raises(ValueError):
        load_dataset(path)


def test_load_rejects_empty_array(tmp_path) -> None:
    path = tmp_path / "d.json"
    path.write_text("[]")
    with pytest.raises(ValueError):
        load_dataset(path)


def test_compute_metrics_recall_and_mrr() -> None:
    outcomes = [
        EvalOutcome(_item(48, "table"), [(10, "text"), (48, "table")]),  # rank 2
        EvalOutcome(_item(12, "text"), [(12, "text")]),  # rank 1
        EvalOutcome(_item(99, "table"), [(1, "text"), (2, "text")]),  # no match
    ]
    metrics = compute_metrics(outcomes)
    assert metrics["questions"] == 3
    assert metrics["recall_at_5"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["recall_at_10"] == pytest.approx(2 / 3, abs=1e-4)
    # MRR = (1/2 + 1/1 + 0) / 3
    assert metrics["mean_reciprocal_rank"] == pytest.approx((0.5 + 1.0) / 3, abs=1e-4)
    # Table questions: page 48 (hit @2) and page 99 (miss) -> 1/2.
    assert metrics["table_retrieval_accuracy"] == pytest.approx(0.5, abs=1e-4)


def test_compute_metrics_no_table_questions() -> None:
    outcomes = [EvalOutcome(_item(1, "text"), [(1, "text")])]
    metrics = compute_metrics(outcomes)
    assert metrics["table_retrieval_accuracy"] is None
    assert metrics["recall_at_5"] == 1.0
