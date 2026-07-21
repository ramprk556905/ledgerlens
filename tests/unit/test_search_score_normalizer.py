"""Unit tests for hybrid-search score normalization."""

from app.services.search_score_normalizer import (
    MIN_MAX,
    RANK,
    normalize_by_key,
    normalize_scores,
)


def test_empty_returns_empty() -> None:
    assert normalize_scores([]) == []


def test_single_positive_maps_to_one() -> None:
    assert normalize_scores([0.42]) == [1.0]


def test_single_zero_maps_to_zero() -> None:
    assert normalize_scores([0.0]) == [0.0]


def test_equal_positive_scores_all_one() -> None:
    assert normalize_scores([0.5, 0.5, 0.5]) == [1.0, 1.0, 1.0]


def test_equal_zero_scores_all_zero() -> None:
    assert normalize_scores([0.0, 0.0]) == [0.0, 0.0]


def test_standard_min_max_range() -> None:
    assert normalize_scores([0.0, 0.5, 1.0]) == [0.0, 0.5, 1.0]


def test_min_max_with_offset_range() -> None:
    result = normalize_scores([2.0, 4.0, 6.0])
    assert result == [0.0, 0.5, 1.0]


def test_negative_scores_handled() -> None:
    result = normalize_scores([-1.0, 0.0, 1.0])
    assert result == [0.0, 0.5, 1.0]


def test_all_outputs_within_unit_interval() -> None:
    result = normalize_scores([-3.2, 0.1, 7.7, 2.5])
    assert all(0.0 <= value <= 1.0 for value in result)


def test_order_independent_by_key() -> None:
    forward = normalize_by_key({("a", 1): 0.2, ("b", 2): 0.8})
    backward = normalize_by_key({("b", 2): 0.8, ("a", 1): 0.2})
    assert forward == backward


def test_rank_mode_orders_by_score() -> None:
    result = normalize_by_key({("a", 1): 0.1, ("b", 2): 0.9, ("c", 3): 0.5}, mode=RANK)
    # Highest raw score receives the highest reciprocal-rank value.
    assert result[("b", 2)] > result[("c", 3)] > result[("a", 1)]
    assert all(0.0 <= value <= 1.0 for value in result.values())


def test_rank_mode_ties_share_value() -> None:
    result = normalize_scores([0.5, 0.5, 0.1], mode=RANK)
    assert result[0] == result[1]
    assert result[0] > result[2]


def test_normalize_by_key_empty() -> None:
    assert normalize_by_key({}, mode=MIN_MAX) == {}
