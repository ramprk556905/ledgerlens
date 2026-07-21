"""Unit tests for query-type retrieval profiles."""

import pytest

from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.query_classifier import QueryType
from app.services.query_profiles import PROFILES, effective_weights, get_profile


def test_every_query_type_has_a_profile() -> None:
    for query_type in QueryType:
        assert query_type in PROFILES


@pytest.mark.parametrize(
    ("query_type", "preferred"),
    [
        (QueryType.TABLE_LOOKUP, TABLE_SUMMARY),
        (QueryType.COMPARISON, TABLE_SUMMARY),
        (QueryType.CALCULATION, TABLE_SUMMARY),
        (QueryType.TREND, TABLE_SUMMARY),
        (QueryType.DEFINITION, TEXT_CHUNK),
        (QueryType.RISK_ANALYSIS, TEXT_CHUNK),
        (QueryType.SUMMARY, TEXT_CHUNK),
        (QueryType.NARRATIVE, TEXT_CHUNK),
    ],
)
def test_preferred_result_type(query_type: QueryType, preferred: str) -> None:
    assert get_profile(query_type).preferred_result_type == preferred


def test_table_bonus_enabled_for_numeric_types() -> None:
    for query_type in (
        QueryType.TABLE_LOOKUP,
        QueryType.COMPARISON,
        QueryType.CALCULATION,
        QueryType.TREND,
    ):
        assert get_profile(query_type).table_bonus_enabled is True
    for query_type in (
        QueryType.DEFINITION,
        QueryType.RISK_ANALYSIS,
        QueryType.SUMMARY,
        QueryType.NARRATIVE,
    ):
        assert get_profile(query_type).table_bonus_enabled is False


def test_effective_weights_normalized_to_one() -> None:
    for query_type in QueryType:
        semantic, keyword = effective_weights(get_profile(query_type))
        assert abs((semantic + keyword) - 1.0) < 1e-9
        assert 0.0 <= semantic <= 1.0
        assert 0.0 <= keyword <= 1.0


def test_lookup_favours_keyword_definition_favours_semantic() -> None:
    lookup_sem, lookup_kw = effective_weights(get_profile(QueryType.TABLE_LOOKUP))
    def_sem, def_kw = effective_weights(get_profile(QueryType.DEFINITION))
    assert lookup_kw > lookup_sem
    assert def_sem > def_kw
