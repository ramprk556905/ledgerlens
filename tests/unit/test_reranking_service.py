"""Unit tests for the deterministic re-ranking service."""

from uuid import UUID

import pytest

from app.config import get_settings
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.hybrid_fusion import HybridCandidate
from app.services.query_classifier import QueryClassification, QueryType
from app.services.query_profiles import get_profile
from app.services.reranking_service import ReRankingService


@pytest.fixture()
def service():
    get_settings.cache_clear()
    return ReRankingService(get_settings())


def _uuid(n: int) -> UUID:
    return UUID(int=n)


def _candidate(
    n: int,
    *,
    result_type: str = TEXT_CHUNK,
    content: str = "",
    title: str | None = None,
    section: str | None = None,
    page: int | None = 1,
    hybrid: float = 0.5,
) -> HybridCandidate:
    return HybridCandidate(
        result_type=result_type,
        source_id=_uuid(n),
        document_id=_uuid(1000),
        page_id=_uuid(2000 + n),
        page_number=page,
        paragraph_id=None,
        table_id=_uuid(3000 + n) if result_type == TABLE_SUMMARY else None,
        section_title=section,
        title=title,
        content=content,
        raw_semantic_score=hybrid,
        raw_keyword_score=hybrid,
        normalized_semantic_score=hybrid,
        normalized_keyword_score=hybrid,
        hybrid_score=hybrid,
        matched_terms=[],
        match_type=None,
        has_semantic=True,
        has_keyword=True,
    )


def _classification(
    query_type: QueryType,
    *,
    years: tuple[int, ...] = (),
    financial_terms: tuple[str, ...] = (),
    numbers: tuple[str, ...] = (),
) -> QueryClassification:
    return QueryClassification(
        query_type=query_type,
        confidence=0.9,
        years=years,
        numbers=numbers,
        percentages=(),
        currency_values=(),
        financial_terms=financial_terms,
        requires_table=query_type
        in {QueryType.TABLE_LOOKUP, QueryType.COMPARISON, QueryType.CALCULATION, QueryType.TREND},
        requires_calculation=query_type is QueryType.CALCULATION,
        matched_indicators=(),
    )


def _rerank(service, classification, candidates, *, query_text="", top_k=10, minimum_score=0.0):
    return service.rerank(
        classification,
        candidates,
        profile=get_profile(classification.query_type),
        query_text=query_text,
        top_k=top_k,
        minimum_score=minimum_score,
    )


def test_exact_year_full_and_partial(service) -> None:
    classification = _classification(QueryType.COMPARISON, years=(2024, 2025))
    full = _rerank(service, classification, [_candidate(1, content="results for 2024 and 2025")])
    partial = _rerank(service, classification, [_candidate(2, content="results for 2024 only")])
    assert full[0].ranking_signals.exact_year_match == pytest.approx(0.10)
    assert partial[0].ranking_signals.exact_year_match == pytest.approx(0.05)


def test_financial_term_full_and_partial(service) -> None:
    classification = _classification(QueryType.NARRATIVE, financial_terms=("revenue", "net income"))
    full = _rerank(service, classification, [_candidate(1, content="revenue and net income rose")])
    partial = _rerank(service, classification, [_candidate(2, content="revenue rose")])
    assert full[0].ranking_signals.financial_term_match == pytest.approx(0.10)
    assert partial[0].ranking_signals.financial_term_match == pytest.approx(0.05)


def test_numeric_table_bonus_applies_for_table_lookup(service) -> None:
    classification = _classification(
        QueryType.TABLE_LOOKUP, years=(2025,), financial_terms=("revenue",)
    )
    result = _rerank(
        service,
        classification,
        [_candidate(1, result_type=TABLE_SUMMARY, content="revenue 2025")],
    )
    assert result[0].ranking_signals.numeric_table_bonus == pytest.approx(0.15)


def test_no_numeric_table_bonus_for_narrative(service) -> None:
    classification = _classification(QueryType.NARRATIVE, financial_terms=("revenue",))
    result = _rerank(
        service,
        classification,
        [_candidate(1, result_type=TABLE_SUMMARY, content="revenue table")],
    )
    assert result[0].ranking_signals.numeric_table_bonus == 0.0


def test_section_match_bonus(service) -> None:
    classification = _classification(QueryType.RISK_ANALYSIS)
    result = _rerank(
        service,
        classification,
        [_candidate(1, content="risk discussion", section="Risk Factors")],
        query_text="what are the risk factors",
    )
    assert result[0].ranking_signals.section_match == pytest.approx(0.05)


def test_title_match_bonus(service) -> None:
    classification = _classification(QueryType.TABLE_LOOKUP, financial_terms=("net income",))
    result = _rerank(
        service,
        classification,
        [_candidate(1, result_type=TABLE_SUMMARY, content="x", title="Net Income Statement")],
    )
    assert result[0].ranking_signals.title_match == pytest.approx(0.05)


def test_result_type_preference_bonus(service) -> None:
    classification = _classification(QueryType.TABLE_LOOKUP, financial_terms=("revenue",))
    result = _rerank(
        service, classification, [_candidate(1, result_type=TABLE_SUMMARY, content="revenue")]
    )
    assert result[0].ranking_signals.result_type_bonus == pytest.approx(0.10)


def test_page_proximity_decreases_with_distance(service) -> None:
    classification = _classification(QueryType.NARRATIVE)
    candidates = [
        _candidate(1, content="anchor", page=10, hybrid=0.9),
        _candidate(2, content="same", page=10, hybrid=0.8),
        _candidate(3, content="near", page=11, hybrid=0.7),
        _candidate(4, content="far", page=50, hybrid=0.6),
    ]
    results = {
        r.candidate.source_id: r.ranking_signals.page_proximity
        for r in _rerank(service, classification, candidates)
    }
    assert results[_uuid(1)] == pytest.approx(0.05)
    assert results[_uuid(3)] == pytest.approx(0.025)
    assert results[_uuid(4)] == 0.0


def test_page_proximity_skipped_when_unavailable(service) -> None:
    classification = _classification(QueryType.NARRATIVE)
    result = _rerank(service, classification, [_candidate(1, content="x", page=None)])
    assert result[0].ranking_signals.page_proximity == 0.0


def test_rerank_score_clamped(service) -> None:
    classification = _classification(
        QueryType.TABLE_LOOKUP, years=(2025,), financial_terms=("revenue", "net income")
    )
    result = _rerank(
        service,
        classification,
        [
            _candidate(
                1,
                result_type=TABLE_SUMMARY,
                content="revenue net income 2025",
                title="Revenue Net Income",
                section="Financial Statements",
                hybrid=1.0,
            )
        ],
        query_text="financial statements revenue net income 2025",
    )
    assert 0.0 <= result[0].rerank_score <= 1.0


def test_strong_table_beats_generic_text_for_lookup(service) -> None:
    classification = _classification(
        QueryType.TABLE_LOOKUP, years=(2025,), financial_terms=("revenue",)
    )
    candidates = [
        _candidate(1, result_type=TEXT_CHUNK, content="unrelated prose", hybrid=0.65),
        _candidate(2, result_type=TABLE_SUMMARY, content="revenue 2025 figures", hybrid=0.60),
    ]
    results = _rerank(service, classification, candidates)
    assert results[0].candidate.source_id == _uuid(2)


def test_definition_text_beats_unrelated_table(service) -> None:
    classification = _classification(QueryType.DEFINITION, financial_terms=("goodwill",))
    candidates = [
        _candidate(1, result_type=TABLE_SUMMARY, content="numbers", hybrid=0.6),
        _candidate(2, result_type=TEXT_CHUNK, content="goodwill is defined as", hybrid=0.55),
    ]
    results = _rerank(service, classification, candidates)
    assert results[0].candidate.source_id == _uuid(2)


def test_minimum_score_filter(service) -> None:
    classification = _classification(QueryType.NARRATIVE)
    candidates = [_candidate(1, content="x", hybrid=0.1)]
    assert _rerank(service, classification, candidates, minimum_score=0.9) == []


def test_top_k_limit(service) -> None:
    classification = _classification(QueryType.NARRATIVE)
    candidates = [_candidate(n, content="x", hybrid=0.9 - n * 0.05) for n in range(1, 6)]
    assert len(_rerank(service, classification, candidates, top_k=2)) == 2


def test_no_duplicates_and_provenance_preserved(service) -> None:
    classification = _classification(QueryType.TABLE_LOOKUP, financial_terms=("revenue",))
    candidates = [
        _candidate(1, result_type=TABLE_SUMMARY, content="revenue", page=7),
        _candidate(2, result_type=TEXT_CHUNK, content="revenue", page=8),
    ]
    results = _rerank(service, classification, candidates)
    keys = [(r.candidate.result_type, r.candidate.source_id) for r in results]
    assert len(keys) == len(set(keys))
    table_result = next(r for r in results if r.candidate.result_type == TABLE_SUMMARY)
    assert table_result.candidate.page_id == _uuid(2001)
    assert table_result.candidate.table_id == _uuid(3001)
    assert table_result.candidate.document_id == _uuid(1000)


def test_deterministic_ordering(service) -> None:
    classification = _classification(QueryType.NARRATIVE, financial_terms=("revenue",))
    candidates = [
        _candidate(1, content="revenue", hybrid=0.5),
        _candidate(2, content="revenue", hybrid=0.5),
        _candidate(3, content="revenue", hybrid=0.5),
    ]
    first = [r.candidate.source_id for r in _rerank(service, classification, candidates)]
    second = [
        r.candidate.source_id for r in _rerank(service, classification, list(reversed(candidates)))
    ]
    assert first == second


def test_empty_candidates(service) -> None:
    assert _rerank(service, _classification(QueryType.NARRATIVE), []) == []
