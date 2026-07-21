"""Unit tests for hybrid-search fusion, ordering, and result balancing."""

from uuid import UUID

from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.hybrid_fusion import (
    ComponentHit,
    HybridCandidate,
    balance_candidates,
    fuse,
    order_candidates,
)
from app.services.search_score_normalizer import MIN_MAX


def _uuid(n: int) -> UUID:
    return UUID(int=n)


def _hit(
    n: int,
    raw: float,
    *,
    result_type: str = TEXT_CHUNK,
    page: int | None = 1,
    matched: list[str] | None = None,
    match_type: str | None = None,
    title: str | None = None,
) -> ComponentHit:
    return ComponentHit(
        result_type=result_type,
        source_id=_uuid(n),
        document_id=_uuid(1000),
        page_id=_uuid(2000 + n),
        page_number=page,
        paragraph_id=_uuid(3000 + n),
        table_id=None,
        section_title="Financials",
        title=title,
        content=f"content-{n}",
        raw_score=raw,
        matched_terms=matched or [],
        match_type=match_type,
    )


def _fuse(semantic, keyword, *, w_sem=0.6, w_kw=0.4, bonus=0.0):
    return fuse(
        semantic,
        keyword,
        semantic_weight=w_sem,
        keyword_weight=w_kw,
        normalization_mode=MIN_MAX,
        both_match_bonus=bonus,
    )


def test_semantic_only_result() -> None:
    candidates = _fuse([_hit(1, 0.9)], [])
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.has_semantic and not candidate.has_keyword
    assert candidate.normalized_keyword_score == 0.0
    # Single semantic candidate normalizes to 1.0, weighted by semantic weight.
    assert candidate.hybrid_score == 0.6


def test_keyword_only_result() -> None:
    candidates = _fuse([], [_hit(1, 0.8, matched=["net"], match_type="exact")])
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.has_keyword and not candidate.has_semantic
    assert candidate.match_type == "exact"
    assert candidate.matched_terms == ["net"]
    assert candidate.hybrid_score == 0.4


def test_same_source_in_both_merges() -> None:
    candidates = _fuse(
        [_hit(1, 0.9)],
        [_hit(1, 0.7, matched=["income"], match_type="mixed")],
    )
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.has_semantic and candidate.has_keyword
    assert candidate.matched_terms == ["income"]
    assert candidate.match_type == "mixed"
    # Both single-item sets normalize to 1.0 -> 0.6 + 0.4 = 1.0.
    assert candidate.hybrid_score == 1.0


def test_same_text_different_type_not_merged() -> None:
    candidates = _fuse(
        [_hit(1, 0.9, result_type=TEXT_CHUNK)],
        [_hit(1, 0.9, result_type=TABLE_SUMMARY)],
    )
    # Same source_id but different result_type must remain two candidates.
    assert len(candidates) == 2


def test_missing_score_not_discarded() -> None:
    candidates = _fuse([_hit(1, 0.9)], [_hit(2, 0.9)])
    keys = {(c.result_type, c.source_id) for c in candidates}
    assert (TEXT_CHUNK, _uuid(1)) in keys
    assert (TEXT_CHUNK, _uuid(2)) in keys


def test_weight_normalization_applied_by_service_side() -> None:
    # fuse uses the weights as given; equal weights split a both-source match.
    candidates = _fuse([_hit(1, 0.5)], [_hit(1, 0.5)], w_sem=0.5, w_kw=0.5)
    assert candidates[0].hybrid_score == 1.0


def test_both_match_bonus_applied_and_clamped() -> None:
    candidates = _fuse([_hit(1, 0.9)], [_hit(1, 0.9)], bonus=0.5)
    # 1.0 weighted + 0.5 bonus clamps to 1.0.
    assert candidates[0].hybrid_score == 1.0


def test_provenance_preserved() -> None:
    candidates = _fuse([], [_hit(5, 0.8, title="Income Statement")])
    candidate = candidates[0]
    assert candidate.document_id == _uuid(1000)
    assert candidate.page_id == _uuid(2005)
    assert candidate.paragraph_id == _uuid(3005)
    assert candidate.title == "Income Statement"


def test_component_scores_within_unit_interval() -> None:
    candidates = _fuse(
        [_hit(1, 0.2), _hit(2, 0.9)],
        [_hit(1, 0.4), _hit(3, 0.6)],
    )
    for candidate in candidates:
        assert 0.0 <= candidate.normalized_semantic_score <= 1.0
        assert 0.0 <= candidate.normalized_keyword_score <= 1.0
        assert 0.0 <= candidate.hybrid_score <= 1.0


def test_ordering_both_source_beats_single_on_tie() -> None:
    both = HybridCandidate(
        result_type=TEXT_CHUNK,
        source_id=_uuid(1),
        document_id=_uuid(1000),
        page_id=None,
        page_number=1,
        paragraph_id=None,
        table_id=None,
        section_title=None,
        title=None,
        content="both",
        raw_semantic_score=0.5,
        raw_keyword_score=0.5,
        normalized_semantic_score=0.5,
        normalized_keyword_score=0.5,
        hybrid_score=0.5,
        matched_terms=[],
        match_type=None,
        has_semantic=True,
        has_keyword=True,
    )
    single = HybridCandidate(
        result_type=TEXT_CHUNK,
        source_id=_uuid(2),
        document_id=_uuid(1000),
        page_id=None,
        page_number=1,
        paragraph_id=None,
        table_id=None,
        section_title=None,
        title=None,
        content="single",
        raw_semantic_score=0.5,
        raw_keyword_score=0.0,
        normalized_semantic_score=0.5,
        normalized_keyword_score=0.0,
        hybrid_score=0.5,
        matched_terms=[],
        match_type=None,
        has_semantic=True,
        has_keyword=False,
    )
    ordered = order_candidates([single, both])
    assert ordered[0] is both


def test_ordering_is_deterministic() -> None:
    candidates = _fuse(
        [_hit(1, 0.9), _hit(2, 0.9), _hit(3, 0.1)],
        [_hit(2, 0.9)],
    )
    first = [c.source_id for c in order_candidates(candidates)]
    second = [c.source_id for c in order_candidates(list(reversed(candidates)))]
    assert first == second


def _candidate(n: int, result_type: str, score: float) -> HybridCandidate:
    return HybridCandidate(
        result_type=result_type,
        source_id=_uuid(n),
        document_id=_uuid(1000),
        page_id=None,
        page_number=1,
        paragraph_id=None,
        table_id=None,
        section_title=None,
        title=None,
        content=f"c{n}",
        raw_semantic_score=score,
        raw_keyword_score=0.0,
        normalized_semantic_score=score,
        normalized_keyword_score=0.0,
        hybrid_score=score,
        matched_terms=[],
        match_type=None,
        has_semantic=True,
        has_keyword=False,
    )


def test_balance_reserves_table_slot() -> None:
    ordered = [
        _candidate(1, TEXT_CHUNK, 0.9),
        _candidate(2, TEXT_CHUNK, 0.8),
        _candidate(3, TEXT_CHUNK, 0.7),
        _candidate(4, TABLE_SUMMARY, 0.2),
    ]
    result = balance_candidates(
        ordered,
        top_k=3,
        requested_types={TEXT_CHUNK, TABLE_SUMMARY},
        min_text=1,
        min_table=1,
        enabled=True,
    )
    types = {c.result_type for c in result}
    assert TABLE_SUMMARY in types
    assert len(result) == 3
    # No duplicates.
    assert len({(c.result_type, c.source_id) for c in result}) == 3


def test_balance_disabled_returns_top_k_by_score() -> None:
    ordered = [
        _candidate(1, TEXT_CHUNK, 0.9),
        _candidate(2, TEXT_CHUNK, 0.8),
        _candidate(3, TABLE_SUMMARY, 0.2),
    ]
    result = balance_candidates(
        ordered,
        top_k=2,
        requested_types={TEXT_CHUNK, TABLE_SUMMARY},
        min_text=1,
        min_table=1,
        enabled=False,
    )
    assert [c.source_id for c in result] == [_uuid(1), _uuid(2)]


def test_balance_no_fabrication_when_type_absent() -> None:
    ordered = [
        _candidate(1, TEXT_CHUNK, 0.9),
        _candidate(2, TEXT_CHUNK, 0.8),
    ]
    result = balance_candidates(
        ordered,
        top_k=2,
        requested_types={TEXT_CHUNK, TABLE_SUMMARY},
        min_text=1,
        min_table=1,
        enabled=True,
    )
    assert all(c.result_type == TEXT_CHUNK for c in result)


def test_balance_top_k_too_small_for_both_minimums() -> None:
    ordered = [
        _candidate(1, TEXT_CHUNK, 0.9),
        _candidate(2, TABLE_SUMMARY, 0.1),
    ]
    result = balance_candidates(
        ordered,
        top_k=1,
        requested_types={TEXT_CHUNK, TABLE_SUMMARY},
        min_text=1,
        min_table=1,
        enabled=True,
    )
    # top_k < min_text + min_table: fall back to top-1 by score.
    assert len(result) == 1
    assert result[0].source_id == _uuid(1)


def test_balance_returns_all_when_within_top_k() -> None:
    ordered = [_candidate(1, TEXT_CHUNK, 0.9), _candidate(2, TABLE_SUMMARY, 0.5)]
    result = balance_candidates(
        ordered,
        top_k=10,
        requested_types={TEXT_CHUNK, TABLE_SUMMARY},
        min_text=1,
        min_table=1,
        enabled=True,
    )
    assert len(result) == 2


def test_balance_final_order_by_hybrid_score() -> None:
    ordered = [
        _candidate(1, TEXT_CHUNK, 0.9),
        _candidate(2, TEXT_CHUNK, 0.85),
        _candidate(3, TEXT_CHUNK, 0.8),
        _candidate(4, TABLE_SUMMARY, 0.3),
    ]
    result = balance_candidates(
        ordered,
        top_k=3,
        requested_types={TEXT_CHUNK, TABLE_SUMMARY},
        min_text=1,
        min_table=1,
        enabled=True,
    )
    scores = [c.hybrid_score for c in result]
    assert scores == sorted(scores, reverse=True)
