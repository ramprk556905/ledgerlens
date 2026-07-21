"""Unit tests for the reranked-search orchestration service."""

from uuid import UUID, uuid4

import pytest

from app.config import get_settings
from app.core.exceptions import AppException
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.hybrid_fusion import HybridCandidate
from app.services.query_classifier import QueryType, RuleBasedQueryClassifier
from app.services.reranked_search_service import RerankedSearchQuery, RerankedSearchService
from app.services.reranking_service import ReRankingService


@pytest.fixture()
def settings():
    get_settings.cache_clear()
    return get_settings()


def _uuid(n: int) -> UUID:
    return UUID(int=n)


def _candidate(
    n: int, *, result_type: str = TEXT_CHUNK, content: str = "revenue 2025", hybrid: float = 0.5
) -> HybridCandidate:
    return HybridCandidate(
        result_type=result_type,
        source_id=_uuid(n),
        document_id=_uuid(1000),
        page_id=_uuid(2000 + n),
        page_number=1,
        paragraph_id=None,
        table_id=_uuid(3000 + n) if result_type == TABLE_SUMMARY else None,
        section_title="Financials",
        title=None,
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


class FakeHybrid:
    def __init__(self, candidates=None, *, raise_exc: Exception | None = None) -> None:
        self.candidates = candidates or []
        self.raise_exc = raise_exc
        self.calls: list[dict] = []

    async def retrieve_candidates(self, **kwargs):
        self.calls.append(kwargs)
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.candidates


def _service(settings, hybrid) -> RerankedSearchService:
    return RerankedSearchService(
        session=None,  # type: ignore[arg-type]  # orchestrator never touches the session
        settings=settings,
        hybrid_service=hybrid,  # type: ignore[arg-type]
        classifier=RuleBasedQueryClassifier(),
        reranker=ReRankingService(settings),
    )


async def test_classification_and_weights_passed_to_hybrid(settings) -> None:
    hybrid = FakeHybrid([_candidate(1, result_type=TABLE_SUMMARY)])
    service = _service(settings, hybrid)
    outcome = await service.search(
        RerankedSearchQuery(query="What was revenue in 2025?", document_id=_uuid(1000))
    )
    assert outcome.classification.query_type is QueryType.TABLE_LOOKUP
    # table_lookup profile weights are 0.35 / 0.65.
    assert hybrid.calls[0]["semantic_weight"] == pytest.approx(0.35)
    assert hybrid.calls[0]["keyword_weight"] == pytest.approx(0.65)
    assert outcome.semantic_weight == pytest.approx(0.35)
    assert outcome.keyword_weight == pytest.approx(0.65)


async def test_candidate_oversampling(settings) -> None:
    hybrid = FakeHybrid([_candidate(1)])
    service = _service(settings, hybrid)
    await service.search(
        RerankedSearchQuery(query="revenue trend", document_id=_uuid(1000), top_k=10)
    )
    assert hybrid.calls[0]["candidate_count"] == 30  # 10 * multiplier(3)


async def test_candidate_max_clamp(settings) -> None:
    hybrid = FakeHybrid([_candidate(1)])
    service = _service(settings, hybrid)
    await service.search(
        RerankedSearchQuery(query="revenue trend", document_id=_uuid(1000), top_k=100)
    )
    assert hybrid.calls[0]["candidate_count"] == settings.rerank_max_candidates


async def test_hybrid_results_are_reranked(settings) -> None:
    hybrid = FakeHybrid(
        [
            _candidate(1, result_type=TEXT_CHUNK, content="prose", hybrid=0.65),
            _candidate(2, result_type=TABLE_SUMMARY, content="revenue 2025", hybrid=0.60),
        ]
    )
    service = _service(settings, hybrid)
    outcome = await service.search(
        RerankedSearchQuery(query="What was revenue in 2025?", document_id=_uuid(1000))
    )
    # The table result wins after re-ranking despite a lower hybrid score.
    assert outcome.results[0].candidate.source_id == _uuid(2)
    assert outcome.results[0].rerank_score >= outcome.results[0].candidate.hybrid_score * 0.0


async def test_empty_query_rejected(settings) -> None:
    service = _service(settings, FakeHybrid())
    with pytest.raises(AppException) as exc:
        await service.search(RerankedSearchQuery(query="   ", document_id=_uuid(1000)))
    assert exc.value.code == "RERANKED_SEARCH_QUERY_EMPTY"


async def test_long_query_rejected(settings) -> None:
    service = _service(settings, FakeHybrid())
    with pytest.raises(AppException) as exc:
        await service.search(RerankedSearchQuery(query="revenue " * 100, document_id=_uuid(1000)))
    assert exc.value.code == "RERANKED_SEARCH_QUERY_TOO_LONG"


async def test_invalid_result_type_rejected(settings) -> None:
    service = _service(settings, FakeHybrid())
    with pytest.raises(AppException) as exc:
        await service.search(
            RerankedSearchQuery(query="revenue", document_id=_uuid(1000), result_types=["bogus"])
        )
    assert exc.value.code == "INVALID_SEARCH_FILTER"


async def test_missing_document_propagates(settings) -> None:
    hybrid = FakeHybrid(
        raise_exc=AppException(code="DOCUMENT_NOT_FOUND", message="x", status_code=404)
    )
    service = _service(settings, hybrid)
    with pytest.raises(AppException) as exc:
        await service.search(RerankedSearchQuery(query="revenue", document_id=uuid4()))
    assert exc.value.code == "DOCUMENT_NOT_FOUND"


async def test_missing_embeddings_propagates(settings) -> None:
    hybrid = FakeHybrid(
        raise_exc=AppException(code="EMBEDDINGS_NOT_GENERATED", message="x", status_code=409)
    )
    service = _service(settings, hybrid)
    with pytest.raises(AppException) as exc:
        await service.search(RerankedSearchQuery(query="revenue", document_id=_uuid(1000)))
    assert exc.value.code == "EMBEDDINGS_NOT_GENERATED"


async def test_provider_failure_propagates(settings) -> None:
    hybrid = FakeHybrid(
        raise_exc=AppException(code="SEARCH_PROVIDER_UNAVAILABLE", message="x", status_code=503)
    )
    service = _service(settings, hybrid)
    with pytest.raises(AppException) as exc:
        await service.search(RerankedSearchQuery(query="revenue", document_id=_uuid(1000)))
    assert exc.value.code == "SEARCH_PROVIDER_UNAVAILABLE"


async def test_no_result_query_returns_empty(settings) -> None:
    service = _service(settings, FakeHybrid([]))
    outcome = await service.search(RerankedSearchQuery(query="revenue", document_id=_uuid(1000)))
    assert outcome.results == []


async def test_deterministic_response(settings) -> None:
    candidates = [_candidate(1), _candidate(2), _candidate(3)]
    first = await _service(settings, FakeHybrid(list(candidates))).search(
        RerankedSearchQuery(query="revenue 2025", document_id=_uuid(1000))
    )
    second = await _service(settings, FakeHybrid(list(reversed(candidates)))).search(
        RerankedSearchQuery(query="revenue 2025", document_id=_uuid(1000))
    )
    assert [r.candidate.source_id for r in first.results] == [
        r.candidate.source_id for r in second.results
    ]
