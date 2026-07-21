"""Unit tests for the hybrid-search service using controlled fake components."""

from uuid import UUID, uuid4

import pytest

from app.config import get_settings
from app.core.exceptions import AppException
from app.models.document import Document, EmbeddingStatus
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK, SearchHit
from app.services.hybrid_search_service import HybridSearchQuery, HybridSearchService
from app.services.keyword_search_service import KeywordSearchResult
from tests.fixtures.embedding_data import make_embeddable_document


@pytest.fixture()
def settings():
    get_settings.cache_clear()
    return get_settings()


class FakeSemantic:
    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.calls: list[tuple[object, int | None]] = []

    async def search_documents(self, request, *, candidate_limit=None):
        self.calls.append((request, candidate_limit))
        return self.hits


class FakeKeyword:
    def __init__(self, results: list[KeywordSearchResult]) -> None:
        self.results = results
        self.calls: list[tuple[object, int | None]] = []

    async def search(self, request, *, candidate_limit=None):
        self.calls.append((request, candidate_limit))
        return self.results


class RaisingSemantic:
    async def search_documents(self, request, *, candidate_limit=None):
        raise AppException(
            code="SEARCH_PROVIDER_UNAVAILABLE", message="no provider", status_code=503
        )


def _uuid(n: int) -> UUID:
    return UUID(int=n)


def _semantic_hit(n: int, score: float, *, result_type: str = TEXT_CHUNK) -> SearchHit:
    return SearchHit(
        result_type=result_type,
        id=_uuid(n),
        document_id=_uuid(1000),
        page_number=1,
        section_title="Financials",
        score=score,
        content=f"semantic-{n}",
        page_id=_uuid(2000 + n),
        paragraph_id=_uuid(3000 + n),
        table_id=None,
    )


def _keyword_result(n: int, score: float, *, result_type: str = TEXT_CHUNK) -> KeywordSearchResult:
    return KeywordSearchResult(
        result_type=result_type,
        source_id=_uuid(n),
        document_id=_uuid(1000),
        page_id=_uuid(2000 + n),
        page_number=1,
        paragraph_id=_uuid(3000 + n),
        table_id=None,
        section_title="Financials",
        title=None,
        content=f"keyword-{n}",
        score=score,
        matched_terms=["net"],
        match_type="exact",
    )


async def _make_ready(session_factory, **kwargs) -> Document:
    async with session_factory() as session:
        doc = await make_embeddable_document(session, **kwargs)
    async with session_factory() as session:
        fresh = await session.get(Document, doc.id)
        assert fresh is not None
        fresh.embedding_status = EmbeddingStatus.COMPLETED
        await session.commit()
    return doc


async def _run(session_factory, settings, semantic, keyword, **query_kwargs):
    async with session_factory() as session:
        service = HybridSearchService(
            session=session,
            settings=settings,
            semantic_service=semantic,  # type: ignore[arg-type]
            keyword_service=keyword,  # type: ignore[arg-type]
        )
        return await service.search(HybridSearchQuery(**query_kwargs))


async def test_valid_query_fuses_results(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="1")
    outcome = await _run(
        session_factory,
        settings,
        FakeSemantic([_semantic_hit(1, 0.9)]),
        FakeKeyword([_keyword_result(1, 0.8)]),
        query="net income",
        document_id=doc.id,
    )
    assert len(outcome.results) == 1
    result = outcome.results[0]
    assert result.has_semantic and result.has_keyword
    assert outcome.semantic_weight == 0.6
    assert outcome.keyword_weight == 0.4


async def test_empty_query_rejected(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _run(
            session_factory,
            settings,
            FakeSemantic([]),
            FakeKeyword([]),
            query="   ",
            document_id=uuid4(),
        )
    assert exc.value.code == "HYBRID_SEARCH_QUERY_EMPTY"


async def test_too_long_query_rejected(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _run(
            session_factory,
            settings,
            FakeSemantic([]),
            FakeKeyword([]),
            query="revenue " * 100,
            document_id=uuid4(),
        )
    assert exc.value.code == "HYBRID_SEARCH_QUERY_TOO_LONG"


async def test_invalid_result_type_rejected(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _run(
            session_factory,
            settings,
            FakeSemantic([]),
            FakeKeyword([]),
            query="net income",
            document_id=uuid4(),
            result_types=["bogus"],
        )
    assert exc.value.code == "INVALID_SEARCH_FILTER"


async def test_invalid_minimum_score_rejected(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _run(
            session_factory,
            settings,
            FakeSemantic([]),
            FakeKeyword([]),
            query="net income",
            document_id=uuid4(),
            minimum_score=1.5,
        )
    assert exc.value.code == "INVALID_SEARCH_FILTER"


async def test_missing_document(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _run(
            session_factory,
            settings,
            FakeSemantic([]),
            FakeKeyword([]),
            query="net income",
            document_id=uuid4(),
        )
    assert exc.value.code == "DOCUMENT_NOT_FOUND"


async def test_missing_embeddings_controlled_error(session_factory, settings) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session, chunk_texts=["x"], summary_texts=[], unique="2"
        )
    with pytest.raises(AppException) as exc:
        await _run(
            session_factory,
            settings,
            FakeSemantic([_semantic_hit(1, 0.9)]),
            FakeKeyword([]),
            query="net income",
            document_id=doc.id,
        )
    assert exc.value.code == "EMBEDDINGS_NOT_GENERATED"


async def test_provider_unavailable_propagates_not_degraded(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="3")
    with pytest.raises(AppException) as exc:
        await _run(
            session_factory,
            settings,
            RaisingSemantic(),
            FakeKeyword([_keyword_result(1, 0.8)]),
            query="net income",
            document_id=doc.id,
        )
    # Hybrid must not silently fall back to keyword-only.
    assert exc.value.code == "SEARCH_PROVIDER_UNAVAILABLE"


async def test_semantic_only_zero_results(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="4")
    outcome = await _run(
        session_factory,
        settings,
        FakeSemantic([]),
        FakeKeyword([_keyword_result(1, 0.8)]),
        query="net income",
        document_id=doc.id,
    )
    assert len(outcome.results) == 1
    assert outcome.results[0].has_keyword


async def test_keyword_zero_results(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="5")
    outcome = await _run(
        session_factory,
        settings,
        FakeSemantic([_semantic_hit(1, 0.9)]),
        FakeKeyword([]),
        query="net income",
        document_id=doc.id,
    )
    assert len(outcome.results) == 1
    assert outcome.results[0].has_semantic


async def test_both_zero_results(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="6")
    outcome = await _run(
        session_factory,
        settings,
        FakeSemantic([]),
        FakeKeyword([]),
        query="net income",
        document_id=doc.id,
    )
    assert outcome.results == []


async def test_candidate_oversampling_and_filters_forwarded(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="7")
    semantic = FakeSemantic([_semantic_hit(1, 0.9)])
    keyword = FakeKeyword([_keyword_result(1, 0.8)])
    await _run(
        session_factory,
        settings,
        semantic,
        keyword,
        query="net income",
        document_id=doc.id,
        top_k=10,
        page_number=1,
        section_title="Financials",
    )
    # top_k(10) * multiplier(3) = 30, below the per-source cap of 100.
    assert semantic.calls[0][1] == 30
    assert keyword.calls[0][1] == 30
    assert keyword.calls[0][0].page_number == 1
    assert keyword.calls[0][0].section_title == "Financials"


async def test_candidate_clamped_to_max(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="8")
    semantic = FakeSemantic([_semantic_hit(1, 0.9)])
    keyword = FakeKeyword([])
    await _run(
        session_factory,
        settings,
        semantic,
        keyword,
        query="net income",
        document_id=doc.id,
        top_k=100,  # 100 * 3 = 300, clamped to hybrid_max_candidates_per_source (100)
    )
    assert semantic.calls[0][1] == settings.hybrid_max_candidates_per_source


async def test_final_minimum_score_filter(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="9")
    # Two semantic-only chunks: after min-max, the lower normalizes to 0.0 and
    # (weighted) stays below a high threshold, while the top normalizes to 1.0.
    outcome = await _run(
        session_factory,
        settings,
        FakeSemantic([_semantic_hit(1, 0.9), _semantic_hit(2, 0.1)]),
        FakeKeyword([]),
        query="net income",
        document_id=doc.id,
        minimum_score=0.5,
    )
    assert len(outcome.results) == 1
    assert outcome.results[0].source_id == _uuid(1)


async def test_top_k_limits_results(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="10")
    semantic = FakeSemantic([_semantic_hit(n, 0.9 - n * 0.05) for n in range(1, 6)])
    outcome = await _run(
        session_factory,
        settings,
        semantic,
        FakeKeyword([]),
        query="net income",
        document_id=doc.id,
        top_k=2,
    )
    assert len(outcome.results) == 2


async def test_deterministic_ordering(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="11")
    semantic = FakeSemantic([_semantic_hit(1, 0.9), _semantic_hit(2, 0.9)])
    keyword = FakeKeyword([_keyword_result(2, 0.8)])
    first = await _run(session_factory, settings, semantic, keyword, query="q", document_id=doc.id)
    second = await _run(
        session_factory,
        settings,
        FakeSemantic([_semantic_hit(2, 0.9), _semantic_hit(1, 0.9)]),
        FakeKeyword([_keyword_result(2, 0.8)]),
        query="q",
        document_id=doc.id,
    )
    assert [r.source_id for r in first.results] == [r.source_id for r in second.results]


async def test_same_source_both_merged(session_factory, settings) -> None:
    doc = await _make_ready(session_factory, chunk_texts=["x"], summary_texts=[], unique="12")
    outcome = await _run(
        session_factory,
        settings,
        FakeSemantic([_semantic_hit(1, 0.9, result_type=TABLE_SUMMARY)]),
        FakeKeyword([_keyword_result(1, 0.8, result_type=TABLE_SUMMARY)]),
        query="net income",
        document_id=doc.id,
    )
    assert len(outcome.results) == 1
    assert outcome.results[0].has_semantic and outcome.results[0].has_keyword
