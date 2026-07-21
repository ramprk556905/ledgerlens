"""Unit tests for the keyword-search service (validation and ranking)."""

from uuid import uuid4

import pytest

from app.config import get_settings
from app.core.exceptions import AppException
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.keyword_search_service import KeywordSearchQuery, KeywordSearchService
from tests.fixtures.embedding_data import make_embeddable_document


@pytest.fixture()
def settings():
    get_settings.cache_clear()
    return get_settings()


async def _search(session_factory, settings, **kwargs):
    async with session_factory() as session:
        service = KeywordSearchService(session=session, settings=settings)
        return await service.search(KeywordSearchQuery(**kwargs))


async def test_valid_query_returns_ranked_results(session_factory, settings) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Net income increased in 2025"],
            summary_texts=[],
            unique="1",
        )
    results = await _search(session_factory, settings, query="net income", document_id=doc.id)
    assert len(results) == 1
    assert results[0].result_type == TEXT_CHUNK
    assert 0.0 <= results[0].score <= 1.0
    assert "net" in results[0].matched_terms


async def test_empty_query_rejected(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _search(session_factory, settings, query="   ")
    assert exc.value.code == "KEYWORD_SEARCH_QUERY_EMPTY"


async def test_too_long_query_rejected(session_factory, settings) -> None:
    long_query = "revenue " * 100  # normalized length exceeds the 500-char default
    with pytest.raises(AppException) as exc:
        await _search(session_factory, settings, query=long_query)
    assert exc.value.code == "KEYWORD_SEARCH_QUERY_TOO_LONG"


async def test_invalid_result_type_rejected(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _search(session_factory, settings, query="net income", result_types=["bogus"])
    assert exc.value.code == "INVALID_SEARCH_FILTER"


async def test_invalid_minimum_score_rejected(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _search(session_factory, settings, query="net income", minimum_score=1.5)
    assert exc.value.code == "INVALID_SEARCH_FILTER"


async def test_missing_document_raises_not_found(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _search(session_factory, settings, query="net income", document_id=uuid4())
    assert exc.value.code == "DOCUMENT_NOT_FOUND"


async def test_zero_results_is_not_an_error(session_factory, settings) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session, chunk_texts=["Net income"], summary_texts=[], unique="2"
        )
    results = await _search(session_factory, settings, query="zznonexistent", document_id=doc.id)
    assert results == []


async def test_keyword_search_does_not_require_embeddings(session_factory, settings) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session, chunk_texts=["Net income figure"], summary_texts=[], unique="3"
        )
        # Documents from the factory have no embeddings generated.
        assert doc.embedding_count == 0
    results = await _search(session_factory, settings, query="net income", document_id=doc.id)
    assert len(results) == 1


async def test_phrase_and_numeric_match_types(session_factory, settings) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Net income was 4.8 in the period"],
            summary_texts=[],
            unique="4",
        )
    numeric = await _search(session_factory, settings, query="4.8", document_id=doc.id)
    assert numeric[0].match_type == "numeric"
    assert "4.8" in numeric[0].matched_terms

    phrase = await _search(session_factory, settings, query='"net income"', document_id=doc.id)
    assert "net income" in phrase[0].matched_terms


async def test_year_match_type(session_factory, settings) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Fiscal results improved in 2025"],
            summary_texts=[],
            unique="5",
        )
    results = await _search(session_factory, settings, query="2025", document_id=doc.id)
    assert results[0].match_type == "year"
    assert "2025" in results[0].matched_terms


async def test_minimum_score_filter(session_factory, settings) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Net income growth continued"],
            summary_texts=[],
            unique="6",
        )
    # Only three of the five query tokens appear, so the base score is 0.6 with
    # no exact-match bonus, letting a high threshold filter the result out.
    query = "net income growth revenue margin"
    high = await _search(
        session_factory, settings, query=query, document_id=doc.id, minimum_score=0.99
    )
    low = await _search(session_factory, settings, query=query, document_id=doc.id)
    assert low  # unfiltered returns the match
    assert high == []  # threshold above achievable score filters it out


async def test_top_k_limits_results(session_factory, settings) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Net income a", "Net income b", "Net income c"],
            summary_texts=[],
            unique="7",
        )
    results = await _search(
        session_factory, settings, query="net income", document_id=doc.id, top_k=2
    )
    assert len(results) == 2


async def test_merges_chunk_and_table_results(session_factory, settings) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Net income narrative"],
            summary_texts=["Net income table data"],
            unique="8",
        )
    results = await _search(session_factory, settings, query="net income", document_id=doc.id)
    types = {result.result_type for result in results}
    assert types == {TEXT_CHUNK, TABLE_SUMMARY}
