"""Unit tests for the keyword-search repository on the SQLite test path."""

from app.repositories.keyword_search_repository import (
    KeywordSearchFilters,
    KeywordSearchRepository,
)
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.keyword_query import normalize_query, parse_query
from tests.fixtures.embedding_data import make_embeddable_document


def _parsed(text: str):
    return parse_query(normalize_query(text))


async def _search(session, query: str, **filter_kwargs):
    repo = KeywordSearchRepository(session)
    return await repo.search(
        _parsed(query),
        filters=KeywordSearchFilters(**filter_kwargs),
        language="english",
        limit=10,
    )


async def test_finds_matching_text_chunk(session_factory) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Net income increased sharply in 2025"],
            summary_texts=[],
            unique="1",
        )
    async with session_factory() as session:
        hits = await _search(session, "net income", document_id=doc.id)
    assert len(hits) == 1
    assert hits[0].result_type == TEXT_CHUNK
    assert hits[0].base_score > 0.0


async def test_finds_matching_table_summary(session_factory) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=[],
            summary_texts=["Total revenue was 4.8 million dollars"],
            unique="2",
        )
    async with session_factory() as session:
        hits = await _search(session, "revenue", document_id=doc.id)
    assert len(hits) == 1
    assert hits[0].result_type == TABLE_SUMMARY
    assert hits[0].table_id is not None


async def test_numeric_signal_matches_without_word_overlap(session_factory) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Operating margin reached 12.5% this period"],
            summary_texts=[],
            unique="3",
        )
    async with session_factory() as session:
        hits = await _search(session, "12.5%", document_id=doc.id)
    assert len(hits) == 1


async def test_no_match_returns_empty(session_factory) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Net income increased"],
            summary_texts=[],
            unique="4",
        )
    async with session_factory() as session:
        hits = await _search(session, "zznonexistentterm", document_id=doc.id)
    assert hits == []


async def test_document_isolation(session_factory) -> None:
    async with session_factory() as session:
        doc_a = await make_embeddable_document(
            session, chunk_texts=["Net income growth"], summary_texts=[], unique="a"
        )
        await make_embeddable_document(
            session, chunk_texts=["Net income growth"], summary_texts=[], unique="b"
        )
    async with session_factory() as session:
        hits = await _search(session, "net income", document_id=doc_a.id)
    assert len(hits) == 1
    assert all(hit.document_id == doc_a.id for hit in hits)


async def test_page_and_section_filters(session_factory) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Net income on the balance sheet"],
            summary_texts=[],
            unique="5",
            section_title="Balance Sheet",
            page_number=3,
        )
    async with session_factory() as session:
        assert await _search(session, "net income", document_id=doc.id, page_number=3)
        assert not await _search(session, "net income", document_id=doc.id, page_number=9)
    async with session_factory() as session:
        assert await _search(
            session, "net income", document_id=doc.id, section_title="Balance Sheet"
        )
        assert not await _search(session, "net income", document_id=doc.id, section_title="Nope")


async def test_result_type_filter(session_factory) -> None:
    async with session_factory() as session:
        doc = await make_embeddable_document(
            session,
            chunk_texts=["Net income figure"],
            summary_texts=["Net income figure"],
            unique="6",
        )
    async with session_factory() as session:
        hits = await _search(
            session,
            "net income",
            document_id=doc.id,
            result_types=frozenset({TEXT_CHUNK}),
        )
    assert hits
    assert all(hit.result_type == TEXT_CHUNK for hit in hits)
