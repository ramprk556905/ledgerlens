"""Unit tests for SemanticSearchService: validation, ranking, filters, isolation."""

import pytest

from app.config import get_settings
from app.core.exceptions import AppException
from app.services.embedding_service import EmbeddingService
from app.services.semantic_search_service import SearchQuery, SemanticSearchService
from tests.fixtures.embedding_data import make_embeddable_document
from tests.fixtures.fake_embedding import BagOfWordsEmbeddingClient


async def _embed(session, settings, client, **kwargs):
    document = await make_embeddable_document(session, **kwargs)
    await EmbeddingService(session, settings, embedding_client=client).generate_embeddings(
        document.id
    )
    return document


async def test_search_ranks_by_token_overlap(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        await _embed(
            session,
            settings,
            client,
            chunk_texts=[
                "total revenue increased year over year",
                "employee headcount and office locations",
            ],
            summary_texts=[],
        )
        service = SemanticSearchService(session, settings, embedding_client=client)
        hits = await service.search_documents(SearchQuery(query="revenue growth"))
        assert hits
        assert "revenue" in hits[0].content.lower()
        assert hits[0].score >= hits[-1].score


async def test_search_empty_query_rejected(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        service = SemanticSearchService(session, settings, embedding_client=client)
        with pytest.raises(AppException) as exc:
            await service.search_documents(SearchQuery(query="   "))
        assert exc.value.code == "SEARCH_QUERY_INVALID"


async def test_search_query_too_long_rejected(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        service = SemanticSearchService(session, settings, embedding_client=client)
        long_query = "x" * (settings.search_max_query_length + 1)
        with pytest.raises(AppException) as exc:
            await service.search_documents(SearchQuery(query=long_query))
        assert exc.value.code == "SEARCH_QUERY_INVALID"


async def test_search_provider_unavailable(session_factory):
    settings = get_settings()
    async with session_factory() as session:
        service = SemanticSearchService(session, settings, embedding_client=None)
        with pytest.raises(AppException) as exc:
            await service.search_documents(SearchQuery(query="revenue"))
        assert exc.value.code == "SEARCH_PROVIDER_UNAVAILABLE"


async def test_search_limit_is_clamped(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        await _embed(
            session,
            settings,
            client,
            chunk_texts=[f"revenue line {i}" for i in range(10)],
            summary_texts=[],
        )
        service = SemanticSearchService(session, settings, embedding_client=client)
        hits = await service.search_documents(
            SearchQuery(query="revenue", top_k=settings.search_max_limit + 100)
        )
        assert len(hits) <= settings.search_max_limit


async def test_search_document_scope_isolation(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        doc_a = await _embed(
            session,
            settings,
            client,
            chunk_texts=["revenue from segment alpha"],
            summary_texts=[],
            unique="a",
        )
        await _embed(
            session,
            settings,
            client,
            chunk_texts=["revenue from segment beta"],
            summary_texts=[],
            unique="b",
        )
        service = SemanticSearchService(session, settings, embedding_client=client)
        hits = await service.search_documents(SearchQuery(query="revenue", document_id=doc_a.id))
        assert hits
        assert all(hit.document_id == doc_a.id for hit in hits)


async def test_search_missing_embeddings_rejected(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        document = await make_embeddable_document(
            session, chunk_texts=["revenue"], summary_texts=[]
        )
        service = SemanticSearchService(session, settings, embedding_client=client)
        with pytest.raises(AppException) as exc:
            await service.search_documents(SearchQuery(query="revenue", document_id=document.id))
        assert exc.value.code == "EMBEDDINGS_NOT_GENERATED"


async def test_search_content_type_filter(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        await _embed(
            session,
            settings,
            client,
            chunk_texts=["revenue in the narrative text"],
            summary_texts=["revenue table summary"],
        )
        service = SemanticSearchService(session, settings, embedding_client=client)
        hits = await service.search_documents(
            SearchQuery(query="revenue", content_type="table_summary")
        )
        assert hits
        assert all(hit.result_type == "table_summary" for hit in hits)


async def test_search_invalid_content_type_rejected(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        service = SemanticSearchService(session, settings, embedding_client=client)
        with pytest.raises(AppException) as exc:
            await service.search_documents(SearchQuery(query="revenue", content_type="bogus"))
        assert exc.value.code == "SEARCH_QUERY_INVALID"


async def test_search_missing_document_rejected(session_factory):
    import uuid

    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        service = SemanticSearchService(session, settings, embedding_client=client)
        with pytest.raises(AppException) as exc:
            await service.search_documents(SearchQuery(query="revenue", document_id=uuid.uuid4()))
        assert exc.value.code == "DOCUMENT_NOT_FOUND"
