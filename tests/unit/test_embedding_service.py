"""Unit tests for EmbeddingService: lifecycle, batching, retries, and failures."""

import pytest

from app.config import get_settings
from app.core.exceptions import AppException
from app.models.document import (
    ChunkingStatus,
    EmbeddingStatus,
    TableSummaryStatus,
)
from app.services.embedding_service import EmbeddingService
from tests.fixtures.embedding_data import make_embeddable_document
from tests.fixtures.fake_embedding import (
    AlwaysTransientClient,
    AuthErrorClient,
    BagOfWordsEmbeddingClient,
    TransientThenSucceedClient,
    WrongDimensionClient,
)


async def _make_document(session, **kwargs):
    return await make_embeddable_document(session, **kwargs)


async def test_generate_embeddings_success(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        document = await _make_document(
            session,
            chunk_texts=["revenue grew strongly", "net income improved"],
            summary_texts=["cash flow summary"],
        )
        service = EmbeddingService(session, settings, embedding_client=client)
        doc, stats = await service.generate_embeddings(document.id)

        assert doc.embedding_status == EmbeddingStatus.COMPLETED
        assert stats.chunk_count == 2
        assert stats.summary_count == 1
        assert stats.embedding_count == 3
        assert doc.embedding_count == 3
        assert doc.embedding_model == settings.embedding_model
        assert doc.embedding_dimension == settings.embedding_dimension
        assert doc.embeddings_generated_at is not None

        chunks = await service.chunks.list_all_by_document_id(document.id)
        assert all(c.embedding is not None for c in chunks)


async def test_generate_is_idempotent(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        document = await _make_document(
            session, chunk_texts=["alpha beta"], summary_texts=["gamma"]
        )
        service = EmbeddingService(session, settings, embedding_client=client)
        await service.generate_embeddings(document.id)
        _, stats = await service.generate_embeddings(document.id)
        assert stats.embedding_count == 2
        assert document.embedding_count == 2


async def test_no_records_completes_with_zero(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        document = await _make_document(session, chunk_texts=[], summary_texts=[])
        service = EmbeddingService(session, settings, embedding_client=client)
        doc, stats = await service.generate_embeddings(document.id)
        assert doc.embedding_status == EmbeddingStatus.COMPLETED
        assert stats.embedding_count == 0
        assert stats.model is None


async def test_requires_chunking_completed(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        document = await _make_document(
            session,
            chunk_texts=["x"],
            summary_texts=["y"],
            chunking=ChunkingStatus.PENDING,
        )
        service = EmbeddingService(session, settings, embedding_client=client)
        with pytest.raises(AppException) as exc:
            await service.generate_embeddings(document.id)
        assert exc.value.code == "DOCUMENT_NOT_CHUNKED"


async def test_requires_summaries_completed(session_factory):
    settings = get_settings()
    client = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    async with session_factory() as session:
        document = await _make_document(
            session,
            chunk_texts=["x"],
            summary_texts=["y"],
            summarizing=TableSummaryStatus.PENDING,
        )
        service = EmbeddingService(session, settings, embedding_client=client)
        with pytest.raises(AppException) as exc:
            await service.generate_embeddings(document.id)
        assert exc.value.code == "DOCUMENT_TABLES_NOT_SUMMARIZED"


async def test_provider_unavailable(session_factory):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_document(session, chunk_texts=["x"], summary_texts=["y"])
        service = EmbeddingService(session, settings, embedding_client=None)
        with pytest.raises(AppException) as exc:
            await service.generate_embeddings(document.id)
        assert exc.value.code == "EMBEDDING_PROVIDER_UNAVAILABLE"
        assert exc.value.status_code == 503


async def test_dimension_mismatch_fails_and_marks_failed(session_factory):
    settings = get_settings()
    client = WrongDimensionClient(dimension=settings.embedding_dimension + 1)
    async with session_factory() as session:
        document = await _make_document(session, chunk_texts=["x"], summary_texts=["y"])
        service = EmbeddingService(session, settings, embedding_client=client)
        with pytest.raises(AppException) as exc:
            await service.generate_embeddings(document.id)
        assert exc.value.code == "EMBEDDING_DIMENSION_MISMATCH"
        assert document.embedding_status == EmbeddingStatus.FAILED


async def test_transient_error_is_retried(session_factory):
    settings = get_settings()
    client = TransientThenSucceedClient(failures=settings.embedding_max_retries)
    async with session_factory() as session:
        document = await _make_document(session, chunk_texts=["x"], summary_texts=["y"])
        service = EmbeddingService(session, settings, embedding_client=client)
        doc, stats = await service.generate_embeddings(document.id)
        assert doc.embedding_status == EmbeddingStatus.COMPLETED
        assert stats.embedding_count == 2


async def test_transient_error_exhausts_retries(session_factory):
    settings = get_settings()
    client = AlwaysTransientClient()
    async with session_factory() as session:
        document = await _make_document(session, chunk_texts=["x"], summary_texts=["y"])
        service = EmbeddingService(session, settings, embedding_client=client)
        with pytest.raises(AppException) as exc:
            await service.generate_embeddings(document.id)
        assert exc.value.code == "EMBEDDING_REQUEST_FAILED"
        assert document.embedding_status == EmbeddingStatus.FAILED
        assert client.calls == settings.embedding_max_retries + 1


async def test_auth_error_is_not_retried(session_factory):
    settings = get_settings()
    client = AuthErrorClient()
    async with session_factory() as session:
        document = await _make_document(session, chunk_texts=["x"], summary_texts=["y"])
        service = EmbeddingService(session, settings, embedding_client=client)
        with pytest.raises(AppException) as exc:
            await service.generate_embeddings(document.id)
        assert exc.value.code == "EMBEDDING_AUTH_FAILED"
        assert client.calls == 1
        assert document.embedding_status == EmbeddingStatus.FAILED
