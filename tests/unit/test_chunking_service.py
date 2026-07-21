"""Unit tests for :class:`ChunkingService` using the SQLite test session."""

from uuid import uuid4

import pytest

from app.config import get_settings
from app.core.exceptions import AppException
from app.models.document import ChunkingStatus, Document, ProcessingStatus
from app.models.page import Page
from app.models.paragraph import Paragraph
from app.services.chunking_service import ChunkingService


async def _seed_processed_document(session, *, with_paragraphs: bool = True) -> Document:
    document = Document(
        original_filename="r.pdf",
        stored_filename="r.pdf",
        file_path="/tmp/r.pdf",
        file_hash=uuid4().hex,
        mime_type="application/pdf",
        file_size=10,
        processing_status=ProcessingStatus.COMPLETED,
    )
    session.add(document)
    await session.flush()

    page = Page(document_id=document.id, page_number=1, text_blocks_json=[])
    session.add(page)
    await session.flush()

    if with_paragraphs:
        for idx in range(3):
            session.add(
                Paragraph(
                    document_id=document.id,
                    page_id=page.id,
                    section_title="Overview",
                    paragraph_index=idx,
                    full_text=" ".join(f"word{i}" for i in range(40)) + ".",
                    token_count=40,
                )
            )
    await session.commit()
    return document


@pytest.fixture()
def settings():
    get_settings.cache_clear()
    return get_settings()


async def test_chunk_document_success(session_factory, settings):
    async with session_factory() as session:
        document = await _seed_processed_document(session)
        service = ChunkingService(session=session, settings=settings)
        doc, para_count, chunk_count = await service.chunk_document(document.id)
        assert doc.chunking_status == ChunkingStatus.COMPLETED
        assert para_count == 3
        assert chunk_count > 0
        assert doc.chunk_count == chunk_count
        assert doc.chunked_at is not None


async def test_chunk_document_not_found(session_factory, settings):
    async with session_factory() as session:
        service = ChunkingService(session=session, settings=settings)
        with pytest.raises(AppException) as exc:
            await service.chunk_document(uuid4())
        assert exc.value.code == "DOCUMENT_NOT_FOUND"
        assert exc.value.status_code == 404


async def test_chunk_document_not_processed(session_factory, settings):
    async with session_factory() as session:
        document = await _seed_processed_document(session)
        document.processing_status = ProcessingStatus.UPLOADED
        await session.commit()
        service = ChunkingService(session=session, settings=settings)
        with pytest.raises(AppException) as exc:
            await service.chunk_document(document.id)
        assert exc.value.code == "DOCUMENT_NOT_PROCESSED"
        assert exc.value.status_code == 409


async def test_chunk_document_no_paragraphs(session_factory, settings):
    async with session_factory() as session:
        document = await _seed_processed_document(session, with_paragraphs=False)
        service = ChunkingService(session=session, settings=settings)
        with pytest.raises(AppException) as exc:
            await service.chunk_document(document.id)
        assert exc.value.code == "NO_PARAGRAPHS_FOUND"
        assert exc.value.status_code == 422


async def test_chunk_document_already_processing(session_factory, settings):
    async with session_factory() as session:
        document = await _seed_processed_document(session)
        document.chunking_status = ChunkingStatus.PROCESSING
        await session.commit()
        service = ChunkingService(session=session, settings=settings)
        with pytest.raises(AppException) as exc:
            await service.chunk_document(document.id)
        assert exc.value.code == "CHUNKING_ALREADY_IN_PROGRESS"
        assert exc.value.status_code == 409


async def test_regeneration_replaces_without_duplicates(session_factory, settings):
    async with session_factory() as session:
        document = await _seed_processed_document(session)
        service = ChunkingService(session=session, settings=settings)
        _, _, first_count = await service.chunk_document(document.id)
        _, _, second_count = await service.chunk_document(document.id)
        assert first_count == second_count
        assert await service.chunks.count_by_document_id(document.id) == second_count


async def test_get_chunk_wrong_document(session_factory, settings):
    async with session_factory() as session:
        document = await _seed_processed_document(session)
        service = ChunkingService(session=session, settings=settings)
        await service.chunk_document(document.id)
        with pytest.raises(AppException) as exc:
            await service.get_chunk(document.id, uuid4())
        assert exc.value.code == "CHUNK_NOT_FOUND"
