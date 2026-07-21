"""Unit tests for the document processing (ingestion) service."""

from uuid import uuid4

import pytest

from app.core.exceptions import AppException
from app.models.document import Document, ProcessingStatus
from app.repositories.page_repository import PageRepository
from app.repositories.paragraph_repository import ParagraphRepository
from app.services.ingestion_service import DocumentProcessingService
from tests.fixtures import pdf_factory as pf


@pytest.fixture()
def settings():
    from app.config import get_settings

    get_settings.cache_clear()
    return get_settings()


async def _make_document(session, file_path: str, data: bytes, status=ProcessingStatus.UPLOADED):
    document = Document(
        original_filename="report.pdf",
        stored_filename="stored.pdf",
        file_path=file_path,
        file_hash=uuid4().hex,
        mime_type="application/pdf",
        file_size=len(data),
        processing_status=status,
    )
    session.add(document)
    await session.commit()
    return document


async def test_process_persists_pages_and_paragraphs(session_factory, settings, tmp_path):
    data = pf.multi_page_pdf(2)
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(data)

    async with session_factory() as session:
        document = await _make_document(session, str(pdf_path), data)
        service = DocumentProcessingService(session, settings)

        processed, paragraph_count = await service.process_document(document.id)

        assert processed.processing_status == ProcessingStatus.COMPLETED
        assert processed.total_pages == 2
        assert paragraph_count >= 2

        pages = await PageRepository(session).count_by_document(document.id)
        paragraphs = await ParagraphRepository(session).count_by_document(document.id)
        assert pages == 2
        assert paragraphs == paragraph_count


async def test_reprocessing_replaces_prior_content(session_factory, settings, tmp_path):
    data = pf.multi_page_pdf(2)
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(data)

    async with session_factory() as session:
        document = await _make_document(session, str(pdf_path), data)
        service = DocumentProcessingService(session, settings)

        await service.process_document(document.id)
        first_pages = await PageRepository(session).count_by_document(document.id)

        # Reprocess a completed document; content must be replaced, not doubled.
        processed, _ = await service.process_document(document.id)
        second_pages = await PageRepository(session).count_by_document(document.id)

        assert processed.processing_status == ProcessingStatus.COMPLETED
        assert first_pages == second_pages == 2


async def test_process_rejects_when_already_processing(session_factory, settings, tmp_path):
    data = pf.simple_narrative_pdf()
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(data)

    async with session_factory() as session:
        document = await _make_document(
            session, str(pdf_path), data, status=ProcessingStatus.PROCESSING
        )
        service = DocumentProcessingService(session, settings)

        with pytest.raises(AppException) as exc:
            await service.process_document(document.id)
        assert exc.value.code == "DOCUMENT_ALREADY_PROCESSING"
        assert exc.value.status_code == 409


async def test_process_missing_file_marks_failed(session_factory, settings, tmp_path):
    async with session_factory() as session:
        missing = str(tmp_path / "missing.pdf")
        document = await _make_document(session, missing, b"")
        service = DocumentProcessingService(session, settings)

        with pytest.raises(AppException) as exc:
            await service.process_document(document.id)
        assert exc.value.code == "DOCUMENT_FILE_NOT_FOUND"

        refreshed = await session.get(Document, document.id)
        assert refreshed.processing_status == ProcessingStatus.FAILED
        assert refreshed.processing_error


async def test_process_corrupted_marks_failed(session_factory, settings, tmp_path):
    pdf_path = tmp_path / "bad.pdf"
    pdf_path.write_bytes(pf.corrupted_pdf())

    async with session_factory() as session:
        document = await _make_document(session, str(pdf_path), pf.corrupted_pdf())
        service = DocumentProcessingService(session, settings)

        with pytest.raises(AppException) as exc:
            await service.process_document(document.id)
        assert exc.value.code == "PDF_OPEN_FAILED"

        refreshed = await session.get(Document, document.id)
        assert refreshed.processing_status == ProcessingStatus.FAILED


async def test_process_unknown_document_raises_404(session_factory, settings):
    async with session_factory() as session:
        service = DocumentProcessingService(session, settings)
        with pytest.raises(AppException) as exc:
            await service.process_document(uuid4())
        assert exc.value.code == "DOCUMENT_NOT_FOUND"
        assert exc.value.status_code == 404
