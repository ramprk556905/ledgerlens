"""Unit tests for TableExtractionService state transitions and persistence."""

import io
from pathlib import Path

import pytest

from app.config import get_settings
from app.core.exceptions import AppException
from app.models.document import Document, ProcessingStatus, TableExtractionStatus
from app.models.page import Page
from app.services.table_extraction_service import TableExtractionService
from tests.fixtures import pdf_factory as pf


async def _make_processed_document(session, tmp_path, pdf_data: bytes) -> Document:
    path = tmp_path / "doc.pdf"
    path.write_bytes(pdf_data)
    document = Document(
        original_filename="doc.pdf",
        stored_filename="doc.pdf",
        file_path=str(path),
        file_hash="hash-" + str(path),
        file_size=len(pdf_data),
        mime_type="application/pdf",
        processing_status=ProcessingStatus.COMPLETED,
    )
    session.add(document)
    await session.flush()

    import pdfplumber

    with pdfplumber.open(io.BytesIO(pdf_data)) as pdf:
        for i, p in enumerate(pdf.pages):
            session.add(
                Page(
                    document_id=document.id,
                    page_number=i + 1,
                    width=float(p.width),
                    height=float(p.height),
                    raw_text="",
                    cleaned_text="",
                    text_blocks_json=[],
                )
            )
    await session.commit()
    return document


async def test_extract_persists_tables(session_factory, tmp_path):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_processed_document(session, tmp_path, pf.ruled_table_pdf())
        service = TableExtractionService(session, settings)
        doc, stats = await service.extract_tables(document.id)
        assert doc.table_extraction_status == TableExtractionStatus.COMPLETED
        assert stats.table_count == 1
        assert doc.table_count == 1


async def test_extract_missing_file_marks_failed(session_factory, tmp_path):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_processed_document(session, tmp_path, pf.ruled_table_pdf())
        # Remove the file so extraction cannot proceed.
        Path(document.file_path).unlink()
        service = TableExtractionService(session, settings)
        with pytest.raises(AppException) as exc:
            await service.extract_tables(document.id)
        assert exc.value.code == "DOCUMENT_FILE_NOT_FOUND"


async def test_extract_rejects_unprocessed(session_factory, tmp_path):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_processed_document(session, tmp_path, pf.ruled_table_pdf())
        document.processing_status = ProcessingStatus.UPLOADED
        await session.commit()
        service = TableExtractionService(session, settings)
        with pytest.raises(AppException) as exc:
            await service.extract_tables(document.id)
        assert exc.value.code == "DOCUMENT_NOT_PROCESSED"


async def test_extract_no_tables_zero_count(session_factory, tmp_path):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_processed_document(session, tmp_path, pf.page_without_table_pdf())
        service = TableExtractionService(session, settings)
        doc, stats = await service.extract_tables(document.id)
        assert doc.table_extraction_status == TableExtractionStatus.COMPLETED
        assert stats.table_count == 0
