"""Unit tests for the document service (duplicate detection, cleanup, lookup)."""

from pathlib import Path
from uuid import uuid4

import pytest

from app.core.exceptions import AppException
from app.services.document_service import DocumentService


async def test_upload_persists_document(session_factory, upload_dir, make_upload, pdf_bytes):
    """A valid upload should persist a document and store the file."""
    from app.config import get_settings

    settings = get_settings()
    async with session_factory() as session:
        service = DocumentService(session, settings)
        document = await service.upload_document(make_upload(pdf_bytes, filename="a.pdf"))

    assert document.id is not None
    assert document.file_size == len(pdf_bytes)
    assert len(list(Path(upload_dir).iterdir())) == 1


async def test_duplicate_upload_raises_and_cleans_up(
    session_factory, upload_dir, make_upload, pdf_bytes
):
    """A duplicate upload should raise DUPLICATE_DOCUMENT and not keep a file."""
    from app.config import get_settings

    settings = get_settings()
    async with session_factory() as session:
        service = DocumentService(session, settings)
        await service.upload_document(make_upload(pdf_bytes, filename="first.pdf"))

    async with session_factory() as session:
        service = DocumentService(session, settings)
        with pytest.raises(AppException) as exc:
            await service.upload_document(make_upload(pdf_bytes, filename="second.pdf"))

    assert exc.value.code == "DUPLICATE_DOCUMENT"
    assert exc.value.status_code == 409
    # Only the first stored file remains; the duplicate was cleaned up.
    assert len(list(Path(upload_dir).iterdir())) == 1


async def test_get_missing_document_raises_404(session_factory, upload_dir):
    """Requesting an unknown document ID should raise DOCUMENT_NOT_FOUND."""
    from app.config import get_settings

    settings = get_settings()
    async with session_factory() as session:
        service = DocumentService(session, settings)
        with pytest.raises(AppException) as exc:
            await service.get_document(uuid4())

    assert exc.value.code == "DOCUMENT_NOT_FOUND"
    assert exc.value.status_code == 404


async def test_delete_document_removes_row_and_file(
    session_factory, upload_dir, make_upload, pdf_bytes
):
    """Deleting a document should remove its database row and stored file."""
    from app.config import get_settings

    settings = get_settings()
    async with session_factory() as session:
        service = DocumentService(session, settings)
        document = await service.upload_document(make_upload(pdf_bytes, filename="a.pdf"))
        document_id = document.id

    assert len(list(Path(upload_dir).iterdir())) == 1

    async with session_factory() as session:
        service = DocumentService(session, settings)
        await service.delete_document(document_id)

    assert len(list(Path(upload_dir).iterdir())) == 0

    async with session_factory() as session:
        service = DocumentService(session, settings)
        with pytest.raises(AppException) as exc:
            await service.get_document(document_id)
    assert exc.value.code == "DOCUMENT_NOT_FOUND"


async def test_delete_document_allows_reupload_of_same_file(
    session_factory, upload_dir, make_upload, pdf_bytes
):
    """Deleting a document should free its file hash for a fresh re-upload."""
    from app.config import get_settings

    settings = get_settings()
    async with session_factory() as session:
        service = DocumentService(session, settings)
        document = await service.upload_document(make_upload(pdf_bytes, filename="a.pdf"))
        await service.delete_document(document.id)

    async with session_factory() as session:
        service = DocumentService(session, settings)
        reuploaded = await service.upload_document(make_upload(pdf_bytes, filename="a.pdf"))

    assert reuploaded.id is not None
    assert len(list(Path(upload_dir).iterdir())) == 1


async def test_delete_missing_document_raises_404(session_factory, upload_dir):
    """Deleting an unknown document ID should raise DOCUMENT_NOT_FOUND."""
    from app.config import get_settings

    settings = get_settings()
    async with session_factory() as session:
        service = DocumentService(session, settings)
        with pytest.raises(AppException) as exc:
            await service.delete_document(uuid4())

    assert exc.value.code == "DOCUMENT_NOT_FOUND"
    assert exc.value.status_code == 404
