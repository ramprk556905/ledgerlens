"""Unit tests for file-safety utilities."""

import hashlib

import pytest

from app.core.exceptions import AppException
from app.utils.file_utils import (
    generate_stored_filename,
    sanitize_original_filename,
    stream_pdf_to_disk,
    validate_extension,
    validate_mime_type,
)


def test_validate_extension_accepts_pdf_case_insensitive():
    """A .pdf extension (any case) should be accepted."""
    validate_extension("Annual_Report.PDF")


def test_validate_extension_rejects_non_pdf():
    """Non-PDF extensions should raise INVALID_FILE_TYPE (400)."""
    with pytest.raises(AppException) as exc:
        validate_extension("data.txt")
    assert exc.value.code == "INVALID_FILE_TYPE"
    assert exc.value.status_code == 400


def test_validate_extension_rejects_missing_filename():
    """A missing filename should be rejected."""
    with pytest.raises(AppException):
        validate_extension(None)


def test_validate_mime_type_rejects_non_pdf():
    """A non-PDF MIME type should raise INVALID_FILE_TYPE (415)."""
    with pytest.raises(AppException) as exc:
        validate_mime_type("text/plain")
    assert exc.value.code == "INVALID_FILE_TYPE"
    assert exc.value.status_code == 415


def test_validate_mime_type_accepts_pdf_with_charset():
    """A PDF MIME type with parameters should be accepted."""
    validate_mime_type("application/pdf; charset=binary")


def test_generate_stored_filename_is_unique_pdf():
    """Stored filenames should be unique and end with .pdf."""
    first = generate_stored_filename()
    second = generate_stored_filename()
    assert first.endswith(".pdf")
    assert first != second


def test_sanitize_original_filename_strips_path():
    """Path traversal components should be stripped from the filename."""
    assert sanitize_original_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_original_filename(None) == "document.pdf"


async def test_stream_valid_pdf(tmp_path, make_upload, pdf_bytes):
    """A valid PDF should be stored with correct hash and size."""
    destination = tmp_path / "stored.pdf"
    file_hash, size = await stream_pdf_to_disk(
        make_upload(pdf_bytes), destination, max_size_bytes=10 * 1024 * 1024, chunk_size=8
    )
    assert size == len(pdf_bytes)
    assert file_hash == hashlib.sha256(pdf_bytes).hexdigest()
    assert destination.exists()


async def test_stream_rejects_bad_signature(tmp_path, make_upload):
    """Content without the %PDF signature should be rejected and cleaned up."""
    destination = tmp_path / "stored.pdf"
    with pytest.raises(AppException) as exc:
        await stream_pdf_to_disk(
            make_upload(b"NOTAPDF-content"), destination, max_size_bytes=1024, chunk_size=1024
        )
    assert exc.value.code == "INVALID_PDF_SIGNATURE"
    assert not destination.exists()


async def test_stream_rejects_empty_file(tmp_path, make_upload):
    """An empty upload should raise EMPTY_FILE and clean up."""
    destination = tmp_path / "stored.pdf"
    with pytest.raises(AppException) as exc:
        await stream_pdf_to_disk(
            make_upload(b""), destination, max_size_bytes=1024, chunk_size=1024
        )
    assert exc.value.code == "EMPTY_FILE"
    assert not destination.exists()


async def test_stream_rejects_oversized_file(tmp_path, make_upload):
    """A file exceeding the max size should raise FILE_TOO_LARGE and clean up."""
    destination = tmp_path / "stored.pdf"
    content = b"%PDF-1.4" + b"a" * 100
    with pytest.raises(AppException) as exc:
        await stream_pdf_to_disk(make_upload(content), destination, max_size_bytes=10, chunk_size=4)
    assert exc.value.code == "FILE_TOO_LARGE"
    assert not destination.exists()
