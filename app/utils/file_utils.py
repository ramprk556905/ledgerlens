"""File-safety utilities for uploaded PDF documents.

Centralizes upload validation, safe filename generation, and streaming
storage. All functions raise :class:`~app.core.exceptions.AppException`
with the project's standard error codes so route handlers can rely on the
global exception handlers to produce consistent responses.
"""

from pathlib import Path
from uuid import uuid4

from starlette.datastructures import UploadFile

from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.utils.hashing import new_sha256

logger = get_logger(__name__)

PDF_SIGNATURE = b"%PDF"
ALLOWED_EXTENSIONS = {".pdf"}
ALLOWED_MIME_TYPES = {"application/pdf", "application/x-pdf"}


def validate_extension(filename: str | None) -> None:
    """Validate that the uploaded file has a ``.pdf`` extension.

    Raises:
        AppException: ``INVALID_FILE_TYPE`` (400) if the extension is missing
            or not a PDF.
    """
    if not filename or Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise AppException(
            code="INVALID_FILE_TYPE",
            message="Only PDF files are accepted.",
            status_code=400,
        )


def validate_mime_type(content_type: str | None) -> None:
    """Validate the declared MIME type of the upload.

    Raises:
        AppException: ``INVALID_FILE_TYPE`` (415) if the MIME type is not an
            accepted PDF content type.
    """
    normalized = (content_type or "").split(";")[0].strip().lower()
    if normalized not in ALLOWED_MIME_TYPES:
        raise AppException(
            code="INVALID_FILE_TYPE",
            message="Invalid file MIME type; expected application/pdf.",
            status_code=415,
        )


def sanitize_original_filename(filename: str | None) -> str:
    """Return a display-safe original filename without any path components."""
    if not filename:
        return "document.pdf"
    return Path(filename).name


def generate_stored_filename() -> str:
    """Generate a UUID-based, collision-resistant stored filename."""
    return f"{uuid4().hex}.pdf"


def ensure_upload_directory(directory: str) -> Path:
    """Create the upload directory if needed and return it as a ``Path``."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_delete(path: Path) -> None:
    """Delete a file if it exists, ignoring errors."""
    try:
        if path.exists():
            path.unlink()
    except OSError:  # pragma: no cover - best-effort cleanup
        logger.warning("Failed to delete partial file: %s", path)


async def stream_pdf_to_disk(
    upload_file: UploadFile,
    destination: Path,
    max_size_bytes: int,
    chunk_size: int,
) -> tuple[str, int]:
    """Stream an uploaded PDF to disk while validating and hashing it.

    The file is written in ``chunk_size`` increments (never fully buffered in
    memory). The first bytes are checked against the ``%PDF`` signature, the
    total size is enforced against ``max_size_bytes``, and a SHA-256 digest is
    computed incrementally. Partially written files are removed on any failure.

    Args:
        upload_file: The incoming upload.
        destination: Target path (must not already exist).
        max_size_bytes: Maximum permitted size in bytes.
        chunk_size: Read/write chunk size in bytes.

    Returns:
        A tuple of ``(sha256_hex, size_in_bytes)``.

    Raises:
        AppException: ``INVALID_PDF_SIGNATURE`` (400), ``EMPTY_FILE`` (400),
            ``FILE_TOO_LARGE`` (413), or ``FILE_STORAGE_FAILED`` (500).
    """
    hasher = new_sha256()
    size = 0
    is_first_chunk = True

    try:
        # Exclusive creation ("x") guarantees we never overwrite an existing file.
        with open(destination, "xb") as buffer:
            while True:
                chunk = await upload_file.read(chunk_size)
                if not chunk:
                    break

                if is_first_chunk:
                    if not chunk.startswith(PDF_SIGNATURE):
                        raise AppException(
                            code="INVALID_PDF_SIGNATURE",
                            message="File does not have a valid PDF signature.",
                            status_code=400,
                        )
                    is_first_chunk = False

                size += len(chunk)
                if size > max_size_bytes:
                    raise AppException(
                        code="FILE_TOO_LARGE",
                        message="Uploaded file exceeds the maximum allowed size.",
                        status_code=413,
                    )

                hasher.update(chunk)
                buffer.write(chunk)

        if size == 0:
            raise AppException(
                code="EMPTY_FILE",
                message="Uploaded file is empty.",
                status_code=400,
            )

        return hasher.hexdigest(), size
    except AppException:
        _safe_delete(destination)
        raise
    except OSError as exc:
        _safe_delete(destination)
        logger.exception("File storage failed for %s", destination)
        raise AppException(
            code="FILE_STORAGE_FAILED",
            message="Failed to store the uploaded file.",
            status_code=500,
        ) from exc
