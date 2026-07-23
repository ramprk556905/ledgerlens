"""Business logic for document upload, retrieval, and listing.

Orchestrates validation, safe storage, hashing, and duplicate prevention.
Route handlers must call this service rather than performing any of these
steps directly.
"""

from pathlib import Path
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import UploadFile

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.document import Document, ProcessingStatus
from app.repositories.document_repository import DocumentRepository
from app.utils.file_utils import (
    ensure_upload_directory,
    generate_stored_filename,
    sanitize_original_filename,
    stream_pdf_to_disk,
    validate_extension,
    validate_mime_type,
)

logger = get_logger(__name__)


class DocumentService:
    """Coordinates document persistence and file storage."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.repository = DocumentRepository(session)

    async def upload_document(self, upload_file: UploadFile) -> Document:
        """Validate, store, and register an uploaded PDF document.

        Args:
            upload_file: The incoming multipart file upload.

        Returns:
            The persisted :class:`Document`.

        Raises:
            AppException: For invalid files, oversized files, duplicates, or
                storage failures (see project error codes).
        """
        validate_extension(upload_file.filename)
        validate_mime_type(upload_file.content_type)

        upload_dir = ensure_upload_directory(self.settings.upload_directory)
        stored_filename = generate_stored_filename()
        destination = upload_dir / stored_filename

        file_hash, file_size = await stream_pdf_to_disk(
            upload_file=upload_file,
            destination=destination,
            max_size_bytes=self.settings.max_upload_size_bytes,
            chunk_size=self.settings.upload_chunk_size_bytes,
        )

        existing = await self.repository.get_by_hash(file_hash)
        if existing is not None:
            self._safe_delete(destination)
            raise AppException(
                code="DUPLICATE_DOCUMENT",
                message="This document has already been uploaded.",
                status_code=409,
            )

        document = Document(
            original_filename=sanitize_original_filename(upload_file.filename),
            stored_filename=stored_filename,
            file_path=str(destination),
            file_hash=file_hash,
            mime_type="application/pdf",
            file_size=file_size,
            processing_status=ProcessingStatus.UPLOADED,
        )
        self.repository.add(document)

        try:
            await self.session.commit()
        except IntegrityError:
            # A concurrent upload of the same file won the race; the unique
            # constraint on file_hash protects data integrity.
            await self.session.rollback()
            self._safe_delete(destination)
            raise AppException(
                code="DUPLICATE_DOCUMENT",
                message="This document has already been uploaded.",
                status_code=409,
            ) from None

        await self.session.refresh(document)
        logger.info("Document uploaded: id=%s size=%d", document.id, file_size)
        return document

    async def get_document(self, document_id: UUID) -> Document:
        """Return a document by ID or raise ``DOCUMENT_NOT_FOUND`` (404)."""
        document = await self.repository.get_by_id(document_id)
        if document is None:
            raise AppException(
                code="DOCUMENT_NOT_FOUND",
                message="Document not found.",
                status_code=404,
            )
        return document

    async def delete_document(self, document_id: UUID) -> None:
        """Delete a document, its derived data, and its stored file.

        Database child rows (pages, paragraphs, chunks, tables, table
        summaries) are removed via ``ON DELETE CASCADE``. The stored PDF is
        removed on a best-effort basis after the database commit succeeds, so
        a file-system failure never leaves an orphaned, uncommitted delete.

        Raises:
            AppException: ``DOCUMENT_NOT_FOUND`` (404) if the document does
                not exist.
        """
        document = await self.get_document(document_id)
        file_path = Path(document.file_path)
        await self.repository.delete(document)
        await self.session.commit()
        self._safe_delete(file_path)
        logger.info("Document deleted: id=%s", document_id)

    async def list_documents(
        self,
        *,
        page: int,
        page_size: int,
        status: ProcessingStatus | None = None,
        filename: str | None = None,
    ) -> tuple[list[Document], int]:
        """Return a page of documents and the total count."""
        return await self.repository.list_documents(
            page=page,
            page_size=page_size,
            status=status,
            filename=filename,
        )

    @staticmethod
    def _safe_delete(path: Path) -> None:
        """Best-effort removal of a stored file."""
        try:
            if path.exists():
                path.unlink()
        except OSError:  # pragma: no cover - best-effort cleanup
            logger.warning("Failed to delete file during rollback: %s", path)
