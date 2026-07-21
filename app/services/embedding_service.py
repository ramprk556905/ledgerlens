"""Business logic for generating and managing document embeddings.

Embeds a document's text chunks (using their chunk text) and table summaries
(using their search text, per the pipeline design) with an optional embedding
provider, then persists the vectors on the corresponding rows. Generation is
atomic: all vectors are computed first, then assigned and committed in a single
transaction so a failure never leaves a document partially embedded. Requests
are batched into single provider calls, and only transient provider failures
are retried. Transaction control lives here; vector math and provider access
live in their respective repository and client modules.
"""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.document import (
    ChunkingStatus,
    Document,
    EmbeddingStatus,
    TableSummaryStatus,
    _utcnow,
)
from app.repositories.document_repository import DocumentRepository
from app.repositories.table_summary_repository import TableSummaryRepository
from app.repositories.text_chunk_repository import TextChunkRepository
from app.services.embedding_client import (
    EmbeddingClient,
    EmbeddingClientError,
    TransientEmbeddingError,
)

logger = get_logger(__name__)


@dataclass
class EmbeddingStats:
    """Aggregate metrics returned to the API layer after generation."""

    chunk_count: int
    summary_count: int
    embedding_count: int
    model: str | None
    dimension: int | None


@dataclass
class _Target:
    """A single row awaiting an embedding, paired with its source text."""

    kind: str
    obj: object
    text: str


class EmbeddingService:
    """Coordinates embedding generation and status reporting for a document."""

    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        embedding_client: EmbeddingClient | None = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.embedding_client = embedding_client
        self.documents = DocumentRepository(session)
        self.chunks = TextChunkRepository(session)
        self.summaries = TableSummaryRepository(session)

    async def _require_document(self, document_id: UUID) -> Document:
        """Return a document or raise ``DOCUMENT_NOT_FOUND`` (404)."""
        document = await self.documents.get_by_id(document_id)
        if document is None:
            raise AppException(
                code="DOCUMENT_NOT_FOUND",
                message="The requested document was not found.",
                status_code=404,
            )
        return document

    async def generate_embeddings(self, document_id: UUID) -> tuple[Document, EmbeddingStats]:
        """Generate and persist embeddings for a document's chunks and summaries.

        Chunking and table summarization must be complete first. Existing
        embeddings are replaced atomically. A document with no chunks or
        summaries succeeds with ``embedding_count == 0``.

        Raises:
            AppException: ``DOCUMENT_NOT_FOUND`` (404),
                ``DOCUMENT_NOT_CHUNKED`` (409),
                ``DOCUMENT_TABLES_NOT_SUMMARIZED`` (409),
                ``EMBEDDING_ALREADY_IN_PROGRESS`` (409),
                ``EMBEDDING_PROVIDER_UNAVAILABLE`` (503),
                ``EMBEDDING_AUTH_FAILED`` (502),
                ``EMBEDDING_DIMENSION_MISMATCH`` (500),
                ``EMBEDDING_REQUEST_FAILED`` (502), or
                ``EMBEDDING_GENERATION_FAILED`` (500).
        """
        document = await self._require_document(document_id)

        if document.chunking_status != ChunkingStatus.COMPLETED:
            raise AppException(
                code="DOCUMENT_NOT_CHUNKED",
                message="The document must be chunked before embeddings can be generated.",
                status_code=409,
            )
        if document.table_summary_status != TableSummaryStatus.COMPLETED:
            raise AppException(
                code="DOCUMENT_TABLES_NOT_SUMMARIZED",
                message="Table summaries must be generated before embeddings can be generated.",
                status_code=409,
            )
        if document.embedding_status == EmbeddingStatus.PROCESSING:
            raise AppException(
                code="EMBEDDING_ALREADY_IN_PROGRESS",
                message="Embedding generation is already in progress for this document.",
                status_code=409,
            )
        if self.embedding_client is None:
            raise AppException(
                code="EMBEDDING_PROVIDER_UNAVAILABLE",
                message="No embedding provider is configured.",
                status_code=503,
            )

        chunks = await self.chunks.list_all_by_document_id(document_id)
        summaries = await self.summaries.list_all_by_document_id(document_id)
        targets = [_Target("chunk", c, c.chunk_text) for c in chunks]
        targets += [_Target("summary", s, s.search_text) for s in summaries]

        document.embedding_status = EmbeddingStatus.PROCESSING
        document.embedding_error = None
        await self.session.commit()

        try:
            stats = await self._embed_and_persist(document, chunks, summaries, targets)
        except AppException as exc:
            await self.session.rollback()
            await self._mark_failed(document, exc.code, exc.message)
            raise
        except Exception as exc:  # noqa: BLE001 - convert to safe error
            logger.exception("Unexpected error while embedding document %s", document_id)
            await self.session.rollback()
            await self._mark_failed(
                document, "EMBEDDING_GENERATION_FAILED", "Failed to generate embeddings."
            )
            raise AppException(
                code="EMBEDDING_GENERATION_FAILED",
                message="Failed to generate embeddings for the document.",
                status_code=500,
            ) from exc

        logger.info(
            "Embedded document %s: chunks=%d summaries=%d embeddings=%d model=%s status=%s",
            document_id,
            stats.chunk_count,
            stats.summary_count,
            stats.embedding_count,
            stats.model or "none",
            document.embedding_status.value,
        )
        return document, stats

    async def _embed_and_persist(
        self,
        document: Document,
        chunks: list,
        summaries: list,
        targets: list[_Target],
    ) -> EmbeddingStats:
        """Compute all vectors, assign them, and commit in one transaction."""
        vectors = self._embed_texts([t.text for t in targets])
        for target, vector in zip(targets, vectors, strict=True):
            target.obj.embedding = vector  # type: ignore[attr-defined]

        dimension = self.settings.embedding_dimension
        document.embedding_count = len(targets)
        document.embedding_model = self.settings.embedding_model
        document.embedding_dimension = dimension
        document.embedding_status = EmbeddingStatus.COMPLETED
        document.embedding_error = None
        document.embeddings_generated_at = _utcnow()
        await self.session.commit()

        return EmbeddingStats(
            chunk_count=len(chunks),
            summary_count=len(summaries),
            embedding_count=len(targets),
            model=self.settings.embedding_model if targets else None,
            dimension=dimension if targets else None,
        )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed all texts in batches, validating vector dimensions."""
        if not texts:
            return []
        assert self.embedding_client is not None  # narrowed by caller
        batch_size = self.settings.embedding_batch_size
        dimension = self.settings.embedding_dimension
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            batch_vectors = self._embed_batch_with_retry(batch)
            if len(batch_vectors) != len(batch):
                raise AppException(
                    code="EMBEDDING_REQUEST_FAILED",
                    message="The embedding provider returned an unexpected number of vectors.",
                    status_code=502,
                )
            for vector in batch_vectors:
                if len(vector) != dimension:
                    raise AppException(
                        code="EMBEDDING_DIMENSION_MISMATCH",
                        message=(
                            f"Embedding provider returned dimension {len(vector)}; "
                            f"expected {dimension}."
                        ),
                        status_code=500,
                    )
            vectors.extend(batch_vectors)
        return vectors

    def _embed_batch_with_retry(self, batch: list[str]) -> list[list[float]]:
        """Embed one batch, retrying only on transient provider failures."""
        assert self.embedding_client is not None  # narrowed by caller
        attempts = self.settings.embedding_max_retries + 1
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self.embedding_client.embed(batch)
            except TransientEmbeddingError as exc:
                last_error = exc
                logger.info("Transient embedding failure on attempt %d/%d.", attempt, attempts)
                continue
            except EmbeddingClientError as exc:
                status = 502 if exc.code != "EMBEDDING_PROVIDER_UNAVAILABLE" else 503
                raise AppException(code=exc.code, message=exc.message, status_code=status) from exc
        raise AppException(
            code="EMBEDDING_REQUEST_FAILED",
            message="The embedding provider failed after all retry attempts.",
            status_code=502,
        ) from last_error

    async def _mark_failed(self, document: Document, code: str, message: str) -> None:
        """Record an embedding failure state (must follow a rollback)."""
        document.embedding_status = EmbeddingStatus.FAILED
        document.embedding_error = f"{code}: {message}"[:500]
        await self.session.commit()

    async def get_status(self, document_id: UUID) -> Document:
        """Return the document so the API can report its embedding status."""
        return await self._require_document(document_id)
