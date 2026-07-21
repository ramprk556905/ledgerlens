"""Business logic for semantic search over embedded document content.

Validates and normalizes a search request, embeds the query with the configured
provider, and delegates ranking to :class:`SearchRepository`. Results span both
text chunks and table summaries and are returned in descending relevance order
with full provenance. This service performs pure semantic (vector) search only;
it never falls back to keyword search.
"""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.document import Document, EmbeddingStatus
from app.repositories.document_repository import DocumentRepository
from app.repositories.search_repository import (
    TABLE_SUMMARY,
    TEXT_CHUNK,
    SearchFilters,
    SearchHit,
    SearchRepository,
)
from app.services.embedding_client import (
    EmbeddingClient,
    EmbeddingClientError,
    TransientEmbeddingError,
)

logger = get_logger(__name__)

_VALID_CONTENT_TYPES = {TEXT_CHUNK, TABLE_SUMMARY}


@dataclass
class SearchQuery:
    """A validated, normalized semantic-search request."""

    query: str
    document_id: UUID | None = None
    content_type: str | None = None
    page_number: int | None = None
    section_title: str | None = None
    top_k: int | None = None


class SemanticSearchService:
    """Coordinates query validation, embedding, and ranked retrieval."""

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
        self.search = SearchRepository(session)

    async def search_documents(
        self, request: SearchQuery, *, candidate_limit: int | None = None
    ) -> list[SearchHit]:
        """Return ranked semantic-search hits for a query.

        When ``candidate_limit`` is provided (used by hybrid search for
        oversampling) it is used directly as the result limit, bypassing the
        public ``top_k``/``search_max_limit`` clamp. This does not affect the
        standalone endpoint, which never passes it.

        Raises:
            AppException: ``SEARCH_QUERY_INVALID`` (400),
                ``SEARCH_PROVIDER_UNAVAILABLE`` (503),
                ``DOCUMENT_NOT_FOUND`` (404),
                ``EMBEDDINGS_NOT_GENERATED`` (409),
                ``EMBEDDING_AUTH_FAILED`` (502), or
                ``EMBEDDING_REQUEST_FAILED`` (502).
        """
        query = request.query.strip()
        if not query:
            raise AppException(
                code="SEARCH_QUERY_INVALID",
                message="The search query must not be empty.",
                status_code=400,
            )
        if len(query) > self.settings.search_max_query_length:
            raise AppException(
                code="SEARCH_QUERY_INVALID",
                message=(
                    "The search query exceeds the maximum length of "
                    f"{self.settings.search_max_query_length} characters."
                ),
                status_code=400,
            )
        if request.content_type is not None and request.content_type not in _VALID_CONTENT_TYPES:
            raise AppException(
                code="SEARCH_QUERY_INVALID",
                message="The content_type filter is not recognized.",
                status_code=400,
            )

        limit = (
            max(1, candidate_limit)
            if candidate_limit is not None
            else self._resolve_limit(request.top_k)
        )

        if request.document_id is not None:
            document = await self._require_document(request.document_id)
            if document.embedding_status != EmbeddingStatus.COMPLETED:
                raise AppException(
                    code="EMBEDDINGS_NOT_GENERATED",
                    message="Embeddings have not been generated for this document.",
                    status_code=409,
                )

        if self.embedding_client is None:
            raise AppException(
                code="SEARCH_PROVIDER_UNAVAILABLE",
                message="No embedding provider is configured for search.",
                status_code=503,
            )

        query_embedding = self._embed_query(query)

        filters = SearchFilters(
            document_id=request.document_id,
            content_type=request.content_type,
            page_number=request.page_number,
            section_title=request.section_title,
        )
        hits = await self.search.semantic_search(query_embedding, filters=filters, limit=limit)
        logger.info(
            "Semantic search returned %d hits (limit=%d, scoped_document=%s).",
            len(hits),
            limit,
            request.document_id or "all",
        )
        return hits

    def _resolve_limit(self, top_k: int | None) -> int:
        """Clamp a requested result count to the configured bounds."""
        if top_k is None:
            return self.settings.search_default_limit
        if top_k < 1:
            raise AppException(
                code="SEARCH_QUERY_INVALID",
                message="top_k must be a positive integer.",
                status_code=400,
            )
        return min(top_k, self.settings.search_max_limit)

    def _embed_query(self, query: str) -> list[float]:
        """Embed the query with a single provider call and validate dimension."""
        assert self.embedding_client is not None  # narrowed by caller
        try:
            vectors = self.embedding_client.embed([query])
        except TransientEmbeddingError as exc:
            raise AppException(
                code="EMBEDDING_REQUEST_FAILED",
                message="The embedding provider failed to embed the query.",
                status_code=502,
            ) from exc
        except EmbeddingClientError as exc:
            status = 502 if exc.code != "EMBEDDING_PROVIDER_UNAVAILABLE" else 503
            raise AppException(code=exc.code, message=exc.message, status_code=status) from exc

        if len(vectors) != 1 or len(vectors[0]) != self.settings.embedding_dimension:
            raise AppException(
                code="EMBEDDING_DIMENSION_MISMATCH",
                message="The embedding provider returned an unexpected query embedding.",
                status_code=500,
            )
        return vectors[0]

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
