"""Business logic for hybrid search.

Combines the existing semantic (vector) and keyword (lexical) retrieval systems
into a single ranked result list. This service owns orchestration only: it
validates the request, confirms document/embedding readiness, oversamples
candidates from each retrieval system, and delegates scoring to the pure
normalization and fusion modules. It performs no direct database access beyond a
document-existence check and never re-implements semantic or keyword retrieval.

Execution is sequential: the semantic and keyword services share a single
SQLAlchemy ``AsyncSession``, which must not run concurrent operations. Running
them one after another is correct and deterministic; that is preferred here over
concurrency.
"""

from dataclasses import dataclass
from time import perf_counter
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.document import EmbeddingStatus
from app.repositories.document_repository import DocumentRepository
from app.repositories.search_repository import (
    TABLE_SUMMARY,
    TEXT_CHUNK,
    SearchHit,
)
from app.services.hybrid_fusion import (
    ComponentHit,
    HybridCandidate,
    balance_candidates,
    fuse,
    order_candidates,
)
from app.services.keyword_search_service import (
    KeywordSearchQuery,
    KeywordSearchResult,
    KeywordSearchService,
)
from app.services.semantic_search_service import SearchQuery, SemanticSearchService

logger = get_logger(__name__)

_VALID_RESULT_TYPES = {TEXT_CHUNK, TABLE_SUMMARY}


@dataclass
class HybridSearchQuery:
    """A hybrid-search request prior to validation."""

    query: str
    document_id: UUID
    top_k: int | None = None
    page_number: int | None = None
    section_title: str | None = None
    result_types: list[str] | None = None
    minimum_score: float = 0.0


@dataclass(frozen=True)
class HybridSearchOutcome:
    """The ranked results plus the effective weights used to produce them."""

    results: list[HybridCandidate]
    semantic_weight: float
    keyword_weight: float


class HybridSearchService:
    """Coordinates oversampled retrieval, score fusion, and result balancing."""

    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        semantic_service: SemanticSearchService,
        keyword_service: KeywordSearchService,
    ) -> None:
        self.session = session
        self.settings = settings
        self.semantic = semantic_service
        self.keyword = keyword_service
        self.documents = DocumentRepository(session)

    async def search(
        self,
        request: HybridSearchQuery,
        *,
        semantic_weight_override: float | None = None,
        keyword_weight_override: float | None = None,
    ) -> HybridSearchOutcome:
        """Return fused, balanced hybrid results for a query.

        ``semantic_weight_override`` / ``keyword_weight_override`` let an internal
        caller (such as re-ranked search) supply query-type weights; they are
        normalized to sum to 1.0. The public endpoint passes neither, so the
        configured defaults are used and standalone behavior is unchanged.

        Raises:
            AppException: ``HYBRID_SEARCH_QUERY_EMPTY`` (400),
                ``HYBRID_SEARCH_QUERY_TOO_LONG`` (400),
                ``INVALID_SEARCH_FILTER`` (400), ``DOCUMENT_NOT_FOUND`` (404),
                or ``EMBEDDINGS_NOT_GENERATED`` (409). Provider/embedding errors
                from the semantic system propagate unchanged.
        """
        started = perf_counter()
        query = self._validate_query(request.query)
        requested_types = self._validate_result_types(request.result_types)
        minimum_score = self._validate_minimum_score(request.minimum_score)
        top_k = self._resolve_limit(request.top_k)

        await self._require_ready(request.document_id)

        candidate_count = min(
            top_k * self.settings.hybrid_candidate_multiplier,
            self.settings.hybrid_max_candidates_per_source,
        )
        semantic_weight, keyword_weight = self._resolve_weights(
            semantic_weight_override, keyword_weight_override
        )

        ordered = await self._retrieve_and_fuse(
            query=query,
            document_id=request.document_id,
            page_number=request.page_number,
            section_title=request.section_title,
            requested_types=requested_types,
            candidate_count=candidate_count,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )
        thresholded = [c for c in ordered if c.hybrid_score >= minimum_score]
        results = balance_candidates(
            thresholded,
            top_k=top_k,
            requested_types=requested_types,
            min_text=self.settings.hybrid_min_text_results,
            min_table=self.settings.hybrid_min_table_results,
            enabled=self.settings.hybrid_enable_result_balancing,
        )

        both_source = sum(1 for c in ordered if c.has_semantic and c.has_keyword)
        logger.info(
            "hybrid search completed",
            extra={
                "document_id": str(request.document_id),
                "query_length": len(query),
                "merged_candidate_count": len(ordered),
                "both_source_match_count": both_source,
                "text_result_count": sum(1 for c in results if c.result_type == TEXT_CHUNK),
                "table_result_count": sum(1 for c in results if c.result_type == TABLE_SUMMARY),
                "semantic_weight": semantic_weight,
                "keyword_weight": keyword_weight,
                "candidate_multiplier": self.settings.hybrid_candidate_multiplier,
                "search_duration_ms": round((perf_counter() - started) * 1000, 2),
            },
        )
        return HybridSearchOutcome(
            results=results,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

    async def retrieve_candidates(
        self,
        *,
        query: str,
        document_id: UUID,
        page_number: int | None,
        section_title: str | None,
        requested_types: set[str],
        candidate_count: int,
        semantic_weight: float,
        keyword_weight: float,
    ) -> list[HybridCandidate]:
        """Return oversampled, fused, ordered candidates for re-ranking.

        Applies the same document/embedding readiness checks as :meth:`search`
        but skips the minimum-score threshold, balancing, and final ``top_k``
        truncation so a downstream re-ranker can score the full candidate set.
        Weights are used as given; the caller normalizes them.
        """
        await self._require_ready(document_id)
        return await self._retrieve_and_fuse(
            query=query,
            document_id=document_id,
            page_number=page_number,
            section_title=section_title,
            requested_types=requested_types,
            candidate_count=candidate_count,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

    async def _retrieve_and_fuse(
        self,
        *,
        query: str,
        document_id: UUID,
        page_number: int | None,
        section_title: str | None,
        requested_types: set[str],
        candidate_count: int,
        semantic_weight: float,
        keyword_weight: float,
    ) -> list[HybridCandidate]:
        # Sequential retrieval (shared AsyncSession must not run concurrently).
        semantic_hits = await self.semantic.search_documents(
            SearchQuery(
                query=query,
                document_id=document_id,
                content_type=(next(iter(requested_types)) if len(requested_types) == 1 else None),
                page_number=page_number,
                section_title=section_title,
            ),
            candidate_limit=candidate_count,
        )
        keyword_results = await self.keyword.search(
            KeywordSearchQuery(
                query=query,
                document_id=document_id,
                page_number=page_number,
                section_title=section_title,
                result_types=sorted(requested_types),
                minimum_score=0.0,
            ),
            candidate_limit=candidate_count,
        )

        semantic_components = [
            self._from_semantic(hit) for hit in semantic_hits if hit.result_type in requested_types
        ]
        keyword_components = [
            self._from_keyword(result)
            for result in keyword_results
            if result.result_type in requested_types
        ]

        candidates = fuse(
            semantic_components,
            keyword_components,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            normalization_mode=self.settings.hybrid_score_normalization,
            both_match_bonus=self.settings.hybrid_both_match_bonus,
        )
        return order_candidates(candidates)

    def _resolve_weights(
        self, semantic_override: float | None, keyword_override: float | None
    ) -> tuple[float, float]:
        """Return effective ``(semantic, keyword)`` weights normalized to sum 1.0."""
        if semantic_override is None and keyword_override is None:
            return self.settings.effective_hybrid_weights
        semantic = (
            semantic_override
            if semantic_override is not None
            else self.settings.hybrid_semantic_weight
        )
        keyword = (
            keyword_override
            if keyword_override is not None
            else self.settings.hybrid_keyword_weight
        )
        if semantic < 0 or keyword < 0 or semantic + keyword <= 0:
            raise AppException(
                code="INVALID_SEARCH_FILTER",
                message="hybrid weight overrides must be non-negative and sum to more than 0.",
                status_code=400,
            )
        total = semantic + keyword
        return (semantic / total, keyword / total)

    def _validate_query(self, raw: str) -> str:
        query = raw.strip()
        if not query:
            raise AppException(
                code="HYBRID_SEARCH_QUERY_EMPTY",
                message="Search query must not be empty.",
                status_code=400,
            )
        if len(query) > self.settings.hybrid_search_max_query_length:
            raise AppException(
                code="HYBRID_SEARCH_QUERY_TOO_LONG",
                message=(
                    "Search query exceeds the maximum length of "
                    f"{self.settings.hybrid_search_max_query_length} characters."
                ),
                status_code=400,
            )
        return query

    @staticmethod
    def _validate_result_types(result_types: list[str] | None) -> set[str]:
        if not result_types:
            return set(_VALID_RESULT_TYPES)
        invalid = [value for value in result_types if value not in _VALID_RESULT_TYPES]
        if invalid:
            raise AppException(
                code="INVALID_SEARCH_FILTER",
                message=f"Unsupported result type(s): {', '.join(sorted(invalid))}.",
                status_code=400,
            )
        return set(result_types)

    @staticmethod
    def _validate_minimum_score(minimum_score: float) -> float:
        if not 0.0 <= minimum_score <= 1.0:
            raise AppException(
                code="INVALID_SEARCH_FILTER",
                message="minimum_score must be between 0 and 1.",
                status_code=400,
            )
        return minimum_score

    def _resolve_limit(self, top_k: int | None) -> int:
        if top_k is None:
            return self.settings.hybrid_search_default_limit
        if top_k < 1:
            raise AppException(
                code="INVALID_SEARCH_FILTER",
                message="top_k must be a positive integer.",
                status_code=400,
            )
        return min(top_k, self.settings.hybrid_search_max_limit)

    async def _require_ready(self, document_id: UUID) -> None:
        document = await self.documents.get_by_id(document_id)
        if document is None:
            raise AppException(
                code="DOCUMENT_NOT_FOUND",
                message="The requested document was not found.",
                status_code=404,
            )
        if document.embedding_status != EmbeddingStatus.COMPLETED:
            # Hybrid search must not silently degrade to keyword-only.
            raise AppException(
                code="EMBEDDINGS_NOT_GENERATED",
                message="Embeddings have not been generated for this document.",
                status_code=409,
            )

    @staticmethod
    def _from_semantic(hit: SearchHit) -> ComponentHit:
        return ComponentHit(
            result_type=hit.result_type,
            source_id=hit.id,
            document_id=hit.document_id,
            page_id=hit.page_id,
            page_number=hit.page_number,
            paragraph_id=hit.paragraph_id,
            table_id=hit.table_id,
            section_title=hit.section_title,
            title=None,
            content=hit.content,
            raw_score=hit.score,
        )

    @staticmethod
    def _from_keyword(result: KeywordSearchResult) -> ComponentHit:
        return ComponentHit(
            result_type=result.result_type,
            source_id=result.source_id,
            document_id=result.document_id,
            page_id=result.page_id,
            page_number=result.page_number,
            paragraph_id=result.paragraph_id,
            table_id=result.table_id,
            section_title=result.section_title,
            title=result.title,
            content=result.content,
            raw_score=result.score,
            matched_terms=list(result.matched_terms),
            match_type=result.match_type,
        )
