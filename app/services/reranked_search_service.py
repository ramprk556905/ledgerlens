"""Orchestration for classified, re-ranked search.

Ties together the deterministic pieces of Phase 10: it validates the request,
classifies the query, selects a retrieval profile, runs hybrid retrieval with
query-type effective weights (oversampling candidates), and re-ranks the
results. It reuses :class:`HybridSearchService` for retrieval and never queries
the database directly, calls an LLM, or generates embeddings.
"""

from dataclasses import dataclass
from time import perf_counter
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.hybrid_fusion import HybridCandidate
from app.services.hybrid_search_service import HybridSearchService
from app.services.keyword_query import normalize_query
from app.services.query_classifier import QueryClassification, QueryClassifier
from app.services.query_profiles import RetrievalProfile, effective_weights, get_profile
from app.services.reranking_service import RerankedCandidate, ReRankingService

logger = get_logger(__name__)

_VALID_RESULT_TYPES = {TEXT_CHUNK, TABLE_SUMMARY}


@dataclass
class RerankedSearchQuery:
    """A reranked-search request prior to validation."""

    query: str
    document_id: UUID
    top_k: int | None = None
    page_number: int | None = None
    section_title: str | None = None
    result_types: list[str] | None = None
    minimum_score: float = 0.0


@dataclass(frozen=True)
class RerankedSearchOutcome:
    """Classification, effective weights, and re-ranked results."""

    classification: QueryClassification
    results: list[RerankedCandidate]
    semantic_weight: float
    keyword_weight: float


class RerankedSearchService:
    """Classifies a query then retrieves and re-ranks candidates."""

    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        hybrid_service: HybridSearchService,
        classifier: QueryClassifier,
        reranker: ReRankingService,
    ) -> None:
        self.session = session
        self.settings = settings
        self.hybrid = hybrid_service
        self.classifier = classifier
        self.reranker = reranker

    async def search(self, request: RerankedSearchQuery) -> RerankedSearchOutcome:
        """Return the query classification and re-ranked results.

        Raises:
            AppException: ``RERANKED_SEARCH_QUERY_EMPTY`` (400),
                ``RERANKED_SEARCH_QUERY_TOO_LONG`` (400),
                ``INVALID_SEARCH_FILTER`` (400), ``DOCUMENT_NOT_FOUND`` (404),
                ``EMBEDDINGS_NOT_GENERATED`` (409),
                ``QUERY_CLASSIFICATION_FAILED`` (500), or ``RERANKING_FAILED``
                (500). Provider/embedding errors propagate unchanged.
        """
        started = perf_counter()
        query = self._validate_query(request.query)
        requested_types = self._validate_result_types(request.result_types)
        minimum_score = self._validate_minimum_score(request.minimum_score)
        top_k = self._resolve_limit(request.top_k)

        classification = self._classify(query)
        profile = get_profile(classification.query_type)
        semantic_weight, keyword_weight = effective_weights(profile)

        candidate_count = min(
            top_k * self.settings.rerank_candidate_multiplier,
            self.settings.rerank_max_candidates,
        )

        candidates = await self.hybrid.retrieve_candidates(
            query=query,
            document_id=request.document_id,
            page_number=request.page_number,
            section_title=request.section_title,
            requested_types=requested_types,
            candidate_count=candidate_count,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )
        rerank_started = perf_counter()
        results = self._rerank(
            classification,
            candidates,
            profile=profile,
            query_text=query,
            top_k=top_k,
            minimum_score=minimum_score,
        )

        now = perf_counter()
        logger.info(
            "reranked search completed",
            extra={
                "document_id": str(request.document_id),
                "query_length": len(query),
                "query_type": str(classification.query_type),
                "classification_confidence": classification.confidence,
                "candidate_count": len(candidates),
                "reranked_result_count": len(results),
                "text_result_count": sum(
                    1 for r in results if r.candidate.result_type == TEXT_CHUNK
                ),
                "table_result_count": sum(
                    1 for r in results if r.candidate.result_type == TABLE_SUMMARY
                ),
                "effective_semantic_weight": semantic_weight,
                "effective_keyword_weight": keyword_weight,
                "rerank_duration_ms": round((now - rerank_started) * 1000, 2),
                "total_search_duration_ms": round((now - started) * 1000, 2),
            },
        )
        return RerankedSearchOutcome(
            classification=classification,
            results=results,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

    def _classify(self, query: str) -> QueryClassification:
        try:
            return self.classifier.classify(query)
        except Exception as exc:  # noqa: BLE001 - boundary: never leak internals
            raise AppException(
                code="QUERY_CLASSIFICATION_FAILED",
                message="The query could not be classified.",
                status_code=500,
            ) from exc

    def _rerank(
        self,
        classification: QueryClassification,
        candidates: list[HybridCandidate],
        *,
        profile: RetrievalProfile,
        query_text: str,
        top_k: int,
        minimum_score: float,
    ) -> list[RerankedCandidate]:
        try:
            return self.reranker.rerank(
                classification,
                candidates,
                profile=profile,
                query_text=query_text,
                top_k=top_k,
                minimum_score=minimum_score,
            )
        except Exception as exc:  # noqa: BLE001 - boundary: never leak internals
            raise AppException(
                code="RERANKING_FAILED",
                message="The results could not be re-ranked.",
                status_code=500,
            ) from exc

    def _validate_query(self, raw: str) -> str:
        query = normalize_query(raw)
        if not query:
            raise AppException(
                code="RERANKED_SEARCH_QUERY_EMPTY",
                message="Search query must not be empty.",
                status_code=400,
            )
        if len(query) > self.settings.rerank_search_max_query_length:
            raise AppException(
                code="RERANKED_SEARCH_QUERY_TOO_LONG",
                message=(
                    "Search query exceeds the maximum length of "
                    f"{self.settings.rerank_search_max_query_length} characters."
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
            return self.settings.rerank_search_default_limit
        if top_k < 1:
            raise AppException(
                code="INVALID_SEARCH_FILTER",
                message="top_k must be a positive integer.",
                status_code=400,
            )
        return min(top_k, self.settings.rerank_search_max_limit)
