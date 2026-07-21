"""Business logic for keyword (lexical full-text) search.

Validates and normalizes a keyword query, verifies structural filters, delegates
matching and lexical base scoring to :class:`KeywordSearchRepository`, then
applies configurable ranking bonuses, de-duplication, minimum-score filtering,
and deterministic ordering.

This service performs pure lexical search only. It never embeds the query, calls
an embedding provider, or invokes semantic search, and it never combines a
lexical score with a semantic score — score fusion is deferred to a later phase.
Keyword search requires only that a scoped document exists; it does not require
embeddings to have been generated.
"""

from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.repositories.document_repository import DocumentRepository
from app.repositories.keyword_search_repository import (
    KeywordHit,
    KeywordSearchFilters,
    KeywordSearchRepository,
)
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.keyword_query import (
    ParsedQuery,
    normalize_query,
    numeric_cores_in_text,
    parse_query,
    tokenize,
    years_in_text,
)

logger = get_logger(__name__)

_VALID_RESULT_TYPES = {TEXT_CHUNK, TABLE_SUMMARY}

# Lower value = higher priority when two results share the same score.
_MATCH_PRIORITY = {
    "phrase": 0,
    "exact": 1,
    "mixed": 2,
    "year": 3,
    "numeric": 4,
    "full_text": 5,
}


@dataclass
class KeywordSearchQuery:
    """A keyword-search request prior to validation and normalization."""

    query: str
    document_id: UUID | None = None
    page_number: int | None = None
    section_title: str | None = None
    result_types: list[str] | None = None
    top_k: int | None = None
    minimum_score: float | None = None


@dataclass(frozen=True)
class KeywordSearchResult:
    """A single ranked keyword-search result with provenance and match detail."""

    result_type: str
    source_id: UUID
    document_id: UUID
    page_id: UUID | None
    page_number: int | None
    paragraph_id: UUID | None
    table_id: UUID | None
    section_title: str | None
    title: str | None
    content: str
    score: float
    matched_terms: list[str] = field(default_factory=list)
    match_type: str = "full_text"


def _dedup_preserve_order(items: list[str]) -> list[str]:
    """Return ``items`` with duplicates removed, preserving first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


class KeywordSearchService:
    """Coordinates keyword-query validation, matching, and lexical ranking."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.documents = DocumentRepository(session)
        self.repo = KeywordSearchRepository(session)

    async def search(
        self, request: KeywordSearchQuery, *, candidate_limit: int | None = None
    ) -> list[KeywordSearchResult]:
        """Return ranked keyword-search results for a query.

        When ``candidate_limit`` is provided (used by hybrid search for
        oversampling) it is used directly as the result limit, bypassing the
        public ``top_k``/``keyword_search_max_limit`` clamp. The standalone
        endpoint never passes it, so its behavior is unchanged.

        Raises:
            AppException: ``KEYWORD_SEARCH_QUERY_EMPTY`` (400),
                ``KEYWORD_SEARCH_QUERY_TOO_LONG`` (400),
                ``INVALID_SEARCH_FILTER`` (400), or ``DOCUMENT_NOT_FOUND`` (404).
        """
        parsed = self._validate_and_parse(request)
        result_types = self._validate_result_types(request.result_types)
        minimum_score = self._validate_minimum_score(request.minimum_score)

        if request.document_id is not None:
            document = await self.documents.get_by_id(request.document_id)
            if document is None:
                raise AppException(
                    code="DOCUMENT_NOT_FOUND",
                    message="Document not found.",
                    status_code=404,
                )

        limit = (
            max(1, candidate_limit)
            if candidate_limit is not None
            else self._resolve_limit(request.top_k)
        )
        filters = KeywordSearchFilters(
            document_id=request.document_id,
            page_number=request.page_number,
            section_title=request.section_title,
            result_types=frozenset(result_types),
        )

        hits = await self.repo.search(
            parsed,
            filters=filters,
            language=self.settings.keyword_search_language,
            limit=limit,
        )

        results = self._rank(parsed, hits, minimum_score=minimum_score)
        results = results[:limit]

        logger.info(
            "keyword search completed",
            extra={
                "query_length": len(parsed.normalized),
                "document_scoped": request.document_id is not None,
                "result_count": len(results),
            },
        )
        return results

    def _validate_and_parse(self, request: KeywordSearchQuery) -> ParsedQuery:
        normalized = normalize_query(request.query)
        if not normalized:
            raise AppException(
                code="KEYWORD_SEARCH_QUERY_EMPTY",
                message="Search query must not be empty.",
                status_code=400,
            )
        if len(normalized) > self.settings.keyword_search_max_query_length:
            raise AppException(
                code="KEYWORD_SEARCH_QUERY_TOO_LONG",
                message=(
                    "Search query exceeds the maximum length of "
                    f"{self.settings.keyword_search_max_query_length} characters."
                ),
                status_code=400,
            )
        return parse_query(normalized)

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
    def _validate_minimum_score(minimum_score: float | None) -> float:
        if minimum_score is None:
            return 0.0
        if not 0.0 <= minimum_score <= 1.0:
            raise AppException(
                code="INVALID_SEARCH_FILTER",
                message="minimum_score must be between 0 and 1.",
                status_code=400,
            )
        return minimum_score

    def _resolve_limit(self, top_k: int | None) -> int:
        if top_k is None:
            return self.settings.keyword_search_default_limit
        return min(top_k, self.settings.keyword_search_max_limit)

    def _rank(
        self,
        parsed: ParsedQuery,
        hits: list[KeywordHit],
        *,
        minimum_score: float,
    ) -> list[KeywordSearchResult]:
        by_key: dict[tuple[str, UUID], KeywordSearchResult] = {}
        for hit in hits:
            result = self._score_hit(parsed, hit)
            if result.score < minimum_score:
                continue
            key = (result.result_type, result.source_id)
            existing = by_key.get(key)
            if existing is None or result.score > existing.score:
                if existing is not None:
                    merged_terms = _dedup_preserve_order(
                        [*existing.matched_terms, *result.matched_terms]
                    )
                    result = self._replace_terms(result, merged_terms)
                by_key[key] = result

        results = list(by_key.values())
        results.sort(
            key=lambda item: (
                -item.score,
                _MATCH_PRIORITY.get(item.match_type, 99),
                item.page_number if item.page_number is not None else 1_000_000,
                str(item.source_id),
            )
        )
        return results

    def _score_hit(self, parsed: ParsedQuery, hit: KeywordHit) -> KeywordSearchResult:
        searchable_lower = hit.searchable_text.lower()
        text_tokens = set(tokenize(hit.searchable_text))
        title_section = f"{hit.title or ''} {hit.section_title or ''}"
        title_section_lower = title_section.lower()
        title_tokens = set(tokenize(title_section))

        phrase_matched = [phrase for phrase in parsed.phrases if phrase in searchable_lower]
        matched_tokens = [token for token in parsed.tokens if token in text_tokens]
        all_tokens_matched = bool(parsed.tokens) and len(matched_tokens) == len(parsed.tokens)

        text_years = years_in_text(hit.searchable_text)
        matched_years = [year for year in parsed.years if year in text_years]

        text_cores = numeric_cores_in_text(hit.searchable_text)
        matched_cores = [core for core in parsed.numeric_cores if core in text_cores]

        title_matched = any(token in title_tokens for token in parsed.tokens) or any(
            phrase in title_section_lower for phrase in parsed.phrases
        )

        score = hit.base_score
        categories: list[str] = []
        if phrase_matched:
            score += self.settings.keyword_search_phrase_match_bonus
            categories.append("phrase")
        if all_tokens_matched:
            score += self.settings.keyword_search_exact_match_bonus
            categories.append("exact")
        if matched_years:
            score += self.settings.keyword_search_year_match_bonus
            categories.append("year")
        if matched_cores:
            score += self.settings.keyword_search_numeric_match_bonus
            categories.append("numeric")
        if title_matched:
            score += self.settings.keyword_search_title_match_bonus

        score = min(1.0, max(0.0, score))

        matched_terms = _dedup_preserve_order(
            [*phrase_matched, *matched_tokens, *matched_years, *matched_cores]
        )

        if len(categories) > 1:
            match_type = "mixed"
        elif len(categories) == 1:
            match_type = categories[0]
        else:
            match_type = "full_text"

        return KeywordSearchResult(
            result_type=hit.result_type,
            source_id=hit.source_id,
            document_id=hit.document_id,
            page_id=hit.page_id,
            page_number=hit.page_number,
            paragraph_id=hit.paragraph_id,
            table_id=hit.table_id,
            section_title=hit.section_title,
            title=hit.title,
            content=hit.content,
            score=score,
            matched_terms=matched_terms,
            match_type=match_type,
        )

    @staticmethod
    def _replace_terms(
        result: KeywordSearchResult, matched_terms: list[str]
    ) -> KeywordSearchResult:
        return KeywordSearchResult(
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
            score=result.score,
            matched_terms=matched_terms,
            match_type=result.match_type,
        )
