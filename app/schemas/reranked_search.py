"""Pydantic schemas for the reranked-search endpoint."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.services.query_classifier import QueryClassification
from app.services.reranking_service import RankingSignals, RerankedCandidate


class RerankedSearchRequest(BaseModel):
    """A classified, re-ranked search request over one document."""

    document_id: UUID = Field(description="Document to search within.")
    query: str = Field(min_length=1, description="Search query.")
    top_k: int | None = Field(default=None, ge=1, description="Maximum results to return.")
    page_number: int | None = Field(
        default=None, ge=1, description="Restrict search to a specific page number."
    )
    section_title: str | None = Field(
        default=None, description="Restrict search to a specific section title."
    )
    result_types: list[str] | None = Field(
        default=None,
        description="Restrict to 'text_chunk' and/or 'table_summary' results.",
    )
    minimum_score: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Drop results scoring below this threshold."
    )


class QueryClassificationResponse(BaseModel):
    """The classification metadata returned alongside results."""

    query_type: str
    confidence: float
    detected_years: list[int]
    detected_numbers: list[str]
    financial_terms: list[str]
    requires_table: bool
    requires_calculation: bool
    matched_indicators: list[str]

    @classmethod
    def from_classification(
        cls, classification: QueryClassification
    ) -> "QueryClassificationResponse":
        """Build the response from an internal classification."""
        return cls(
            query_type=str(classification.query_type),
            confidence=classification.confidence,
            detected_years=list(classification.years),
            detected_numbers=list(classification.numbers),
            financial_terms=list(classification.financial_terms),
            requires_table=classification.requires_table,
            requires_calculation=classification.requires_calculation,
            matched_indicators=list(classification.matched_indicators),
        )


class RankingSignalsResponse(BaseModel):
    """Explainable per-result ranking contributions."""

    exact_year_match: float
    financial_term_match: float
    numeric_table_bonus: float
    section_match: float
    title_match: float
    result_type_bonus: float
    page_proximity: float

    @classmethod
    def from_signals(cls, signals: RankingSignals) -> "RankingSignalsResponse":
        """Build the response from internal ranking signals."""
        return cls(
            exact_year_match=signals.exact_year_match,
            financial_term_match=signals.financial_term_match,
            numeric_table_bonus=signals.numeric_table_bonus,
            section_match=signals.section_match,
            title_match=signals.title_match,
            result_type_bonus=signals.result_type_bonus,
            page_proximity=signals.page_proximity,
        )


class EffectiveWeightsResponse(BaseModel):
    """The query-type effective weights used for retrieval."""

    semantic: float
    keyword: float


class RerankedSearchResult(BaseModel):
    """A single re-ranked result with component, hybrid, and re-rank scores."""

    result_type: str
    source_id: UUID
    document_id: UUID
    page_id: UUID | None = None
    page_number: int | None = None
    paragraph_id: UUID | None = None
    table_id: UUID | None = None
    section_title: str | None = None
    title: str | None = None
    content: str
    semantic_score: float
    keyword_score: float
    hybrid_score: float
    rerank_score: float
    matched_terms: list[str]
    match_type: str | None = None
    ranking_signals: RankingSignalsResponse

    @classmethod
    def from_reranked(cls, reranked: RerankedCandidate) -> "RerankedSearchResult":
        """Build a response item from an internal re-ranked candidate."""
        candidate = reranked.candidate
        return cls(
            result_type=candidate.result_type,
            source_id=candidate.source_id,
            document_id=candidate.document_id,
            page_id=candidate.page_id,
            page_number=candidate.page_number,
            paragraph_id=candidate.paragraph_id,
            table_id=candidate.table_id,
            section_title=candidate.section_title,
            title=candidate.title,
            content=candidate.content,
            semantic_score=candidate.normalized_semantic_score,
            keyword_score=candidate.normalized_keyword_score,
            hybrid_score=candidate.hybrid_score,
            rerank_score=reranked.rerank_score,
            matched_terms=candidate.matched_terms,
            match_type=candidate.match_type,
            ranking_signals=RankingSignalsResponse.from_signals(reranked.ranking_signals),
        )


class RerankedSearchResponse(BaseModel):
    """A classified, re-ranked set of search results for a query."""

    query: str
    search_type: Literal["reranked"] = "reranked"
    query_classification: QueryClassificationResponse
    effective_weights: EffectiveWeightsResponse
    count: int
    results: list[RerankedSearchResult]

    @classmethod
    def create(
        cls,
        query: str,
        *,
        classification: QueryClassification,
        results: list[RerankedCandidate],
        semantic_weight: float,
        keyword_weight: float,
    ) -> "RerankedSearchResponse":
        """Build the full reranked-search response."""
        items = [RerankedSearchResult.from_reranked(result) for result in results]
        return cls(
            query=query,
            query_classification=QueryClassificationResponse.from_classification(classification),
            effective_weights=EffectiveWeightsResponse(
                semantic=semantic_weight, keyword=keyword_weight
            ),
            count=len(items),
            results=items,
        )
