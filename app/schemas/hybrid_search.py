"""Pydantic schemas for the hybrid-search endpoint."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.services.hybrid_fusion import HybridCandidate


class HybridSearchRequest(BaseModel):
    """A hybrid-search request combining semantic and keyword retrieval."""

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


class HybridSearchResultItem(BaseModel):
    """A single fused hybrid-search result with component and hybrid scores."""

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
    matched_terms: list[str]
    match_type: str | None = None

    @classmethod
    def from_candidate(cls, candidate: HybridCandidate) -> "HybridSearchResultItem":
        """Build a response item, exposing normalized component scores."""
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
            matched_terms=candidate.matched_terms,
            match_type=candidate.match_type,
        )


class HybridSearchResponse(BaseModel):
    """A ranked set of hybrid-search results for a query."""

    query: str
    search_type: Literal["hybrid"] = "hybrid"
    semantic_weight: float
    keyword_weight: float
    count: int
    results: list[HybridSearchResultItem]

    @classmethod
    def create(
        cls,
        query: str,
        *,
        results: list[HybridCandidate],
        semantic_weight: float,
        keyword_weight: float,
    ) -> "HybridSearchResponse":
        """Build a hybrid-search response from fused candidates."""
        items = [HybridSearchResultItem.from_candidate(candidate) for candidate in results]
        return cls(
            query=query,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            count=len(items),
            results=items,
        )
