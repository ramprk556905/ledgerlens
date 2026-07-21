"""Pydantic schemas for the keyword (lexical full-text) search endpoint."""

from uuid import UUID

from pydantic import BaseModel, Field

from app.services.keyword_search_service import KeywordSearchResult


class KeywordSearchRequest(BaseModel):
    """A keyword-search request over document text chunks and table summaries."""

    query: str = Field(min_length=1, description="Keyword search query.")
    document_id: UUID | None = Field(
        default=None, description="Restrict search to a single document."
    )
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
    minimum_score: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Drop results scoring below this threshold."
    )
    top_k: int | None = Field(
        default=None, ge=1, description="Maximum number of results to return."
    )


class KeywordSearchResultItem(BaseModel):
    """A single ranked keyword-search result with provenance and match detail."""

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
    score: float
    matched_terms: list[str]
    match_type: str

    @classmethod
    def from_result(cls, result: KeywordSearchResult) -> "KeywordSearchResultItem":
        """Build a response item from a service keyword-search result."""
        return cls(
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
            matched_terms=result.matched_terms,
            match_type=result.match_type,
        )


class KeywordSearchResponse(BaseModel):
    """A ranked set of keyword-search results for a query."""

    query: str
    search_type: str = "keyword"
    count: int
    results: list[KeywordSearchResultItem]

    @classmethod
    def create(cls, query: str, results: list[KeywordSearchResult]) -> "KeywordSearchResponse":
        """Build a keyword-search response from service results."""
        items = [KeywordSearchResultItem.from_result(result) for result in results]
        return cls(query=query, count=len(items), results=items)
