"""Pydantic schemas for semantic-search endpoints."""

from uuid import UUID

from pydantic import BaseModel, Field

from app.repositories.search_repository import SearchHit


class SearchRequest(BaseModel):
    """A semantic-search request over embedded document content."""

    query: str = Field(min_length=1, description="Natural-language search query.")
    document_id: UUID | None = Field(
        default=None, description="Restrict search to a single document."
    )
    content_type: str | None = Field(
        default=None,
        description="Restrict search to 'text_chunk' or 'table_summary' results.",
    )
    page_number: int | None = Field(
        default=None, ge=1, description="Restrict search to a specific page number."
    )
    section_title: str | None = Field(
        default=None, description="Restrict search to a specific section title."
    )
    top_k: int | None = Field(
        default=None, ge=1, description="Maximum number of results to return."
    )


class SearchResultItem(BaseModel):
    """A single ranked semantic-search result with provenance."""

    result_type: str
    id: UUID
    document_id: UUID
    page_number: int | None
    section_title: str | None
    score: float
    content: str
    page_id: UUID | None = None
    paragraph_id: UUID | None = None
    table_id: UUID | None = None

    @classmethod
    def from_hit(cls, hit: SearchHit) -> "SearchResultItem":
        """Build a response item from a repository search hit."""
        return cls(
            result_type=hit.result_type,
            id=hit.id,
            document_id=hit.document_id,
            page_number=hit.page_number,
            section_title=hit.section_title,
            score=hit.score,
            content=hit.content,
            page_id=hit.page_id,
            paragraph_id=hit.paragraph_id,
            table_id=hit.table_id,
        )


class SearchResponse(BaseModel):
    """A ranked set of semantic-search results for a query."""

    query: str
    count: int
    results: list[SearchResultItem]

    @classmethod
    def create(cls, query: str, hits: list[SearchHit]) -> "SearchResponse":
        """Build a search response from repository hits."""
        items = [SearchResultItem.from_hit(hit) for hit in hits]
        return cls(query=query, count=len(items), results=items)
