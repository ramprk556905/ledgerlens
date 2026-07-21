"""Semantic-search endpoint.

Exposes a single POST endpoint that performs vector similarity search over a
document's embedded text chunks and table summaries. The handler stays thin:
it maps the request to a validated query, delegates to
:class:`~app.services.semantic_search_service.SemanticSearchService`, and
returns ranked results.
"""

from fastapi import APIRouter, Depends

from app.dependencies import get_semantic_search_service
from app.schemas.search import SearchRequest, SearchResponse
from app.services.semantic_search_service import SearchQuery, SemanticSearchService

router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def semantic_search(
    request: SearchRequest,
    service: SemanticSearchService = Depends(get_semantic_search_service),
) -> SearchResponse:
    """Return ranked semantic-search results for a natural-language query."""
    hits = await service.search_documents(
        SearchQuery(
            query=request.query,
            document_id=request.document_id,
            content_type=request.content_type,
            page_number=request.page_number,
            section_title=request.section_title,
            top_k=request.top_k,
        )
    )
    return SearchResponse.create(query=request.query, hits=hits)
