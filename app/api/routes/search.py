"""Search endpoints.

Exposes two independent search endpoints:

* ``POST /search`` performs vector similarity (semantic) search over a
  document's embedded text chunks and table summaries.
* ``POST /search/keyword`` performs lexical full-text (keyword) search over the
  same content without requiring embeddings.

The two endpoints are deliberately separate and never combine scores; hybrid
scoring is deferred to a later phase. Each handler stays thin: it maps the
request to a validated query, delegates to the relevant service, and returns
ranked results.
"""

from fastapi import APIRouter, Depends

from app.dependencies import get_keyword_search_service, get_semantic_search_service
from app.schemas.keyword_search import KeywordSearchRequest, KeywordSearchResponse
from app.schemas.search import SearchRequest, SearchResponse
from app.services.keyword_search_service import KeywordSearchQuery, KeywordSearchService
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


@router.post("/keyword", response_model=KeywordSearchResponse)
async def keyword_search(
    request: KeywordSearchRequest,
    service: KeywordSearchService = Depends(get_keyword_search_service),
) -> KeywordSearchResponse:
    """Return ranked keyword (lexical full-text) results for a query."""
    results = await service.search(
        KeywordSearchQuery(
            query=request.query,
            document_id=request.document_id,
            page_number=request.page_number,
            section_title=request.section_title,
            result_types=request.result_types,
            top_k=request.top_k,
            minimum_score=request.minimum_score,
        )
    )
    return KeywordSearchResponse.create(query=request.query, results=results)
