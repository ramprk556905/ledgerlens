"""Search endpoints.

Exposes four independent search endpoints:

* ``POST /search`` performs vector similarity (semantic) search over a
  document's embedded text chunks and table summaries.
* ``POST /search/keyword`` performs lexical full-text (keyword) search over the
  same content without requiring embeddings.
* ``POST /search/hybrid`` combines semantic and keyword retrieval into a single
  fused, score-normalized, ranked result list.
* ``POST /search/reranked`` classifies the query, runs hybrid retrieval with
  query-type weights, and re-ranks candidates with deterministic signals.

The standalone endpoints are deliberately unchanged. Each handler stays thin: it
maps the request to a validated query, delegates to the relevant service, and
returns ranked results.
"""

from fastapi import APIRouter, Depends

from app.dependencies import (
    get_hybrid_search_service,
    get_keyword_search_service,
    get_reranked_search_service,
    get_semantic_search_service,
)
from app.schemas.hybrid_search import HybridSearchRequest, HybridSearchResponse
from app.schemas.keyword_search import KeywordSearchRequest, KeywordSearchResponse
from app.schemas.reranked_search import RerankedSearchRequest, RerankedSearchResponse
from app.schemas.search import SearchRequest, SearchResponse
from app.services.hybrid_search_service import HybridSearchQuery, HybridSearchService
from app.services.keyword_search_service import KeywordSearchQuery, KeywordSearchService
from app.services.reranked_search_service import RerankedSearchQuery, RerankedSearchService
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


@router.post("/hybrid", response_model=HybridSearchResponse)
async def hybrid_search(
    request: HybridSearchRequest,
    service: HybridSearchService = Depends(get_hybrid_search_service),
) -> HybridSearchResponse:
    """Return fused semantic + keyword results for a query."""
    outcome = await service.search(
        HybridSearchQuery(
            query=request.query,
            document_id=request.document_id,
            top_k=request.top_k,
            page_number=request.page_number,
            section_title=request.section_title,
            result_types=request.result_types,
            minimum_score=request.minimum_score,
        )
    )
    return HybridSearchResponse.create(
        query=request.query,
        results=outcome.results,
        semantic_weight=outcome.semantic_weight,
        keyword_weight=outcome.keyword_weight,
    )


@router.post("/reranked", response_model=RerankedSearchResponse)
async def reranked_search(
    request: RerankedSearchRequest,
    service: RerankedSearchService = Depends(get_reranked_search_service),
) -> RerankedSearchResponse:
    """Classify the query, retrieve hybrid candidates, and re-rank them."""
    outcome = await service.search(
        RerankedSearchQuery(
            query=request.query,
            document_id=request.document_id,
            top_k=request.top_k,
            page_number=request.page_number,
            section_title=request.section_title,
            result_types=request.result_types,
            minimum_score=request.minimum_score,
        )
    )
    return RerankedSearchResponse.create(
        query=request.query,
        classification=outcome.classification,
        results=outcome.results,
        semantic_weight=outcome.semantic_weight,
        keyword_weight=outcome.keyword_weight,
    )
