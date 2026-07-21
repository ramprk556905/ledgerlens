"""Shared FastAPI dependencies.

Provides a single import location for dependency injection: application
settings, the async database session, and constructed service instances.
"""

from collections.abc import AsyncIterator

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database.session import get_session
from app.services.answer_client import build_answer_client
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_client import build_embedding_client
from app.services.embedding_service import EmbeddingService
from app.services.hybrid_search_service import HybridSearchService
from app.services.ingestion_service import DocumentProcessingService
from app.services.keyword_search_service import KeywordSearchService
from app.services.llm_client import build_llm_client
from app.services.query_classifier import RuleBasedQueryClassifier
from app.services.question_answering_service import QuestionAnsweringService
from app.services.reranked_search_service import RerankedSearchService
from app.services.reranking_service import ReRankingService
from app.services.semantic_search_service import SemanticSearchService
from app.services.table_extraction_service import TableExtractionService
from app.services.table_summary_service import TableSummaryService

__all__ = [
    "get_session",
    "get_settings",
    "Settings",
    "get_document_service",
    "get_processing_service",
    "get_chunking_service",
    "get_table_extraction_service",
    "get_table_summary_service",
    "get_embedding_service",
    "get_semantic_search_service",
    "get_keyword_search_service",
    "get_hybrid_search_service",
    "get_reranked_search_service",
    "get_question_answering_service",
]


async def get_document_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[DocumentService]:
    """Provide a :class:`DocumentService` bound to the request session."""
    yield DocumentService(session=session, settings=settings)


async def get_processing_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[DocumentProcessingService]:
    """Provide a :class:`DocumentProcessingService` bound to the request session."""
    yield DocumentProcessingService(session=session, settings=settings)


async def get_chunking_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[ChunkingService]:
    """Provide a :class:`ChunkingService` bound to the request session."""
    yield ChunkingService(session=session, settings=settings)


async def get_table_extraction_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[TableExtractionService]:
    """Provide a :class:`TableExtractionService` bound to the request session."""
    yield TableExtractionService(session=session, settings=settings)


async def get_table_summary_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[TableSummaryService]:
    """Provide a :class:`TableSummaryService` with an optional LLM client."""
    yield TableSummaryService(
        session=session,
        settings=settings,
        llm_client=build_llm_client(settings),
    )


async def get_embedding_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[EmbeddingService]:
    """Provide an :class:`EmbeddingService` with an optional embedding client."""
    yield EmbeddingService(
        session=session,
        settings=settings,
        embedding_client=build_embedding_client(settings),
    )


async def get_semantic_search_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[SemanticSearchService]:
    """Provide a :class:`SemanticSearchService` with an optional embedding client."""
    yield SemanticSearchService(
        session=session,
        settings=settings,
        embedding_client=build_embedding_client(settings),
    )


async def get_keyword_search_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[KeywordSearchService]:
    """Provide a :class:`KeywordSearchService` bound to the request session."""
    yield KeywordSearchService(session=session, settings=settings)


async def get_hybrid_search_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
    semantic_service: SemanticSearchService = Depends(get_semantic_search_service),
    keyword_service: KeywordSearchService = Depends(get_keyword_search_service),
) -> AsyncIterator[HybridSearchService]:
    """Provide a :class:`HybridSearchService` reusing the semantic and keyword services.

    All four dependencies resolve to the same request-scoped ``AsyncSession``, so
    the composed services share one session and run sequentially.
    """
    yield HybridSearchService(
        session=session,
        settings=settings,
        semantic_service=semantic_service,
        keyword_service=keyword_service,
    )


async def get_reranked_search_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
    hybrid_service: HybridSearchService = Depends(get_hybrid_search_service),
) -> AsyncIterator[RerankedSearchService]:
    """Provide a :class:`RerankedSearchService` reusing the hybrid search service.

    The rule-based classifier and re-ranker are lightweight, stateless, and need
    no external clients, so app startup never requires API credentials.
    """
    yield RerankedSearchService(
        session=session,
        settings=settings,
        hybrid_service=hybrid_service,
        classifier=RuleBasedQueryClassifier(),
        reranker=ReRankingService(settings),
    )


async def get_question_answering_service(
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
    reranked_service: RerankedSearchService = Depends(get_reranked_search_service),
) -> AsyncIterator[QuestionAnsweringService]:
    """Provide a :class:`QuestionAnsweringService` with an optional answer client.

    The answer provider is built lazily and may be ``None`` when no API key is
    configured, so app startup never requires answer-generation credentials; the
    endpoint returns ``ANSWER_PROVIDER_UNAVAILABLE`` when called in that state.
    """
    yield QuestionAnsweringService(
        session=session,
        settings=settings,
        reranked_service=reranked_service,
        answer_client=build_answer_client(settings),
    )
