"""Shared FastAPI dependencies.

Provides a single import location for dependency injection: application
settings, the async database session, and constructed service instances.
"""

from collections.abc import AsyncIterator

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database.session import get_session
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.ingestion_service import DocumentProcessingService
from app.services.llm_client import build_llm_client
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
