"""Document management endpoints.

Route handlers stay thin: they validate input, delegate to
:class:`~app.services.document_service.DocumentService`, and return typed
response schemas.
"""

from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, UploadFile, status

from app.dependencies import (
    get_chunking_service,
    get_document_service,
    get_embedding_service,
    get_processing_service,
    get_table_extraction_service,
    get_table_summary_service,
)
from app.models.document import ProcessingStatus
from app.models.table import Table
from app.models.table_summary import TableSummary
from app.models.text_chunk import TextChunk
from app.schemas.chunk import (
    ChunkGenerationResponse,
    ChunkResponse,
    PaginatedChunks,
)
from app.schemas.document import (
    DocumentResponse,
    DocumentUploadResponse,
    PaginatedDocuments,
)
from app.schemas.embedding import (
    EmbeddingGenerationResponse,
    EmbeddingStatusResponse,
)
from app.schemas.page import PageListResponse, PageResponse
from app.schemas.paragraph import ParagraphListResponse, ParagraphResponse
from app.schemas.processing import ProcessingResponse
from app.schemas.table import (
    BoundingBox,
    PaginatedTables,
    TableExtractionResponse,
    TableResponse,
)
from app.schemas.table_summary import (
    PaginatedTableSummaries,
    TableSummaryGenerationResponse,
    TableSummaryResponse,
)
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import DocumentProcessingService
from app.services.table_extraction_service import TableExtractionService
from app.services.table_summary_service import TableSummaryService

router = APIRouter(prefix="/documents", tags=["documents"])


def _to_chunk_response(chunk: TextChunk) -> ChunkResponse:
    """Build a :class:`ChunkResponse`, sourcing ``page_number`` from the page."""
    return ChunkResponse(
        id=chunk.id,
        document_id=chunk.document_id,
        page_id=chunk.page_id,
        page_number=chunk.page.page_number,
        paragraph_id=chunk.paragraph_id,
        section_title=chunk.section_title,
        chunk_index=chunk.chunk_index,
        chunk_text=chunk.chunk_text,
        search_text=chunk.search_text,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
        token_count=chunk.token_count,
        created_at=chunk.created_at,
    )


def _to_table_response(table: Table) -> TableResponse:
    """Build a :class:`TableResponse` from a persisted table."""
    headers = table.headers_json or {}
    bbox = table.bounding_box_json or {}
    return TableResponse(
        id=table.id,
        document_id=table.document_id,
        page_id=table.page_id,
        page_number=table.page.page_number,
        section_title=table.section_title,
        table_index=table.table_index,
        table_title=table.table_title,
        headers=headers.get("flattened_headers", []),
        header_rows=headers.get("header_rows", []),
        rows=table.rows_json or [],
        markdown_content=table.markdown_content,
        bounding_box=BoundingBox(
            x0=bbox.get("x0", 0.0),
            y0=bbox.get("y0", 0.0),
            x1=bbox.get("x1", 0.0),
            y1=bbox.get("y1", 0.0),
        ),
        extraction_method=table.extraction_method,
        extraction_confidence=table.extraction_confidence,
        warnings=table.extraction_warnings_json or [],
        row_count=table.row_count,
        column_count=table.column_count,
        units=table.units,
        currency=table.currency,
        is_continuation=table.is_continuation,
        continuation_of_table_id=table.continuation_of_table_id,
        created_at=table.created_at,
    )


def _to_summary_response(summary: TableSummary) -> TableSummaryResponse:
    """Build a :class:`TableSummaryResponse` from a persisted summary."""
    return TableSummaryResponse(
        id=summary.id,
        document_id=summary.document_id,
        table_id=summary.table_id,
        summary_text=summary.summary_text,
        search_text=summary.search_text,
        source_model=summary.source_model,
        is_validated=summary.is_validated,
        validation_warnings=summary.validation_warnings_json or [],
        created_at=summary.created_at,
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    service: DocumentService = Depends(get_document_service),
) -> DocumentUploadResponse:
    """Upload and validate a PDF document."""
    document = await service.upload_document(file)
    return DocumentUploadResponse.model_validate(document)


@router.get("", response_model=PaginatedDocuments)
async def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status: ProcessingStatus | None = Query(None),
    filename: str | None = Query(None, max_length=512),
    service: DocumentService = Depends(get_document_service),
) -> PaginatedDocuments:
    """List documents with pagination, status filtering, and filename search."""
    items, total = await service.list_documents(
        page=page,
        page_size=page_size,
        status=status,
        filename=filename,
    )
    return PaginatedDocuments.create(
        items=[DocumentResponse.model_validate(item) for item in items],
        page=page,
        page_size=page_size,
        total=total,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: UUID,
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Return full details for a single document."""
    document = await service.get_document(document_id)
    return DocumentResponse.model_validate(document)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: UUID,
    service: DocumentService = Depends(get_document_service),
) -> None:
    """Delete a document, its derived data, and its stored file."""
    await service.delete_document(document_id)


@router.post("/{document_id}/process", response_model=ProcessingResponse)
async def process_document(
    document_id: UUID,
    service: DocumentProcessingService = Depends(get_processing_service),
) -> ProcessingResponse:
    """Parse and analyze a document, persisting its pages and paragraphs."""
    document, paragraph_count = await service.process_document(document_id)
    return ProcessingResponse(
        document_id=document.id,
        processing_status=document.processing_status,
        total_pages=document.total_pages,
        paragraph_count=paragraph_count,
        message="Document processed successfully.",
    )


@router.get("/{document_id}/pages", response_model=PageListResponse)
async def list_pages(
    document_id: UUID,
    service: DocumentProcessingService = Depends(get_processing_service),
) -> PageListResponse:
    """List the extracted pages of a document."""
    document, pages = await service.list_pages(document_id)
    return PageListResponse(
        document_id=document.id,
        total_pages=len(pages),
        items=[PageResponse.model_validate(page) for page in pages],
    )


@router.get("/{document_id}/pages/{page_number}", response_model=PageResponse)
async def get_page(
    document_id: UUID,
    page_number: int,
    service: DocumentProcessingService = Depends(get_processing_service),
) -> PageResponse:
    """Return a single extracted page of a document."""
    page = await service.get_page(document_id, page_number)
    return PageResponse.model_validate(page)


@router.get("/{document_id}/paragraphs", response_model=ParagraphListResponse)
async def list_paragraphs(
    document_id: UUID,
    service: DocumentProcessingService = Depends(get_processing_service),
) -> ParagraphListResponse:
    """List the narrative paragraphs extracted from a document."""
    document, paragraphs = await service.list_paragraphs(document_id)
    return ParagraphListResponse(
        document_id=document.id,
        total_paragraphs=len(paragraphs),
        items=[ParagraphResponse.model_validate(p) for p in paragraphs],
    )


@router.post("/{document_id}/chunks/generate", response_model=ChunkGenerationResponse)
async def generate_chunks(
    document_id: UUID,
    service: ChunkingService = Depends(get_chunking_service),
) -> ChunkGenerationResponse:
    """Generate paragraph-aware chunks for a processed document."""
    document, paragraph_count, chunk_count = await service.chunk_document(document_id)
    return ChunkGenerationResponse(
        document_id=document.id,
        paragraph_count=paragraph_count,
        chunk_count=chunk_count,
        chunking_status=document.chunking_status,
        target_tokens=service.settings.chunk_target_tokens,
        overlap_tokens=service.settings.chunk_overlap_tokens,
        message="Chunks generated successfully.",
    )


@router.get("/{document_id}/chunks", response_model=PaginatedChunks)
async def list_chunks(
    document_id: UUID,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    page_number: int | None = Query(None, ge=1),
    paragraph_id: UUID | None = Query(None),
    section_title: str | None = Query(None, max_length=512),
    service: ChunkingService = Depends(get_chunking_service),
) -> PaginatedChunks:
    """List a document's chunks with pagination and optional filters."""
    items, total = await service.list_chunks(
        document_id,
        page=page,
        page_size=page_size,
        page_number=page_number,
        paragraph_id=paragraph_id,
        section_title=section_title,
    )
    return PaginatedChunks.create(
        items=[_to_chunk_response(chunk) for chunk in items],
        page=page,
        page_size=page_size,
        total=total,
    )


@router.get("/{document_id}/chunks/{chunk_id}", response_model=ChunkResponse)
async def get_chunk(
    document_id: UUID,
    chunk_id: UUID,
    service: ChunkingService = Depends(get_chunking_service),
) -> ChunkResponse:
    """Return a single chunk that belongs to a document."""
    chunk = await service.get_chunk(document_id, chunk_id)
    return _to_chunk_response(chunk)


@router.post(
    "/{document_id}/tables/extract",
    response_model=TableExtractionResponse,
)
async def extract_tables(
    document_id: UUID,
    service: TableExtractionService = Depends(get_table_extraction_service),
) -> TableExtractionResponse:
    """Extract structured tables from a processed document.

    Re-extraction is allowed for completed or previously failed documents; a
    document currently extracting is rejected. Documents with no detected
    tables succeed with ``table_count == 0``.
    """
    document, stats = await service.extract_tables(document_id)
    message = (
        "Table extraction completed."
        if stats.table_count
        else "Table extraction completed; no tables were detected."
    )
    return TableExtractionResponse(
        document_id=document.id,
        table_extraction_status=document.table_extraction_status,
        table_count=stats.table_count,
        pages_scanned=stats.pages_scanned,
        methods_used=stats.methods_used,
        message=message,
    )


@router.get("/{document_id}/tables", response_model=PaginatedTables)
async def list_tables(
    document_id: UUID,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    page_number: int | None = Query(default=None, ge=1),
    section_title: str | None = Query(default=None),
    extraction_method: str | None = Query(default=None),
    min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
    service: TableExtractionService = Depends(get_table_extraction_service),
) -> PaginatedTables:
    """Return a paginated list of tables extracted from a document."""
    items, total = await service.list_tables(
        document_id,
        page=page,
        page_size=page_size,
        page_number=page_number,
        section_title=section_title,
        extraction_method=extraction_method,
        min_confidence=min_confidence,
    )
    return PaginatedTables.create(
        items=[_to_table_response(table) for table in items],
        page=page,
        page_size=page_size,
        total=total,
    )


@router.post(
    "/{document_id}/tables/summaries/generate",
    response_model=TableSummaryGenerationResponse,
)
async def generate_table_summaries(
    document_id: UUID,
    service: TableSummaryService = Depends(get_table_summary_service),
) -> TableSummaryGenerationResponse:
    """Generate searchable summaries for every table in a document.

    Requires that tables have already been extracted. Existing summaries are
    replaced. Documents with no tables succeed with ``summary_count == 0``.
    """
    document, stats = await service.generate_summaries(document_id)
    message = (
        "Table summaries generated."
        if stats.summary_count
        else "Table summarization completed; the document has no tables."
    )
    return TableSummaryGenerationResponse(
        document_id=document.id,
        table_summary_status=document.table_summary_status,
        table_count=stats.table_count,
        summary_count=stats.summary_count,
        validated_count=stats.validated_count,
        fallback_count=stats.fallback_count,
        source_model=stats.source_model,
        message=message,
    )


@router.get("/{document_id}/tables/summaries", response_model=PaginatedTableSummaries)
async def list_table_summaries(
    document_id: UUID,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    service: TableSummaryService = Depends(get_table_summary_service),
) -> PaginatedTableSummaries:
    """Return a paginated list of table summaries for a document."""
    items, total = await service.list_summaries(
        document_id,
        page=page,
        page_size=page_size,
    )
    return PaginatedTableSummaries.create(
        items=[_to_summary_response(summary) for summary in items],
        page=page,
        page_size=page_size,
        total=total,
    )


@router.get("/{document_id}/tables/{table_id}", response_model=TableResponse)
async def get_table(
    document_id: UUID,
    table_id: UUID,
    service: TableExtractionService = Depends(get_table_extraction_service),
) -> TableResponse:
    """Return a single table that belongs to a document."""
    table = await service.get_table(document_id, table_id)
    return _to_table_response(table)


@router.get(
    "/{document_id}/tables/{table_id}/summary",
    response_model=TableSummaryResponse,
)
async def get_table_summary(
    document_id: UUID,
    table_id: UUID,
    service: TableSummaryService = Depends(get_table_summary_service),
) -> TableSummaryResponse:
    """Return the summary for a single table in a document."""
    summary = await service.get_summary(document_id, table_id)
    return _to_summary_response(summary)


@router.post(
    "/{document_id}/embeddings/generate",
    response_model=EmbeddingGenerationResponse,
)
async def generate_embeddings(
    document_id: UUID,
    service: EmbeddingService = Depends(get_embedding_service),
) -> EmbeddingGenerationResponse:
    """Generate embeddings for a document's text chunks and table summaries.

    Requires that chunking and table summarization have completed. Existing
    embeddings are replaced atomically. Documents with no chunks or summaries
    succeed with ``embedding_count == 0``.
    """
    document, stats = await service.generate_embeddings(document_id)
    message = (
        "Embeddings generated."
        if stats.embedding_count
        else "Embedding generation completed; the document has no embeddable content."
    )
    return EmbeddingGenerationResponse(
        document_id=document.id,
        embedding_status=document.embedding_status,
        chunk_count=stats.chunk_count,
        summary_count=stats.summary_count,
        embedding_count=stats.embedding_count,
        model=stats.model,
        dimension=stats.dimension,
        message=message,
    )


@router.get(
    "/{document_id}/embeddings/status",
    response_model=EmbeddingStatusResponse,
)
async def get_embedding_status(
    document_id: UUID,
    service: EmbeddingService = Depends(get_embedding_service),
) -> EmbeddingStatusResponse:
    """Return the current embedding status of a document."""
    document = await service.get_status(document_id)
    return EmbeddingStatusResponse(
        document_id=document.id,
        embedding_status=document.embedding_status,
        embedding_count=document.embedding_count,
        embedding_model=document.embedding_model,
        embedding_dimension=document.embedding_dimension,
        embedding_error=document.embedding_error,
        embeddings_generated_at=document.embeddings_generated_at,
    )
