"""Shared factory for building documents with embeddable content in tests."""

from app.models.document import (
    ChunkingStatus,
    Document,
    ProcessingStatus,
    TableExtractionStatus,
    TableSummaryStatus,
)
from app.models.page import Page
from app.models.paragraph import Paragraph
from app.models.table import Table
from app.models.table_summary import TableSummary
from app.models.text_chunk import TextChunk


async def make_embeddable_document(
    session,
    *,
    chunk_texts: list[str],
    summary_texts: list[str],
    chunking: ChunkingStatus = ChunkingStatus.COMPLETED,
    summarizing: TableSummaryStatus = TableSummaryStatus.COMPLETED,
    unique: str = "0",
    section_title: str = "Financials",
    page_number: int = 1,
) -> Document:
    """Create a document with the given chunks and table summaries.

    ``unique`` keeps file hashes and table fingerprints distinct across
    documents created within a single test.
    """
    document = Document(
        original_filename="doc.pdf",
        stored_filename="doc.pdf",
        file_path="/tmp/doc.pdf",
        file_hash=f"hash-embed-{unique}",
        file_size=10,
        mime_type="application/pdf",
        processing_status=ProcessingStatus.COMPLETED,
        chunking_status=chunking,
        table_extraction_status=TableExtractionStatus.COMPLETED,
        table_summary_status=summarizing,
    )
    session.add(document)
    await session.flush()

    page = Page(
        document_id=document.id,
        page_number=page_number,
        width=600.0,
        height=800.0,
        raw_text="",
        cleaned_text="",
        text_blocks_json=[],
    )
    session.add(page)
    await session.flush()

    paragraph = Paragraph(
        document_id=document.id,
        page_id=page.id,
        section_title=section_title,
        paragraph_index=0,
        full_text=" ".join(chunk_texts) or "empty",
        token_count=1,
    )
    session.add(paragraph)
    await session.flush()

    for index, text in enumerate(chunk_texts):
        session.add(
            TextChunk(
                document_id=document.id,
                page_id=page.id,
                paragraph_id=paragraph.id,
                section_title=section_title,
                chunk_index=index,
                chunk_text=text,
                search_text=text,
                start_char=0,
                end_char=len(text),
                token_count=1,
            )
        )

    for index, text in enumerate(summary_texts):
        table = Table(
            document_id=document.id,
            page_id=page.id,
            source_page_number=page_number,
            section_title=section_title,
            table_index=index,
            table_title=f"Table {index}",
            headers_json={"header_rows": [["a"]], "flattened_headers": ["a"]},
            rows_json=[["1"]],
            markdown_content="| a |",
            raw_text="a",
            bounding_box_json={"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0},
            extraction_method="pdfplumber_lines",
            extraction_confidence=0.9,
            extraction_warnings_json=[],
            row_count=1,
            column_count=1,
            table_fingerprint=f"fp-{unique}-{index}",
            is_continuation=False,
        )
        session.add(table)
        await session.flush()
        session.add(
            TableSummary(
                document_id=document.id,
                table_id=table.id,
                summary_text=text,
                search_text=text,
                source_model="fallback_template",
                is_validated=True,
                validation_warnings_json=[],
            )
        )

    await session.commit()
    return document
