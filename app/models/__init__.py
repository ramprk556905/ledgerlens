"""ORM models package.

Importing this package ensures every model is registered on the shared
``Base.metadata`` so migrations and metadata-based table creation work.
"""

from app.models.document import (
    ChunkingStatus,
    Document,
    EmbeddingStatus,
    ProcessingStatus,
    TableExtractionStatus,
    TableSummaryStatus,
)
from app.models.page import Page
from app.models.paragraph import Paragraph
from app.models.table import Table
from app.models.table_summary import TableSummary
from app.models.text_chunk import TextChunk

__all__ = [
    "ChunkingStatus",
    "Document",
    "EmbeddingStatus",
    "Page",
    "Paragraph",
    "ProcessingStatus",
    "Table",
    "TableExtractionStatus",
    "TableSummary",
    "TableSummaryStatus",
    "TextChunk",
]
