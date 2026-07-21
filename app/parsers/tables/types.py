"""Typed data structures for the table-extraction pipeline.

These dataclasses are the interchange format between detection, extraction,
normalization, validation, and the persistence layer. They contain no database
or framework dependencies so the pipeline stays pure and testable.
"""

from dataclasses import dataclass, field

# (x0, y0, x1, y1) in PDF coordinate units.
BBox = tuple[float, float, float, float]

# A raw cell may be missing (None) before normalization.
RawRow = list[str | None]


@dataclass(frozen=True)
class TableConfig:
    """Tunable thresholds for table extraction (sourced from settings)."""

    min_rows: int = 2
    min_columns: int = 2
    min_confidence: float = 0.35
    enable_camelot: bool = True
    try_lattice: bool = True
    try_stream: bool = True
    max_tables_per_page: int = 20
    max_rows: int = 500
    max_columns: int = 50
    continuation_header_similarity: float = 0.80
    duplicate_bbox_tolerance: float = 5.0


@dataclass
class PageContext:
    """Minimal per-page metadata needed for detection and association."""

    page_number: int
    width: float
    height: float
    blocks: list[dict] = field(default_factory=list)


@dataclass
class RawTable:
    """A table as returned by an extraction engine, before normalization."""

    rows: list[RawRow]
    bbox: BBox
    extraction_method: str
    engine_score: float
    has_ruling_lines: bool = False


@dataclass
class TableCandidate:
    """A detected candidate table region with supporting signals."""

    page_number: int
    bbox: BBox
    confidence: float
    detection_method: str
    supporting_signals: list[str] = field(default_factory=list)


@dataclass
class NormalizedTable:
    """A cleaned table with separated header rows and body rows."""

    header_rows: list[list[str]]
    flattened_headers: list[str]
    rows: list[list[str]]
    row_count: int
    column_count: int
    units: str | None
    currency: str | None
    bbox: BBox
    extraction_method: str
    engine_score: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExtractedTable:
    """A fully processed table ready for persistence."""

    page_number: int
    section_title: str | None
    table_index: int
    table_title: str | None
    header_rows: list[list[str]]
    flattened_headers: list[str]
    rows: list[list[str]]
    markdown_content: str
    raw_text: str
    bbox: BBox
    extraction_method: str
    extraction_confidence: float
    warnings: list[str]
    row_count: int
    column_count: int
    units: str | None
    currency: str | None
    fingerprint: str
    is_continuation: bool = False
    # Index into the result's ``tables`` list identifying the continuation
    # parent, resolved to a database id by the service after insertion.
    continuation_parent_index: int | None = None


@dataclass
class TableExtractionResult:
    """Aggregate result of extracting tables from a whole document."""

    tables: list[ExtractedTable] = field(default_factory=list)
    pages_scanned: int = 0
    candidate_count: int = 0
    duplicate_count: int = 0
    fallback_count: int = 0
    methods_used: list[str] = field(default_factory=list)
