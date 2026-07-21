"""Table-extraction orchestration pipeline.

Given a PDF file path and stored Phase 3 page metadata, this module opens the
document once, extracts tables page-by-page using the layered pdfplumber
strategy (with an optional Camelot fallback), normalizes and validates each
table, associates titles and sections, removes duplicates by fingerprint,
assigns per-page indexes, and detects continuation relationships.

It is pure with respect to the database: it returns typed dataclasses that the
service maps onto ORM models.
"""

from pathlib import Path

import pdfplumber

from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.parsers.tables import camelot_extractor, pdfplumber_extractor
from app.parsers.tables.confidence import compute_confidence
from app.parsers.tables.continuation_detector import detect_continuations
from app.parsers.tables.detector import detect_candidates
from app.parsers.tables.fingerprint import build_fingerprint
from app.parsers.tables.header_detector import detect_headers
from app.parsers.tables.markdown_renderer import render_markdown, render_raw_text
from app.parsers.tables.normalizer import normalize_table
from app.parsers.tables.title_detector import detect_title
from app.parsers.tables.types import (
    BBox,
    ExtractedTable,
    NormalizedTable,
    PageContext,
    RawTable,
    TableConfig,
    TableExtractionResult,
)
from app.parsers.tables.validator import validate_table

logger = get_logger(__name__)

_HEADING_KEY = "is_heading"


def _page_headings_sorted(context: PageContext) -> list[tuple[float, str]]:
    """Return (y_top, text) for heading blocks on a page, ordered top-to-bottom."""
    headings: list[tuple[float, str]] = []
    for block in context.blocks:
        if not block.get(_HEADING_KEY):
            continue
        text = str(block.get("text", "")).strip()
        if not text:
            continue
        bbox = block.get("bbox")
        y0 = float(bbox[1]) if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else 0.0
        headings.append((y0, text))
    return sorted(headings, key=lambda item: item[0])


def _section_for_table(
    table_top: float, headings: list[tuple[float, str]], carried: str | None
) -> str | None:
    """Return the closest heading above a table, or the carried section."""
    section = carried
    for y0, text in headings:
        if y0 <= table_top:
            section = text
        else:
            break
    return section


def extract_document_tables(
    file_path: Path,
    page_contexts: list[PageContext],
    config: TableConfig,
    camelot_runner: camelot_extractor.CamelotRunner | None = None,
) -> TableExtractionResult:
    """Extract all tables from a document.

    Args:
        file_path: Path to the stored PDF file.
        page_contexts: Stored per-page metadata ordered by page number.
        config: Table-extraction thresholds.
        camelot_runner: Optional injected Camelot runner (for tests). When
            ``None``, Camelot is used only if installed and enabled.

    Returns:
        A :class:`TableExtractionResult` with tables and safe aggregate metrics.

    Raises:
        AppException: ``TABLE_EXTRACTION_FAILED`` (500) if the PDF cannot be
            opened for table extraction.
    """
    result = TableExtractionResult()
    contexts_by_page = {ctx.page_number: ctx for ctx in page_contexts}
    methods: set[str] = set()

    try:
        pdf = pdfplumber.open(str(file_path))
    except Exception as exc:  # noqa: BLE001 - normalize any pdfplumber failure
        logger.warning("pdfplumber failed to open %s for table extraction.", file_path.name)
        raise AppException(
            code="TABLE_EXTRACTION_FAILED",
            message="The document could not be opened for table extraction.",
            status_code=500,
        ) from exc

    try:
        with pdf:
            carried_section: str | None = None
            for context in page_contexts:
                result.pages_scanned += 1
                index = context.page_number - 1
                if index < 0 or index >= len(pdf.pages):
                    continue
                page = pdf.pages[index]
                headings = _page_headings_sorted(context)

                candidates = detect_candidates(page, context, config.max_tables_per_page)
                result.candidate_count += len(candidates)

                raw_tables, fallback_used = _extract_page(
                    page, file_path, context, config, camelot_runner
                )
                if fallback_used:
                    result.fallback_count += 1

                page_tables = _process_page_tables(
                    raw_tables,
                    context,
                    headings,
                    carried_section,
                    config,
                    fallback_used,
                )
                result.duplicate_count += page_tables.duplicate_count
                for method in page_tables.methods:
                    methods.add(method)
                result.tables.extend(page_tables.tables)

                if headings:
                    carried_section = headings[-1][1]

        detect_continuations(result.tables, contexts_by_page, config)
        result.methods_used = sorted(methods)
        return result
    except AppException:
        raise
    except Exception as exc:  # noqa: BLE001 - convert to a safe error
        logger.exception("Unexpected error during table extraction for %s", file_path.name)
        raise AppException(
            code="TABLE_EXTRACTION_FAILED",
            message="Failed to extract tables from the document.",
            status_code=500,
        ) from exc


def _extract_page(
    page: object,
    file_path: Path,
    context: PageContext,
    config: TableConfig,
    camelot_runner: camelot_extractor.CamelotRunner | None,
) -> tuple[list[RawTable], bool]:
    """Extract raw tables for a page, using Camelot only as a fallback."""
    raw_tables = pdfplumber_extractor.extract_page_tables(page, config.max_tables_per_page)
    if raw_tables:
        return raw_tables, False

    if not config.enable_camelot:
        return [], False

    has_lines = bool(getattr(page, "lines", None)) or bool(getattr(page, "rects", None))
    fallback = camelot_extractor.extract_page_tables(
        str(file_path),
        context.page_number,
        config,
        has_ruling_lines=has_lines,
        runner=camelot_runner,
    )
    return fallback, bool(fallback)


class _PageTables:
    """Internal container for processed tables of a single page."""

    def __init__(self) -> None:
        self.tables: list[ExtractedTable] = []
        self.duplicate_count = 0
        self.methods: set[str] = set()


def _process_page_tables(
    raw_tables: list[RawTable],
    context: PageContext,
    headings: list[tuple[float, str]],
    carried_section: str | None,
    config: TableConfig,
    fallback_used: bool,
) -> _PageTables:
    """Normalize, validate, associate, and de-duplicate a page's raw tables."""
    output = _PageTables()
    seen_fingerprints: set[str] = set()
    table_index = 0

    for raw in raw_tables:
        rows, norm_warnings, units, currency = normalize_table(raw)
        if not rows:
            continue
        rows = rows[: config.max_rows]
        rows = [r[: config.max_columns] for r in rows]

        header_rows, flattened, body_rows, header_warnings = detect_headers(rows)
        warnings = _dedupe(norm_warnings + header_warnings)
        if fallback_used:
            warnings.append("EXTRACTION_FALLBACK_USED")

        column_count = _column_count(header_rows, body_rows)
        normalized = NormalizedTable(
            header_rows=header_rows,
            flattened_headers=flattened,
            rows=body_rows,
            row_count=len(body_rows),
            column_count=column_count,
            units=units,
            currency=currency,
            bbox=raw.bbox,
            extraction_method=raw.extraction_method,
            engine_score=raw.engine_score,
            warnings=warnings,
        )

        validation = validate_table(normalized, config)
        if not validation.is_valid:
            continue
        normalized.warnings = _dedupe(validation.warnings)

        confidence = compute_confidence(normalized, has_header=bool(header_rows))
        if confidence < config.min_confidence:
            normalized.warnings.append("LOW_CONFIDENCE")

        fingerprint = build_fingerprint(
            context.page_number,
            header_rows,
            body_rows,
            raw.bbox,
            config.duplicate_bbox_tolerance,
        )
        if fingerprint in seen_fingerprints:
            output.duplicate_count += 1
            continue
        seen_fingerprints.add(fingerprint)

        title = detect_title(raw.bbox, context.blocks)
        section = _section_for_table(raw.bbox[1], headings, carried_section)

        output.tables.append(
            ExtractedTable(
                page_number=context.page_number,
                section_title=section,
                table_index=table_index,
                table_title=title,
                header_rows=header_rows,
                flattened_headers=flattened,
                rows=body_rows,
                markdown_content=render_markdown(flattened, body_rows),
                raw_text=render_raw_text(header_rows, body_rows),
                bbox=raw.bbox,
                extraction_method=raw.extraction_method,
                extraction_confidence=confidence,
                warnings=_dedupe(normalized.warnings),
                row_count=len(body_rows),
                column_count=column_count,
                units=units,
                currency=currency,
                fingerprint=fingerprint,
            )
        )
        output.methods.add(raw.extraction_method)
        table_index += 1

    return output


def _column_count(header_rows: list[list[str]], body_rows: list[list[str]]) -> int:
    """Return the effective column count across header and body rows."""
    widths = [len(r) for r in header_rows] + [len(r) for r in body_rows]
    return max(widths) if widths else 0


def _dedupe(items: list[str]) -> list[str]:
    """Return ``items`` without duplicates, preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def bbox_is_valid(bbox: BBox) -> bool:
    """Return whether a bounding box satisfies ``x1 > x0`` and ``y1 > y0``."""
    return bbox[2] > bbox[0] and bbox[3] > bbox[1]
