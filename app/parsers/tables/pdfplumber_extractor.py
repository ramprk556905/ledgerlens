"""Primary table extraction using ``pdfplumber``.

Runs a small, signal-driven set of strategies rather than every mode blindly:
a lines strategy for ruled tables and a text strategy for borderless aligned
tables. Overlapping results from the two strategies are de-duplicated, keeping
the ruled result when present.
"""

from typing import Any

from app.parsers.tables.types import BBox, RawTable

_LINES_SETTINGS = {"vertical_strategy": "lines", "horizontal_strategy": "lines"}
_TEXT_SETTINGS = {"vertical_strategy": "text", "horizontal_strategy": "text"}


def _has_ruling_lines(page: Any) -> bool:
    """Return whether the page contains vector ruling lines or rectangles."""
    try:
        lines = list(getattr(page, "lines", []) or [])
        rects = list(getattr(page, "rects", []) or [])
        edges = list(getattr(page, "edges", []) or [])
    except Exception:  # noqa: BLE001 - defensive against odd pdfplumber pages
        return False
    return bool(lines) or bool(rects) or len(edges) >= 4


def _bbox_of(table: Any) -> BBox:
    """Return a table's bounding box as floats."""
    x0, y0, x1, y1 = table.bbox
    return (float(x0), float(y0), float(x1), float(y1))


def _overlaps(a: BBox, b: BBox) -> bool:
    """Return whether two bounding boxes substantially overlap."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1e-6, (bx1 - bx0) * (by1 - by0))
    # Compare against the smaller region so a large borderless block that
    # subsumes one or more ruled tables is still recognized as overlapping.
    return inter / min(area_a, area_b) >= 0.5


def _engine_score(rows: list[list[str | None]], has_lines: bool) -> float:
    """Heuristic engine score in ``[0, 1]`` for a raw pdfplumber table."""
    if not rows:
        return 0.0
    widths = [len(r) for r in rows]
    consistency = widths.count(max(set(widths), key=widths.count)) / len(widths)
    base = 0.8 if has_lines else 0.6
    return round(min(1.0, base * consistency), 4)


def _extract_with(page: Any, settings: dict, method: str, has_lines: bool) -> list[RawTable]:
    """Extract tables from a page with a single strategy."""
    results: list[RawTable] = []
    try:
        found = page.find_tables(settings)
    except Exception:  # noqa: BLE001 - normalize any pdfplumber failure
        return results
    for table in found:
        try:
            rows = table.extract()
        except Exception:  # noqa: BLE001
            continue
        if not rows:
            continue
        results.append(
            RawTable(
                rows=rows,
                bbox=_bbox_of(table),
                extraction_method=method,
                engine_score=_engine_score(rows, has_lines),
                has_ruling_lines=has_lines,
            )
        )
    return results


def extract_page_tables(page: Any, max_tables: int) -> list[RawTable]:
    """Extract raw tables from one pdfplumber page using layered strategies.

    Args:
        page: A ``pdfplumber`` page object.
        max_tables: Maximum number of tables to return for the page.

    Returns:
        De-duplicated raw tables, preferring the ruled-lines result on overlap.
    """
    has_lines = _has_ruling_lines(page)

    line_tables = _extract_with(page, _LINES_SETTINGS, "pdfplumber_lines", has_lines)
    text_tables = _extract_with(page, _TEXT_SETTINGS, "pdfplumber_text", has_lines)

    combined: list[RawTable] = list(line_tables)
    for candidate in text_tables:
        if any(_overlaps(candidate.bbox, existing.bbox) for existing in combined):
            continue
        combined.append(candidate)

    return combined[:max_tables]
