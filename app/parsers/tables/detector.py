"""Table candidate detection.

Combines multiple signals to describe where tables are likely to occur on a
page: vector ruling lines, pdfplumber's own table finder, and the Phase 3
``is_probable_table`` block metadata. The result is a set of candidate regions
with confidence and supporting signals. Actual cell extraction is performed by
the extractor modules; this module exists to explain *why* a region is treated
as a table and to keep noisy regions (prose, lists) from dominating.
"""

from typing import Any

from app.parsers.tables.types import BBox, PageContext, TableCandidate


def _block_bbox(block: dict) -> BBox | None:
    """Return a block bounding box from stored metadata, if present."""
    bbox = block.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return tuple(float(v) for v in bbox)  # type: ignore[return-value]
    if all(k in block for k in ("x0", "y0", "x1", "y1")):
        return (
            float(block["x0"]),
            float(block["y0"]),
            float(block["x1"]),
            float(block["y1"]),
        )
    return None


def _probable_table_boxes(context: PageContext) -> list[BBox]:
    """Return bounding boxes of Phase 3 probable-table blocks."""
    boxes: list[BBox] = []
    for block in context.blocks:
        if block.get("is_probable_table"):
            bbox = _block_bbox(block)
            if bbox is not None:
                boxes.append(bbox)
    return boxes


def detect_candidates(page: Any, context: PageContext, max_candidates: int) -> list[TableCandidate]:
    """Detect candidate table regions on a page.

    Args:
        page: A ``pdfplumber`` page object.
        context: Stored Phase 3 page metadata (blocks with detection flags).
        max_candidates: Maximum number of candidates to return.

    Returns:
        Candidate regions annotated with confidence and supporting signals.
    """
    candidates: list[TableCandidate] = []
    probable_boxes = _probable_table_boxes(context)

    try:
        found = (
            page.find_tables({"vertical_strategy": "lines", "horizontal_strategy": "lines"}) or []
        )
        text_found = (
            page.find_tables({"vertical_strategy": "text", "horizontal_strategy": "text"}) or []
        )
    except Exception:  # noqa: BLE001 - normalize pdfplumber failures
        found, text_found = [], []

    has_lines = bool(getattr(page, "lines", None)) or bool(getattr(page, "rects", None))

    for table in found:
        x0, y0, x1, y1 = table.bbox
        bbox: BBox = (float(x0), float(y0), float(x1), float(y1))
        signals = ["ruled_lines"] if has_lines else ["pdfplumber_lines"]
        if any(_boxes_overlap(bbox, pb) for pb in probable_boxes):
            signals.append("phase3_probable_table")
        candidates.append(
            TableCandidate(
                page_number=context.page_number,
                bbox=bbox,
                confidence=0.8 if has_lines else 0.6,
                detection_method="pdfplumber_lines",
                supporting_signals=signals,
            )
        )

    for table in text_found:
        x0, y0, x1, y1 = table.bbox
        bbox = (float(x0), float(y0), float(x1), float(y1))
        if any(_boxes_overlap(bbox, c.bbox) for c in candidates):
            continue
        signals = ["aligned_text_columns"]
        if any(_boxes_overlap(bbox, pb) for pb in probable_boxes):
            signals.append("phase3_probable_table")
        candidates.append(
            TableCandidate(
                page_number=context.page_number,
                bbox=bbox,
                confidence=0.55,
                detection_method="pdfplumber_text",
                supporting_signals=signals,
            )
        )

    return candidates[:max_candidates]


def _boxes_overlap(a: BBox, b: BBox) -> bool:
    """Return whether two bounding boxes intersect at all."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)
