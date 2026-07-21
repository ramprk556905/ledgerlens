"""Deterministic table fingerprinting for duplicate detection.

Builds a SHA-256 hash from stable table content (page number, normalized
headers, normalized rows, and a coarse bounding box) so that the same table
returned by multiple extraction strategies collapses to one stored row.
"""

import hashlib
import json

from app.parsers.tables.types import BBox


def _quantize_bbox(bbox: BBox, tolerance: float) -> tuple[int, int, int, int]:
    """Snap a bounding box to a tolerance grid so near-identical boxes match."""
    step = tolerance if tolerance > 0 else 1.0
    return tuple(int(round(coord / step)) for coord in bbox)  # type: ignore[return-value]


def build_fingerprint(
    page_number: int,
    header_rows: list[list[str]],
    rows: list[list[str]],
    bbox: BBox,
    bbox_tolerance: float,
) -> str:
    """Return a deterministic SHA-256 fingerprint for a normalized table."""
    payload = {
        "page": page_number,
        "headers": [[cell.strip().lower() for cell in row] for row in header_rows],
        "rows": [[cell.strip().lower() for cell in row] for row in rows],
        "bbox": _quantize_bbox(bbox, bbox_tolerance),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
