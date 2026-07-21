"""Optional Camelot fallback extraction.

Camelot requires heavy optional dependencies (pandas, OpenCV) and, for the
lattice strategy, a system Ghostscript installation. This module never imports
Camelot at application import time and never crashes startup when Camelot is
missing: :func:`camelot_available` reports availability and
:func:`extract_page_tables` returns an empty list when it cannot run.

Tests inject a fake runner via :func:`extract_page_tables`'s ``runner`` argument
so no Ghostscript/Java/network access is required.
"""

from collections.abc import Callable

from app.core.logging import get_logger
from app.parsers.tables.types import BBox, RawTable, TableConfig

logger = get_logger(__name__)

# A runner takes (file_path, page_number, flavor) and returns a list of
# (rows, bbox, engine_score) tuples. This indirection keeps Camelot optional and
# fully mockable in tests.
CamelotRunner = Callable[[str, int, str], list[tuple[list[list[str]], BBox, float]]]


def camelot_available() -> bool:
    """Return whether the Camelot package can be imported."""
    try:
        import camelot  # noqa: F401
    except Exception:  # noqa: BLE001 - any import/dependency error means unavailable
        return False
    return True


def _default_runner(
    file_path: str, page_number: int, flavor: str
) -> list[tuple[list[list[str]], BBox, float]]:
    """Run Camelot for one page and flavor, returning rows/bbox/score tuples."""
    import camelot  # imported lazily; only reached when Camelot is available

    tables = camelot.read_pdf(file_path, pages=str(page_number), flavor=flavor)
    results: list[tuple[list[list[str]], BBox, float]] = []
    for table in tables:
        rows = [[str(cell) for cell in row] for row in table.data]
        raw_bbox = getattr(table, "_bbox", (0.0, 0.0, 0.0, 0.0))
        bbox: BBox = tuple(float(v) for v in raw_bbox)  # type: ignore[assignment]
        report = getattr(table, "parsing_report", {}) or {}
        accuracy = float(report.get("accuracy", 0.0)) / 100.0
        results.append((rows, bbox, max(0.0, min(1.0, accuracy))))
    return results


def extract_page_tables(
    file_path: str,
    page_number: int,
    config: TableConfig,
    has_ruling_lines: bool,
    runner: CamelotRunner | None = None,
) -> list[RawTable]:
    """Extract tables for one page via Camelot, choosing a flavor by signal.

    Uses ``lattice`` when ruling lines are present (and enabled), otherwise
    ``stream``. Returns an empty list when Camelot is unavailable or errors,
    logging a safe warning; it never raises.
    """
    active_runner = runner or (_default_runner if camelot_available() else None)
    if active_runner is None:
        logger.warning("Camelot unavailable; continuing with pdfplumber only.")
        return []

    flavors: list[str] = []
    if has_ruling_lines and config.try_lattice:
        flavors.append("lattice")
    if config.try_stream:
        flavors.append("stream")
    if not has_ruling_lines and config.try_lattice and "lattice" not in flavors:
        flavors.append("lattice")

    for flavor in flavors:
        method = f"camelot_{flavor}"
        try:
            produced = active_runner(file_path, page_number, flavor)
        except Exception:  # noqa: BLE001 - normalize any Camelot/runtime failure
            logger.warning("Camelot %s failed on page %d.", flavor, page_number)
            continue
        raw = _to_raw_tables(produced, method, has_ruling_lines, config)
        if raw:
            return raw
    return []


def _to_raw_tables(
    produced: list[tuple[list[list[str]], BBox, float]],
    method: str,
    has_ruling_lines: bool,
    config: TableConfig,
) -> list[RawTable]:
    """Convert runner tuples into :class:`RawTable` objects."""
    results: list[RawTable] = []
    for rows, bbox, score in produced[: config.max_tables_per_page]:
        if not rows:
            continue
        results.append(
            RawTable(
                rows=[list(r) for r in rows],
                bbox=bbox,
                extraction_method=method,
                engine_score=max(0.0, min(1.0, score)),
                has_ruling_lines=has_ruling_lines,
            )
        )
    return results
