"""Unit tests for pagination calculations."""

from app.schemas.document import PaginatedDocuments


def test_pages_rounds_up():
    """Total page count should round up for partial pages."""
    result = PaginatedDocuments.create(items=[], page=1, page_size=20, total=45)
    assert result.pages == 3


def test_pages_exact_multiple():
    """An exact multiple should not add an extra page."""
    result = PaginatedDocuments.create(items=[], page=1, page_size=10, total=20)
    assert result.pages == 2


def test_pages_zero_when_empty():
    """Zero total documents should yield zero pages."""
    result = PaginatedDocuments.create(items=[], page=1, page_size=20, total=0)
    assert result.pages == 0
