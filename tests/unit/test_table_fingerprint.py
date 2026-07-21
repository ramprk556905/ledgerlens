"""Unit tests for deterministic table fingerprinting."""

from app.parsers.tables.fingerprint import build_fingerprint


def test_fingerprint_is_deterministic():
    a = build_fingerprint(1, [["Metric"]], [["Revenue", "12.4"]], (10, 10, 100, 100), 5.0)
    b = build_fingerprint(1, [["Metric"]], [["Revenue", "12.4"]], (10, 10, 100, 100), 5.0)
    assert a == b


def test_fingerprint_case_insensitive_content():
    a = build_fingerprint(1, [["Metric"]], [["Revenue"]], (10, 10, 100, 100), 5.0)
    b = build_fingerprint(1, [["METRIC"]], [["revenue"]], (10, 10, 100, 100), 5.0)
    assert a == b


def test_fingerprint_tolerates_small_bbox_shift():
    a = build_fingerprint(1, [["Metric"]], [["Revenue"]], (10, 10, 100, 100), 5.0)
    b = build_fingerprint(1, [["Metric"]], [["Revenue"]], (12, 11, 101, 102), 5.0)
    assert a == b


def test_fingerprint_differs_on_content():
    a = build_fingerprint(1, [["Metric"]], [["Revenue"]], (10, 10, 100, 100), 5.0)
    b = build_fingerprint(1, [["Metric"]], [["Profit"]], (10, 10, 100, 100), 5.0)
    assert a != b


def test_fingerprint_differs_on_page():
    a = build_fingerprint(1, [["Metric"]], [["Revenue"]], (10, 10, 100, 100), 5.0)
    b = build_fingerprint(2, [["Metric"]], [["Revenue"]], (10, 10, 100, 100), 5.0)
    assert a != b
