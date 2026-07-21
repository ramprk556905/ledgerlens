"""Tests for SHA-256 hashing helpers."""

import hashlib

from app.utils.hashing import compute_sha256, new_sha256


def test_compute_sha256_matches_hashlib():
    """compute_sha256 should match hashlib for known input."""
    assert compute_sha256(b"abc") == hashlib.sha256(b"abc").hexdigest()


def test_new_sha256_incremental_equals_oneshot():
    """Incremental hashing should equal a single-shot digest."""
    hasher = new_sha256()
    hasher.update(b"hello ")
    hasher.update(b"world")
    assert hasher.hexdigest() == hashlib.sha256(b"hello world").hexdigest()
